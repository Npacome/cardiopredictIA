#!/usr/bin/env python3
"""
CardioPredict AI - Entrainement du modele EBM (Explainable Boosting Machine)
et export vers model_ebm.js (lu par index.html).

Usage:
    # Avec le vrai dataset (Kaggle: "Cardiovascular Diseases Risk Prediction", CVD_cleaned.csv)
    python train_ebm.py --csv CVD_cleaned.csv

    # Mode demonstration (donnees SYNTHETIQUES, uniquement pour tester la chaine)
    python train_ebm.py --demo

Le modele est ecrit dans model/model_ebm.json, lu par le serveur (app.py).
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split

TARGET = "Heart_Disease"

AGE_MID = {
    "18-24": 21, "25-29": 27, "30-34": 32, "35-39": 37, "40-44": 42,
    "45-49": 47, "50-54": 52, "55-59": 57, "60-64": 62, "65-69": 67,
    "70-74": 72, "75-79": 77, "80+": 82,
}

# Variables du modele (identiques a celles du formulaire web)
FEATURES = [
    "Sex", "Age", "BMI", "General_Health", "Diabetes", "Arthritis",
    "Depression", "Exercise", "Smoking_History",
    "Fruit_Consumption", "Green_Vegetables_Consumption", "FriedPotato_Consumption",
]
CATEGORICAL = ["Sex", "General_Health", "Diabetes", "Arthritis",
               "Depression", "Exercise", "Smoking_History"]
CONTINUOUS = [f for f in FEATURES if f not in CATEGORICAL]

LABELS_FR = {
    "Sex": "Sexe", "Age": "Âge", "BMI": "IMC (BMI)",
    "General_Health": "Santé générale", "Diabetes": "Diabète",
    "Arthritis": "Arthrite", "Depression": "Dépression",
    "Exercise": "Exercice physique", "Smoking_History": "Tabagisme",
    "Fruit_Consumption": "Fruits", "Green_Vegetables_Consumption": "Légumes verts",
    "FriedPotato_Consumption": "Fritures",
}


# --------------------------------------------------------------------------
# Donnees
# --------------------------------------------------------------------------
def load_real(csv_path):
    df = pd.read_csv(csv_path)
    missing = [c for c in [TARGET, "Age_Category", "BMI"] if c not in df.columns]
    if missing:
        sys.exit(f"Colonnes manquantes dans le CSV: {missing}")
    df["Age"] = df["Age_Category"].map(AGE_MID)
    df[TARGET] = (df[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
    df = df.dropna(subset=FEATURES + [TARGET])
    return df[FEATURES + [TARGET]]


def make_demo(n=30000, seed=0):
    """Donnees SYNTHETIQUES: ne sert qu'a verifier que la chaine fonctionne."""
    rng = np.random.default_rng(seed)
    age_cat = rng.choice(list(AGE_MID), n, p=np.array(
        [4, 5, 6, 7, 7, 7, 8, 9, 10, 11, 10, 8, 8]) / 100)
    age = np.array([AGE_MID[a] for a in age_cat], float)
    sex = rng.choice(["Female", "Male"], n)
    bmi = np.clip(rng.normal(28.6, 6.3, n), 14, 70)
    gh = rng.choice(["Excellent", "Very Good", "Good", "Fair", "Poor"], n,
                    p=[.2, .35, .28, .12, .05])
    dia = rng.choice(["No", "Yes", "No, pre-diabetes or borderline",
                      "Yes, but female told only during pregnancy"], n,
                     p=[.82, .13, .04, .01])
    art = rng.choice(["No", "Yes"], n, p=[.67, .33])
    dep = rng.choice(["No", "Yes"], n, p=[.8, .2])
    exe = rng.choice(["No", "Yes"], n, p=[.23, .77])
    smo = rng.choice(["No", "Yes"], n, p=[.58, .42])
    fruit = np.clip(rng.gamma(2, 15, n), 0, 120).round()
    veg = np.clip(rng.gamma(2, 8, n), 0, 120).round()
    fry = np.clip(rng.gamma(1.5, 4, n), 0, 120).round()

    s = pd.Series
    logit = (-5.6 + 0.055 * (age - 20)
             + s(gh).map({"Excellent": -.6, "Very Good": -.3, "Good": 0,
                          "Fair": .6, "Poor": 1.2}).values
             + s(dia).map({"No": 0, "Yes": .7, "No, pre-diabetes or borderline": .25,
                           "Yes, but female told only during pregnancy": .1}).values
             + .02 * np.clip(bmi - 25, 0, None)
             + (sex == "Male") * .5 + (smo == "Yes") * .35 + (exe == "No") * .25
             + (art == "Yes") * .3 + (dep == "Yes") * .2 - .004 * veg + .003 * fry)
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({
        "Sex": sex, "Age": age, "BMI": bmi.round(2), "General_Health": gh,
        "Diabetes": dia, "Arthritis": art, "Depression": dep, "Exercise": exe,
        "Smoking_History": smo, "Fruit_Consumption": fruit,
        "Green_Vegetables_Consumption": veg, "FriedPotato_Consumption": fry,
        TARGET: y})


# --------------------------------------------------------------------------
# Export du modele pour JavaScript
# --------------------------------------------------------------------------
def export_model(ebm, metrics, source, n_train):
    terms = []
    for i, name in enumerate(ebm.term_names_):
        assert "&" not in name, "Interactions non supportees par l'export (interactions=0)"
        scores = np.asarray(ebm.term_scores_[i], float)
        bins = ebm.bins_[i][0]
        t = {"name": name, "label": LABELS_FR.get(name, name),
             "scores": [round(float(v), 6) for v in scores]}
        if isinstance(bins, dict):
            t["type"] = "nominal"
            t["categories"] = {str(k): int(v) for k, v in bins.items()}
        else:
            t["type"] = "continuous"
            t["cuts"] = [round(float(v), 6) for v in bins]
        terms.append(t)
    return {
        "model": "EBM (interpret.glassbox.ExplainableBoostingClassifier)",
        "source": source,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train": int(n_train),
        "intercept": round(float(ebm.intercept_[0] if np.ndim(ebm.intercept_) else ebm.intercept_), 6),
        "metrics": metrics,
        "terms": terms,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="Chemin vers CVD_cleaned.csv")
    ap.add_argument("--demo", action="store_true", help="Donnees synthetiques (test)")
    ap.add_argument("--out", default="model/model_ebm.json")
    ap.add_argument("--check", default="", help="Ecrit un fichier de verification Python (tests)")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="Sous-echantillonner pour aller plus vite (0 = tout)")
    ap.add_argument("--outer-bags", type=int, default=8)
    args = ap.parse_args()

    if args.demo:
        df, source = make_demo(), "DEMO - donnees synthetiques (non valide cliniquement)"
    elif args.csv:
        df, source = load_real(args.csv), f"Dataset reel: {args.csv}"
    else:
        sys.exit("Donnez --csv CVD_cleaned.csv ou --demo")

    if args.max_rows and len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=42)

    X, y = df[FEATURES], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    ftypes = ["nominal" if f in CATEGORICAL else "continuous" for f in FEATURES]
    ebm = ExplainableBoostingClassifier(
        feature_names=FEATURES, feature_types=ftypes,
        interactions=0, max_bins=64, outer_bags=args.outer_bags, random_state=42)
    ebm.fit(Xtr, ytr)

    proba = ebm.predict_proba(Xte)[:, 1]
    prev = float(ytr.mean())
    thr = prev  # seuil de decision indicatif = prevalence
    tn, fp, fn, tp = confusion_matrix(yte, proba >= thr).ravel()
    metrics = {
        "auc": round(float(roc_auc_score(yte, proba)), 4),
        "average_precision": round(float(average_precision_score(yte, proba)), 4),
        "brier": round(float(brier_score_loss(yte, proba)), 4),
        "prevalence_train": round(prev, 4),
        "recall_at_prevalence": round(float(tp / (tp + fn)), 4),
        "specificity_at_prevalence": round(float(tn / (tn + fp)), 4),
        "n_test": int(len(yte)),
    }
    print("Metriques (jeu de test):", json.dumps(metrics, indent=2))

    model = export_model(ebm, metrics, source, len(ytr))
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)
    if args.check:
        chk = Xte.head(200).copy()
        chk["proba_python"] = ebm.predict_proba(Xte.head(200))[:, 1]
        chk.to_json(args.check, orient="records")
    print(f"Modele exporte: {args.out}")


if __name__ == "__main__":
    main()

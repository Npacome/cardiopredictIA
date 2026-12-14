"""Inference EBM en Python pur (sans la bibliotheque interpret).

Un EBM est un modele additif : logit = intercept + somme des scores de chaque variable.
Le fichier model/model_ebm.json contient, pour chaque variable, ses classes (ou
coupures) et les scores appris a l'entrainement.
"""
import json
import math
from bisect import bisect_right


class EBMModel:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            self.spec = json.load(f)
        self.intercept = self.spec["intercept"]
        self.terms = self.spec["terms"]
        self.feature_names = [t["name"] for t in self.terms]
        self.metrics = self.spec.get("metrics", {})
        self.version = self.spec.get("trained_at", "inconnu")
        self.source = self.spec.get("source", "inconnu")
        self.n_train = self.spec.get("n_train")
        self.is_demo = "DEMO" in str(self.source).upper()
        self.prevalence = self.metrics.get("prevalence_train", 0.08)

    @staticmethod
    def _bin_index(term, value):
        if value is None:
            return 0
        if term["type"] == "nominal":
            idx = term["categories"].get(str(value))
            return len(term["scores"]) - 1 if idx is None else idx
        # continu : indice = (nombre de coupures <= x) + 1
        return bisect_right(term["cuts"], value) + 1

    def predict(self, features):
        """features: dict {nom_variable: valeur}. Retourne (proba, logit, contributions)."""
        logit = self.intercept
        contributions = []
        for term in self.terms:
            score = term["scores"][self._bin_index(term, features.get(term["name"]))]
            logit += score
            contributions.append({"name": term["name"], "label": term["label"], "score": score})
        prob = 1.0 / (1.0 + math.exp(-logit))
        return prob, logit, contributions

    def risk_level(self, prob):
        """Niveaux relatifs a la prevalence observee dans les donnees d'entrainement."""
        if prob < 1.25 * self.prevalence:
            return "low"
        if prob < 3 * self.prevalence:
            return "moderate"
        return "high"

    def info(self):
        return {
            "model": "EBM",
            "trained_at": self.version,
            "source": self.source,
            "n_train": self.n_train,
            "auc": self.metrics.get("auc"),
            "prevalence": self.prevalence,
            "is_demo": self.is_demo,
        }

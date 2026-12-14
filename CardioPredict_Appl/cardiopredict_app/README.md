# CardioPredict AI — application web + base de données

Le participant remplit le formulaire → le **serveur** calcule la probabilité avec un modèle **EBM**
→ si la personne a donné son consentement, l'évaluation est **enregistrée dans une base SQLite**
pour les études futures. Une page **/admin** (protégée par jeton) permet de consulter, exporter et
compléter les données.

## 1. Lancer l'application (sur votre PC)

```bash
pip install -r requirements.txt
python app.py
```
- Formulaire patient : http://127.0.0.1:5000 (autres appareils du même Wi-Fi : l'adresse « Depuis un autre appareil » affichée au lancement)
- Administration : http://127.0.0.1:5000/admin
- Mot de passe administrateur par défaut : `cardioplus2026` (modifiable dans `app.py`, ou via `CARDIO_ADMIN_TOKEN`).

La base est créée automatiquement : `data/cardiopredict.db`.

## 2. Mettre le VRAI modèle (important)

Le modèle fourni (`model/model_ebm.json`) est entraîné sur des **données synthétiques** : il ne sert qu'à
tester l'application (une bannière jaune le signale). Pour le vrai modèle :

```bash
pip install -r requirements-train.txt
python train_ebm.py --csv CVD_cleaned.csv      # dataset Kaggle "Cardiovascular Diseases Risk Prediction"
```
Cela écrit `model/model_ebm.json` ; relancez le serveur. La bannière disparaît, et l'AUC réelle est affichée.
(Ou utilisez le notebook Colab `CardioPredict_EBM_Entrainement.ipynb`, puis copiez le JSON dans `model/`.)

## 3. Ce qui est enregistré (table `evaluations`)

Date (UTC), code participant (facultatif), les 13 réponses du formulaire + IMC, la probabilité, le logit,
le niveau de risque, la contribution de chaque variable, la version/source/AUC du modèle, et
`observed_outcome` (`unknown` / `yes` / `no`) à remplir plus tard lors du suivi (page admin).
Aucun nom, aucune adresse IP, aucun identifiant n'est stocké. **Rien n'est enregistré sans la case de consentement.**
Les profils « Exemple » ne sont jamais enregistrés.

Analyser les données avec pandas :
```python
import sqlite3, pandas as pd
df = pd.read_sql("SELECT * FROM evaluations", sqlite3.connect("data/cardiopredict.db"))
```
Quand `observed_outcome` est renseigné, vous pouvez calculer l'AUC réelle du modèle sur vos participants
et réentraîner un modèle avec vos propres données.

## 4. Sécurité intégrée

- Seul `POST /api/predict` est public ; tout `/api/admin/*` exige le jeton (`X-Admin-Token`), comparé en temps constant.
- Validation stricte côté serveur (valeurs autorisées, bornes numériques, taille de requête 20 Ko), requêtes SQL paramétrées.
- Limitation de débit par IP (30 prédictions/min ; tentatives admin limitées).
- Export CSV protégé contre l'injection de formules Excel ; affichage sans HTML injecté.

## 5. Mettre en ligne (pour que d'autres personnes l'utilisent)

Le serveur doit rester allumé et garder le fichier `data/` (disque persistant).
- **PythonAnywhere** (gratuit, fichiers persistants) : adapté à ce projet Flask + SQLite.
- **VPS / Render / Railway** : `gunicorn -w 2 -b 0.0.0.0:8000 app:app` ; attention, un disque *éphémère* efface la base
  à chaque redémarrage → activez un disque persistant ou sauvegardez via l'export CSV.
- Utilisez **HTTPS** (données de santé) et définissez `CARDIO_ADMIN_TOKEN` en variable d'environnement.
- Sauvegarde : copiez régulièrement `data/cardiopredict.db`.

## 6. Cadre éthique

Il s'agit de données de santé : avant de collecter auprès de vraies personnes, validez le protocole avec votre
encadreur (accord éthique, information des participants, conformité à la loi ivoirienne sur la protection des
données personnelles / ARTCI). Les résultats sont une estimation statistique, **pas un diagnostic médical**.

## Fichiers

| Fichier | Rôle |
|---|---|
| `app.py` | Serveur Flask : API, base SQLite, administration |
| `ebm_predict.py` | Calcul de la prédiction EBM (Python pur) |
| `model/model_ebm.json` | Modèle exporté par `train_ebm.py` |
| `train_ebm.py` | Entraînement EBM (vrai dataset ou `--demo`) |
| `static/index.html` | Formulaire patient |
| `static/admin.html` | Page d'administration |

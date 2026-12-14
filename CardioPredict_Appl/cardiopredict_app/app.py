"""CardioPredict AI - serveur web (Flask) + base de donnees SQLite.

Lancement :  python app.py        puis ouvrir http://127.0.0.1:5000
Production : gunicorn -w 2 -b 0.0.0.0:8000 app:app

- Public  : GET /  (formulaire) et POST /api/predict (prediction + enregistrement si consentement)
- Admin   : GET /admin et /api/admin/*  (proteges par un jeton secret, voir README)
"""
import csv
import hmac
import io
import json
import math
import os
import re
import secrets
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import wraps

from flask import Flask, Response, g, jsonify, request, send_from_directory
from werkzeug.middleware.proxy_fix import ProxyFix

from ebm_predict import EBMModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("CARDIO_DATA_DIR", os.path.join(BASE_DIR, "data"))
DB_PATH = os.environ.get("CARDIO_DB", os.path.join(DATA_DIR, "cardiopredict.db"))
MODEL_PATH = os.environ.get("CARDIO_MODEL", os.path.join(BASE_DIR, "model", "model_ebm.json"))
os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(__name__, static_folder=None)
if os.environ.get("RENDER"):  # derriere le proxy Render : vraie IP client + HTTPS
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024  # 20 Ko max par requete
model = EBMModel(MODEL_PATH)

# ---------------------------------------------------------------------------
# Jeton administrateur
# ---------------------------------------------------------------------------
DEFAULT_ADMIN_TOKEN = "cardioplus2026"


def load_admin_token():
    """Mot de passe admin : CARDIO_ADMIN_TOKEN s'il est defini, sinon la valeur par defaut."""
    env = os.environ.get("CARDIO_ADMIN_TOKEN", "").strip()
    return env or DEFAULT_ADMIN_TOKEN


ADMIN_TOKEN = load_admin_token()
if os.environ.get("RENDER") and ADMIN_TOKEN == DEFAULT_ADMIN_TOKEN:
    raise RuntimeError("Definissez CARDIO_ADMIN_TOKEN (variable d'environnement) en production.")

# ---------------------------------------------------------------------------
# Validation des entrees
# ---------------------------------------------------------------------------
AGE_MID = {"18-24": 21, "25-29": 27, "30-34": 32, "35-39": 37, "40-44": 42, "45-49": 47,
           "50-54": 52, "55-59": 57, "60-64": 62, "65-69": 67, "70-74": 72, "75-79": 77, "80+": 82}
YES_NO = {"Yes", "No"}
CHOICES = {
    "Sex": {"Female", "Male"},
    "Age_Category": set(AGE_MID),
    "General_Health": {"Excellent", "Very Good", "Good", "Fair", "Poor"},
    "Diabetes": {"No", "Yes", "No, pre-diabetes or borderline",
                 "Yes, but female told only during pregnancy"},
    "Arthritis": YES_NO, "Depression": YES_NO, "Exercise": YES_NO, "Smoking_History": YES_NO,
}
RANGES = {
    "Height_cm": (120, 220), "Weight_kg": (30, 250),
    "Fruit_Consumption": (0, 120), "Green_Vegetables_Consumption": (0, 120),
    "FriedPotato_Consumption": (0, 120),
}
CODE_RE = re.compile(r"^[A-Za-z0-9_.\- ]{0,30}$")
OUTCOMES = {"unknown", "yes", "no"}


class ValidationError(Exception):
    pass


def validate_inputs(data):
    if not isinstance(data, dict):
        raise ValidationError("Corps JSON invalide.")
    inputs = data.get("inputs")
    if not isinstance(inputs, dict):
        raise ValidationError("Champ 'inputs' manquant.")
    clean = {}
    for name, allowed in CHOICES.items():
        v = inputs.get(name)
        if v not in allowed:
            raise ValidationError(f"Valeur invalide pour {name}.")
        clean[name] = v
    for name, (lo, hi) in RANGES.items():
        v = inputs.get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValidationError(f"{name} doit etre un nombre entre {lo} et {hi}.")
        clean[name] = float(v)
    consent = data.get("consent", False)
    if not isinstance(consent, bool):
        raise ValidationError("Le champ 'consent' doit etre vrai ou faux.")
    code = data.get("participant_code", "")
    if code is None:
        code = ""
    if not isinstance(code, str) or not CODE_RE.match(code.strip()):
        raise ValidationError("Code participant invalide (lettres, chiffres, . _ - espace, 30 max).")
    clean["BMI"] = round(clean["Weight_kg"] / (clean["Height_cm"] / 100) ** 2, 2)
    return clean, consent, code.strip()


# ---------------------------------------------------------------------------
# Base de donnees
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS evaluations (
    id                TEXT PRIMARY KEY,
    created_at        TEXT NOT NULL,
    participant_code  TEXT,
    consent           INTEGER NOT NULL CHECK (consent = 1),
    sex               TEXT NOT NULL,
    age_category      TEXT NOT NULL,
    height_cm         REAL NOT NULL,
    weight_kg         REAL NOT NULL,
    bmi               REAL NOT NULL,
    general_health    TEXT NOT NULL,
    diabetes          TEXT NOT NULL,
    arthritis         TEXT NOT NULL,
    depression        TEXT NOT NULL,
    exercise          TEXT NOT NULL,
    smoking_history   TEXT NOT NULL,
    fruit_consumption REAL NOT NULL,
    green_veg_consumption REAL NOT NULL,
    fried_potato_consumption REAL NOT NULL,
    probability       REAL NOT NULL,
    logit             REAL NOT NULL,
    risk_level        TEXT NOT NULL,
    contributions_json TEXT NOT NULL,
    model_version     TEXT,
    model_source      TEXT,
    model_auc         REAL,
    observed_outcome  TEXT NOT NULL DEFAULT 'unknown' CHECK (observed_outcome IN ('unknown','yes','no')),
    outcome_updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_eval_created ON evaluations(created_at);
"""


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH, timeout=10)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    con.commit()
    con.close()


init_db()


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Limitation de debit (en memoire, par adresse IP)
# ---------------------------------------------------------------------------
_hits = defaultdict(deque)


def too_many(bucket, limit, window=60):
    key = (bucket, request.remote_addr)
    q, t = _hits[key], time.monotonic()
    while q and t - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(t)
    return False


_fails = defaultdict(deque)


def _prune_fails(ip, window=60):
    q, t = _fails[ip], time.monotonic()
    while q and t - q[0] > window:
        q.popleft()
    return q


def too_many_failures(limit=10):
    """Bloque une IP apres 10 mauvais mots de passe en 1 minute (mot de passe simple = on limite les essais)."""
    return len(_prune_fails(request.remote_addr)) >= limit


def record_failure():
    _prune_fails(request.remote_addr).append(time.monotonic())


def admin_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if too_many("admin", 60):
            return jsonify(error="Trop de requetes."), 429
        if too_many_failures():
            return jsonify(error="Trop de tentatives. Reessayez dans une minute."), 429
        token = request.headers.get("X-Admin-Token", "")
        if not hmac.compare_digest(token.encode(), ADMIN_TOKEN.encode()):
            record_failure()
            return jsonify(error="Acces refuse."), 401
        return fn(*a, **kw)
    return wrapper


@app.after_request
def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.get("/")
def page_index():
    return send_from_directory(os.path.join(BASE_DIR, "static"), "index.html")


@app.get("/admin")
def page_admin():
    return send_from_directory(os.path.join(BASE_DIR, "static"), "admin.html")


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------
@app.get("/api/model")
def api_model():
    return jsonify(model.info())


@app.post("/api/predict")
def api_predict():
    if too_many("predict", 30):
        return jsonify(error="Trop de requetes, reessayez dans une minute."), 429
    data = request.get_json(silent=True)
    try:
        inputs, consent, code = validate_inputs(data)
    except ValidationError as e:
        return jsonify(error=str(e)), 400

    features = {
        "Sex": inputs["Sex"], "Age": AGE_MID[inputs["Age_Category"]], "BMI": inputs["BMI"],
        "General_Health": inputs["General_Health"], "Diabetes": inputs["Diabetes"],
        "Arthritis": inputs["Arthritis"], "Depression": inputs["Depression"],
        "Exercise": inputs["Exercise"], "Smoking_History": inputs["Smoking_History"],
        "Fruit_Consumption": inputs["Fruit_Consumption"],
        "Green_Vegetables_Consumption": inputs["Green_Vegetables_Consumption"],
        "FriedPotato_Consumption": inputs["FriedPotato_Consumption"],
    }
    prob, logit, contributions = model.predict(features)
    level = model.risk_level(prob)

    record_id = None
    if consent:  # on n'enregistre RIEN sans consentement explicite
        record_id = str(uuid.uuid4())
        db = get_db()
        db.execute(
            """INSERT INTO evaluations (id, created_at, participant_code, consent, sex, age_category,
                height_cm, weight_kg, bmi, general_health, diabetes, arthritis, depression, exercise,
                smoking_history, fruit_consumption, green_veg_consumption, fried_potato_consumption,
                probability, logit, risk_level, contributions_json, model_version, model_source, model_auc)
               VALUES (?,?,?,1,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (record_id, now_iso(), code, inputs["Sex"], inputs["Age_Category"], inputs["Height_cm"],
             inputs["Weight_kg"], inputs["BMI"], inputs["General_Health"], inputs["Diabetes"],
             inputs["Arthritis"], inputs["Depression"], inputs["Exercise"], inputs["Smoking_History"],
             inputs["Fruit_Consumption"], inputs["Green_Vegetables_Consumption"],
             inputs["FriedPotato_Consumption"], round(prob, 6), round(logit, 6), level,
             json.dumps({c["name"]: round(c["score"], 5) for c in contributions}),
             model.version, model.source, model.metrics.get("auc")))
        db.commit()

    return jsonify(
        probability=prob, logit=logit, risk_level=level, bmi=inputs["BMI"],
        prevalence=model.prevalence, contributions=contributions,
        saved=record_id is not None, id=record_id, model=model.info())


# ---------------------------------------------------------------------------
# API administrateur
# ---------------------------------------------------------------------------
def row_to_dict(r):
    d = dict(r)
    d["contributions"] = json.loads(d.pop("contributions_json"))
    return d


@app.get("/api/admin/records")
@admin_required
def admin_records():
    try:
        limit = min(max(int(request.args.get("limit", 200)), 1), 1000)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        return jsonify(error="Parametres invalides."), 400
    db = get_db()
    total = db.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0]
    rows = db.execute("SELECT * FROM evaluations ORDER BY created_at DESC LIMIT ? OFFSET ?",
                      (limit, offset)).fetchall()
    return jsonify(total=total, records=[row_to_dict(r) for r in rows])


@app.get("/api/admin/stats")
@admin_required
def admin_stats():
    db = get_db()
    one = lambda q: db.execute(q).fetchone()[0]
    levels = {r[0]: r[1] for r in db.execute("SELECT risk_level, COUNT(*) FROM evaluations GROUP BY risk_level")}
    outcomes = {r[0]: r[1] for r in db.execute("SELECT observed_outcome, COUNT(*) FROM evaluations GROUP BY observed_outcome")}
    return jsonify(
        total=one("SELECT COUNT(*) FROM evaluations"),
        mean_probability=one("SELECT COALESCE(AVG(probability),0) FROM evaluations"),
        levels=levels, outcomes=outcomes, model=model.info())


@app.patch("/api/admin/records/<rid>")
@admin_required
def admin_update(rid):
    body = request.get_json(silent=True) or {}
    outcome = body.get("observed_outcome")
    if outcome not in OUTCOMES:
        return jsonify(error="observed_outcome doit etre unknown, yes ou no."), 400
    db = get_db()
    cur = db.execute("UPDATE evaluations SET observed_outcome=?, outcome_updated_at=? WHERE id=?",
                     (outcome, now_iso(), rid))
    db.commit()
    return (jsonify(ok=True) if cur.rowcount else (jsonify(error="Introuvable."), 404))


@app.delete("/api/admin/records/<rid>")
@admin_required
def admin_delete(rid):
    db = get_db()
    cur = db.execute("DELETE FROM evaluations WHERE id=?", (rid,))
    db.commit()
    return (jsonify(ok=True) if cur.rowcount else (jsonify(error="Introuvable."), 404))


def csv_safe(v):
    """Neutralise l'injection de formules Excel (=, +, -, @) dans les champs texte."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


@app.get("/api/admin/export.csv")
@admin_required
def admin_export_csv():
    rows = [row_to_dict(r) for r in get_db().execute("SELECT * FROM evaluations ORDER BY created_at")]
    out = io.StringIO()
    out.write("﻿")  # BOM : Excel lit correctement l'UTF-8
    if rows:
        contrib_keys = list(rows[0]["contributions"].keys())
        base_keys = [k for k in rows[0] if k != "contributions"]
        w = csv.writer(out)
        w.writerow(base_keys + ["contrib_" + k for k in contrib_keys])
        for r in rows:
            w.writerow([csv_safe(r[k]) for k in base_keys] + [r["contributions"].get(k) for k in contrib_keys])
    return Response(out.getvalue(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=cardiopredict_export.csv"})


@app.get("/api/admin/export.json")
@admin_required
def admin_export_json():
    rows = [row_to_dict(r) for r in get_db().execute("SELECT * FROM evaluations ORDER BY created_at")]
    return Response(json.dumps(rows, ensure_ascii=False, indent=1), mimetype="application/json",
                    headers={"Content-Disposition": "attachment; filename=cardiopredict_export.json"})


def lan_ip():
    """Adresse IP locale de cet ordinateur sur le reseau (Wi-Fi / Ethernet)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # aucune donnee n'est envoyee
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


if __name__ == "__main__":
    # 0.0.0.0 = accessible depuis les autres appareils du meme reseau.
    # Pour limiter a cet ordinateur seulement : HOST=127.0.0.1 (PowerShell : $env:HOST="127.0.0.1")
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    print(f"\nCardioPredict AI demarre sur le port {port}\n")
    print("  Sur cet ordinateur :")
    print(f"    Formulaire     : http://127.0.0.1:{port}")
    print(f"    Administration : http://127.0.0.1:{port}/admin")
    ip = lan_ip()
    if host == "0.0.0.0" and ip:
        print("  Depuis un autre appareil (meme Wi-Fi) :")
        print(f"    Formulaire     : http://{ip}:{port}")
        print(f"    Administration : http://{ip}:{port}/admin")
    print()
    app.run(host=host, port=port, debug=False, threaded=True)

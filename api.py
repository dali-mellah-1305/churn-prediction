
import json
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# 1. Version de l'application
APP_VERSION = (
    os.getenv('RENDER_GIT_COMMIT')
    or os.getenv('APP_VERSION', 'dev')
)[:7]


# 2. Chargement des artefacts ML
model = joblib.load('model.joblib')

expected_columns = list(joblib.load('expected_columns.joblib'))

with open('best_run.json', encoding='utf-8') as f:
    best_run = json.load(f)

with open('feature_schema.json', encoding='utf-8') as f:
    FEATURE_SCHEMA = json.load(f)


# 3. Configuration des origines autorisées
ALLOWED_ORIGINS = os.getenv(
    'ALLOWED_ORIGINS',
    'https://TON-USERNAME.github.io,http://localhost:5500'
).split(',')


# 4. Initialisation de FastAPI
app = FastAPI(
    title='Churn Prediction API',
    version=APP_VERSION
)


# 5. Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=['GET', 'POST'],
    allow_headers=['Content-Type'],
)


# 6. Endpoint : vérifier l'état de l'API
@app.get('/health')
def health():
    return {
        'status': 'ok',
        'version': APP_VERSION,
        'modele': best_run['run_name'],
        'f1': best_run['f1'],
        'entraine_le': best_run.get('trained_at'),
    }


# 7. Endpoint : récupérer le schéma des variables
@app.get('/schema')
def schema():
    return FEATURE_SCHEMA


# 8. Endpoint : prédiction du churn
@app.post('/predict')
def predict(client: dict):

    # Vérification des champs manquants
    missing = [
        f['name']
        for f in FEATURE_SCHEMA['fields']
        if f['name'] not in client
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail=f'Champs manquants : {missing}'
        )

    try:
        # Transformation des données et One-Hot Encoding
        row = pd.get_dummies(pd.DataFrame([client]))

        # Alignement des colonnes avec le modèle
        row = row.reindex(
            columns=expected_columns,
            fill_value=0
        ).astype(float)

        # Prédiction de la probabilité de churn
        proba = float(model.predict_proba(row)[0][1])

    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f'Entrée invalide : {exc}'
        )

    # Résultat de la prédiction
    return {
        'churn': int(proba >= 0.5),
        'probabilite': round(proba, 4)
    }

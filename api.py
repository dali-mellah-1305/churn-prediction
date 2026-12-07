import json
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


APP_VERSION = (os.getenv('RENDER_GIT_COMMIT') or os.getenv('APP_VERSION', 'dev'))[:7]

model = joblib.load('model.joblib')
expected_columns = list(joblib.load('expected_columns.joblib'))

with open('best_run.json', encoding='utf-8') as f:
    best_run = json.load(f)

with open('feature_schema.json', encoding='utf-8') as f:
    FEATURE_SCHEMA = json.load(f)

ALLOWED_ORIGINS = os.getenv(
    'ALLOWED_ORIGINS',
    'https://TON-USERNAME.github.io,http://localhost:5500',
).split(',')

FIELD_TYPES = {'str': (str,), 'int': (int,), 'float': (int, float)}

app = FastAPI(title='Churn Prediction API', version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=['GET', 'POST'],
    allow_headers=['Content-Type'],
)


@app.get('/')
def home():
    return {'message': app.title}


@app.get('/health')
def health():
    return {
        'status': 'ok',
        'version': APP_VERSION,
        'modele': best_run['run_name'],
        'f1': best_run['f1'],
        'entraine_le': best_run.get('trained_at'),
    }


@app.get('/schema')
def schema():
    return FEATURE_SCHEMA


@app.post('/predict')
def predict(client: dict):
    fields = FEATURE_SCHEMA['fields']
    missing = [field['name'] for field in fields if field['name'] not in client]
    if missing:
        raise HTTPException(status_code=422, detail=f'Champs manquants : {missing}')

    customer = {}
    for field in fields:
        name = field['name']
        value = client[name]
        dtype = field['dtype']
        if type(value) not in FIELD_TYPES[dtype]:
            raise HTTPException(status_code=422, detail=f'{name} : type {dtype} attendu')
        if field['type'] == 'select':
            if value not in field['options']:
                raise HTTPException(status_code=422, detail=f'{name} : option inconnue')
        elif not field['min'] <= value <= field['max']:
            raise HTTPException(
                status_code=422,
                detail=f"{name} : valeur attendue entre {field['min']} et {field['max']}",
            )
        customer[name] = value

    row = pd.get_dummies(pd.DataFrame([customer]))
    row = row.reindex(columns=expected_columns, fill_value=0).astype(float)
    proba = float(model.predict_proba(row)[0][1])

    return {'churn': int(proba >= 0.5), 'probabilite': round(proba, 4)}

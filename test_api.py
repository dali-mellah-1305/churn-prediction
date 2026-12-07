"""Tests automatiques de l'API. Lancer avec : pytest -v"""
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)

# Un client valide, utilisé comme base par plusieurs tests
VALID = {
    "CreditScore": 619, "Geography": "France", "Gender": "Female", "Age": 42,
    "Tenure": 2, "Balance": 0.0, "NumOfProducts": 1, "HasCrCard": 1,
    "IsActiveMember": 1, "EstimatedSalary": 101348.88,
}


def test_home():
    response = client.get("/")
    # TODO 1 : code HTTP attendu quand tout va bien
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    # TODO 2 : valeur attendue du champ "status"
    assert response.json()["status"] == "ok"


def test_predict_valide():
    # TODO 3 : route de prédiction
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert body["churn"] in (0, 1)
    assert 0 <= body["probabilite"] <= 1


def test_predict_age_negatif():
    data = {**VALID, "Age": -5}
    response = client.post("/predict", json=data)
    # TODO 5 : code HTTP renvoyé par FastAPI quand une donnée est invalide
    assert response.status_code == 422


def test_predict_champ_manquant():
    data = VALID.copy()
    # TODO 6 : supprimer le champ "Geography" du dictionnaire data
    del data["Geography"]
    response = client.post("/predict", json=data)
    assert response.status_code == 422


def test_predict_pays_inconnu():
    # TODO 7 : écrire ce test vous-même : un client avec Geography = "Tunisia"
    # doit être refusé (code 422)
    data = {**VALID, "Geography": "Tunisia"}
    response = client.post("/predict", json=data)
    assert response.status_code == 422


def test_predict_type_invalide():
    data = {**VALID, "Age": "abc"}
    response = client.post("/predict", json=data)
    assert response.status_code == 422


def test_predict_deterministe():
    # Le même client doit toujours recevoir la même réponse
    r1 = client.post("/predict", json=VALID).json()
    r2 = client.post("/predict", json=VALID).json()
    assert r1 == r2

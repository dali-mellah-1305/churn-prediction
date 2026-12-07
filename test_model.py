
import joblib
from sklearn.metrics import f1_score

from retrain import (
    load_base,
    find_target,
    find_drop,
    split_base,
    prepare
)


# 1. Charger le modèle entraîné
model = joblib.load("model.joblib")

# 2. Charger les colonnes attendues
expected_columns = list(
    joblib.load("expected_columns.joblib")
)

# 3. Charger le dataset
df = load_base()

# 4. Identifier la variable cible
target = find_target(df)

# 5. Identifier les colonnes à supprimer
drop = find_drop(df, target)

# 6. Découpage Train/Test identique à retrain.py
train_df, test_df = split_base(df)

# 7. Prétraitement et One-Hot Encoding
X_test, y_test = prepare(test_df, target, drop)

# 8. Aligner les colonnes avec celles du modèle
X_test = X_test.reindex(
    columns=expected_columns,
    fill_value=0
).astype(float)


# Test 1 : vérifier le chargement du modèle
def test_model_loaded():
    assert model is not None


# Test 2 : vérifier les colonnes
def test_feature_columns():
    assert list(X_test.columns) == expected_columns


# Test 3 : vérifier les prédictions
def test_model_prediction():
    y_pred = model.predict(X_test)

    assert len(y_pred) == len(y_test)
    assert set(y_pred).issubset({0, 1})


# Test 4 : vérifier les probabilités
def test_model_probability():
    probabilities = model.predict_proba(X_test)

    assert probabilities.shape == (len(X_test), 2)
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()


# Test 5 : vérifier la performance du modèle
def test_model_f1():
    y_pred = model.predict(X_test)

    score = f1_score(y_test, y_pred)

    print(f"F1-score : {score:.4f}")

    assert score >= 0.40

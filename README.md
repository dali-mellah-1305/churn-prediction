# TP3 – MLOps : Suivi des expériences, gestion des modèles et tests d'API
**MLOps – From Experiment Tracking to Model Deployment**

##  Objectif

Découvrir trois pratiques fondamentales du MLOps :

- **MLflow Tracking :** suivre les expériences, enregistrer les paramètres, les métriques et les modèles.
- **Model Registry :** gérer les versions des modèles et les alias (`champion`).
- **Pytest :** automatiser les tests de qualité du modèle et de l'API FastAPI.

##  Prérequis

- Python 3.9+
- TP1 et TP2 terminés.
- Connaissances de base en Python, scikit-learn et FastAPI.
- Dataset `churn.csv`.

##  Structure du projet

```text
tp3_mlops/
├── churn.csv
├── common.py
├── train_mlflow.py
├── select_best.py
├── register_model.py
├── load_champion.py
├── api.py
├── test_api.py
├── test_model.py
└── requirements.txt
```

##  Installation

Créer et activer un environnement virtuel :

**Windows :**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**Linux / macOS :**
```bash
python -m venv venv
source venv/bin/activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

##  Réalisation du TP

### 1. Suivi des expériences avec MLflow

```bash
python train_mlflow.py
```

Entraîner plusieurs modèles et enregistrer leurs paramètres, métriques et artefacts.

### 2. Interface MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Interface disponible sur : http://127.0.0.1:5000

### 3. Sélection du meilleur modèle

```bash
python select_best.py
```

Sélectionner le meilleur modèle selon le F1-score et exporter les artefacts avec Joblib.

### 4. Model Registry

```bash
python register_model.py
python load_champion.py
```

Enregistrer le modèle, gérer ses versions et promouvoir la version retenue avec l'alias `champion`.

### 5. Tests automatisés

```bash
pytest -v
```

Vérifier automatiquement la qualité du modèle et le fonctionnement de l'API.

##  Technologies utilisées

- Python
- Pandas
- Scikit-learn
- MLflow
- Joblib
- FastAPI
- Pydantic
- Pytest


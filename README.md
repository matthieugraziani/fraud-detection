# Fraud Detection

<div align="center">

[![CI](https://github.com/matthieugraziani/fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/matthieugraziani/fraud-detection/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![MLflow](https://img.shields.io/badge/tracking-MLflow-orange.svg)](https://mlflow.org/)

</div>

Pipeline de détection d'anomalies et de fraude par apprentissage non supervisé, avec benchmark de modèles, API FastAPI et dashboard Streamlit. Le dépôt vise une architecture reproductible allant de l'exploration des données à l'inférence.

## Fonctionnalités

- **Modèles** : Isolation Forest, Autoencoder PyTorch et LSTM Autoencoder.
- **Évaluation** : ROC-AUC, Average Precision, F1, précision, rappel, spécificité et balanced accuracy.
- **Préparation des données** : normalisation RobustScaler, variables retardées et statistiques glissantes.
- **Serving** : API REST FastAPI et dashboard Streamlit.
- **MLOps** : suivi MLflow, versionnement des exécutions, comparaison des métriques et détection de régression.

## Architecture

```text
CSV / données synthétiques
          |
          v
   Chargement + features
          |
          v
 RobustScaler (fit train)
          |
          +------ Isolation Forest
          +------ Autoencoder
          +------ LSTM Autoencoder
          |
          v
 Évaluation + MLflow
       /       \
      v         v
  FastAPI    Streamlit
```

## Installation

Python 3.10 ou supérieur est requis.

```bash
git clone https://github.com/matthieugraziani/fraud-detection.git
cd fraud-detection
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Données

Le benchmark utilise le jeu de données Credit Card Fraud (Kaggle, 284 807 transactions dont 492 fraudes). Le téléchargement Kaggle nécessite un jeton API configuré localement. Ne commitez jamais `kaggle.json` ni vos identifiants.

Pour tester sans compte Kaggle :

```bash
python -c "from fraud_detection.data.loader import generate_synthetic; generate_synthetic()"
```

Cela génère un fichier synthétique dans `data/raw/`.

## Utilisation

### Tests et qualité

```bash
ruff check src tests
ruff format --check src tests
mypy --explicit-package-bases --config-file pyproject.toml src/fraud_detection
pytest tests -q --cov=fraud_detection
```

### Benchmark et suivi des versions

Démarrez MLflow dans un terminal :

```bash
mlflow ui --port 5000
```

Puis lancez le benchmark :

```bash
python -m fraud_detection.evaluation.benchmark \
  --data data/raw/creditcard.csv \
  --target Class \
  --experiment fraud-detection \
  --model-version 0.1.1
```

Chaque exécution est enregistrée dans MLflow avec le nom et la version du modèle, les métriques de test, le seuil calibré sur validation et l'identifiant de l'exécution de référence. La version du package installé est utilisée si `--model-version` n'est pas renseigné.

La comparaison est effectuée séparément pour chaque modèle (Isolation Forest, Autoencoder, LSTM-AE). Une baisse relative supérieure à 5 % sur AUC-ROC, Average Precision ou F1 est signalée comme une régression. Pour faire échouer le benchmark en cas de régression :

```bash
python -m fraud_detection.evaluation.benchmark \
  --data data/raw/creditcard.csv \
  --target Class \
  --experiment fraud-detection \
  --regression-tolerance 0.05 \
  --fail-on-regression
```

Consultez l'historique complet et exportez-le en CSV :

```bash
python -m fraud_detection.tracking.report --experiment fraud-detection
python -m fraud_detection.tracking.report --experiment fraud-detection --output reports/model-performance.csv
```

L'interface MLflow (`http://localhost:5000`) permet également d'explorer les exécutions, les paramètres, les métriques et les artefacts sauvegardés.

### API FastAPI

```bash
uvicorn fraud_detection.serving.api:app --reload --port 8000
# ou
ad-api
```

- `GET /health`
- `POST /predict`
- `POST /threshold/{model_name}?threshold=0.7`

Exemple :

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[[0.1,-1.2,0.8,0.3]],"model_name":"isolation_forest"}'
```

Le nombre et l'ordre des features envoyées doivent correspondre exactement à ceux utilisés lors de l'entraînement du modèle.

### Dashboard

```bash
streamlit run src/fraud_detection/serving/dashboard.py
# ou
ad-dashboard
```

Chargez un CSV depuis la barre latérale. Le modèle sélectionné doit être entraîné ou présent dans `models/`.

## Docker

Les deux images peuvent être construites depuis la racine du dépôt :

```bash
docker build -f docker/Dockerfile.api -t fraud-detection-api .
docker build -f docker/Dockerfile.dashboard -t fraud-detection-dashboard .
```

Après avoir entraîné ou obtenu les modèles, placez les artefacts attendus (`isolation_forest.pkl`, `autoencoder.pkl`, `lstm_ae.pkl`) dans le dossier local `models/`. Le dossier est monté en lecture seule dans les conteneurs :

```bash
docker compose up --build
```

- API : http://localhost:8000/docs
- Dashboard : http://localhost:8501

Les images ne contiennent aucun modèle entraîné. Le volume `./models` permet de fournir les artefacts au runtime sans les intégrer à l'image.

## Structure

```text
fraud-detection/
├── .github/workflows/
│   ├── ci.yml
│   └── benchmark.yml
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_benchmark_models.ipynb
├── src/fraud_detection/
│   ├── config/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── serving/
│   └── tracking/
├── tests/
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.dashboard
├── docker-compose.yml
├── docs/
│   └── architecture.md
└── pyproject.toml
```

## Limites et précautions

Les résultats de détection dépendent du dataset, de la séparation train/test, de la calibration du seuil et de la dérive des données. Les scores présentés dans un benchmark ne constituent pas une garantie de performance en production. Le seuil doit être calibré sur un jeu de validation distinct, et non optimisé sur le jeu de test final.

La détection de régression compare des exécutions du même modèle au sein d'une même expérience MLflow. Pour une comparaison fiable, utilisez le même dataset, la même stratégie de séparation et des versions de données identifiées. Le rapprochement historique utilise l'empreinte SHA-256 du fichier CSV : deux exécutions ne sont comparées que si leur fichier de données est strictement identique. Une variation de données ne déclenche donc pas à elle seule une alerte de régression.

## Licence

MIT.

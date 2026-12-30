# Architecture

## Vue d'ensemble

Le projet sépare les responsabilités en cinq domaines :

- `config/` : paramètres applicatifs.
- `data/` : chargement, génération et préparation des jeux de données.
- `models/` : interface commune et détecteurs d'anomalies.
- `evaluation/` : métriques et benchmark reproductible.
- `serving/` : exposition des modèles via FastAPI et Streamlit.

## Flux ML

1. Charger les données et isoler la cible éventuelle.
2. Ajuster les transformations uniquement sur les données d'entraînement.
3. Entraîner les détecteurs.
4. Évaluer les scores sur un jeu distinct et calibrer le seuil sur validation.
5. Sauvegarder le modèle et ses prétraitements dans `models/`.
6. Charger l'artefact dans l'API ou le dashboard.

## Artefacts et données

Les données brutes, les modèles entraînés et les sorties MLflow ne sont pas versionnés. Ils doivent être conservés dans un stockage contrôlé et réinjectés au runtime. Un modèle de production doit être accompagné de sa version, de ses features attendues, de son seuil et des informations de validation.

## Interfaces

- FastAPI : `fraud_detection.serving.api:app`, endpoints `/health`, `/predict` et `/threshold/{model_name}`.
- Streamlit : `src/fraud_detection/serving/dashboard.py`.

## Limites opérationnelles

Le dépôt fournit un socle de recherche et de démonstration. Avant une mise en production, ajouter authentification, autorisation, journalisation structurée, suivi de dérive, gestion des versions de modèles, tests de charge et procédure de rollback.

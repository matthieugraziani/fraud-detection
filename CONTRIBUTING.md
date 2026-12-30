# Contribuer

Merci de contribuer à Fraud Detection.

## Préparer l'environnement

Python 3.10, 3.11 ou 3.12 est requis.

```bash
python -m pip install -e ".[dev]"
```

## Vérifications avant une pull request

```bash
ruff check src tests
ruff format --check src tests
python -m mypy --explicit-package-bases --config-file pyproject.toml src/fraud_detection
python -m pytest tests -q --cov=fraud_detection
```

## Règles de contribution

- Créer une branche dédiée depuis `main` : `feat/*`, `fix/*`, `docs/*` ou `chore/*`.
- Ajouter ou mettre à jour les tests pour tout changement de comportement.
- Ne jamais commiter de données personnelles, secrets, jetons Kaggle ou modèles entraînés.
- Décrire le problème, la solution, les tests exécutés et les éventuelles limites dans la pull request.
- Garder les changements ciblés ; éviter les réorganisations sans rapport avec le sujet.

## Convention de commits

Utiliser des messages explicites, par exemple `fix: validate prediction inputs`, `docs: explain model artifacts` ou `test: cover API threshold handling`.

# Politique de sécurité

## Signaler une vulnérabilité

Ne publiez pas de détails exploitables dans une issue publique. Utilisez la fonction **Report a vulnerability** de l'onglet Security du dépôt GitHub afin de transmettre le signalement de manière privée.

Incluez si possible :
- une description et l'impact potentiel ;
- les étapes de reproduction ;
- les versions et configurations concernées ;
- une proposition de mitigation, si elle est connue.

## Bonnes pratiques

- Ne commitez jamais de secrets, jetons Kaggle, données bancaires ou données personnelles.
- Stockez les secrets CI dans GitHub Actions Secrets.
- Traitez les fichiers et modèles fournis par des tiers comme des entrées non fiables.
- Mettez à jour rapidement les dépendances vulnérables.

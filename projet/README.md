# Le code du projet

Le sujet est dans [`SUJET.md`](SUJET.md), l'installation et la commande à lancer dans le [README du dépôt](../README.md).

| Fichier | Rôle |
|---|---|
| `pipeline.py` | enchaîne toutes les étapes ; c'est le seul fichier à lancer |
| `config.py` | toutes les décisions : découpage, hypothèses de coût, défaut rare, règles d'alerte |
| `donnees_toles.py` | télécharge et lit NEU-DET, réduit le défaut rare à 15 images, fabrique les images supplémentaires |
| `reference_toles.py` | la référence sans deep learning : SVM de texture et seuillage |
| `detecteur.py` | entraîne et applique les détecteurs YOLOv8 |
| `mesures_toles.py` | appariement des cadres, coût, rappel, mAP, choix du seuil, incertitudes |
| `inspection.py` | partie 1 : comparaison des systèmes, seuils, mesure sur le test, robustesse |
| `rares.py` | partie 2 : ce que l'on perd avec 15 images, et ce que chaque solution regagne |
| `pompes.py` | partie 3 : découpage de SKAB, scores d'anomalie, alertes, coût |
| `figures.py` | les figures |
| `rapport.md`, `rapport.py` | le texte du rapport, et sa mise en page en PDF |

## Le protocole en bref

- **Tôles.** Découpage commun `tp.decoupage_neu()` : 160 images par type pour l'entraînement, 40 pour la validation, 100 pour
  le test. La réduction à 15 images ne touche que l'entraînement.
- **Pompes.** Dans chaque famille d'essais, les plus anciens servent aux réglages et les plus récents au test. Les
  moyennes et les écarts-types viennent du début de chaque enregistrement.
- **Test.** Aucun choix n'est fait dessus. `pipeline.py` écrit `resultats/reglages.json` avant de le lire.

## Refaire le PDF après une modification de `rapport.md`

```bash
uv run --with reportlab python projet/rapport.py
```

`--with` ajoute reportlab le temps de la commande, sans changer l'environnement du cours.

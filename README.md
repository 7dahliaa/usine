# Projet Usine 4.0

Application au deep learning, ING3 option IA, CY Tech. Le projet étudie deux besoins d'une aciérie : l'inspection des
tôles par caméra (y compris un défaut rare, connu par 15 images) et la détection de pannes sur des pompes.

**Membres du groupe : À COMPLÉTER (prénom, nom et dossier de TD de chacun).**

## Installation

Il faut [uv](https://docs.astral.sh/uv/getting-started/installation/), qui installe aussi la bonne version de Python.

```bash
# À COMPLÉTER : adresse du dépôt du groupe
git clone <adresse-du-depot> usine
cd usine
uv sync
```

Les données ne sont pas dans le dépôt. Au premier lancement, le pipeline les télécharge dans `donnees/` : NEU-DET depuis
Kaggle (27 Mo, sans compte) et SKAB. Si Kaggle est inaccessible, téléchargez le jeu `kaustubhdikshit/neu-surface-defect-database`
et décompressez-le dans `donnees/NEU/`.

## Tout relancer

```bash
uv run python projet/pipeline.py
```

Cette commande charge les données, reprend les poids sauvegardés, refait tous les réglages sur la validation, mesure les
résultats sur le test et trace les figures.

**Durée mesurée : 5 min 18 s** sur un Mac M4 (16 Go), téléchargement des données compris. Les détecteurs tournent sur le
processeur, sans carte graphique. Nous n'avons pas mesuré la durée sur une machine de l'école.

| Option | Effet |
|---|---|
| `--sans-test` | s'arrête après les réglages, sans lire le test |
| `--reentrainer` | refait aussi tous les entraînements : environ 3 h 30 sur le Mac M4, bien plus sans carte graphique |

Un nouvel entraînement ne redonne pas exactement les mêmes poids : les chiffres peuvent bouger légèrement.

## Où sont les résultats

| Fichier | Contenu |
|---|---|
| `projet/rapport.pdf` | le rapport pour la direction de l'usine |
| `projet/resultats/reglages.json` | comparaisons et seuils choisis sur la validation, écrits avant la lecture du test |
| `projet/resultats/test.json` | tous les résultats sur le test |
| `projet/resultats/figures/` | les figures du rapport |
| `projet/sauvegardes/` | les poids des modèles et les calculs longs |

Le code est décrit fichier par fichier dans [`projet/README.md`](projet/README.md).

## Usage des outils d'IA

Nous avons utilisé Claude Code (Anthropic) : il a écrit le code, lancé les calculs et rédigé le rapport et ce README, à partir
du sujet et du cours.

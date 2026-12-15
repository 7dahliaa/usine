"""Réglages communs du projet : chemins, hypothèses de coût, constantes du protocole.

Tout ce qui est une DÉCISION (et non un résultat) est écrit ici, pour qu'un lecteur puisse la discuter
et la modifier sans chercher dans le code.
"""
import os
import sys
from pathlib import Path

# YOLO (Ultralytics) ne doit ni installer de paquets ni envoyer de statistiques pendant nos calculs.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_VERBOSE", "false")

PROJET = Path(__file__).resolve().parent
RACINE = PROJET.parent
sys.path.insert(0, str(RACINE / "outils"))  # outils fournis avec le cours (tp_utils)

SAUVEGARDES = PROJET / "sauvegardes"  # poids des modèles entraînés (versionnés)
RESULTATS = PROJET / "resultats"      # tableaux, réglages et figures produits par le pipeline
FIGURES = RESULTATS / "figures"
for _d in (SAUVEGARDES, RESULTATS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

GRAINE = 0

# --------------------------------------------------------------------------
# Tôles : protocole
# --------------------------------------------------------------------------
# 300 images par type : 100 pour le test, 40 pour la validation, 160 pour l'entraînement.
# Nous prenons 40 images de validation par type (et non 20) car c'est sur elles que se règlent les seuils :
# avec 20 images, un seul défaut de plus ou de moins suffirait à déplacer le seuil.
N_TEST, N_VAL = 100, 40

# Un défaut est « vu » si une boîte le recouvre avec une IoU d'au moins 0,3. Les défauts d'acier ont des
# contours flous : pour envoyer un opérateur au bon endroit, 0,3 suffit. Le mAP@0,5 usuel est donné en plus.
IOU_VU = 0.3

TAILLE_YOLO = 320   # images de 200 px agrandies à 320 px
EPOQUES_YOLO = 50

# --------------------------------------------------------------------------
# Tôles : hypothèses de coût (euros). Ce sont NOS hypothèses, à remplacer par les chiffres de l'usine.
# --------------------------------------------------------------------------
# Défaut non vu : réclamation ou déclassement à 2 000 EUR, qui se produit environ 1 fois sur 20 -> 100 EUR.
COUT_DEFAUT_MANQUE = 100.0
# Fausse alerte : 3 minutes d'un opérateur et de ligne ralentie, à 100 EUR de l'heure -> 5 EUR.
COUT_FAUSSE_ALERTE = 5.0
# Défaut vu mais mal nommé : l'opérateur corrige l'étiquette, avec un risque de mauvaise orientation -> 10 EUR.
COUT_MAUVAIS_TYPE = 10.0

# --------------------------------------------------------------------------
# Défauts rares
# --------------------------------------------------------------------------
# L'inclusion est choisie avant toute mesure : c'est le défaut le plus petit du jeu (4,5 % de l'image en médiane),
# il ressemble aux rayures et aux piqûres, et il fragilise la tôle. Le manquer coûte donc cher.
CLASSE_RARE = "inclusion"
N_RARE = 15
TIRAGES_RARES = (0, 1, 2)  # trois tirages des 15 images : un seul tirage pourrait être chanceux

# --------------------------------------------------------------------------
# Pompes : protocole et hypothèses de coût
# --------------------------------------------------------------------------
CALIBRATION = 400     # secondes de fonctionnement normal, au début de chaque enregistrement
FENETRE = 32          # longueur des fenêtres (secondes)
# Panne non anticipée : pompe endommagée et arrêt de production -> 20 000 EUR.
COUT_PANNE = 20000.0
# Fausse alerte : deux heures de technicien et contrôle de la pompe -> 200 EUR.
COUT_INTERVENTION = 200.0
# Une alerte n'est utile que si elle arrive tôt : au-delà de ce délai, l'anomalie est comptée comme manquée.
DELAI_UTILE = 120     # secondes
# Une fausse alerte qui reste allumée rappelle le technicien : elle est recomptée toutes les 10 minutes.
RAPPEL = 600          # secondes

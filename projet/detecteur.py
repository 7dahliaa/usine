"""Détecteur YOLOv8 : entraînement (long, une seule fois) et prédictions."""
import shutil

import numpy as np
import torch

import config as cfg
import donnees_toles as dt
import tp_utils as tp

DOSSIER = cfg.SAUVEGARDES / "detecteurs"

# Stratégies comparées pour le défaut rare ; la première est « ne rien faire ».
STRATEGIES = ("aucune", "surechantillonnage", "copier-coller")


def liste_entrainements():
    """Tous les entraînements du projet : (nom, modèle de départ, jeu, graine).

    Deux tailles de détecteur sont candidates pour l'inspection. Pour les défauts rares, on prend yolov8n, le plus
    rapide, avec trois tirages des 15 images ; la référence « toutes les images » a elle aussi trois graines."""
    travaux = [("complet_n_0", "yolov8n.pt", ("complet", 0), 0), ("complet_s_0", "yolov8s.pt", ("complet", 0), 0)]
    for t in cfg.TIRAGES_RARES:
        travaux += [(f"rare_{s}_{t}", "yolov8n.pt", (s, t), t) for s in STRATEGIES]
    travaux += [(f"complet_n_{g}", "yolov8n.pt", ("complet", g), g) for g in cfg.TIRAGES_RARES if g]
    return travaux


def _preparer_jeu(train, strategie, tirage):
    if strategie == "complet":
        return dt.ecrire_jeu_yolo(f"complet_{tirage}", train)
    autres, rares = dt.reduire_classe_rare(train, tirage)
    supplements = []
    if strategie != "aucune":  # on complète jusqu'à 160 images, le nombre d'images des autres types
        supplements = dt.images_supplementaires(strategie, autres, rares, 160 - cfg.N_RARE, 200 + tirage)
    return dt.ecrire_jeu_yolo(f"{strategie}_{tirage}", autres + rares, supplements)


def entrainer(nom, depart, jeu, graine, train):
    """Fine-tuning de YOLOv8 pré-entraîné sur COCO. L'époque gardée est la meilleure sur la validation."""
    modele = tp.charger_yolo(depart)
    modele.train(data=str(_preparer_jeu(train, *jeu)), epochs=cfg.EPOQUES_YOLO, imgsz=cfg.TAILLE_YOLO, batch=16,
                 seed=graine, device=str(tp.appareil()), amp=False, workers=2, plots=False, verbose=False,
                 # images en niveaux de gris : pas de variation de teinte ni de saturation.
                 # une tôle n'a ni haut ni bas : on ajoute la symétrie verticale à la symétrie horizontale.
                 hsv_h=0.0, hsv_s=0.0, flipud=0.5,
                 project=str(tp.SORTIES / "projet"), name=nom, exist_ok=True)
    etat = torch.load(tp.SORTIES / "projet" / nom / "weights" / "best.pt", map_location="cpu", weights_only=False)
    for cle in ("project", "data", "save_dir", "name"):  # chemins propres à la machine d'entraînement
        etat.get("train_args", {}).pop(cle, None)
    DOSSIER.mkdir(parents=True, exist_ok=True)
    provisoire = DOSSIER / f"{nom}.part"
    torch.save(etat, provisoire)
    provisoire.replace(DOSSIER / f"{nom}.pt")  # un entraînement interrompu ne laisse jamais de poids incomplets


def entrainer_manquants(train, refaire=False):
    if refaire:
        shutil.rmtree(DOSSIER, ignore_errors=True)
    for nom, depart, jeu, graine in liste_entrainements():
        if not (DOSSIER / f"{nom}.pt").exists():
            print(f"  entraînement de {nom}", flush=True)
            entrainer(nom, depart, jeu, graine, train)


def predire(nom, images):
    """Boîtes (n,4), scores et classes pour chaque image, sans seuil (0,01) : les seuils sont appliqués ensuite.

    Le calcul se fait sur CPU pour donner les mêmes nombres sur toutes les machines. La NMS est commune à tous les
    types : deux boîtes de types différents sur le même défaut donneraient deux alertes à l'opérateur."""
    from ultralytics import YOLO

    modele = YOLO(str(DOSSIER / f"{nom}.pt"))
    sorties = []
    for image in images:
        tableau = image["pixels"] if "pixels" in image else np.asarray(tp.Image.open(image["chemin"]).convert("RGB"))
        b = modele.predict(tableau[..., ::-1], conf=0.01, iou=0.5, imgsz=cfg.TAILLE_YOLO, agnostic_nms=True,
                           device="cpu", verbose=False)[0].boxes
        sorties.append((b.xyxy.numpy(), b.conf.numpy(), b.cls.numpy().astype(int)))
    return sorties

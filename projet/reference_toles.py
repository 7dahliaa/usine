"""Référence sans deep learning pour les tôles : un classifieur de texture nomme le défaut, un seuillage le localise.

1. Type : descripteurs de texture (LBP, HOG, histogramme, orientation) puis SVM. C et gamma choisis sur la validation.
2. Position : on cherche les zones qui s'écartent du fond local de la tôle. Les réglages du seuillage sont choisis
   séparément pour chaque type de défaut, sur l'entraînement : une rayure fine et une plaque n'ont pas la même taille.
"""
from itertools import product

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog, local_binary_pattern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config as cfg
import donnees_toles as dt
import mesures_toles as mt


def descripteur(gris):
    """Texture d'une tôle. Le HOG est moyenné sur l'image : la position du défaut ne renseigne pas sur son type."""
    g = cv2.createCLAHE(2.0, (4, 4)).apply(gris)
    parties = []
    for rayon in (1, 2, 3):  # LBP : motifs locaux à trois échelles
        motifs = local_binary_pattern(g, 8 * rayon, rayon, "uniform")
        parties.append(np.histogram(motifs, bins=8 * rayon + 2, range=(0, 8 * rayon + 2), density=True)[0])
    h = hog(gris / 255.0, orientations=9, pixels_per_cell=(25, 25), cells_per_block=(1, 1), feature_vector=False)
    h = h.reshape(-1, 9)
    parties += [h.mean(0), h.std(0)]
    parties.append(np.histogram(gris, bins=16, range=(0, 256), density=True)[0] * 16)
    centre = gris.astype(np.float32) - cv2.GaussianBlur(gris.astype(np.float32), (0, 0), 25)
    parties.append([gris.mean() / 255, gris.std() / 255, centre.std() / 50,
                    ((centre / (centre.std() + 1e-6)) ** 3).mean()])  # asymétrie : défaut sombre ou clair
    return np.concatenate(parties)


def descripteurs(pixels):
    return np.stack(Parallel(n_jobs=-1)(delayed(descripteur)(g) for g in pixels))


GRILLE_SVM = list(product((1, 3, 10, 30, 100), ("scale", 0.003, 0.001)))


def entrainer_svm(x, y, x_val, y_val, poids=None):
    """SVM réglé sur la validation. `poids="balanced"` donne plus d'importance aux types rares."""
    def essai(c, g):
        m = make_pipeline(StandardScaler(), SVC(C=c, gamma=g, class_weight=poids)).fit(x, y)
        # moyenne des taux de réussite par type : un type rare y pèse autant que les autres
        p = m.predict(x_val)
        return np.mean([np.mean(p[y_val == k] == k) for k in np.unique(y_val)])
    scores = [essai(c, g) for c, g in GRILLE_SVM]
    c, g = GRILLE_SVM[int(np.argmax(scores))]
    modele = make_pipeline(StandardScaler(), SVC(C=c, gamma=g, class_weight=poids)).fit(x, y)
    return modele, dict(C=c, gamma=g, reussite_val=float(max(scores)))


def probabilites(modele, x):
    """Confiance dans chaque type : softmax des scores du SVM (il n'en donne pas directement)."""
    s = modele.decision_function(x)
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# --------------------------------------------------------------------------
# Localisation par seuillage
# --------------------------------------------------------------------------
# sens : défaut plus sombre, plus clair, ou les deux ; flou : taille du fond local ; lissage : regroupe les petits motifs ;
# k : seuil en écarts-types ; fermeture : relie les morceaux proches (hauteur, largeur) ; aire minimale en pixels.
GRILLE_BOITES = [dict(sens=s, flou=f, lissage=l, k=k, fermeture=m, aire=a) for s, f, l, k, m, a in product(
    ("sombre", "clair", "deux"), (12, 30), (1, 3, 8), (0.3, 0.7, 1.0, 1.5, 2.0), ((9, 9), (31, 9), (25, 25)), (100, 400))]


def boites_seuillage(gris, sens, flou, lissage, k, fermeture, aire):
    """Boîtes des zones anormales et leur contraste (entre 0 et 1), qui sert de score."""
    g = gris.astype(np.float32)
    ecart = g - cv2.GaussianBlur(g, (0, 0), flou)
    ecart = -ecart if sens == "sombre" else np.abs(ecart) if sens == "deux" else ecart
    ecart = cv2.GaussianBlur(ecart, (0, 0), lissage)
    ecart = (ecart - ecart.mean()) / (ecart.std() + 1e-6)
    masque = cv2.morphologyEx((ecart > k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones(fermeture, np.uint8))
    _, zones, stats, _ = cv2.connectedComponentsWithStats(masque)
    boites, scores = [], []
    for i in range(1, len(stats)):
        x, y, l, h, n = stats[i]
        if n >= aire:
            boites.append([x, y, x + l, y + h])
            scores.append(1 - np.exp(-ecart[y:y + h, x:x + l][zones[y:y + h, x:x + l] == i].mean() / 2))
    return np.array(boites, np.float32).reshape(-1, 4), np.array(scores, np.float32)


def _boite_type(images, c):
    """Boîte fixe de repli : parmi les boîtes du type c à l'entraînement, celle qui recouvre le mieux les autres."""
    b = np.concatenate([i["boites"][i["classes"] == c] for i in images])
    return b[(mt.iou(b, b) >= cfg.IOU_VU).sum(1).argmax()]


def regler_localisation(train):
    """Pour chaque type, le réglage de coût minimal sur les images d'entraînement de ce type.

    Une boîte fixe, la même pour toutes les images, est aussi candidate : pour les défauts qui couvrent presque toute
    l'image, une méthode simple et honnête peut être de toujours désigner la même zone."""
    def cout(images, c, predire):
        predictions = [(b, s, np.full(len(b), c)) for b, s in (predire(i["gris"]) for i in images)]
        return mt.bilan(images, predictions, 0.0)["cout_par_image"]

    def regler(c):
        images = [dict(i, gris=dt.lire_gris(i["chemin"])) for i in train if i["type"] == c]
        fixe = _boite_type(images, c).tolist()
        essais = [(cout(images, c, lambda g: (np.array([fixe], np.float32), np.ones(1))), dict(fixe=fixe))]
        essais += [(cout(images, c, lambda g, r=r: boites_seuillage(g, **r)), r) for r in GRILLE_BOITES]
        meilleur = min(essais, key=lambda e: e[0])
        return dict(cout_train=meilleur[0], reglage=meilleur[1])

    return Parallel(n_jobs=-1)(delayed(regler)(c) for c in range(mt.N_CLASSES))


def predire(probas, localisation, pixels):
    """Système de référence complet : le type vient du SVM, la position du seuillage réglé pour ce type."""
    sorties = []
    for p, gris in zip(probas, pixels):
        c = int(p.argmax())
        r = localisation[c]["reglage"]
        boites, scores = ((np.array([r["fixe"]], np.float32), np.ones(1)) if "fixe" in r
                          else boites_seuillage(gris, **r))
        sorties.append((boites, np.asarray(scores) * p[c], np.full(len(boites), c)))
    return sorties

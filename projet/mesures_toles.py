"""Mesures communes à toutes les méthodes d'inspection : coût, rappel, AP. Une seule définition, pour des
comparaisons équitables.

Une prédiction est un triplet (boîtes, scores, classes) par image ; la vérité est dans image["boites"], image["classes"].
"""
import numpy as np

import config as cfg

N_CLASSES = 6


def iou(a, b):
    """IoU entre toutes les boîtes de a (n, 4) et toutes celles de b (m, 4) : matrice (n, m)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    g = np.maximum(a[:, None, :2], b[None, :, :2])
    d = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(d - g, 0, None).prod(2)
    aire = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (aire(a)[:, None] + aire(b)[None] - inter + 1e-9)


def apparier(image, prediction, seuil_iou=cfg.IOU_VU):
    """Associe chaque boîte prédite (de la plus sûre à la moins sûre) au défaut encore libre qu'elle recouvre le mieux.

    Renvoie, pour chaque boîte prédite, l'indice du défaut trouvé ou -1. Le type n'intervient pas ici : un défaut
    vu mais mal nommé est compté à part, car il coûte moins cher qu'un défaut manqué."""
    boites, scores, _ = prediction
    recouvrement = iou(boites, image["boites"])
    associe, libre = np.full(len(boites), -1), np.ones(len(image["boites"]), bool)
    for k in np.argsort(-np.asarray(scores), kind="stable"):
        if not libre.any():
            break
        j = int(np.argmax(np.where(libre, recouvrement[k], -1)))
        if recouvrement[k, j] >= seuil_iou:
            associe[k], libre[j] = j, False
    return associe


def filtrer(prediction, seuil):
    """Garde les boîtes dont le score atteint le seuil. `seuil` : un nombre, ou un nombre par type de défaut."""
    b, s, c = prediction
    garde = s >= np.broadcast_to(seuil, N_CLASSES)[c] if len(s) else np.zeros(0, bool)
    return b[garde], s[garde], c[garde]


def bilan(images, predictions, seuil):
    """Compte les défauts vus, mal nommés, manqués et les fausses alertes, type par type, puis en déduit le coût."""
    total, vus, mal, fausses = (np.zeros(N_CLASSES, int) for _ in range(4))
    confusion = np.zeros((N_CLASSES, N_CLASSES + 1), int)  # dernière colonne : manqué
    sans_alerte = 0
    for image, prediction in zip(images, predictions):
        p = filtrer(prediction, seuil)
        associe = apparier(image, p)
        total += np.bincount(image["classes"], minlength=N_CLASSES)
        sans_alerte += len(p[0]) == 0
        for k, j in enumerate(associe):
            if j < 0:
                fausses[p[2][k]] += 1
            else:
                vrai = image["classes"][j]
                vus[vrai] += 1
                mal[vrai] += vrai != p[2][k]
                confusion[vrai, p[2][k]] += 1
    manques = total - vus
    confusion[:, -1] = manques
    cout = cfg.COUT_DEFAUT_MANQUE * manques.sum() + cfg.COUT_MAUVAIS_TYPE * mal.sum() + cfg.COUT_FAUSSE_ALERTE * fausses.sum()
    bons = vus - mal
    return dict(cout_par_image=float(cout / len(images)), rappel=float(vus.sum() / total.sum()),
                rappel_bon_type=float(bons.sum() / total.sum()),
                precision=float(vus.sum() / max(1, vus.sum() + fausses.sum())),
                fausses_par_image=float(fausses.sum() / len(images)), sans_alerte=int(sans_alerte),
                total=total.tolist(), vus=vus.tolist(), mal_nommes=mal.tolist(), manques=manques.tolist(),
                fausses=fausses.tolist(), confusion=confusion.tolist())


def ecart_de_cout(images, p1, s1, p2, s2, n=1000):
    """Intervalle à 95 % de (coût du système 1 - coût du système 2), sur les MÊMES images tirées au sort (bootstrap apparié)."""
    d = np.array([bilan([i], [a], s1)["cout_par_image"] - bilan([i], [b], s2)["cout_par_image"]
                  for i, a, b in zip(images, p1, p2)])
    tirages = np.random.default_rng(cfg.GRAINE).integers(0, len(images), (n, len(images)))
    return [float(q) for q in np.quantile(d[tirages].mean(1), [0.025, 0.975])]


def ap_par_classe(images, predictions, seuil_iou=0.5):
    """Précision moyenne par type (aire sous la courbe précision/rappel), au seuil d'IoU usuel de 0,5.

    Ici, une boîte n'est juste que si son type l'est aussi. Interpolation sur 101 points, comme COCO."""
    resultat = []
    for c in range(N_CLASSES):
        justes, scores, n = [], [], 0
        for image, (b, s, t) in zip(images, predictions):
            cible = dict(boites=image["boites"][image["classes"] == c])
            n += len(cible["boites"])
            justes.append(apparier(cible, (b[t == c], s[t == c], None), seuil_iou) >= 0)
            scores.append(s[t == c])
        ordre = np.argsort(-np.concatenate(scores), kind="stable")
        ok = np.concatenate(justes)[ordre]
        if len(ok) == 0:
            resultat.append(0.0)
            continue
        rappel, precision = np.cumsum(ok) / n, np.cumsum(ok) / np.arange(1, len(ok) + 1)
        enveloppe = np.maximum.accumulate(precision[::-1])[::-1]
        points = np.searchsorted(rappel, np.linspace(0, 1, 101))
        resultat.append(float(np.append(enveloppe, 0)[points].mean()))
    return resultat


SEUILS = np.round(np.concatenate([np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.96, 0.025)]), 3)


def regler_seuil(images, predictions):
    """Seuil de confiance qui donne le coût le plus bas sur la validation. Renvoie (seuil, courbe des coûts)."""
    couts = [bilan(images, predictions, s)["cout_par_image"] for s in SEUILS]
    return float(SEUILS[int(np.argmin(couts))]), couts


def intervalle(images, predictions, seuil, cle="cout_par_image", n=1000):
    """Intervalle à 95 % par bootstrap sur les images : de combien le résultat bougerait avec d'autres tôles ?"""
    unitaires = [bilan([i], [p], seuil) for i, p in zip(images, predictions)]
    tirages = np.random.default_rng(cfg.GRAINE).integers(0, len(images), (n, len(images)))
    if cle == "rappel":
        v, t = np.array([sum(u["vus"]) for u in unitaires]), np.array([sum(u["total"]) for u in unitaires])
        valeurs = v[tirages].sum(1) / t[tirages].sum(1)
    else:
        valeurs = np.array([u[cle] for u in unitaires])[tirages].mean(1)
    return [float(q) for q in np.quantile(valeurs, [0.025, 0.975])]

"""Données des tôles : téléchargement, découpage unique, conversion YOLO, jeux réduits pour les défauts rares."""
import shutil
import urllib.request
import zipfile

import cv2
import numpy as np

import config as cfg
import tp_utils as tp

CLASSES = tp.NEU_CLASSES
RARE = CLASSES.index(cfg.CLASSE_RARE)
URL_NEU = "https://www.kaggle.com/api/v1/datasets/download/kaustubhdikshit/neu-surface-defect-database"
DOSSIER_YOLO = tp.DONNEES / "neu-projet"  # distinct du jeu YOLO du TD 2, qui n'a pas le même découpage


def preparer_neu():
    """Télécharge NEU-DET si besoin, puis écrit le jeu au format YOLO avec le découpage commun du projet."""
    source = tp.DONNEES / "NEU"
    if not any(source.rglob("*.xml")):
        print("  téléchargement de NEU-DET (27 Mo)...")
        source.mkdir(parents=True, exist_ok=True)
        archive = tp.DONNEES / "neu.zip"
        try:
            urllib.request.urlretrieve(URL_NEU, archive)
            with zipfile.ZipFile(archive) as z:
                z.extractall(source)
        except Exception as e:
            raise SystemExit(f"Téléchargement impossible ({e}). Téléchargez « NEU surface defect database » sur "
                             f"Kaggle et décompressez-le dans {source}.")
        finally:
            archive.unlink(missing_ok=True)
    if not (DOSSIER_YOLO / "config.yaml").exists():  # écrit en dernier : sa présence garantit un jeu complet
        shutil.rmtree(DOSSIER_YOLO, ignore_errors=True)
        tp.voc_vers_yolo(source, DOSSIER_YOLO, CLASSES, parties=tp.decoupage_neu(cfg.N_TEST, cfg.N_VAL))


def lire_gris(chemin):
    return np.asarray(tp.Image.open(chemin).convert("L"))


def type_image(chemin):
    """Type principal d'une image, donné par son nom."""
    return CLASSES.index(tp._classe_neu(chemin))


def charger_partie(partie):
    """Liste de dictionnaires {chemin, type, boites, classes} pour train, val ou test.

    L'entraînement est débarrassé des images copiées dans la validation ou le test (voir _sans_doublons)."""
    images = [dict(chemin=p, type=type_image(p), **dict(zip(("boites", "classes"), tp.lire_annotations(p))))
              for p in tp.lister_images(DOSSIER_YOLO, partie)]
    return _sans_doublons(images) if partie == "train" else images


def _vignettes(chemins):
    v = np.stack([cv2.resize(lire_gris(p), (32, 32), interpolation=cv2.INTER_AREA).astype(float).ravel() for p in chemins])
    v -= v.mean(1, keepdims=True)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _sans_doublons(images, seuil=0.995):
    """Retire de l'entraînement les images quasi identiques à une image de validation ou de test.

    NEU-DET contient une image présente deux fois sous deux noms (patches_101 et patches_105). Avec notre découpage,
    les deux tombent dans l'entraînement et le filtre ne retire rien : il protège le test si le découpage change."""
    evaluation = [p for partie in ("val", "test") for p in tp.lister_images(DOSSIER_YOLO, partie)]
    ressemblance = _vignettes([i["chemin"] for i in images]) @ _vignettes(evaluation).T
    return [i for i, r in zip(images, ressemblance.max(1)) if r < seuil]


# --------------------------------------------------------------------------
# Défauts rares : réduction à 15 images, puis fabrication d'images supplémentaires
# --------------------------------------------------------------------------
def reduire_classe_rare(train, tirage):
    """Garde 15 images du défaut rare (tirées au hasard) et toutes les images sans défaut rare.

    Quelques images d'un autre type contiennent aussi une inclusion annotée : on les retire, sinon le modèle
    disposerait en cachette de plus de 15 images du défaut rare."""
    rng = np.random.default_rng(100 + tirage)
    rares = [i for i in train if i["type"] == RARE]
    autres = [i for i in train if i["type"] != RARE and RARE not in i["classes"]]
    choisies = sorted(rng.choice(len(rares), cfg.N_RARE, replace=False))
    return autres, [rares[k] for k in choisies]


def _retourner(gris, boites, horizontal, vertical):
    n, b = gris.shape[0], boites.copy()
    if horizontal:
        gris, b[:, [0, 2]] = gris[:, ::-1], n - b[:, [2, 0]]
    if vertical:
        gris, b[:, [1, 3]] = gris[::-1], n - b[:, [3, 1]]
    return gris, b


def varier(image, rng):
    """Suréchantillonnage : une variante d'une vraie image (symétries, contraste, luminosité, bruit léger)."""
    gris, boites = _retourner(lire_gris(image["chemin"]).astype(np.float32), image["boites"],
                              rng.random() < 0.5, rng.random() < 0.5)
    moyenne = gris.mean()
    gris = (gris - moyenne) * rng.uniform(0.7, 1.4) + moyenne * rng.uniform(0.7, 1.3) + rng.normal(0, 3, gris.shape)
    return np.clip(gris, 0, 255).astype(np.uint8), boites, image["classes"]


def coller(donneuse, fond, rng):
    """Copier-coller : ajoute à une autre tôle une inclusion prélevée sur une des 15 images.

    On ne colle pas les pixels bruts (le bord du rectangle se verrait) mais leur écart au fond local de la tôle
    d'origine, avec un bord adouci : l'inclusion prend ainsi l'éclairage de la tôle d'arrivée."""
    cible = lire_gris(fond["chemin"]).astype(np.float32)
    source = lire_gris(donneuse["chemin"]).astype(np.float32)
    boites, classes = list(fond["boites"]), list(fond["classes"])
    relief_complet = source - np.median(source, axis=0, keepdims=True) * 0.5 - cv2.GaussianBlur(source, (0, 0), 30) * 0.5
    disponibles = np.flatnonzero(donneuse["classes"] == RARE)
    for k in rng.choice(disponibles, min(len(disponibles), int(rng.integers(1, 4))), replace=False):
        x1, y1, x2, y2 = donneuse["boites"][k].round().astype(int)
        relief = relief_complet[y1:y2, x1:x2]
        if min(relief.shape) < 6:
            continue
        relief = relief - np.median(np.concatenate([relief[:, :2].ravel(), relief[:, -2:].ravel()]))  # bord à zéro
        echelle = rng.uniform(0.75, 1.25)
        l, h = (int(np.clip(v * echelle, 6, 190)) for v in (x2 - x1, y2 - y1))
        relief = cv2.resize(relief, (l, h))
        if rng.random() < 0.5:
            relief = relief[:, ::-1]
        if rng.random() < 0.5:
            relief = relief[::-1]
        masque = np.zeros((h, l), np.float32)
        marge = max(1, min(h, l) // 8)
        masque[marge:h - marge, marge:l - marge] = 1
        masque = cv2.GaussianBlur(masque, (0, 0), marge)
        for _ in range(20):  # cherche une zone libre de tout défaut
            x, y = int(rng.integers(0, 200 - l + 1)), int(rng.integers(0, 200 - h + 1))
            libre = all(min(x + l, b[2]) <= max(x, b[0]) or min(y + h, b[3]) <= max(y, b[1]) for b in boites)
            if libre:
                cible[y:y + h, x:x + l] += relief * masque * rng.uniform(0.8, 1.3)
                boites.append(np.array([x, y, x + l, y + h], np.float32))
                classes.append(RARE)
                break
    return np.clip(cible, 0, 255).astype(np.uint8), np.array(boites, np.float32).reshape(-1, 4), np.array(classes, int)


def images_supplementaires(strategie, autres, rares, n, graine):
    """Fabrique n images (gris, boîtes, classes) contenant le défaut rare."""
    rng = np.random.default_rng(graine)
    if strategie == "surechantillonnage":
        return [varier(rares[k % len(rares)], rng) for k in range(n)]
    # Copier-coller : une moitié d'images variées, une moitié de collages sur des tôles au fond lisse (rayures),
    # les plus proches du fond sur lequel apparaissent les inclusions.
    fonds = [i for i in autres if i["type"] == CLASSES.index("scratches")]
    sorties = [varier(rares[k % len(rares)], rng) for k in range(n // 2)]
    while len(sorties) < n:
        essai = coller(rares[rng.integers(len(rares))], fonds[rng.integers(len(fonds))], rng)
        if RARE in essai[2]:
            sorties.append(essai)
    return sorties


def ecrire_jeu_yolo(nom, images, supplements=()):
    """Écrit un jeu d'entraînement YOLO : une liste d'images existantes, plus des images fabriquées.

    Ce fichier de configuration ne mentionne jamais le test : l'entraînement ne peut pas y toucher."""
    dossier = DOSSIER_YOLO / "jeux" / nom
    shutil.rmtree(dossier, ignore_errors=True)
    (dossier / "images").mkdir(parents=True)
    (dossier / "labels").mkdir()
    chemins = [i["chemin"] for i in images]
    for k, (gris, boites, classes) in enumerate(supplements):
        chemin = dossier / "images" / f"sup_{k:03d}.png"
        tp.Image.fromarray(gris).convert("RGB").save(chemin)
        n = gris.shape[0]
        lignes = [f"{c} {(b[0] + b[2]) / 2 / n:.6f} {(b[1] + b[3]) / 2 / n:.6f} {(b[2] - b[0]) / n:.6f} {(b[3] - b[1]) / n:.6f}"
                  for b, c in zip(boites, classes)]
        (dossier / "labels" / f"sup_{k:03d}.txt").write_text("\n".join(lignes))
        chemins.append(chemin)
    (dossier / "train.txt").write_text("\n".join(p.as_posix() for p in chemins), encoding="utf-8")
    noms = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    yaml = dossier / "config.yaml"
    yaml.write_text(f'path: "{DOSSIER_YOLO.as_posix()}"\ntrain: "{(dossier / "train.txt").as_posix()}"\n'
                    f"val: images/val\nnames:\n{noms}\n", encoding="utf-8")
    return yaml

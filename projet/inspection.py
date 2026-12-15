"""Inspection des tôles : réglages sur la validation, puis mesure unique sur le test.

Trois systèmes sont comparés, sur les mêmes images et avec le même coût :
- « référence » : SVM de texture pour le type, seuillage pour la position (aucun réseau de neurones) ;
- « détecteur » : YOLOv8 donne à la fois la position et le type ;
- « détecteur + SVM » : YOLOv8 donne la position, le SVM donne le type de la tôle entière.
"""
import json

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as cfg
import detecteur
import donnees_toles as dt
import mesures_toles as mt
import reference_toles as rt
import tp_utils as tp

CHEMIN_LOCALISATION = cfg.SAUVEGARDES / "localisation_reference.json"


def pixels(images):
    return [dt.lire_gris(i["chemin"]) for i in images]


def types(images):
    return np.array([i["type"] for i in images])


def localisation_sauvegardee(cle, train, refaire=False):
    """Le réglage du seuillage (1 620 essais par type) prend quelques minutes : on le garde dans un fichier."""
    memoire = json.loads(CHEMIN_LOCALISATION.read_text()) if CHEMIN_LOCALISATION.exists() else {}
    if cle not in memoire or refaire:
        print(f"  réglage de la localisation classique ({cle})", flush=True)
        memoire[cle] = rt.regler_localisation(train)
        CHEMIN_LOCALISATION.write_text(json.dumps(memoire, indent=1))
    return memoire[cle]


def imposer_type(predictions, probas):
    """Remplace le type donné par le détecteur par celui du SVM, unique pour toute l'image."""
    return [(b, s, np.full(len(b), int(p.argmax()))) for (b, s, _), p in zip(predictions, probas)]


def resume(images, predictions, seuil):
    ap = mt.ap_par_classe(images, predictions)
    return dict(seuil=seuil, map50=float(np.mean(ap)), ap50=ap, **mt.bilan(images, predictions, seuil))


# --------------------------------------------------------------------------
# Faut-il un réseau pour reconnaître le TYPE ? Courbe d'apprentissage, sur la validation
# --------------------------------------------------------------------------
def courbe_apprentissage(train, val, x, xv):
    """Réussite sur le type selon le nombre d'images par type : SVM de texture contre EfficientNet-B0 gelé.

    EfficientNet-B0, pré-entraîné sur ImageNet, fournit un vecteur par image ; une régression logistique conclut."""
    reseau = tp.charger_modele("efficientnet_b0")
    reseau.classifier = torch.nn.Identity()

    def vecteurs(images):
        return tp.extraire_embeddings(reseau, tp.DatasetImages([i["chemin"] for i in images], types(images).tolist(),
                                                               tp.transformation(224)))
    e, ev, y, yv = vecteurs(train), vecteurs(val), types(train), types(val)
    lignes = []
    for n in (5, 10, 30, 160):
        for tirage in range(3 if n < 160 else 1):
            rng = np.random.default_rng(tirage)
            idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:n] for c in range(mt.N_CLASSES)])
            _, svm = rt.entrainer_svm(x[idx], y[idx], xv, yv)
            reg = max(float(np.mean(make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
                                    .fit(e[idx], y[idx]).predict(ev) == yv)) for c in (0.001, 0.01, 0.1, 1))
            lignes.append(dict(images_par_type=n, tirage=tirage, svm_texture=svm["reussite_val"], efficientnet=reg))
    return lignes


# --------------------------------------------------------------------------
# Que devient le seuil quand presque toutes les tôles sont saines ?
# --------------------------------------------------------------------------
FREQUENCES = (1.0, 0.2, 0.05, 0.01)  # part des tôles qui portent un défaut (1 = NEU-DET)


def cout_en_ligne(images, predictions, seuil, frequence):
    """Coût moyen d'une tôle sur la ligne. Une tôle défectueuse coûte ce que mesure NEU-DET ; une tôle saine ne coûte
    que ses fausses alertes, estimées sur les zones saines (voir alertes_zone_saine)."""
    b, saine = mt.bilan(images, predictions, seuil), alertes_zone_saine(images, predictions, seuil)["alertes_par_tole_saine"]
    sans = cfg.COUT_DEFAUT_MANQUE * sum(b["total"]) / len(images)  # aucun contrôle : tous les défauts passent
    return dict(frequence=frequence, seuil=float(seuil), rappel=b["rappel"], alertes_par_tole_saine=saine,
                cout=frequence * b["cout_par_image"] + (1 - frequence) * cfg.COUT_FAUSSE_ALERTE * saine,
                cout_sans_controle=frequence * sans)


def seuils_selon_frequence(images, predictions):
    return [min((cout_en_ligne(images, predictions, s, f) for s in mt.SEUILS), key=lambda r: r["cout"]) for f in FREQUENCES]


# --------------------------------------------------------------------------
# Réglages sur la validation
# --------------------------------------------------------------------------
# Du plus simple au plus lourd : à coût équivalent, c'est le premier de cette liste qui est retenu.
CANDIDATS = {"détecteur (YOLOv8n)": ("complet_n_0", False), "détecteur (YOLOv8s)": ("complet_s_0", False),
             "détecteur (YOLOv8n) + SVM": ("complet_n_0", True), "détecteur (YOLOv8s) + SVM": ("complet_s_0", True)}


def regler(train, val, refaire=False):
    """Compare les systèmes sur la validation. Renvoie tout ce qu'il faudra appliquer tel quel au test."""
    x, xv = rt.descripteurs(pixels(train)), rt.descripteurs(pixels(val))
    svm, reglage_svm = rt.entrainer_svm(x, types(train), xv, types(val))
    localisation = localisation_sauvegardee("complet", train, refaire)
    probas = rt.probabilites(svm, xv)
    systemes = {"référence (SVM + seuillage)": rt.predire(probas, localisation, pixels(val))}
    brutes = {nom: detecteur.predire(nom, val) for nom in {m for m, _ in CANDIDATS.values()}}
    for nom, (poids, avec_svm) in CANDIDATS.items():
        systemes[nom] = imposer_type(brutes[poids], probas) if avec_svm else brutes[poids]
    tableau = {}
    for nom, predictions in systemes.items():
        seuil, courbe = mt.regler_seuil(val, predictions)
        tableau[nom] = resume(val, predictions, seuil) | {"courbe": courbe}
        r = tableau[nom]
        print(f"  {nom:28s} coût {r['cout_par_image']:6.1f} EUR/tôle  rappel {r['rappel']:.3f}  mAP@0,5 {r['map50']:.3f}  "
              f"fausses alertes/tôle {r['fausses_par_image']:.2f}  seuil {seuil}", flush=True)
    # Choix : parmi les systèmes dont l'écart de coût avec le moins cher n'est pas significatif, on garde le plus simple.
    moins_cher = min(CANDIDATS, key=lambda n: tableau[n]["cout_par_image"])
    ecarts = {n: mt.ecart_de_cout(val, systemes[n], tableau[n]["seuil"], systemes[moins_cher], tableau[moins_cher]["seuil"])
              for n in CANDIDATS}
    retenu = next(n for n in CANDIDATS if ecarts[n][0] <= 0)
    for n, (bas, haut) in ecarts.items():
        print(f"  {n:28s} écart de coût avec {moins_cher} : [{bas:+.1f} ; {haut:+.1f}] EUR/tôle", flush=True)
    # Le seuil bouge-t-il si nos hypothèses de coût sont fausses ?
    sensibilite = []
    origine = cfg.COUT_DEFAUT_MANQUE
    for cout in (25.0, 50.0, 100.0, 200.0, 400.0):
        cfg.COUT_DEFAUT_MANQUE = cout
        s, _ = mt.regler_seuil(val, systemes[retenu])
        b = mt.bilan(val, systemes[retenu], s)
        sensibilite.append({"cout_defaut_manque": cout, "seuil": s, "rappel": b["rappel"],
                            "fausses_par_image": b["fausses_par_image"]})
    cfg.COUT_DEFAUT_MANQUE = origine
    frequences = {nom: seuils_selon_frequence(val, systemes[nom]) for nom in ("référence (SVM + seuillage)", retenu)}
    return dict(svm=reglage_svm, systemes=tableau, retenu=retenu, ecarts=ecarts, sensibilite=sensibilite, frequences=frequences,
                apprentissage=courbe_apprentissage(train, val, x, xv))


# --------------------------------------------------------------------------
# Test : une seule mesure, avec les réglages choisis plus haut
# --------------------------------------------------------------------------
def preparer_systemes(train, val, reglages):
    """Renvoie {nom: fonction(images) -> prédictions} pour la référence et le système retenu."""
    x, xv = rt.descripteurs(pixels(train)), rt.descripteurs(pixels(val))
    svm, _ = rt.entrainer_svm(x, types(train), xv, types(val))
    localisation = localisation_sauvegardee("complet", train)
    poids, avec_svm = CANDIDATS[reglages["retenu"]]

    def lire(images):
        return [i["pixels"][..., 0] if "pixels" in i else dt.lire_gris(i["chemin"]) for i in images]

    def reference(images):
        g = lire(images)
        return rt.predire(rt.probabilites(svm, rt.descripteurs(g)), localisation, g)

    def systeme(images):
        p = detecteur.predire(poids, images)
        return imposer_type(p, rt.probabilites(svm, rt.descripteurs(lire(images)))) if avec_svm else p

    return {"référence (SVM + seuillage)": reference, reglages["retenu"]: systeme}


def alertes_zone_saine(images, predictions, seuil):
    """Estime les fausses alertes sur une tôle SAINE, alors que NEU-DET n'en contient aucune.

    On compte les boîtes posées à plus de 90 % hors de tout défaut annoté, et on rapporte ce nombre à la surface
    saine examinée. C'est un ordre de grandeur, pas une mesure : seule une campagne sur la ligne donnerait le vrai chiffre."""
    n, surface = 0, 0.0
    for image, p in zip(images, predictions):
        defaut = np.zeros((200, 200), bool)
        for x1, y1, x2, y2 in image["boites"].round().astype(int):
            defaut[max(0, y1):y2, max(0, x1):x2] = True
        surface += 1 - defaut.mean()
        for x1, y1, x2, y2 in np.clip(mt.filtrer(p, seuil)[0], 0, 200).round().astype(int):
            zone = defaut[y1:y2, x1:x2]
            n += zone.size > 0 and zone.mean() < 0.1
    return dict(alertes=int(n), surface_saine_en_images=float(surface), alertes_par_tole_saine=float(n / surface))


def rappel_par_taille(images, predictions, seuil):
    """Rappel selon la surface du défaut : les petits défauts sont-ils moins bien vus ?"""
    aires, vus = [], []
    for image, p in zip(images, predictions):
        trouves = set(apparie for apparie in mt.apparier(image, mt.filtrer(p, seuil)) if apparie >= 0)
        for j, b in enumerate(image["boites"]):
            aires.append((b[2] - b[0]) * (b[3] - b[1]) / 40000)
            vus.append(j in trouves)
    aires, vus = np.array(aires), np.array(vus)
    bornes = [(0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1.01)]
    return [dict(de=a, a=min(b, 1), n=int(((aires >= a) & (aires < b)).sum()), rappel=float(vus[(aires >= a) & (aires < b)].mean()))
            for a, b in bornes]


def _degrader(gris, nom, rng):
    g = gris.astype(np.float32)
    g = {"flou léger": lambda: cv2.GaussianBlur(g, (0, 0), 1.0), "flou fort": lambda: cv2.GaussianBlur(g, (0, 0), 2.0),
         "éclairage divisé par 2": lambda: g * 0.5, "éclairage multiplié par 1,5": lambda: g * 1.5,
         "bruit léger": lambda: g + rng.normal(0, 8, g.shape), "bruit fort": lambda: g + rng.normal(0, 20, g.shape)}[nom]()
    return np.repeat(np.clip(g, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


DEGRADATIONS = ("flou léger", "flou fort", "éclairage divisé par 2", "éclairage multiplié par 1,5", "bruit léger", "bruit fort")


def tester(train, val, test, reglages):
    """Mesure finale. Aucun choix n'est fait ici : les seuils viennent de `reglages`."""
    resultats, predictions = {}, {}
    for nom, systeme in preparer_systemes(train, val, reglages).items():
        seuil = reglages["systemes"][nom]["seuil"]
        p = predictions[nom] = systeme(test)
        r = resume(test, p, seuil)
        r["ic_cout"], r["ic_rappel"] = mt.intervalle(test, p, seuil), mt.intervalle(test, p, seuil, "rappel")
        r["zone_saine"], r["par_taille"] = alertes_zone_saine(test, p, seuil), rappel_par_taille(test, p, seuil)
        r["type_image"] = float(np.mean([bool(len(b)) and int(c[np.argmax(s)]) == i["type"] for i, (b, s, c) in zip(test, p)]))
        r["frequences"] = [cout_en_ligne(test, p, f["seuil"], f["frequence"]) for f in reglages["frequences"][nom]]
        r["robustesse"] = {}
        for k, d in enumerate(DEGRADATIONS):
            rng = np.random.default_rng(k)
            abimees = [dict(i, pixels=_degrader(dt.lire_gris(i["chemin"]), d, rng)) for i in test]
            b = resume(abimees, systeme(abimees), seuil)
            r["robustesse"][d] = {c: b[c] for c in ("cout_par_image", "rappel", "rappel_bon_type", "map50", "fausses_par_image")}
        resultats[nom] = r
        print(f"  {nom:28s} coût {r['cout_par_image']:6.1f} EUR/tôle {np.round(r['ic_cout'], 1)}  rappel {r['rappel']:.3f}  "
              f"mAP@0,5 {r['map50']:.3f}  fausses alertes/tôle {r['fausses_par_image']:.2f}", flush=True)
    return resultats, predictions

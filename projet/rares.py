"""Défauts rares : que perd-on quand l'inclusion n'a que 15 images, et que regagne-t-on ?

Seul l'ENTRAÎNEMENT est réduit. La validation et le test gardent toutes leurs images. Chaque chiffre est la moyenne
de trois tirages des 15 images, avec l'écart entre tirages : sur si peu d'images, un seul tirage ne prouve rien.

Solutions comparées :
- pour le détecteur : suréchantillonnage avec variations, copier-coller d'inclusions sur d'autres tôles ;
- pour la référence classique : pondération des types dans le SVM, mêmes images suréchantillonnées ;
- pour toutes : un seuil de confiance propre au défaut rare, choisi lui aussi par le coût sur la validation.
"""
import numpy as np

import config as cfg
import detecteur
import donnees_toles as dt
import inspection
import mesures_toles as mt
import reference_toles as rt

TOUTES = "toutes les images"
SOLUTIONS_REFERENCE = ("aucune", "pondération", "surechantillonnage")


def _svm_reduit(train, val_x, val_y, solution, tirage, x_train, position):
    """SVM entraîné avec 15 images du défaut rare (les mêmes que pour le détecteur)."""
    if solution == TOUTES:
        x, y = x_train, inspection.types(train)
    else:
        autres, rares = dt.reduire_classe_rare(train, tirage)
        garde = [position[i["chemin"]] for i in autres + rares]
        x, y = x_train[garde], inspection.types(train)[garde]
        if solution in ("surechantillonnage", "copier-coller"):
            sup = dt.images_supplementaires("surechantillonnage", autres, rares, 160 - cfg.N_RARE, 200 + tirage)
            x = np.concatenate([x, rt.descripteurs([g for g, _, _ in sup])])
            y = np.concatenate([y, np.full(len(sup), dt.RARE)])
    return rt.entrainer_svm(x, y, val_x, val_y, "balanced" if solution == "pondération" else None)[0]


def _seuil_rare(images, predictions, seuil):
    """Garde le seuil commun pour les autres types, et cherche pour le défaut rare celui de coût minimal."""
    def vecteur(s):
        v = np.full(mt.N_CLASSES, seuil)
        v[dt.RARE] = s
        return v
    couts = [mt.bilan(images, predictions, vecteur(s))["cout_par_image"] for s in mt.SEUILS]
    return vecteur(mt.SEUILS[int(np.argmin(couts))]).tolist()


def _ligne(images, predictions, seuil):
    """Résultats sur le défaut rare, et sur l'ensemble pour vérifier que les autres types ne se dégradent pas."""
    b, c = mt.bilan(images, predictions, seuil), dt.RARE
    ap = mt.ap_par_classe(images, predictions)
    bons, n = b["vus"][c] - b["mal_nommes"][c], b["total"][c]
    cout_rare = (cfg.COUT_DEFAUT_MANQUE * b["manques"][c] + cfg.COUT_MAUVAIS_TYPE * b["mal_nommes"][c]
                 + cfg.COUT_FAUSSE_ALERTE * b["fausses"][c]) / n
    return dict(rappel_rare=b["vus"][c] / n, rappel_rare_bon_type=bons / n, ap50_rare=ap[c], fausses_rare=b["fausses"][c],
                cout_par_defaut_rare=float(cout_rare), cout_par_image=b["cout_par_image"],
                map50_autres=float(np.mean([a for k, a in enumerate(ap) if k != c])))


def scenarios():
    """(famille, solution, tirage, nom des poids du détecteur)."""
    for t in cfg.TIRAGES_RARES:
        yield "détecteur", TOUTES, t, f"complet_n_{t}"
        for s in detecteur.STRATEGIES:
            yield "détecteur", s, t, f"rare_{s}_{t}"
    for t in cfg.TIRAGES_RARES:
        for s in ((TOUTES,) if t == 0 else ()) + SOLUTIONS_REFERENCE:
            yield "référence", s, t, None


def predictions_scenarios(train, val, images, avec_svm, refaire=False):
    """Calcule les prédictions de chaque scénario sur `images` (la validation d'abord, le test à la fin)."""
    x_train, position = rt.descripteurs(inspection.pixels(train)), {i["chemin"]: k for k, i in enumerate(train)}
    xv, yv = rt.descripteurs(inspection.pixels(val)), inspection.types(val)
    gris = inspection.pixels(images)
    x = rt.descripteurs(gris)
    for famille, solution, tirage, poids in scenarios():
        if famille == "détecteur":
            p = detecteur.predire(poids, images)
            if avec_svm:
                svm = _svm_reduit(train, xv, yv, solution, tirage, x_train, position)
                p = inspection.imposer_type(p, rt.probabilites(svm, x))
        else:
            svm = _svm_reduit(train, xv, yv, solution, tirage, x_train, position)
            if solution == TOUTES:
                localisation = inspection.localisation_sauvegardee("complet", train)
            else:  # le seuillage du défaut rare est lui aussi réglé avec 15 images seulement
                autres, rares = dt.reduire_classe_rare(train, tirage)
                localisation = inspection.localisation_sauvegardee(f"rare_{tirage}", autres + rares, refaire and solution == "aucune")
            p = rt.predire(rt.probabilites(svm, x), localisation, gris)
        yield (famille, solution, tirage), p


def regler(train, val, avec_svm, refaire=False):
    """Sur la validation : seuils de chaque scénario, puis choix de la solution la moins chère en moyenne."""
    lignes = []
    for (famille, solution, tirage), p in predictions_scenarios(train, val, val, avec_svm, refaire):
        commun, _ = mt.regler_seuil(val, p)
        for mode, seuil in (("commun", [commun] * mt.N_CLASSES), ("propre au défaut rare", _seuil_rare(val, p, commun))):
            lignes.append(dict(famille=famille, solution=solution, tirage=tirage, seuil_mode=mode, seuil=seuil, **_ligne(val, p, seuil)))
    choix = {}
    for famille in ("détecteur", "référence"):
        moyennes = {(r["solution"], r["seuil_mode"]): r["cout_par_image"] for r in moyenner(lignes)
                    if r["famille"] == famille and r["solution"] != TOUTES}
        choix[famille] = list(min(moyennes, key=moyennes.get))
    afficher(lignes)
    print(f"  solutions retenues : {choix}", flush=True)
    return dict(lignes=lignes, choix=choix)


def tester(train, val, test, avec_svm, reglages):
    """Sur le test : tous les scénarios, avec les seuils choisis sur la validation. La solution retenue est déjà fixée."""
    lignes = []
    for (famille, solution, tirage), p in predictions_scenarios(train, val, test, avec_svm):
        for r in reglages["lignes"]:
            if (r["famille"], r["solution"], r["tirage"]) == (famille, solution, tirage):
                lignes.append(dict(famille=famille, solution=solution, tirage=tirage, seuil_mode=r["seuil_mode"],
                                   seuil=r["seuil"], **_ligne(test, p, r["seuil"])))
    afficher(lignes)
    return dict(lignes=lignes, choix=reglages["choix"])


def moyenner(lignes):
    """Moyenne et écart-type sur les tirages."""
    groupes = {}
    for r in lignes:
        groupes.setdefault((r["famille"], r["solution"], r["seuil_mode"]), []).append(r)
    cles = ("rappel_rare", "rappel_rare_bon_type", "ap50_rare", "fausses_rare", "cout_par_defaut_rare", "cout_par_image", "map50_autres")
    return [dict(famille=f, solution=s, seuil_mode=m, **{c: float(np.mean([r[c] for r in g])) for c in cles},
                 **{f"{c}_ecart": float(np.std([r[c] for r in g])) for c in cles}) for (f, s, m), g in groupes.items()]


def afficher(lignes):
    for r in moyenner(lignes):
        print(f"  {r['famille']:10s} {r['solution']:20s} seuil {r['seuil_mode']:22s} rappel inclusion {r['rappel_rare']:.3f} "
              f"(bon type {r['rappel_rare_bon_type']:.3f} ± {r['rappel_rare_bon_type_ecart']:.3f})  AP {r['ap50_rare']:.3f}  "
              f"mAP autres {r['map50_autres']:.3f}  coût/tôle {r['cout_par_image']:.1f}", flush=True)

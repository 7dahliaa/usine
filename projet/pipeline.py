"""Projet Usine 4.0 : une commande relance toute l'étude, des données aux résultats sur le test.

    uv run python projet/pipeline.py                  à partir des poids sauvegardés (quelques minutes)
    uv run python projet/pipeline.py --reentrainer    refait aussi tous les entraînements (plusieurs heures)

Étapes : 1. données ; 2. entraînements ; 3. réglages, sur la validation seulement ; 4. mesure finale sur le test.
Les réglages sont écrits dans resultats/reglages.json AVANT que les images de test ne soient lues : l'étape 4 les
applique sans rien choisir.
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import config as cfg
import detecteur
import donnees_toles as dt
import figures
import inspection
import pompes
import rares
import tp_utils as tp


def titre(texte):
    print(f"\n[{time.perf_counter() - DEPART:5.0f} s] {texte}", flush=True)


def ecrire(nom, contenu):
    (cfg.RESULTATS / nom).write_text(json.dumps(contenu, indent=1, ensure_ascii=False), encoding="utf-8")


def main(refaire, reglages_seulement):
    tp.fixer_graine(cfg.GRAINE)
    titre("1. Données : NEU-DET et SKAB")
    dt.preparer_neu()
    train, val = dt.charger_partie("train"), dt.charger_partie("val")
    pompes_reglage, pompes_test = pompes.charger_experiences()
    print(f"  tôles : {len(train)} images d'entraînement, {len(val)} de validation")
    print(f"  pompes : {len(pompes_reglage)} enregistrements de réglage, {len(pompes_test)} de test")

    titre("2. Entraînements (seulement ceux dont les poids manquent)")
    detecteur.entrainer_manquants(train, refaire)
    pompes.entrainer_autoencodeurs(pompes_reglage, refaire)

    titre("3a. Inspection : comparaison et seuils sur la validation")
    r_toles = inspection.regler(train, val, refaire)
    avec_svm = inspection.CANDIDATS[r_toles["retenu"]][1]
    print(f"  système retenu : {r_toles['retenu']}")
    titre("3b. Défauts rares : comparaison et seuils sur la validation")
    r_rares = rares.regler(train, val, avec_svm, refaire)
    titre("3c. Pompes : comparaison et seuils sur les expériences de réglage")
    r_pompes = pompes.regler(pompes_reglage)
    retenue = min(r_pompes, key=lambda f: r_pompes[f]["cout_croise"])
    print(f"  méthode retenue : {retenue}")
    ecrire("reglages.json", dict(toles=r_toles, rares=r_rares, pompes=r_pompes, pompes_retenue=retenue))
    if reglages_seulement:
        return

    titre("4a. Test : inspection")
    test = dt.charger_partie("test")
    t_toles, predictions = inspection.tester(train, val, test, r_toles)
    titre("4b. Test : défauts rares")
    t_rares = rares.tester(train, val, test, avec_svm, r_rares)
    titre("4c. Test : pompes")
    t_pompes = pompes.evaluer(r_pompes, pompes_test)
    for famille, r in t_pompes.items():
        print(f"  {famille:27s} coût {r['cout']:8.0f} EUR  pannes manquées ou vues trop tard {r['manquees']}/17  "
              f"fausses alertes {r['fausses']}  AP {r['ap']:.3f}  F1 {r['f1']:.3f}")
    ecrire("test.json", dict(toles=t_toles, rares=t_rares | {"moyennes": rares.moyenner(t_rares["lignes"])}, pompes=t_pompes))

    titre("5. Figures")
    figures.toles(r_toles, t_toles)
    retenu = r_toles["retenu"]
    figures.confusion(t_toles, retenu)  # annexe du rapport
    figures.exemples(test, predictions[retenu], r_toles["systemes"][retenu]["seuil"], "toles_exemples")
    figures.defauts_rares(t_rares)
    reseau = min((f for f in pompes.RESEAUX), key=lambda f: r_pompes[f]["cout_croise"])
    figures.pompes_delais(t_pompes, retenue, reseau)
    figures.pompes_scores(r_pompes, retenue, pompes_test, ("valve1/8", "other/13", "normal/2"))
    titre(f"Terminé. Tableaux et figures dans {cfg.RESULTATS}")


if __name__ == "__main__":
    DEPART = time.perf_counter()
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--reentrainer", action="store_true", help="refait tous les entraînements (plusieurs heures)")
    a.add_argument("--sans-test", action="store_true", help="s'arrête après les réglages : à utiliser pendant la mise au point")
    o = a.parse_args()
    main(o.reentrainer, o.sans_test)

"""Figures du rapport. Bleu : méthode retenue ou deep learning ; orange : référence classique, partout."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
import donnees_toles as dt
import mesures_toles as mt
import pompes
import rares

BLEU, ORANGE, VERT, GRIS, ENCRE = "#257de0", "#f47230", "#00b894", "#b5b5b5", "#333333"
NOMS = ["craquelures", "inclusion", "plaques", "piqûres", "calamine", "rayures"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": ENCRE, "xtick.color": ENCRE, "ytick.color": ENCRE, "axes.titlesize": 10,
                     "axes.titlelocation": "left", "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 170})


def _finir(fig, nom):
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / f"{nom}.png")
    plt.close(fig)


def _barres(ax, valeurs, etiquettes, couleurs, format_="{:.2f}"):
    """Barres groupées : `valeurs` est un dictionnaire {série: liste}. La valeur est écrite au bout de chaque barre."""
    n = len(valeurs)
    for k, (serie, v) in enumerate(valeurs.items()):
        y = np.arange(len(v)) + (k - (n - 1) / 2) * 0.38
        ax.barh(y, v, 0.34, color=couleurs[k], label=serie)
        for yy, x in zip(y, v):
            ax.text(x, yy, " " + format_.format(x), va="center", fontsize=7.5, color=ENCRE)
    ax.set_yticks(range(len(etiquettes)), etiquettes)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def toles(reglages, resultats):
    reference, retenu = "référence (SVM + seuillage)", reglages["retenu"]
    couleurs = (ORANGE, BLEU)
    # 1. résultats par type sur le test
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    rappel = {n: [v / t for v, t in zip(resultats[n]["vus"], resultats[n]["total"])] for n in (reference, retenu)}
    _barres(axes[0], rappel, NOMS, couleurs)
    axes[0].set(title="Part des défauts vus (rappel)", xlim=(0, 1.15))
    _barres(axes[1], {n: resultats[n]["ap50"] for n in (reference, retenu)}, NOMS, couleurs)
    axes[1].set(title="Précision moyenne (AP à IoU 0,5)", xlim=(0, 1.15))
    poignees, textes = axes[0].get_legend_handles_labels()
    fig.legend(poignees, textes, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "toles_par_type.png", bbox_inches="tight")
    plt.close(fig)
    # 2. coût selon le seuil, sur la validation
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for nom, couleur in ((reference, ORANGE), (retenu, BLEU)):
        r = reglages["systemes"][nom]
        ax.plot(mt.SEUILS, r["courbe"], color=couleur, lw=2, label=nom)
        ax.plot(r["seuil"], min(r["courbe"]), "o", ms=8, color=couleur, mec="white", mew=1.5)
        ax.annotate(f"{r['seuil']:g}".replace(".", ","), (r["seuil"], min(r["courbe"])), xytext=(0, -14),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set(title="Coût sur la validation selon le seuil de confiance", xlabel="seuil de confiance", ylabel="euros par tôle", ylim=(0, None))
    ax.legend(loc="lower right")
    _finir(fig, "toles_seuil")
    # 3. robustesse
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    etats = ["image normale"] + list(resultats[retenu]["robustesse"])
    _barres(ax, {n: [resultats[n]["cout_par_image"]] + [v["cout_par_image"] for v in resultats[n]["robustesse"].values()]
                 for n in (reference, retenu)}, etats, couleurs, "{:.0f}")
    ax.set(title="Coût par tôle quand l'image se dégrade (test)", xlabel="euros par tôle")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.18), ncol=2)
    _finir(fig, "toles_robustesse")
    # 4. faut-il un réseau pour nommer le type ?
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for cle, nom, couleur in (("svm_texture", "SVM de texture", ORANGE), ("efficientnet", "EfficientNet-B0 gelé", BLEU)):
        ns = sorted({l["images_par_type"] for l in reglages["apprentissage"]})
        ax.plot(ns, [100 * np.mean([l[cle] for l in reglages["apprentissage"] if l["images_par_type"] == n]) for n in ns],
                "o-", color=couleur, lw=2, ms=6, label=nom)
    ax.set_xscale("log")
    ax.set_xticks(ns, ns)
    ax.minorticks_off()
    ax.set(title="Type reconnu (validation)", xlabel="images d'entraînement par type", ylabel="% de tôles")
    ax.legend(loc="lower right")
    _finir(fig, "toles_apprentissage")


def f1_par_type(r):
    """Précision, rappel et F1 de chaque type, déduits de la matrice de confusion et des fausses alertes de `bilan`.

    Un défaut ne compte comme trouvé que s'il est vu ET bien nommé. Une boîte est juste si elle tombe sur un défaut
    de son type ; elle est fausse si elle ne tombe sur aucun défaut ou sur un défaut d'un autre type."""
    m = np.array(r["confusion"])[:, :-1]  # sans la colonne « manqué »
    justes = np.diag(m)
    precision = justes / np.maximum(1, m.sum(0) + np.array(r["fausses"]))
    rappel = justes / np.maximum(1, np.array(r["total"]))
    return precision, rappel, 2 * precision * rappel / np.maximum(1e-9, precision + rappel)


def confusion(resultats, retenu):
    """Annexe : matrices de confusion sur le test, en % de chaque ligne, avec la colonne des défauts manqués.

    Ce n'est pas elle qui guide nos choix (c'est le coût), mais elle montre OÙ se trouvent les erreurs."""
    reference = "référence (SVM + seuillage)"
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
    colonnes = NOMS + ["manqué"]
    for ax, nom, titre in ((axes[0], reference, "Référence (SVM + seuillage)"), (axes[1], retenu, "Détecteur retenu (YOLOv8n)")):
        m = np.array(resultats[nom]["confusion"], float)
        pourcent = 100 * m / m.sum(1, keepdims=True)
        ax.imshow(pourcent, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if m[i, j]:
                    ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if pourcent[i, j] > 55 else ENCRE)
        f1 = f1_par_type(resultats[nom])[2]
        ax.set_yticks(range(6), [f"{n}  (F1 {v:.2f})".replace(".", ",") for n, v in zip(NOMS, f1)], fontsize=7.5)
        ax.set_xticks(range(7), colonnes, rotation=40, ha="right", fontsize=7.5)
        ax.axvline(5.5, color="white", lw=2)  # sépare la colonne « manqué »
        ax.grid(False)
        ax.set(title=titre, xlabel="type proposé par le système", ylabel="type réel" if ax is axes[0] else None)
    _finir(fig, "toles_confusion")


def exemples(test, predictions, seuil, nom):
    """Une tôle par type : en haut une tôle bien traitée, en bas celle qui coûte le plus cher."""
    fig, axes = plt.subplots(2, 6, figsize=(7.6, 3.1))
    couts = np.array([mt.bilan([i], [p], seuil)["cout_par_image"] for i, p in zip(test, predictions)])
    for c in range(6):
        ids = np.flatnonzero([i["type"] == c for i in test])
        ordre = ids[np.argsort(couts[ids], kind="stable")]
        for ax, k in zip(axes[:, c], (ordre[0], ordre[-1])):
            ax.imshow(dt.lire_gris(test[k]["chemin"]), cmap="gray", vmin=0, vmax=255)
            for boites, couleur, style in ((test[k]["boites"], VERT, "-"), (mt.filtrer(predictions[k], seuil)[0], ORANGE, "--")):
                for x1, y1, x2, y2 in boites:
                    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=couleur, lw=1.1, ls=style))
            ax.set_title(f"{couts[k]:.0f} EUR", fontsize=7.5, loc="center")
            ax.axis("off")
        axes[0, c].text(0.5, 1.28, NOMS[c], transform=axes[0, c].transAxes, ha="center", fontsize=8.5, weight="bold")
    _finir(fig, nom)


ETIQUETTES = {"aucune": "15 images, rien de plus", "surechantillonnage": "+ images variées", "copier-coller": "+ copier-coller",
              "pondération": "+ pondération", rares.TOUTES: "toutes les images"}


def defauts_rares(resultats):
    """Part des inclusions vues et bien nommées. Un point par tirage des 15 images, un trait pour la moyenne."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharex=True)
    for ax, famille, solutions, titre in (
            (axes[0], "référence", (rares.TOUTES,) + rares.SOLUTIONS_REFERENCE, "Référence classique"),
            (axes[1], "détecteur", (rares.TOUTES, "aucune", "surechantillonnage", "copier-coller"), "Détecteur YOLOv8n")):
        for y, s in enumerate(solutions):
            for mode, couleur, dy in (("commun", GRIS, -0.14), ("propre au défaut rare", BLEU, 0.14)):
                v = [100 * l["rappel_rare_bon_type"] for l in resultats["lignes"]
                     if (l["famille"], l["solution"], l["seuil_mode"]) == (famille, s, mode)]
                ax.plot(v, [y + dy] * len(v), "o", color=couleur, ms=5, mec="white", mew=0.6,
                        label={"commun": "seuil commun"}.get(mode, "seuil propre à l'inclusion") if y == 0 else None)
                ax.plot([np.mean(v)] * 2, [y + dy - 0.12, y + dy + 0.12], color=couleur, lw=2)
        ax.set_yticks(range(len(solutions)), [ETIQUETTES[s] for s in solutions])
        ax.invert_yaxis()
        ax.set(title=titre, xlabel="% des inclusions vues et bien nommées")
        ax.grid(axis="y", visible=False)
    poignees, textes = axes[0].get_legend_handles_labels()
    fig.legend(poignees, textes, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / "rares.png", bbox_inches="tight")
    plt.close(fig)


def pompes_delais(resultats, retenue, reseau):
    """Délai avant l'alerte, expérience par expérience."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    details = [d for d in resultats[retenue]["details"] if d["panne"] != "aucune"]
    for famille, couleur, dy in ((reseau, ORANGE, 0.16), (retenue, BLEU, -0.16)):
        autres = {d["nom"]: d for d in resultats[famille]["details"]}
        for y, d in enumerate(details):
            delai = autres[d["nom"]]["delai"]
            if delai is None:
                ax.plot(430, y + dy, "x", color=couleur, ms=7, mew=2)
            else:
                ax.plot([0, delai], [y + dy] * 2, color=couleur, lw=1.2, alpha=0.6)
                ax.plot(delai, y + dy, "o", color=couleur, ms=6, mec="white", mew=0.6)
        ax.plot([], [], "o", color=couleur, label=famille)
    ax.axvline(cfg.DELAI_UTILE, color=ENCRE, lw=1, ls="--")
    ax.text(cfg.DELAI_UTILE + 4, -0.75, "délai utile", fontsize=8)
    ax.text(430, -0.75, "jamais", fontsize=8, ha="center")
    ax.set_yticks(range(len(details)), [f"{d['nom']} : {d['panne']}" for d in details], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="secondes entre le début de l'anomalie et l'alerte (croix : aucune alerte)", xlim=(-5, 450))
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.02), ncol=2)
    _finir(fig, "pompes_delais")


def pompes_scores(choix, retenue, exps, noms, fichier="pompes_scores"):
    """Score de la méthode retenue au cours du temps, pour quelques expériences."""
    c = choix[retenue]
    f = pompes.candidats()[retenue][c["configuration"]]
    fig, axes = plt.subplots(1, len(noms), figsize=(7.6, 2.5), sharey=True)
    for ax, nom in zip(axes, noms):
        e = next(e for e in exps if e.nom == nom)
        s = np.maximum(pompes.normaliser_score(f(e), e), 0.05)
        ax.axvspan(0, e.calibration / 60, color="#f0f0f0", lw=0)
        if e.debut is not None:
            ax.axvspan(e.debut / 60, e.fin / 60, color="#fbd9c6", lw=0)
        ax.plot(np.arange(len(s)) / 60, s, color=BLEU, lw=1)
        ax.axhline(c["seuil"], color=ENCRE, lw=1, ls="--")
        ax.set_yscale("log")
        ax.set(title=f"{nom}\n{e.panne if e.debut is not None else 'aucune panne'}", xlabel="minutes")
    axes[0].set_ylabel("score d'anomalie")
    _finir(fig, fichier)

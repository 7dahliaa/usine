"""Surveillance des pompes (SKAB) : découpage, scores d'anomalie, alertes, coût.

Protocole
---------
- 34 expériences, chacune avec une anomalie provoquée. On les range par date à l'intérieur de chaque famille :
  la première moitié sert aux réglages, la seconde au test. Aucune expérience n'est partagée entre les deux.
- Dans chaque expérience, le « normal » est le début de l'enregistrement (400 s). Il fournit les moyennes, les
  écarts-types et l'échelle du score. On surveille la suite.
- L'enregistrement de 2 h 30 sans anomalie est coupé en deux dans le temps : il ne sert qu'à compter
  les fausses alertes, en réglage (première moitié) et en test (seconde moitié).
"""
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from torch import nn

import config as cfg
import tp_utils as tp

CAPTEURS = tp.SKAB_CAPTEURS
NOMS_CAPTEURS = ["vibration 1", "vibration 2", "courant", "pression", "température moteur", "température eau",
                 "tension", "débit"]
PANNES = {1: "fuite ou ajout d'eau", 2: "fuite ou ajout d'eau", 3: "fuite ou ajout d'eau", 4: "fuite ou ajout d'eau",
          5: "balourd brutal", 6: "balourd linéaire", 7: "balourd en échelon", 8: "balourd bref",
          9: "balourd exponentiel", 10: "ajout d'eau lent", 11: "ajout d'eau soudain", 12: "vidange du réservoir",
          13: "cavitation", 14: "eau chaude"}


@dataclass
class Experience:
    nom: str
    panne: str
    x: np.ndarray            # (T, 8) mesures brutes
    y: np.ndarray            # (T,) 1 pendant l'anomalie
    t: np.ndarray            # (T,) secondes écoulées (quelques mesures manquent dans les fichiers)
    calibration: int = cfg.CALIBRATION
    z: np.ndarray = field(default=None)

    def __post_init__(self):
        if self.z is None:
            self.z = self._normaliser(self.x[:self.calibration].mean(0))

    def _normaliser(self, moyenne):
        ref = self.x[:self.calibration]
        # Un capteur presque constant aurait un écart-type quasi nul : on le borne par 0,1 % de sa valeur moyenne.
        ecart = np.maximum(ref.std(0), 1e-3 * np.abs(ref.mean(0)) + 1e-6)
        return np.clip((self.x - moyenne) / ecart, -50, 50).astype(np.float32)

    @cached_property
    def glissante(self):
        """La même expérience, avec une référence qui suit la dérive lente des capteurs (l'eau chauffe, par exemple).

        La moyenne de référence est celle des 400 s qui se terminent DELAI_UTILE secondes avant l'instant jugé :
        rien ne vient du futur, et une anomalie a 120 s pour être vue avant d'entrer dans sa propre référence."""
        fin = np.maximum(np.arange(len(self.x)) - cfg.DELAI_UTILE, self.calibration)
        debut = np.maximum(0, fin - cfg.CALIBRATION)
        cumul = np.concatenate([np.zeros((1, self.x.shape[1])), np.cumsum(self.x, axis=0)])
        return replace(self, z=self._normaliser((cumul[fin] - cumul[debut]) / (fin - debut)[:, None]))

    @property
    def debut(self):
        """Première seconde de l'anomalie (None si l'enregistrement est normal)."""
        return int(np.argmax(self.y)) if self.y.any() else None

    @property
    def fin(self):
        return int(len(self.y) - np.argmax(self.y[::-1])) if self.y.any() else None


def _experience(nom, panne, df, calibration=cfg.CALIBRATION):
    y = df["anomaly"].to_numpy().astype(int) if "anomaly" in df else np.zeros(len(df), int)
    t = (df["datetime"] - df["datetime"].iloc[0]).dt.total_seconds().to_numpy()
    return Experience(nom, panne, df[CAPTEURS].to_numpy(float), y, t, calibration)


def charger_experiences():
    """Renvoie (réglage, test), deux listes d'expériences rangées par date."""
    brut = tp.charger_skab()
    reglage, test = [], []
    for groupe, pannes in (("valve1", "vanne d'entrée fermée"), ("valve2", "vanne de sortie fermée"), ("other", None)):
        exps = []
        for k, df in enumerate(brut[groupe]):
            numero = k + 1 if groupe == "other" else k
            calibration = cfg.CALIBRATION
            # Dans other/2, l'anomalie commence dès la seconde 104 : 400 s de calibration contiendraient la panne.
            # Un technicien ne certifierait comme saines que les 100 premières secondes. C'est la seule exception.
            if (groupe, numero) == ("other", 2):
                calibration = 100
            exps.append((df["datetime"].iloc[0], _experience(f"{groupe}/{numero}", pannes or PANNES[numero], df, calibration)))
        exps = [e for _, e in sorted(exps, key=lambda c: c[0])]
        reglage += exps[:len(exps) // 2]
        test += exps[len(exps) // 2:]
    normal = brut["anomaly-free"]
    moitie = len(normal) // 2
    reglage.append(_experience("normal/1", "aucune", normal.iloc[:moitie].reset_index(drop=True)))
    test.append(_experience("normal/2", "aucune", normal.iloc[moitie:].reset_index(drop=True)))
    return reglage, test


# --------------------------------------------------------------------------
# Scores d'anomalie. Chaque méthode apprend sur les trois premiers quarts de la calibration ; le dernier quart,
# qu'elle n'a pas vu, fixe l'échelle du score (1 = niveau que le régime normal ne dépasse que 1 % du temps).
# --------------------------------------------------------------------------
def fenetres(z, taille=cfg.FENETRE):
    """Une fenêtre par seconde, qui se termine à cette seconde : on n'utilise jamais le futur."""
    complet = np.concatenate([np.repeat(z[:1], taille - 1, axis=0), z])
    return np.lib.stride_tricks.sliding_window_view(complet, taille, axis=0).transpose(0, 2, 1)  # (T, taille, 8)


def moyenne_passee(v, n):
    """Moyenne sur les n dernières secondes (causale)."""
    c = np.cumsum(np.concatenate([np.zeros((1,) + v.shape[1:]), v]), axis=0)
    i = np.arange(1, len(v) + 1)
    d = np.maximum(0, i - n)
    return (c[i] - c[d]) / (i - d).reshape((-1,) + (1,) * (v.ndim - 1))


def normaliser_score(s, exp):
    """0 = niveau médian du régime normal, 1 = niveau que le régime normal ne dépasse que 1 % du temps."""
    recent = s[exp.calibration * 3 // 4:exp.calibration]
    milieu = np.median(recent)
    return (s - milieu) / (np.quantile(recent, 0.99) - milieu + 1e-9)


def carte_controle(exp, n):
    """Référence 1, la plus simple : écart moyen de chaque capteur sur n secondes ; on garde le capteur le plus écarté."""
    return np.abs(moyenne_passee(exp.z, n)).max(1)


def _resume(exp, n):
    """Moyenne et dispersion récentes de chaque capteur : 16 nombres par seconde."""
    m = moyenne_passee(exp.z, n)
    return np.concatenate([m, np.sqrt(np.maximum(moyenne_passee(exp.z ** 2, n) - m ** 2, 0))], axis=1)


def acp(exp, n, variance):
    """Référence 2 : ACP (T2 + Q). Q mesure ce que l'ACP ne reconstruit pas, T2 l'éloignement dans le plan appris."""
    r = _resume(exp, n)
    a = exp.calibration * 3 // 4
    mu, ec = r[n:a].mean(0), r[n:a].std(0) + 0.05
    r = (r - mu) / ec
    p = PCA(variance, svd_solver="full").fit(r[n:a])
    c = p.transform(r)
    q = ((r - p.inverse_transform(c)) ** 2).sum(1)
    t2 = (c ** 2 / p.explained_variance_).sum(1)
    return np.sqrt(q / np.median(q[n:a]) + t2 / np.median(t2[n:a]))


def foret(exp, n):
    """Référence 3 : Isolation Forest sur les mêmes résumés."""
    r = _resume(exp, n)
    a = exp.calibration * 3 // 4
    f = IsolationForest(n_estimators=200, random_state=cfg.GRAINE).fit(r[min(n, a // 2):a])
    return -f.score_samples(r)


class AutoencodeurConv(nn.Module):
    """Autoencodeur à convolutions : 32 s x 8 capteurs = 256 valeurs, résumées en 8 x `code` valeurs."""

    def __init__(self, code=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(8, 32, 5, 2, 2), nn.ReLU(), nn.Conv1d(32, 16, 5, 2, 2), nn.ReLU(),
                                 nn.Conv1d(16, code, 3, 1, 1))
        self.dec = nn.Sequential(nn.ConvTranspose1d(code, 16, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose1d(16, 32, 4, 2, 1), nn.ReLU(), nn.Conv1d(32, 8, 5, 1, 2))

    def forward(self, x):  # (lot, temps, capteurs)
        return self.dec(self.enc(x.transpose(1, 2))).transpose(1, 2)


class AutoencodeurLSTM(nn.Module):
    """Autoencodeur récurrent : un LSTM résume la fenêtre en un vecteur, un autre la reconstruit."""

    def __init__(self, code=32):
        super().__init__()
        self.enc, self.dec = nn.LSTM(8, code, batch_first=True), nn.LSTM(code, code, batch_first=True)
        self.sortie = nn.Linear(code, 8)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        return self.sortie(self.dec(h[-1][:, None].expand(-1, x.shape[1], -1))[0])


RESEAUX = {"AE convolutif": AutoencodeurConv, "AE LSTM": AutoencodeurLSTM}
GRAINES_AE = (0, 1, 2)


def chemin_ae(nom, graine):
    return cfg.SAUVEGARDES / "pompes" / f"{nom.replace(' ', '_')}_{graine}.pt"


def entrainer_autoencodeurs(reglage, refaire=False):
    """Entraîne les autoencodeurs sur les calibrations des expériences de RÉGLAGE seulement.

    Chaque réseau apprend sur le début des calibrations (0-75 %) et s'arrête selon la fin (75-100 %).
    Le bruit ajouté à l'entrée l'oblige à apprendre les relations entre capteurs et non à recopier."""
    coupes = [(e, e.calibration * 3 // 4) for e in reglage]
    tr = np.concatenate([fenetres(e.z)[cfg.FENETRE:a:2] for e, a in coupes])
    va = np.concatenate([fenetres(e.z)[a + cfg.FENETRE:e.calibration:2] for e, a in coupes])
    Xt, Xv = torch.tensor(tr.copy()), torch.tensor(va.copy())
    for nom, classe in RESEAUX.items():
        for graine in GRAINES_AE:
            chemin = chemin_ae(nom, graine)
            if chemin.exists() and not refaire:
                continue
            print(f"  entraînement de {nom}, graine {graine}", flush=True)
            tp.fixer_graine(graine)
            modele = classe()
            opt = torch.optim.Adam(modele.parameters(), 2e-3)
            meilleur, etat, attente = np.inf, None, 0
            for _ in range(80):
                modele.train()
                for idx in torch.randperm(len(Xt)).split(64):
                    opt.zero_grad()
                    ((modele(Xt[idx] + 0.1 * torch.randn_like(Xt[idx])) - Xt[idx]) ** 2).mean().backward()
                    opt.step()
                modele.eval()
                with torch.no_grad():
                    perte = ((modele(Xv) - Xv) ** 2).mean().item()
                if perte < meilleur - 1e-4:
                    meilleur, etat, attente = perte, {k: v.clone() for k, v in modele.state_dict().items()}, 0
                elif (attente := attente + 1) >= 8:
                    break
            chemin.parent.mkdir(parents=True, exist_ok=True)
            torch.save(etat, chemin)


def charger_ae(nom, graine):
    modele = RESEAUX[nom]()
    modele.load_state_dict(torch.load(chemin_ae(nom, graine), map_location="cpu", weights_only=True))
    return modele.eval()


@torch.no_grad()
def erreur_ae(modele, exp):
    """Erreur de reconstruction, seconde par seconde et capteur par capteur : (T, 8)."""
    x = torch.tensor(fenetres(exp.z).copy())
    return torch.cat([((modele(l) - l) ** 2).mean(1) for l in x.split(512)]).numpy()


# --------------------------------------------------------------------------
# Du score à l'alerte
# --------------------------------------------------------------------------
def alertes(score, seuil, persistance, depart, rearmement=60):
    """Débuts et fins d'alerte. L'alerte part quand le score dépasse le seuil pendant `persistance` secondes de
    suite ; elle ne peut repartir qu'après être restée éteinte `rearmement` secondes (sinon le technicien recevrait
    dix messages pour le même événement)."""
    haut = score > seuil
    haut[:depart] = False
    rang = np.arange(len(haut))
    suite = rang - np.maximum.accumulate(np.where(haut, -1, rang))  # secondes consécutives au-dessus du seuil
    actif = np.flatnonzero(suite >= persistance)
    if len(actif) == 0:
        return []
    coupures = np.flatnonzero(np.diff(actif) > rearmement)
    return list(zip(actif[np.r_[0, coupures + 1]].tolist(), actif[np.r_[coupures, len(actif) - 1]].tolist()))


def juger(exp, score, seuil, persistance):
    """Résultat d'une expérience : délai avant la première alerte, fausses alertes, coût.

    Seule une alerte QUI DÉMARRE pendant l'anomalie compte comme détection. Une alerte déjà allumée avant l'anomalie
    est fausse et ne vaut pas détection : sans cette règle, un système toujours en alerte paraîtrait parfait.
    Une fausse alerte qui dure est recomptée toutes les RAPPEL secondes. La surveillance s'arrête à la fin de
    l'anomalie : la pompe est alors entre les mains du technicien, puis recalibrée (hypothèse écrite au rapport)."""
    eps = alertes(score, seuil, persistance, exp.calibration)
    limite = len(score) if exp.debut is None else exp.debut
    duree_fausse = [min(f, limite) - d for d, f in eps if d < limite]
    fausses = sum(1 + duree // cfg.RAPPEL for duree in duree_fausse)
    if exp.debut is None:
        delai = None
    else:
        bons = [d for d, _ in eps if exp.debut <= d < exp.fin]
        delai = float(exp.t[bons[0]] - exp.t[exp.debut]) if bons else None
    manquee = exp.debut is not None and (delai is None or delai > cfg.DELAI_UTILE)
    part_alerte = float(sum(duree_fausse) / (limite - exp.calibration))
    # Sur le long enregistrement sans anomalie, on suppose qu'une panne aurait pu survenir à n'importe quel instant :
    # une alerte déjà allumée à tort l'aurait masquée. Ce coût vaut donc COUT_PANNE x part du temps en fausse alerte.
    masquee = part_alerte if exp.debut is None else 0.0
    return dict(nom=exp.nom, panne=exp.panne, delai=delai, fausses=int(fausses), manquee=bool(manquee), episodes=eps,
                part_alerte=part_alerte, normal_s=int(limite - exp.calibration),
                cout=cfg.COUT_PANNE * (manquee + masquee) + cfg.COUT_INTERVENTION * fausses)


SEUILS = np.round(np.geomspace(1, 60, 50), 3)
PERSISTANCES = (1, 5, 10, 20, 30)


def grille_couts(exps, scores):
    """Coût de chaque expérience pour chaque réglage : tableau (persistances, seuils, expériences)."""
    return np.array([[[juger(e, s, m, p)["cout"] for e, s in zip(exps, scores)] for m in SEUILS] for p in PERSISTANCES])


def choisir_alerte(couts):
    """Réglage de coût total minimal. Plusieurs seuils donnent souvent le même coût : on prend le milieu du plus
    large plateau, plus stable qu'un de ses bords."""
    total = couts.sum(2)
    mini, meilleur = total.min(), (0, 0, 0)
    for i, ligne in enumerate(total):
        for bloc in np.split(np.arange(len(SEUILS)), np.flatnonzero(np.diff(np.isclose(ligne, mini))) + 1):
            if np.isclose(ligne[bloc[0]], mini) and len(bloc) > meilleur[0]:
                meilleur = (len(bloc), i, int(bloc[(len(bloc) - 1) // 2]))
    return meilleur[1], meilleur[2]


def cout_validation_croisee(couts):
    """Règle l'alerte sur toutes les expériences sauf une, mesure sur celle-là, et recommence pour chacune.

    Sert à comparer les méthodes : le coût au réglage est trop flatteur, puisqu'il juge sur les données du réglage."""
    total = 0.0
    for k in range(couts.shape[2]):
        i, j = choisir_alerte(np.delete(couts, k, axis=2))
        total += couts[i, j, k]
    return float(total)


def mesures_points(exps, scores, seuil):
    """Métriques seconde par seconde, pour comparer aux travaux publiés : AP, F1, taux de fausses alarmes, oublis."""
    y = np.concatenate([e.y[e.calibration:] for e in exps if e.debut is not None])
    s = np.concatenate([v[e.calibration:] for e, v in zip(exps, scores) if e.debut is not None])
    p = s > seuil
    tp_, fp, fn = (p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum()
    return dict(ap=float(average_precision_score(y, s)), f1=float(2 * tp_ / max(1, 2 * tp_ + fp + fn)),
                far=float(fp / (y == 0).sum()), mar=float(fn / (y == 1).sum()))


# --------------------------------------------------------------------------
# Étude : comparer sur les expériences de réglage, puis mesurer une fois sur le test
# --------------------------------------------------------------------------
def candidats():
    """Toutes les configurations comparées : {famille: {nom de la configuration: fonction(expérience) -> score}}."""
    reseaux = {nom: [charger_ae(nom, g) for g in GRAINES_AE] for nom in RESEAUX}
    familles = {
        "Carte de contrôle": {f"moyenne {n} s": (lambda e, n=n: carte_controle(e, n)) for n in (5, 10, 20, 32, 60)},
        "ACP (T2 + Q)": {f"résumé {n} s, variance {v}": (lambda e, n=n, v=v: acp(e, n, v))
                         for n in (10, 20, 32, 60) for v in (0.7, 0.8, 0.9)},
        "Isolation Forest": {f"résumé {n} s": (lambda e, n=n: foret(e, n)) for n in (10, 20, 32, 60)},
    }
    for nom, modeles in reseaux.items():  # moyenne des erreurs de trois réseaux, plus stable qu'un seul
        familles[nom] = {
            f"erreur {texte}": (lambda e, ms=modeles, f=f: np.mean([f(erreur_ae(m, e)) for m in ms], axis=0))
            for texte, f in (("moyenne des capteurs", lambda a: a.mean(1)), ("du pire capteur", lambda a: a.max(1)))}
    # Chaque configuration est essayée avec la calibration fixe du départ et avec la calibration glissante.
    sortie = {famille: {f"{nom}, calibration {mode}": (lambda e, f=f, m=mode: f(e.glissante if m == "glissante" else e))
                        for mode in ("fixe", "glissante") for nom, f in confs.items()}
              for famille, confs in familles.items()}
    # L'ACP glissante est suivie à part : c'est notre réponse à la dérive lente des capteurs, nous voulons la mesurer
    # même si elle n'est pas la moins chère.
    toutes = sortie.pop("ACP (T2 + Q)")
    sortie["ACP, calibration fixe"] = {n: f for n, f in toutes.items() if n.endswith("fixe")}
    sortie["ACP, calibration glissante"] = {n: f for n, f in toutes.items() if n.endswith("glissante")}
    return sortie


def scores_de(fonction, exps):
    return [normaliser_score(fonction(e), e) for e in exps]


def regler(reglage):
    """Pour chaque famille, la configuration de plus faible coût en validation croisée (à égalité, meilleure AP)."""
    choix = {}
    for famille, configurations in candidats().items():
        essais = []
        for nom, f in configurations.items():
            scores = scores_de(f, reglage)
            couts = grille_couts(reglage, scores)
            i, j = choisir_alerte(couts)
            essais.append(dict(configuration=nom, persistance=int(PERSISTANCES[i]), seuil=float(SEUILS[j]),
                               cout_reglage=float(couts[i, j].sum()), cout_croise=cout_validation_croisee(couts),
                               courbe=couts[i].sum(1).tolist(),
                               **mesures_points(reglage, scores, SEUILS[j])))
        choix[famille] = min(essais, key=lambda e: (e["cout_croise"], -e["ap"])) | {"n_essais": len(essais)}
        c = choix[famille]
        print(f"  {famille:27s} {c['configuration']:50s} coût croisé {c['cout_croise']:8.0f}  réglage "
              f"{c['cout_reglage']:8.0f}  AP {c['ap']:.3f}  seuil {c['seuil']:.2f}  tenue {c['persistance']} s", flush=True)
    return choix


def capteur_suspect(exp, instant):
    """Capteur qui s'écarte le plus de son niveau normal au moment de l'alerte : première piste pour le technicien."""
    z = np.abs(moyenne_passee(exp.z, 20))[instant]
    return NOMS_CAPTEURS[int(z.argmax())]


def evaluer(choix, exps):
    """Applique tels quels les réglages choisis, expérience par expérience."""
    tout = candidats()
    resultats = {}
    for famille, c in choix.items():
        scores = scores_de(tout[famille][c["configuration"]], exps)
        details = []
        for e, s in zip(exps, scores):
            r = juger(e, s, c["seuil"], c["persistance"])
            utiles = [d for d, _ in r["episodes"] if e.debut is not None and e.debut <= d < e.fin]
            r["capteur"] = capteur_suspect(e, utiles[0]) if utiles else None
            details.append(r)
        resultats[famille] = dict(cout=sum(r["cout"] for r in details), manquees=sum(r["manquee"] for r in details),
                                  fausses=sum(r["fausses"] for r in details), details=details,
                                  **mesures_points(exps, scores, c["seuil"]))
    return resultats

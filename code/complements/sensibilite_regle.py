"""Sensibilité de la règle de semis aux seuils de pluie et de poche sèche.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

La cible du classifieur (2.7.4) dépend de trois seuils : le cumul de pluie sur 3 jours,
l'humidité du sol à 0-7 cm et la poche sèche maximale tolérée dans les 30 jours suivants. Le
script garde l'humidité aux seuils de la règle (0,20 et 0,22 m³/m³ ; leur effet est déjà au
Tableau 32) et fait varier les deux autres seuils sur une grille 3 x 3, qui contient aussi les
variantes à un seul seuil :
- maïs : pluie 15 / 20 / 25 mm, poche sèche 5 / 7 / 10 jours ;
- riz pluvial : pluie 20 / 25 / 30 mm, poche sèche 3 / 5 / 7 jours.

Pour chaque variante et chaque série, la cible est recalculée avec la fonction de
resultats_complementaires.py (même construction que le notebook 02), puis le classifieur est
réentraîné sur 1980-2014 avec les 9 variables et les hyperparamètres du modèle enregistré
(Annexe B, graine 42, classes pondérées) et testé sur 2015-2025 au seuil de 0,5, sans écart à la
coupure, comme au notebook 04. Indicateurs :
- part de jours favorables (1980-2025 et test) et indice de Jaccard avec la cible de la règle ;
- précision, rappel, F1 et MCC du classifieur sur le test ;
- F1 de la climatologie lissée sur 15 jours au seuil de 0,3 (3.3.1), écart du RF à cette
  climatologie et son intervalle à 95 % par bootstrap apparié sur les 11 années de test
  (2 000 tirages, graine 0) ; même calcul face à la climatologie non lissée au meilleur seuil
  choisi sur le test (Annexe G.9), utile quand la part de jours favorables est trop faible pour
  que la fréquence passe 0,3 ; F1 de la régression logistique à 9 variables, classes pondérées ;
- date médiane du premier jour favorable de 2015-2025, dans l'année civile (comme en G.6) et
  dans la saison de semis admissible (comme en 4.2).

Section du mémoire : 2.7.4, 2.9 et Annexe G.5 (Tableau 33).
Entrées : data/processed/data_features.csv (notebook 02), models/rf_*.pkl (notebook 04),
          fonctions reprises de code/complements/resultats_complementaires.py.
Sorties : data/outputs/results/sensibilite_regle.csv.
Exécution, depuis la racine du dépôt :
    python code/complements/sensibilite_regle.py
"""

import ast
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier  # noqa: F401 (utilisé par le code repris)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
SORTIE = ROOT / 'data/outputs/results/sensibilite_regle.csv'

# Reprise des paramètres et des fonctions de resultats_complementaires.py, sans exécuter ses calculs :
# on ne garde de son code que les constantes et les fonctions nommées ci-dessous.
REPRIS = {
    'FEATURES',
    'VILLES',
    'CULTURES',
    'SERIES',
    'ANNEE_COUPURE',
    'REGLE',
    'SAISON',
    'MOIS_FR',
    'r3',
    'date_jour',
    'doy_2001',
    'poche_seche',
    'construire_cible',
    'rf_meme_reglage',
    'climatologie',
}
source = ROOT / 'code/complements/resultats_complementaires.py'
arbre = ast.parse(source.read_text(encoding='utf-8'))
noeuds = [
    n
    for n in arbre.body
    if (isinstance(n, ast.FunctionDef) and n.name in REPRIS)
    or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in REPRIS for t in n.targets))
]
exec(compile(ast.Module(body=noeuds, type_ignores=[]), str(source), 'exec'))

GRILLE = {
    'mais': {'pluie': [15.0, 20.0, 25.0], 'poche': [5, 7, 10]},
    'riz': {'pluie': [20.0, 25.0, 30.0], 'poche': [3, 5, 7]},
}
F1_MEMOIRE = {
    ('Bouaké', 'mais'): 0.611,
    ('Bouaké', 'riz'): 0.535,
    ('Korhogo', 'mais'): 0.658,
    ('Korhogo', 'riz'): 0.538,
}  # Tableau 11
GRILLE_CLIM = np.round(np.arange(0.01, 1.00, 0.01), 2)  # comme en G.9


def comptes_par_annee(y, yp, annees, liste):
    """Vrais positifs, faux positifs et faux négatifs de chaque année de test."""
    return np.array(
        [
            [
                ((y == 1) & (yp == 1) & (annees == a)).sum(),
                ((y == 0) & (yp == 1) & (annees == a)).sum(),
                ((y == 1) & (yp == 0) & (annees == a)).sum(),
            ]
            for a in liste
        ]
    )


def f1_comptes(c):
    """F1 à partir des sommes (VP, FP, FN) ; 0 si aucun jour n'est prédit ni observé favorable."""
    vp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    den = 2 * vp + fp + fn
    return np.where(den > 0, 2 * vp / np.maximum(den, 1), 0.0)


def premier_jour_median(dates, cible, annees, saison=None):
    """Médiane du premier jour favorable (jour de l'année ramené à 2001) et nombre d'années sans."""
    jours, sans = [], 0
    for a in annees:
        if saison is None:
            masque = (dates.dt.year == a).values
        else:
            (m0, j0), (m1, j1) = saison
            masque = (
                (dates >= pd.Timestamp(a, m0, j0)) & (dates <= pd.Timestamp(a, m1, j1))
            ).values
        idx = np.flatnonzero(masque & (cible == 1))
        if len(idx):
            jours.append(doy_2001(dates.iloc[idx[0]]))
        else:
            sans += 1
    med = float(np.median(jours)) if jours else np.nan
    return med, sans


modeles = {(v, c): joblib.load(ROOT / f'models/rf_{v.lower()}_{c}.pkl') for v, c in SERIES}
df = pd.read_csv(ROOT / 'data/processed/data_features.csv', parse_dates=['date'])
df = df.sort_values(['ville', 'date']).reset_index(drop=True)
ANNEES_TEST = list(range(ANNEE_COUPURE + 1, 2026))

lignes = []
for v, c in SERIES:
    dv = df[df.ville == v].sort_values('date').reset_index(drop=True)
    pl0, so0, sec0 = REGLE[c]
    # Contrôle : la fonction reprise redonne la cible du fichier de données
    base = construire_cible(dv, pl0, so0, sec0)
    assert (base == dv[f'cible_{c}'].values).all(), f'cible recalculée différente : {v} {c}'
    garde = dv[FEATURES].notna().all(axis=1).values  # même filtre que preparer_donnees
    app = garde & (dv.annee <= ANNEE_COUPURE).values
    test = garde & (dv.annee > ANNEE_COUPURE).values
    X_app, X_test = dv.loc[app, FEATURES].values, dv.loc[test, FEATURES].values
    annees_test = dv.loc[test, 'annee'].values
    jour_annee_app = dv.loc[app, 'jour_annee'].values
    for pl in GRILLE[c]['pluie']:
        for sec in GRILLE[c]['poche']:
            cible = base if (pl, sec) == (pl0, sec0) else construire_cible(dv, pl, so0, sec)
            y_app, y = cible[app], cible[test]
            rf = rf_meme_reglage(modeles[(v, c)]).fit(X_app, y_app)
            yp = rf.predict(X_test)
            # Climatologie par jour de l'année (3.3.1) : lissée, seuil 0,3 ; non lissée, meilleur seuil
            tr = pd.DataFrame({'jour_annee': jour_annee_app, 'y': y_app})
            te = pd.DataFrame({'jour_annee': dv.loc[test, 'jour_annee'].values})
            yp_clim = (climatologie(tr, te, 'y') >= 0.3).astype(int)
            brute = climatologie(tr, te, 'y', lissage=False)
            f1_grille = [
                f1_score(y, (brute >= g).astype(int), zero_division=0) for g in GRILLE_CLIM
            ]
            g_opt = GRILLE_CLIM[int(np.argmax(f1_grille))]
            yp_clim_opt = (brute >= g_opt).astype(int)
            lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
            yp_lr = lr.fit(X_app, y_app).predict(X_test)
            # Écart RF - climatologie : bootstrap apparié sur les années de test
            c_rf = comptes_par_annee(y, yp, annees_test, ANNEES_TEST)
            c_cl = comptes_par_annee(y, yp_clim, annees_test, ANNEES_TEST)
            c_op = comptes_par_annee(y, yp_clim_opt, annees_test, ANNEES_TEST)
            rng = np.random.default_rng(0)
            tirages = rng.integers(0, len(ANNEES_TEST), size=(2000, len(ANNEES_TEST)))
            f1_boot_rf = f1_comptes(c_rf[tirages].sum(axis=1))
            lo, hi = np.percentile(f1_boot_rf - f1_comptes(c_cl[tirages].sum(axis=1)), [2.5, 97.5])
            lo_op, hi_op = np.percentile(
                f1_boot_rf - f1_comptes(c_op[tirages].sum(axis=1)), [2.5, 97.5]
            )
            f1_op, f1_lr = max(f1_grille), f1_score(y, yp_lr, zero_division=0)
            f1_rf, f1_cl = f1_score(y, yp, zero_division=0), f1_score(y, yp_clim, zero_division=0)
            # Recouvrement avec la cible de la règle sur 1980-2025
            jaccard = (cible & base).sum() / (cible | base).sum()
            med_an, sans_an = premier_jour_median(dv.date, cible, ANNEES_TEST)
            med_sa, sans_sa = premier_jour_median(dv.date, cible, ANNEES_TEST, SAISON[(v, c)])
            if pl == pl0 and sec == sec0:
                type_var = 'regle'
            elif pl == pl0:
                type_var = 'poche_seule'
            elif sec == sec0:
                type_var = 'pluie_seule'
            else:
                type_var = 'grille'
            lignes.append(
                {
                    'ville': v,
                    'culture': c,
                    'variante': type_var,
                    'seuil_pluie_3j_mm': pl,
                    'seuil_humidite_m3m3': so0,
                    'poche_seche_max_j': sec,
                    'part_favorables_1980_2025_pct': r3(100 * cible.mean(), 1),
                    'part_favorables_test_pct': r3(100 * y.mean(), 1),
                    'jaccard_avec_regle_1980_2025': r3(jaccard),
                    'rf_precision': r3(precision_score(y, yp, zero_division=0)),
                    'rf_rappel': r3(recall_score(y, yp, zero_division=0)),
                    'rf_f1': r3(f1_rf),
                    'rf_mcc': r3(matthews_corrcoef(y, yp)),
                    'climatologie_lissee_0.3_f1': r3(f1_cl),
                    'ecart_f1_rf_moins_climatologie': r3(f1_rf - f1_cl),
                    'ecart_ic95_bas': r3(lo),
                    'ecart_ic95_haut': r3(hi),
                    'ecart_significatif_95': bool(lo > 0 or hi < 0),
                    'climatologie_meilleur_seuil_f1': r3(f1_op),
                    'climatologie_meilleur_seuil': g_opt,
                    'ecart_f1_rf_moins_climatologie_meilleur_seuil': r3(f1_rf - f1_op),
                    'ecart_meilleur_seuil_ic95_bas': r3(lo_op),
                    'ecart_meilleur_seuil_ic95_haut': r3(hi_op),
                    'ecart_meilleur_seuil_significatif_95': bool(lo_op > 0 or hi_op < 0),
                    'regression_logistique_9_variables_f1': r3(f1_lr),
                    'ecart_f1_rf_moins_regression_logistique': r3(f1_rf - f1_lr),
                    'premier_jour_favorable_annee_median_2015_2025': (
                        date_jour(med_an) if med_an == med_an else None
                    ),
                    'premier_jour_favorable_annee_median_jour': r3(med_an, 1),
                    'annees_sans_jour_favorable_2015_2025': sans_an,
                    'premier_jour_favorable_saison_median_2015_2025': (
                        date_jour(med_sa) if med_sa == med_sa else None
                    ),
                    'premier_jour_favorable_saison_median_jour': r3(med_sa, 1),
                    'annees_sans_jour_favorable_en_saison_2015_2025': sans_sa,
                }
            )
            print(
                f'{v} {c} pluie {pl:g} mm, poche {sec} j : F1 RF {f1_rf:.3f}, '
                f'climatologie {f1_cl:.3f}, part test {100 * y.mean():.1f} %'
            )
    ref = [l for l in lignes if l['ville'] == v and l['culture'] == c and l['variante'] == 'regle'][
        0
    ]
    assert ref['rf_f1'] == F1_MEMOIRE[(v, c)], (
        f'F1 de référence non retrouvé : {v} {c} {ref["rf_f1"]}'
    )

t = pd.DataFrame(lignes)
t.to_csv(SORTIE, index=False)
print(f'\nEnregistré : {SORTIE.relative_to(ROOT)} ({len(t)} lignes)')

"""Résultats complémentaires du mémoire : chiffres cités que les notebooks n'impriment pas.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script relit les données et les modèles produits par les notebooks 01 à 04 et par
seuil_decision.py, puis recalcule les indicateurs que le mémoire cite sans qu'aucun notebook
ne les affiche. Chaque bloc suit la méthode décrite dans la section indiquée.

Blocs calculés :
- classifieur sur le test 2015-2025 au seuil de 0,5 : prévalence, modèle nul, exactitude,
  précision, rappel, F1, MCC, PR-AUC, ROC-AUC, matrice de confusion, FPR, FDR, FNR, épisodes
  de jours favorables, intervalle de confiance à 95 % du F1 par bootstrap sur les années
  (500 tirages, graine 0) (2.8.2, 3.3.1, 3.3.2, Tableaux 11, 12 et 15) ;
- références : climatologie lissée sur 15 jours (seuil 0,3), climatologie non lissée (seuil 0,3
  et meilleur seuil au pas de 0,01), régressions logistiques pondérées ou non, persistance, et
  écarts du RF à chaque référence avec leur intervalle par bootstrap apparié sur les années
  (2 000 tirages, graine 0) (3.3.1, Tableau 13) ;
- contrôles d'ablation (Tableau 14), performances année par année (Tableau 17), importance MDI
  et par permutation (10 répétitions) du maïs et du riz, classement par permutation année par
  année (3.3.3, 4.1) ;
- modèle réduit de l'hypothèse H1 et intervalle de son écart à la climatologie (4.1.2) ;
- mode dégradé du bulletin : température du sol remplacée par sa médiane mensuelle 1980-2014
  (3.3.4, Tableau 18) ;
- validation croisée temporelle avec et sans intervalle de 30 jours, et contrôle d'embargo de
  30 jours à la coupure 2014/2015 (2.8.1, Annexe C) ;
- variantes de la cible : règle réduite à la pluie et à l'humidité, seuils d'humidité de 0,21 et
  0,25, cumul sur 5 jours pour le riz, base de 8 °C des degrés-jours du maïs, délai jusqu'au jour
  favorable suivant, plages de valeurs (2.4.1, 2.7.4, 2.8.2, 2.9) ;
- climat observé : tendances annuelles, variations mensuelles 1980-2009 contre 2010-2025 avec
  tests de Mann-Whitney et correction de Holm par site, jours de stress hydrique, corrélations
  entre pluie et humidité du sol, autocorrélations (1.1, 2.1.1, 3.1, 3.2.1) ;
- début de saison des pluies : moyennes, décalages, tests de Mann-Whitney et de Welch,
  intervalle bootstrap, variantes de définition (2.6.2, 4.2.2, Annexe D) ;
- fin de saison des pluies (réserve de 70 mm, Kouassi et al., 2020) et contrôle des saisons de
  semis admissibles par la durée du cycle (4.2.2) ;
- calendrier dérivé du modèle : réussites, faux départs, semis sans déclenchement par stratégie,
  tests binomiaux appariés, fenêtres médianes et P25-P75, contrôle sur 1980-2014 (4.2) ;
- bulletin de prévision : jours favorables aux deux seuils et comparaison des variables prévues
  aux mêmes jours de 1980-2014 (2.7.2, 3.3.4) ;
- seuils de décision : reprise des sorties de seuil_decision.py et plages citées (3.3.2,
  Tableau 16) ;
- projections 2026-2030 : reprise des fichiers du notebook 09 (parts de jours prédits favorables,
  écarts des modèles CMIP6, contrôle de l'imputation, sensibilité à la pluie) et plages citées
  (2.10, 4.3) ;
- comparaison de la série homogène à l'ancienne série « best match », si le fichier
  data/raw/data_serie_best_match.csv est présent (2.2.1).

Section du mémoire : chapitres 3 et 4, Annexes C, D et G (section indiquée pour chaque bloc).
Entrées : data/raw/data_era5_complet.csv, data/raw/data_serie_best_match.csv (notebook 01),
          data/processed/data_features.csv, data/processed/data_debuts_saison.csv (notebook 02),
          models/rf_*.pkl (notebook 04), data/outputs/results/bulletin_*.csv (notebook 07),
          data/outputs/results/calendrier_derive_2015_2025.csv (notebook 08), fichiers de
          projections du notebook 09 et data/outputs/results/seuil_decision_1980_2014.csv.
Sorties : data/outputs/results/resultats_complementaires.json (tous les blocs, clés
          explicites) et data/outputs/results/resultats_complementaires_<bloc>.csv (un
          tableau lisible par bloc).
Exécution, depuis la racine du dépôt :
    python code/complements/resultats_complementaires.py [--racine DOSSIER] [--sortie DOSSIER]
L'option --racine applique le même calcul à une autre copie du dépôt ; l'option --sortie
choisit le dossier des résultats (par défaut data/outputs/results de la racine).
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')
# avertissements des processus de calcul parallèle
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
sys.stdout.reconfigure(line_buffering=True)  # suivi de l'avancement, même vers un fichier

# ---------------------------------------------------------------------------------------------
# Paramètres communs (identiques à ceux des notebooks 02, 04 et 08)
# ---------------------------------------------------------------------------------------------
FEATURES = [
    'temperature_2m',
    'precipitation',
    'soil_temperature_0_to_7cm',
    'et0_fao_evapotranspiration',
    'gradient_air_sol',
    'djc_mais',
    'djc_riz',
    'mois',
    'jour_annee',
]
VILLES = ['Bouaké', 'Korhogo']
CULTURES = ['mais', 'riz']
SERIES = [(v, c) for v in VILLES for c in CULTURES]
ANNEE_COUPURE = 2014  # apprentissage 1980-2014, test 2015-2025
# Règle de la cible (2.7.4) : cumul de pluie sur 3 jours, humidité du sol, poche sèche maximale
REGLE = {'mais': (20.0, 0.20, 7), 'riz': (25.0, 0.22, 5)}
SEUIL_STRESS = 0.15  # point de flétrissement (2.9)
# Saisons de semis admissibles (4.2.2) et périodes traditionnelles (2.2.2), comme au notebook 08
SAISON = {
    ('Bouaké', 'mais'): ((3, 1), (5, 31)),
    ('Bouaké', 'riz'): ((6, 1), (7, 5)),
    ('Korhogo', 'mais'): ((5, 21), (7, 9)),
    ('Korhogo', 'riz'): ((6, 1), (7, 4)),
}
TRAD = {
    ('Bouaké', 'mais'): [3, 4],
    ('Korhogo', 'mais'): [6, 7],
    ('Bouaké', 'riz'): [6],
    ('Korhogo', 'riz'): [6],
}
PLUIE_PAYSANNE, JOURS_PAYSANNE = 10.0, 2  # Marteau et al. (2011)
MOIS_FR = [
    'janvier',
    'février',
    'mars',
    'avril',
    'mai',
    'juin',
    'juillet',
    'août',
    'septembre',
    'octobre',
    'novembre',
    'décembre',
]


# ---------------------------------------------------------------------------------------------
# Fonctions utilitaires
# ---------------------------------------------------------------------------------------------
def r3(x, n=3):
    """Arrondi pour l'affichage et l'export ; None si la valeur manque."""
    if x is None:
        return None
    if isinstance(x, (float, np.floating)) and np.isnan(x):
        return None
    return round(float(x), n)


def en_json(obj):
    """Convertit récursivement les types numpy et pandas en types JSON."""
    if isinstance(obj, dict):
        return {str(k): en_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [en_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime('%Y-%m-%d')
    return obj


def date_jour(doy):
    """Jour de l'année (année non bissextile) écrit en date française, par exemple « 9 mars »."""
    t = pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=int(round(doy)) - 1)
    return f'{t.day} {MOIS_FR[t.month - 1]}'


def doy_2001(ts):
    """Jour de l'année ramené à une année non bissextile (comparaison entre années)."""
    jour = 28 if (ts.month == 2 and ts.day == 29) else ts.day  # 29 février ramené au 28
    return pd.Timestamp(2001, ts.month, jour).dayofyear


def mann_kendall_p(y):
    """p-value bilatérale du test de Mann-Kendall (tau de Kendall contre le temps)."""
    return stats.kendalltau(np.arange(len(y)), y)[1]


def scores(y, yp):
    """Indicateurs d'une prédiction binaire."""
    return {
        'exactitude': accuracy_score(y, yp),
        'precision': precision_score(y, yp, zero_division=0),
        'rappel': recall_score(y, yp, zero_division=0),
        'f1': f1_score(y, yp, zero_division=0),
        'mcc': matthews_corrcoef(y, yp),
    }


def episodes(y):
    """Nombre d'épisodes (suites de jours consécutifs égaux à 1) d'un vecteur binaire."""
    y = np.asarray(y).astype(int)
    return int(((y == 1) & (np.r_[0, y[:-1]] == 0)).sum())


def poche_seche(precip, i, max_seq, horizon=30):
    """Vrai si plus de max_seq jours consécutifs à moins de 1 mm suivent le jour i sur 30 jours."""
    seq = 0
    for j in range(i + 1, min(i + horizon, len(precip) - 1) + 1):
        if precip[j] < 1.0:
            seq += 1
            if seq > max_seq:
                return True
        else:
            seq = 0
    return False


def construire_cible(dv, seuil_pluie, seuil_sol, max_sec, fenetre=3):
    """Cible binaire du notebook 02, avec des seuils et une fenêtre de cumul paramétrables."""
    precip = dv['precipitation'].values
    cumul = dv['precipitation'].rolling(fenetre, min_periods=fenetre).sum().fillna(0).values
    sol = dv['soil_moisture_0_to_7cm'].values
    cible = np.zeros(len(dv), dtype=int)
    for i in range(len(dv)):
        if cumul[i] < seuil_pluie or sol[i] < seuil_sol:
            continue
        if not poche_seche(precip, i, max_sec):
            cible[i] = 1
    return cible


def rf_meme_reglage(rf):
    """Forêt aléatoire aux hyperparamètres du modèle enregistré (graine 42, classes pondérées)."""
    p = rf.get_params()
    return RandomForestClassifier(
        n_estimators=p['n_estimators'],
        max_depth=p['max_depth'],
        min_samples_split=p['min_samples_split'],
        min_samples_leaf=p['min_samples_leaf'],
        max_features=p['max_features'],
        random_state=42,
        n_jobs=-1,
        class_weight='balanced',
    )


def climatologie(train, test, cible, lissage=True):
    """Fréquence de la cible par jour de l'année sur 1980-2014, lissée ou non sur 15 jours."""
    freq = train.groupby('jour_annee')[cible].mean().reindex(range(1, 367)).interpolate()
    if lissage:
        bord = np.concatenate([freq.values[-7:], freq.values, freq.values[:7]])
        valeurs = pd.Series(bord).rolling(15, center=True).mean().values[7:-7]
    else:
        valeurs = freq.values
    return test['jour_annee'].map(dict(zip(range(1, 367), valeurs))).values


def ic_percentile(x):
    return [r3(np.percentile(x, 2.5)), r3(np.percentile(x, 97.5))]


# ---------------------------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('--racine', type=Path, default=Path(__file__).resolve().parents[2])
parser.add_argument('--sortie', type=Path, default=None)
args = parser.parse_args()
ROOT = args.racine.resolve()
SORTIE = (args.sortie or ROOT / 'data/outputs/results').resolve()
SORTIE.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / 'data/processed/data_features.csv', parse_dates=['date'])
df = df.sort_values(['ville', 'date']).reset_index(drop=True)
brut = pd.read_csv(ROOT / 'data/raw/data_era5_complet.csv', parse_dates=['date'])
brut = brut.sort_values(['ville', 'date']).reset_index(drop=True)
brut['annee'], brut['mois'], brut['doy'] = (
    brut.date.dt.year,
    brut.date.dt.month,
    brut.date.dt.dayofyear,
)
debuts = pd.read_csv(ROOT / 'data/processed/data_debuts_saison.csv', parse_dates=['debut_saison'])
modeles = {(v, c): joblib.load(ROOT / f'models/rf_{v.lower()}_{c}.pkl') for v, c in SERIES}
seuils_csv = pd.read_csv(ROOT / 'data/outputs/results/seuil_decision_1980_2014.csv')
SEUIL_F05 = {
    (r.ville, r.culture): float(r.seuil)
    for r in seuils_csv.itertuples()
    if r.critere.startswith('max F0')
}

R = {
    'source': {
        # Chemin relatif au dépôt : aucun chemin local n'est écrit dans le fichier de résultats
        'racine': os.path.relpath(ROOT, Path(__file__).resolve().parents[2]),
        'donnees': 'data/processed/data_features.csv',
        'modeles': 'models/rf_*.pkl',
        'seuils_F05': SEUIL_F05,
    }
}
TABLES = {}
print(f'Racine : {ROOT}')

# Découpage de chaque série, comme preparer_donnees du notebook 04
D = {}
for v, c in SERIES:
    cible = f'cible_{c}'
    d = df[df.ville == v].dropna(subset=FEATURES + [cible]).copy()
    tr, te = d[d.annee <= ANNEE_COUPURE], d[d.annee > ANNEE_COUPURE]
    rf = modeles[(v, c)]
    D[(v, c)] = {
        'd': d,
        'tr': tr,
        'te': te,
        'cible': cible,
        'y': te[cible].values.astype(int),
        'yp': rf.predict(te[FEATURES].values),
        'proba': rf.predict_proba(te[FEATURES].values)[:, 1],
    }

# ---------------------------------------------------------------------------------------------
# 1. Classifieur sur le test 2015-2025, seuil 0,5 (2.8.2, 3.3.1, 3.3.2)
# ---------------------------------------------------------------------------------------------
print('1. Classifieur sur le test')
lignes, bruts = [], []
rng_ic = np.random.default_rng(0)  # bootstrap du F1 : 500 tirages, graine 0
for v, c in SERIES:
    s = D[(v, c)]
    y, yp, proba, te = s['y'], s['yp'], s['proba'], s['te']
    vn, fp, fn, vp = confusion_matrix(y, yp).ravel()
    prev = y.mean()
    annees = te.annee.values
    idx_annee = {a: np.where(annees == a)[0] for a in np.unique(annees)}
    f1_boot = []
    for _ in range(500):
        tirage = rng_ic.choice(list(idx_annee), len(idx_annee), replace=True)
        i = np.concatenate([idx_annee[a] for a in tirage])
        f1_boot.append(f1_score(y[i], yp[i], zero_division=0))
    ytr = s['tr'][s['cible']].values
    sc = scores(y, yp)
    bruts.append({**sc, 'pr_auc': average_precision_score(y, proba)})
    lignes.append(
        {
            'ville': v,
            'culture': c,
            'n_jours_apprentissage': len(ytr),
            'n_jours_test': len(y),
            'part_apprentissage_pct': r3(100 * len(ytr) / (len(ytr) + len(y)), 1),
            'prevalence_pct': r3(100 * prev, 1),
            'exactitude_modele_nul_pct': r3(100 * (1 - prev), 1),
            'exactitude_rf_pct': r3(100 * sc['exactitude'], 1),
            'gain_exactitude_points': r3(100 * (sc['exactitude'] - (1 - prev)), 1),
            'gain_exactitude_points_valeurs_arrondies': r3(
                round(100 * sc['exactitude'], 1) - round(100 * (1 - prev), 1), 1
            ),
            'precision': r3(sc['precision']),
            'rappel': r3(sc['rappel']),
            'f1': r3(sc['f1']),
            'mcc': r3(sc['mcc']),
            'pr_auc': r3(average_precision_score(y, proba)),
            'pr_auc_sur_prevalence': r3(average_precision_score(y, proba) / prev, 1),
            'roc_auc': r3(roc_auc_score(y, proba)),
            'ic95_f1_bas': r3(np.percentile(f1_boot, 2.5)),
            'ic95_f1_haut': r3(np.percentile(f1_boot, 97.5)),
            'vrais_negatifs': int(vn),
            'faux_positifs': int(fp),
            'faux_negatifs': int(fn),
            'vrais_positifs': int(vp),
            'fpr_pct': r3(100 * fp / (fp + vn), 1),
            'fdr_pct': r3(100 * fp / (fp + vp), 1),
            'fnr_pct': r3(100 * fn / (fn + vp), 1),
            'jours_favorables_test': int(y.sum()),
            'episodes_test': episodes(y),
            'duree_moyenne_episode_test_j': r3(y.sum() / episodes(y), 1),
            'jours_favorables_apprentissage': int(ytr.sum()),
            'episodes_apprentissage': episodes(ytr),
        }
    )
t_clf = pd.DataFrame(lignes)
TABLES['classifieur_test'] = t_clf
tot_j, tot_e = t_clf.jours_favorables_test.sum(), t_clf.episodes_test.sum()
R['classifieur_test'] = {
    'methode': 'modèles enregistrés, test 2015-2025, seuil 0,5 (predict) ; IC du F1 : bootstrap '
    'sur les 11 années de test, 500 tirages avec remise, graine 0',
    'par_serie': t_clf.to_dict(orient='records'),
    'moyennes_4_series': {k: r3(np.mean([b[k] for b in bruts])) for k in ('f1', 'mcc', 'pr_auc')},
    'plages': {
        k: [r3(t_clf[k].min()), r3(t_clf[k].max())]
        for k in [
            'prevalence_pct',
            'precision',
            'rappel',
            'f1',
            'mcc',
            'pr_auc',
            'roc_auc',
            'pr_auc_sur_prevalence',
            'ic95_f1_bas',
            'ic95_f1_haut',
            'fdr_pct',
            'fpr_pct',
            'fnr_pct',
            'duree_moyenne_episode_test_j',
        ]
    },
    'duree_moyenne_episode_toutes_series_j': r3(tot_j / tot_e, 1),
}

# ---------------------------------------------------------------------------------------------
# 2. Contrôles d'ablation (Tableau 14) ; le modèle sans pluie ni date est le modèle réduit de H1
# ---------------------------------------------------------------------------------------------
print('2. Ablations')
VARIANTES = {
    'sans_pluie_du_jour': [f for f in FEATURES if f != 'precipitation'],
    'sans_date': [f for f in FEATURES if f not in ('mois', 'jour_annee')],
    'sans_pluie_ni_date': [f for f in FEATURES if f not in ('precipitation', 'mois', 'jour_annee')],
    'date_seule': ['mois', 'jour_annee'],
    'pluie_du_jour_seule': ['precipitation'],
    'variables_de_la_cible': ['rain_roll_3', 'soil_moisture_0_to_7cm'],
}
lignes = []
for v, c in SERIES:
    s = D[(v, c)]
    y = s['y']
    lignes.append(
        {
            'ville': v,
            'culture': c,
            'modele': 'complet',
            'f1': r3(f1_score(y, s['yp'])),
            'mcc': r3(matthews_corrcoef(y, s['yp'])),
        }
    )
    for nom, var in VARIANTES.items():
        m = rf_meme_reglage(modeles[(v, c)]).fit(s['tr'][var].values, s['tr'][s['cible']].values)
        yp = m.predict(s['te'][var].values)
        s[f'yp_{nom}'] = yp
        lignes.append(
            {
                'ville': v,
                'culture': c,
                'modele': nom,
                'f1': r3(f1_score(y, yp)),
                'mcc': r3(matthews_corrcoef(y, yp)),
            }
        )
t_abl = pd.DataFrame(lignes)
TABLES['ablations'] = t_abl
pivot = t_abl.pivot_table(index='modele', columns=['ville', 'culture'], values='f1')
perte_pluie = pivot.loc['complet'] - pivot.loc['sans_pluie_du_jour']
R['ablations'] = {
    'methode': 'réentraînement sur 1980-2014 avec les hyperparamètres du modèle enregistré, '
    'graine 42, classes pondérées ; F1 et MCC sur 2015-2025',
    'par_serie': t_abl.to_dict(orient='records'),
    'perte_f1_sans_pluie_du_jour': [r3(perte_pluie.min()), r3(perte_pluie.max())],
    'f1_sans_pluie_ni_date_plage': [
        r3(pivot.loc['sans_pluie_ni_date'].min()),
        r3(pivot.loc['sans_pluie_ni_date'].max()),
    ],
}

# ---------------------------------------------------------------------------------------------
# 3. Références et écarts par bootstrap apparié (3.3.1, Tableau 13 ; 4.1.2 pour H1)
# ---------------------------------------------------------------------------------------------
print('3. Références')
lignes, lignes_boot, grille = [], [], np.round(np.arange(0.01, 1.00, 0.01), 2)
rng_app = np.random.default_rng(0)  # bootstrap apparié : 2 000 tirages, graine 0
for v, c in SERIES:
    s = D[(v, c)]
    tr, te, cible, y = s['tr'], s['te'], s['cible'], s['y']
    ytr = tr[cible].values
    pred = {'rf': s['yp'], 'rf_reduit_h1': s['yp_sans_pluie_ni_date']}
    pred['climatologie_lissee_0.3'] = (climatologie(tr, te, cible) >= 0.3).astype(int)
    brute = climatologie(tr, te, cible, lissage=False)
    pred['climatologie_non_lissee_0.3'] = (brute >= 0.3).astype(int)
    f1_grille = [f1_score(y, (brute >= g).astype(int), zero_division=0) for g in grille]
    g_opt = grille[int(np.argmax(f1_grille))]
    pred['climatologie_non_lissee_seuil_optimal'] = (brute >= g_opt).astype(int)
    for nom, var, poids in [
        ('regression_logistique_9_variables', FEATURES, 'balanced'),
        ('regression_logistique_9_variables_non_ponderee', FEATURES, None),
        ('regression_logistique_pluie_seule', ['precipitation'], 'balanced'),
        ('regression_logistique_pluie_seule_non_ponderee', ['precipitation'], None),
    ]:
        lr = LogisticRegression(max_iter=1000, random_state=42, class_weight=poids)
        pred[nom] = lr.fit(tr[var].values, ytr).predict(te[var].values)
    pred['persistance'] = te[cible].shift(1).fillna(0).astype(int).values
    for nom, yp in pred.items():
        sc = scores(y, yp)
        lignes.append(
            {
                'ville': v,
                'culture': c,
                'modele': nom,
                'seuil': (g_opt if nom.endswith('optimal') else None),
                **{k: r3(val) for k, val in sc.items()},
                'exactitude_pct': r3(100 * sc['exactitude'], 1),
            }
        )
    # Bootstrap apparié sur les années : mêmes années tirées pour les deux modèles comparés
    annees = te.annee.values
    idx_annee = {a: np.where(annees == a)[0] for a in np.unique(annees)}
    paires = {
        'rf_moins_climatologie': ('rf', 'climatologie_lissee_0.3'),
        'rf_moins_regression_9_variables': ('rf', 'regression_logistique_9_variables'),
        'rf_moins_regression_pluie_seule': ('rf', 'regression_logistique_pluie_seule'),
        'reduit_moins_climatologie': ('rf_reduit_h1', 'climatologie_lissee_0.3'),
        'reduit_moins_regression_9_variables': (
            'rf_reduit_h1',
            'regression_logistique_9_variables',
        ),
        'reduit_moins_regression_pluie_seule': (
            'rf_reduit_h1',
            'regression_logistique_pluie_seule',
        ),
    }
    ecarts = {k: [] for k in paires}
    for _ in range(2000):
        tirage = rng_app.choice(list(idx_annee), len(idx_annee))
        i = np.concatenate([idx_annee[a] for a in tirage])
        f = {
            m: f1_score(y[i], pred[m][i], zero_division=0)
            for m in {x for p in paires.values() for x in p}
        }
        for k, (a, b) in paires.items():
            ecarts[k].append(f[a] - f[b])
    for k, (a, b) in paires.items():
        lo, hi = np.percentile(ecarts[k], [2.5, 97.5])
        lignes_boot.append(
            {
                'ville': v,
                'culture': c,
                'ecart': k,
                'valeur_f1': r3(f1_score(y, pred[a]) - f1_score(y, pred[b])),
                'ecart_des_f1_arrondis': r3(
                    round(f1_score(y, pred[a]), 3) - round(f1_score(y, pred[b]), 3)
                ),
                'ic95_bas': r3(lo),
                'ic95_haut': r3(hi),
                'significatif_95': bool(lo > 0 or hi < 0),
            }
        )
t_ref = pd.DataFrame(lignes)
t_boot = pd.DataFrame(lignes_boot)
TABLES['references'] = t_ref
TABLES['ecarts_bootstrap'] = t_boot
f1p = t_ref.pivot_table(index='modele', columns=['ville', 'culture'], values='f1')
rf_contre = t_boot[t_boot.ecart.str.startswith('rf_moins')]
R['references'] = {
    'methode': "climatologie : fréquence de la cible par jour de l'année sur 1980-2014, lissée sur "
    '15 jours (fenêtre centrée, circulaire), jour favorable si elle atteint 0,3 ; version '
    'non lissée au seuil de 0,3 et au meilleur seuil choisi sur le test (grille 0,01 à '
    '0,99, pas de 0,01) ; régressions logistiques max_iter=1000, graine 42, classes '
    'pondérées ou non ; persistance : cible de la veille ; bootstrap apparié sur les 11 '
    'années de test, 2 000 tirages, graine 0',
    'par_serie': t_ref.to_dict(orient='records'),
    'ecarts_bootstrap': t_boot.to_dict(orient='records'),
    'synthese': {
        'f1_climatologie_lissee_plage': [
            r3(f1p.loc['climatologie_lissee_0.3'].min()),
            r3(f1p.loc['climatologie_lissee_0.3'].max()),
        ],
        'f1_climatologie_non_lissee_seuil_optimal_plage': [
            r3(f1p.loc['climatologie_non_lissee_seuil_optimal'].min()),
            r3(f1p.loc['climatologie_non_lissee_seuil_optimal'].max()),
        ],
        'f1_persistance_plage': [
            r3(f1p.loc['persistance'].min()),
            r3(f1p.loc['persistance'].max()),
        ],
        'ecarts_rf_significatifs': f'{int(rf_contre.significatif_95.sum())} sur {len(rf_contre)}',
        'borne_inferieure_ecarts_rf_plage': [
            r3(rf_contre.ic95_bas.min()),
            r3(rf_contre.ic95_bas.max()),
        ],
        'avance_rf_sur_regression_9_variables_plage': [
            r3(t_boot[t_boot.ecart == 'rf_moins_regression_9_variables'].valeur_f1.min()),
            r3(t_boot[t_boot.ecart == 'rf_moins_regression_9_variables'].valeur_f1.max()),
        ],
        'avance_rf_sur_regression_pluie_seule_plage': [
            r3(t_boot[t_boot.ecart == 'rf_moins_regression_pluie_seule'].valeur_f1.min()),
            r3(t_boot[t_boot.ecart == 'rf_moins_regression_pluie_seule'].valeur_f1.max()),
        ],
    },
}
h1 = t_boot[t_boot.ecart == 'reduit_moins_climatologie']
h1_autres = t_boot[
    t_boot.ecart.isin(
        ['reduit_moins_regression_9_variables', 'reduit_moins_regression_pluie_seule']
    )
]
R['hypothese_h1'] = {
    'methode': "modèle réduit : RF sans pluie du jour, mois ni jour de l'année (mêmes réglages) ; "
    'écart de F1 à la climatologie lissée, bootstrap apparié (bloc références)',
    'par_serie': [
        {
            'ville': v,
            'culture': c,
            'f1_reduit': r3(f1p.loc['rf_reduit_h1'][(v, c)]),
            'f1_climatologie': r3(f1p.loc['climatologie_lissee_0.3'][(v, c)]),
            'f1_regression_9_variables': r3(f1p.loc['regression_logistique_9_variables'][(v, c)]),
            'f1_regression_pluie_seule': r3(f1p.loc['regression_logistique_pluie_seule'][(v, c)]),
            **{
                k: val
                for k, val in h1[(h1.ville == v) & (h1.culture == c)]
                .iloc[0][['valeur_f1', 'ic95_bas', 'ic95_haut', 'significatif_95']]
                .items()
            },
        }
        for v, c in SERIES
    ],
    'series_au_dessus_de_la_climatologie': int(
        (f1p.loc['rf_reduit_h1'] > f1p.loc['climatologie_lissee_0.3']).sum()
    ),
    'ecarts_significatifs': int(h1.significatif_95.sum()),
    'ecart_reduit_moins_climatologie_plage': [r3(h1.valeur_f1.min()), r3(h1.valeur_f1.max())],
    'series_au_dessus_de_la_regression_9_variables': int(
        (f1p.loc['rf_reduit_h1'] > f1p.loc['regression_logistique_9_variables']).sum()
    ),
    'series_au_dessus_de_la_regression_pluie_seule': int(
        (f1p.loc['rf_reduit_h1'] > f1p.loc['regression_logistique_pluie_seule']).sum()
    ),
    'ecarts_aux_regressions_logistiques': h1_autres.to_dict(orient='records'),
}

# ---------------------------------------------------------------------------------------------
# 4. Performances année par année (Tableau 17) et contexte pluviométrique des années de test
# ---------------------------------------------------------------------------------------------
print('4. Année par année')
lignes, resume = [], []
cumul_annuel = brut.groupby(['ville', 'annee']).precipitation.sum()
for v, c in SERIES:
    s = D[(v, c)]
    t = s['te'][['annee']].copy()
    t['y'], t['yp'] = s['y'], s['yp']
    for a, g in t.groupby('annee'):
        moy = cumul_annuel[v].mean()
        lignes.append(
            {
                'ville': v,
                'culture': c,
                'annee': a,
                'exactitude': r3(accuracy_score(g.y, g.yp)),
                'exactitude_modele_nul': r3(1 - g.y.mean()),
                'f1': r3(f1_score(g.y, g.yp, zero_division=0)),
                'jours_favorables': int(g.y.sum()),
                'ecart_pluie_annuelle_a_la_moyenne_1980_2025_pct': r3(
                    100 * (cumul_annuel[v][a] / moy - 1), 1
                ),
            }
        )
t_an = pd.DataFrame(lignes)
for (v, c), g in t_an.groupby(['ville', 'culture'], sort=False):
    ga, gf = g.set_index('annee').exactitude, g.set_index('annee').f1
    resume.append(
        {
            'ville': v,
            'culture': c,
            'exactitude_moyenne': r3(ga.mean()),
            'exactitude_min': r3(ga.min()),
            'annee_exactitude_min': int(ga.idxmin()),
            'exactitude_max': r3(ga.max()),
            'annee_exactitude_max': int(ga.idxmax()),
            'amplitude_exactitude_points': r3(100 * (ga.max() - ga.min()), 1),
            'f1_moyen': r3(gf.mean()),
            'f1_min': r3(gf.min()),
            'annee_f1_min': int(gf.idxmin()),
            'jours_favorables_annee_f1_min': int(
                g.set_index('annee').jours_favorables[gf.idxmin()]
            ),
            'f1_max': r3(gf.max()),
            'annee_f1_max': int(gf.idxmax()),
        }
    )
t_res_an = pd.DataFrame(resume)
TABLES['annee_par_annee'] = t_an
TABLES['annee_par_annee_resume'] = t_res_an
R['annee_par_annee'] = {
    'methode': 'prédictions du modèle enregistré au seuil de 0,5, regroupées par année',
    'resume': t_res_an.to_dict(orient='records'),
    'detail': t_an.to_dict(orient='records'),
    'f1_annuel_plage': [r3(t_an.f1.min()), r3(t_an.f1.max())],
}

# ---------------------------------------------------------------------------------------------
# 5. Importance des variables : MDI et permutation sur le test, puis par année (3.3.3, 4.1)
# ---------------------------------------------------------------------------------------------
print('5. Importance des variables')
lignes, lignes_an = [], []
for v, c in SERIES:
    s, rf = D[(v, c)], modeles[(v, c)]
    X, y = s['te'][FEATURES].values, s['y']
    perm = permutation_importance(rf, X, y, scoring='f1', n_repeats=10, random_state=0)
    for k, f in enumerate(FEATURES):
        lignes.append(
            {
                'ville': v,
                'culture': c,
                'variable': f,
                'mdi_pct': r3(100 * rf.feature_importances_[k], 1),
                'permutation_baisse_f1': r3(perm.importances_mean[k]),
                'permutation_ecart_type': r3(perm.importances_std[k]),
            }
        )
    annees = s['te'].annee.values
    for a in np.unique(annees):
        m = annees == a
        pa = permutation_importance(rf, X[m], y[m], scoring='f1', n_repeats=10, random_state=0)
        ordre = np.argsort(-pa.importances_mean)
        lignes_an.append(
            {
                'ville': v,
                'culture': c,
                'annee': int(a),
                'premiere': FEATURES[ordre[0]],
                'deuxieme': FEATURES[ordre[1]],
                'troisieme': FEATURES[ordre[2]],
                **{f'perm_{f}': r3(pa.importances_mean[k]) for k, f in enumerate(FEATURES)},
            }
        )
t_imp = pd.DataFrame(lignes)
t_imp_an = pd.DataFrame(lignes_an)
TABLES['importance'] = t_imp
TABLES['importance_par_annee'] = t_imp_an
stab = []
for (v, c), g in t_imp_an.groupby(['ville', 'culture'], sort=False):
    tete = g.premiere.value_counts()
    top3 = pd.concat([g.premiere, g.deuxieme, g.troisieme]).value_counts()
    stab.append(
        {
            'ville': v,
            'culture': c,
            'annees': len(g),
            'variable_en_tete_nb_annees': tete.to_dict(),
            'annees_ou_la_pluie_n_est_pas_en_tete': g[g.premiere != 'precipitation'].annee.tolist(),
            'presence_dans_les_3_premieres_nb_annees': top3.to_dict(),
        }
    )
R['importance'] = {
    'methode': 'MDI : feature_importances_ du modèle enregistré ; permutation : baisse du F1 sur '
    '2015-2025, 10 répétitions, graine 0 ; même calcul sur chaque année de test',
    'par_serie': t_imp.to_dict(orient='records'),
    'classement_par_annee': stab,
    'permutation_degres_jours_et_mois_plage': [
        r3(
            t_imp[
                t_imp.variable.isin(['djc_mais', 'djc_riz', 'mois']) & (t_imp.culture == 'mais')
            ].permutation_baisse_f1.min()
        ),
        r3(
            t_imp[
                t_imp.variable.isin(['djc_mais', 'djc_riz', 'mois']) & (t_imp.culture == 'mais')
            ].permutation_baisse_f1.max()
        ),
    ],
}

# ---------------------------------------------------------------------------------------------
# 6. Mode dégradé du bulletin (3.3.4, Tableau 18)
# ---------------------------------------------------------------------------------------------
print('6. Mode dégradé')
lignes = []
for v, c in SERIES:
    s = D[(v, c)]
    mediane = (
        s['d'][s['d'].annee <= ANNEE_COUPURE].groupby('mois').soil_temperature_0_to_7cm.median()
    )
    te2 = s['te'].copy()
    te2['soil_temperature_0_to_7cm'] = te2.mois.map(mediane)
    te2['gradient_air_sol'] = te2.temperature_2m - te2.soil_temperature_0_to_7cm
    yp = modeles[(v, c)].predict(te2[FEATURES].values)
    ref, deg = scores(s['y'], s['yp']), scores(s['y'], yp)
    lignes.append(
        {
            'ville': v,
            'culture': c,
            'f1_reference': r3(ref['f1']),
            'f1_degrade': r3(deg['f1']),
            'perte_f1': r3(deg['f1'] - ref['f1']),
            'mcc_reference': r3(ref['mcc']),
            'mcc_degrade': r3(deg['mcc']),
            'precision_degradee': r3(deg['precision']),
            'rappel_degrade': r3(deg['rappel']),
        }
    )
t_deg = pd.DataFrame(lignes)
TABLES['mode_degrade'] = t_deg
R['mode_degrade'] = {
    'methode': 'température du sol du test remplacée par sa médiane mensuelle '
    '1980-2014, gradient air-sol recalculé, modèle enregistré, seuil 0,5',
    'par_serie': t_deg.to_dict(orient='records'),
}

# ---------------------------------------------------------------------------------------------
# 7. Validation croisée temporelle et contrôle d'embargo (2.8.1, Annexe C)
# ---------------------------------------------------------------------------------------------
print('7. Validation croisée et embargo')
lignes, resume = [], []
for v, c in SERIES:
    s, rf = D[(v, c)], modeles[(v, c)]
    X, Y = s['tr'][FEATURES].values, s['tr'][s['cible']].values
    moy = {}
    for gap in (0, 30):
        f1s = []
        for pli, (i_a, i_v) in enumerate(TimeSeriesSplit(n_splits=5, gap=gap).split(X), 1):
            yp = clone(rf).fit(X[i_a], Y[i_a]).predict(X[i_v])
            sc = scores(Y[i_v], yp)
            f1s.append(sc['f1'])
            lignes.append(
                {
                    'ville': v,
                    'culture': c,
                    'intervalle_jours': gap,
                    'partition': pli,
                    **{k: r3(val) for k, val in sc.items()},
                    'exactitude_modele_nul': r3(1 - Y[i_v].mean()),
                }
            )
        g = pd.DataFrame(
            [
                l
                for l in lignes
                if l['ville'] == v and l['culture'] == c and l['intervalle_jours'] == gap
            ]
        )
        moy[gap] = g
    # Embargo à la coupure : 30 derniers jours d'apprentissage retirés
    tr_e = s['tr'].iloc[:-30]
    m_e = clone(rf).fit(tr_e[FEATURES].values, tr_e[s['cible']].values)
    yp_e = m_e.predict(s['te'][FEATURES].values)
    garde = np.arange(len(s['y'])) >= 30  # 30 premiers jours de test retirés
    g0, g30 = moy[0], moy[30]
    resume.append(
        {
            'ville': v,
            'culture': c,
            'f1_moyen_sans_intervalle': r3(g0.f1.mean()),
            'f1_ecart_type_sans_intervalle': r3(g0.f1.std(ddof=1)),
            'exactitude_moyenne': r3(g0.exactitude.mean()),
            'exactitude_ecart_type': r3(g0.exactitude.std(ddof=1)),
            'mcc_moyen': r3(g0.mcc.mean()),
            'f1_moyen_intervalle_30j': r3(g30.f1.mean()),
            'ecart_f1_intervalle_30j': r3(g30.f1.mean() - g0.f1.mean()),
            'f1_test_reference': r3(f1_score(s['y'], s['yp'])),
            'f1_test_embargo_30j': r3(f1_score(s['y'], yp_e)),
            'f1_test_reference_sans_30_premiers_jours': r3(f1_score(s['y'][garde], s['yp'][garde])),
            'f1_test_embargo_des_deux_cotes': r3(f1_score(s['y'][garde], yp_e[garde])),
        }
    )
t_cv = pd.DataFrame(lignes)
t_cv_res = pd.DataFrame(resume)
TABLES['validation_croisee'] = t_cv
TABLES['validation_croisee_resume'] = t_cv_res
ecarts_emb = np.r_[
    (t_cv_res.f1_test_embargo_30j - t_cv_res.f1_test_reference).abs(),
    (
        t_cv_res.f1_test_embargo_des_deux_cotes - t_cv_res.f1_test_reference_sans_30_premiers_jours
    ).abs(),
    t_cv_res.ecart_f1_intervalle_30j.abs(),
]
R['validation_croisee'] = {
    'methode': 'TimeSeriesSplit à 5 partitions sur 1980-2014, sans intervalle puis avec 30 jours '
    '(paramètre gap), modèle aux hyperparamètres retenus ; embargo : réentraînement sans '
    'les 30 derniers jours de 2014, test complet puis test sans ses 30 premiers jours',
    'resume': t_cv_res.to_dict(orient='records'),
    'par_partition': t_cv.to_dict(orient='records'),
    'ecart_f1_maximal_intervalle_ou_embargo': r3(ecarts_emb.max()),
}

# ---------------------------------------------------------------------------------------------
# 8. Variantes de la cible et contrôles de la règle (2.4.1, 2.7.4, 2.8.2, 2.9)
# ---------------------------------------------------------------------------------------------
print('8. Variantes de la cible')
lignes, lignes_delai = [], []
for v, c in SERIES:
    s = D[(v, c)]
    pl, so, sec = REGLE[c]
    dv = df[df.ville == v].sort_values('date').reset_index(drop=True)
    cible = dv[f'cible_{c}'].values
    # Règle réduite aux deux conditions du jour J (pluie sur 3 jours, humidité du sol)
    deux = ((dv.rain_roll_3 >= pl) & (dv.soil_moisture_0_to_7cm >= so)).astype(int).values
    test = (dv.annee > ANNEE_COUPURE).values
    sc_deux = scores(cible[test], deux[test])
    # Seuils d'humidité à la limite sans stress : 0,21 (maïs) et 0,25 (riz)
    so_lim = {'mais': 0.21, 'riz': 0.25}[c]
    cible_lim = construire_cible(dv, pl, so_lim, sec)
    dv['cible_lim'] = cible_lim
    d = dv.dropna(subset=FEATURES)
    tr, te = d[d.annee <= ANNEE_COUPURE], d[d.annee > ANNEE_COUPURE]
    m = rf_meme_reglage(modeles[(v, c)]).fit(tr[FEATURES].values, tr.cible_lim.values)
    f1_lim = f1_score(te.cible_lim.values, m.predict(te[FEATURES].values))
    lignes.append(
        {
            'ville': v,
            'culture': c,
            'part_jours_favorables_1980_2025_pct': r3(100 * cible.mean(), 1),
            'regle_deux_conditions_f1_test': r3(sc_deux['f1']),
            'regle_deux_conditions_precision_test': r3(sc_deux['precision']),
            'regle_deux_conditions_rappel_test': r3(sc_deux['rappel']),
            'part_ecartee_par_la_poche_seche_test_pct': r3(
                100 * (1 - cible[test & (deux == 1)].mean()), 1
            ),
            'part_ecartee_par_la_poche_seche_1980_2025_pct': r3(
                100 * (1 - cible[deux == 1].mean()), 1
            ),
            'seuil_humidite_limite': so_lim,
            'jours_favorables_perdus_1980_2025_pct': r3(
                100 * (1 - cible_lim.sum() / cible.sum()), 1
            ),
            'f1_test_reference': r3(f1_score(s['y'], s['yp'])),
            'f1_test_seuil_limite': r3(f1_lim),
            'part_riz_cumul_5_jours_1980_2025_pct': (
                r3(100 * construire_cible(dv, 25.0, 0.22, 5, fenetre=5).mean(), 1)
                if c == 'riz'
                else None
            ),
        }
    )
    # Délai jusqu'au jour favorable suivant, de l'ouverture de la saison à 30 jours après sa clôture
    (m0, j0), (m1, j1) = SAISON[(v, c)]
    delais = []
    for a in range(1980, 2026):
        fen = (
            (dv.date >= pd.Timestamp(a, m0, j0))
            & (dv.date <= pd.Timestamp(a, m1, j1) + pd.Timedelta(days=30))
        ).values
        yf = cible[fen]
        idx = np.flatnonzero(yf)
        if len(idx) < 2:
            continue
        sauts = np.diff(idx)
        delais += list(sauts[sauts > 1])  # fin d'un épisode au début du suivant
    lignes_delai.append(
        {
            'ville': v,
            'culture': c,
            'nb_intervalles': len(delais),
            'delai_median_jours': r3(np.median(delais), 1),
        }
    )
t_var = pd.DataFrame(lignes)
t_delai = pd.DataFrame(lignes_delai)
# Degrés-jours du maïs en base 8 °C : les quatre modèles réentraînés
chg = []
djc8 = {}
for v in VILLES:
    dv = df[df.ville == v].sort_values('date')
    djc8[v] = np.maximum(dv.temperature_2m - 8.0, 0).rolling(30, min_periods=30).sum()
for v, c in SERIES:
    s = D[(v, c)]
    tr, te = s['tr'].copy(), s['te'].copy()
    tr['djc_mais'], te['djc_mais'] = djc8[v].loc[tr.index], djc8[v].loc[te.index]
    m = rf_meme_reglage(modeles[(v, c)]).fit(tr[FEATURES].values, tr[s['cible']].values)
    chg.append(
        {
            'ville': v,
            'culture': c,
            'predictions_differentes_test': int((m.predict(te[FEATURES].values) != s['yp']).sum()),
        }
    )
# Plages de valeurs et quantile de l'humidité (2.4.1, 2.9)
plages = {}
for v in VILLES:
    b = brut[brut.ville == v]
    plages[v] = {
        'pluie_max_mm': r3(b.precipitation.max(), 1),
        'humidite_min': r3(b.soil_moisture_0_to_7cm.min()),
        'humidite_max': r3(b.soil_moisture_0_to_7cm.max()),
        'humidite_moyenne': r3(b.soil_moisture_0_to_7cm.mean()),
        'humidite_q999_1980_2016': r3(b[b.annee <= 2016].soil_moisture_0_to_7cm.quantile(0.999)),
        'humidite_q999_1980_2025': r3(b.soil_moisture_0_to_7cm.quantile(0.999)),
        'temperature_min': r3(b.temperature_2m.min(), 1),
        'temperature_max': r3(b.temperature_2m.max(), 1),
        'tmin_min': r3(b.temperature_min.min(), 1),
        'tmax_max': r3(b.temperature_max.max(), 1),
        'etp_max': r3(b.et0_fao_evapotranspiration.max(), 1),
        'temperature_sol_min': r3(b.soil_temperature_0_to_7cm.min(), 1),
        'temperature_sol_max': r3(b.soil_temperature_0_to_7cm.max(), 1),
        'temperature_moyenne_min_journaliere': r3(b.temperature_2m.min(), 1),
        'ecart_moyen_tmax_tmin_moins_moyenne_c': r3(
            ((b.temperature_max + b.temperature_min) / 2 - b.temperature_2m).mean(), 2
        ),
        'dates_manquantes': int(len(pd.date_range(b.date.min(), b.date.max())) - b.date.nunique()),
        'valeurs_manquantes': int(b.drop(columns=['ville']).isna().sum().sum()),
    }
TABLES['cible_variantes'] = t_var
TABLES['delai_jour_favorable_suivant'] = t_delai
R['cible'] = {
    'methode': 'règle du notebook 02 recalculée ; variantes réentraînées avec les réglages du modèle '
    "enregistré ; délai : écart entre la fin d'un épisode favorable et le jour favorable "
    "suivant, de l'ouverture de la saison admissible à 30 jours après sa clôture, 1980-2025",
    'par_serie': t_var.to_dict(orient='records'),
    'delai_jour_favorable_suivant': t_delai.to_dict(orient='records'),
    'djc_mais_base_8': chg,
    'plages_de_valeurs': plages,
}

# ---------------------------------------------------------------------------------------------
# 9. Climat observé (1.1, 2.1.1, 3.1, 3.2.1)
# ---------------------------------------------------------------------------------------------
print('9. Climat')
lignes_an, lignes_mois, climat = [], [], {}
for v in VILLES:
    b = brut[brut.ville == v].sort_values('date').reset_index(drop=True)
    cum = b.groupby('annee').precipitation.sum()
    x = cum.index.values.astype(float)
    reg = stats.linregress(x, cum.values)
    resid = cum.values - (reg.intercept + reg.slope * x)
    temp = b.groupby('annee').temperature_2m.mean()
    reg_t = stats.linregress(temp.index.values.astype(float), temp.values)
    sol = b.groupby('annee').soil_moisture_0_to_7cm.mean()
    reg_s = stats.linregress(sol.index.values.astype(float), sol.values)
    stress = (b[b.mois.between(4, 9)].soil_moisture_0_to_7cm < SEUIL_STRESS).groupby(b.annee).sum()
    reg_st = stats.linregress(stress.index.values.astype(float), stress.values.astype(float))
    saison = b[b.doy.between(60, 330)]
    stress_60_330 = (saison.soil_moisture_0_to_7cm < SEUIL_STRESS).groupby(saison.annee).sum()
    etp = b.groupby('annee').et0_fao_evapotranspiration.sum()
    reg_e = stats.linregress(etp.index.values.astype(float), etp.values)
    etp16 = etp.loc[:2016]
    reg_e16 = stats.linregress(etp16.index.values.astype(float), etp16.values)
    mens = b.groupby(['annee', 'mois']).precipitation.sum().unstack()
    av, ap = mens.loc[1980:2009], mens.loc[2010:2025]
    p_mw = [stats.mannwhitneyu(av[m], ap[m], alternative='two-sided').pvalue for m in range(1, 13)]
    p_holm = multipletests(p_mw, method='holm')[1]
    for m in range(1, 13):
        lignes_mois.append(
            {
                'ville': v,
                'mois': m,
                'moyenne_1980_2009_mm': r3(av[m].mean(), 1),
                'moyenne_2010_2025_mm': r3(ap[m].mean(), 1),
                'variation_pct': r3(100 * (ap[m].mean() / av[m].mean() - 1), 1),
                'p_mann_whitney': r3(p_mw[m - 1], 4),
                'p_holm': r3(p_holm[m - 1], 4),
                'moyenne_1980_2025_mm': r3(mens[m].mean(), 1),
                'moyenne_1980_2016_mm': r3(mens.loc[:2016, m].mean(), 1),
            }
        )
    avmai = av[[4, 5]].sum(axis=1).mean()
    apmai = ap[[4, 5]].sum(axis=1).mean()
    # Corrélations entre pluie et humidité du sol (3.1.3) et entre variables (3.2.1)
    f = df[df.ville == v]
    corr_cumul = {
        f'{k}_jours': r3(
            b.precipitation.rolling(k, min_periods=k).sum().corr(b.soil_moisture_0_to_7cm), 2
        )
        for k in (3, 7, 30)
    }
    climat[v] = {
        'pluie_annuelle': {
            'moyenne_mm': r3(cum.mean(), 0),
            'ecart_type_pct_moyenne': r3(100 * cum.std(ddof=1) / cum.mean(), 1),
            'ecart_type_moyenne_5_ans_pct': r3(100 * cum.std(ddof=1) / cum.mean() / np.sqrt(5), 1),
            'pente_mm_par_an': r3(reg.slope, 2),
            'p_regression': r3(reg.pvalue, 4),
            'p_mann_kendall': r3(mann_kendall_p(cum.values), 4),
            'significative_apres_bonferroni_2_tests': bool(reg.pvalue < 0.025),
            'autocorrelation_residus_rang_1': r3(pd.Series(resid).autocorr(1), 3),
            'variation_sur_45_ans_mm': r3(reg.slope * 45, 0),
            'variation_sur_45_ans_pct_moyenne': r3(100 * reg.slope * 45 / cum.mean(), 1),
            'minimum_mm': r3(cum.min(), 0),
            'annee_minimum': int(cum.idxmin()),
            'maximum_mm': r3(cum.max(), 0),
            'annee_maximum': int(cum.idxmax()),
        },
        'temperature': {
            'pente_c_par_decennie': r3(10 * reg_t.slope, 3),
            'hausse_1980_2025_c': r3(45 * reg_t.slope, 2),
            'p': float(reg_t.pvalue),
        },
        'humidite_annuelle': {
            'pente_m3_par_an': r3(reg_s.slope, 5),
            'p': float(reg_s.pvalue),
            'moyenne_1980_2025': r3(b.soil_moisture_0_to_7cm.mean()),
        },
        'etp_annuelle': {
            'pente_mm_par_an_1980_2025': r3(reg_e.slope, 2),
            'p_1980_2025': float(reg_e.pvalue),
            'hausse_sur_la_droite_1980_2025_pct': r3(
                100 * reg_e.slope * 45 / (reg_e.intercept + reg_e.slope * 1980), 1
            ),
            'pente_mm_par_an_1980_2016': r3(reg_e16.slope, 2),
            'p_1980_2016': float(reg_e16.pvalue),
            'hausse_sur_la_droite_1980_2016_pct': r3(
                100 * reg_e16.slope * 36 / (reg_e16.intercept + reg_e16.slope * 1980), 1
            ),
        },
        'jours_de_stress_avril_septembre': {
            'pente_jours_par_an': r3(reg_st.slope, 3),
            'p': float(reg_st.pvalue),
        },
        'jours_sous_0_15_jours_60_a_330': {
            int(a): int(stress_60_330[a]) for a in (2014, 2019, 2025)
        },
        'cumul_annuel_mm': {int(a): r3(cum[a], 0) for a in (2014, 2019, 2025)},
        'mois': {
            'variation_avril_mai_pct': r3(100 * (apmai / avmai - 1), 1),
            'nb_mois_significatifs_apres_holm': int((p_holm < 0.05).sum()),
            'mois_au_dessus_de_100_mm_1980_2025': [m for m in range(1, 13) if mens[m].mean() > 100],
            'mois_sous_40_mm_1980_2025': [m for m in range(1, 13) if mens[m].mean() < 40],
            'mois_le_plus_arrose_1980_2025': int(mens.mean().idxmax()),
            'cumul_du_mois_le_plus_arrose_mm': r3(mens.mean().max(), 0),
            'cumul_mars_a_juillet_min_max_mm': [
                r3(mens.mean().loc[3:7].min(), 0),
                r3(mens.mean().loc[3:7].max(), 0),
            ],
        },
        'correlations': {
            'pluie_humidite_pearson': r3(b.precipitation.corr(b.soil_moisture_0_to_7cm)),
            'pluie_humidite_spearman': r3(
                b.precipitation.corr(b.soil_moisture_0_to_7cm, method='spearman')
            ),
            'pluie_cumulee_humidite_pearson': corr_cumul,
            'autocorrelation_humidite_rang_1': r3(b.soil_moisture_0_to_7cm.autocorr(1), 2),
            'temperature_sol_humidite': r3(
                f.soil_temperature_0_to_7cm.corr(f.soil_moisture_0_to_7cm), 2
            ),
            'temperature_sol_cumul_3_jours': r3(f.soil_temperature_0_to_7cm.corr(f.rain_roll_3), 2),
            'pluie_du_jour_cumul_3_jours': r3(f.precipitation.corr(f.rain_roll_3), 2),
            'pluie_du_jour_cible_mais': r3(f.precipitation.corr(f.cible_mais), 2),
        },
    }
    for a in cum.index:
        lignes_an.append(
            {
                'ville': v,
                'annee': int(a),
                'pluie_mm': r3(cum[a], 1),
                'temperature_moyenne_c': r3(temp[a], 2),
                'humidite_moyenne': r3(sol[a], 4),
                'jours_stress_avril_septembre': int(stress[a]),
                'jours_sous_0_15_jours_60_a_330': int(stress_60_330[a]),
            }
        )
t_mois = pd.DataFrame(lignes_mois)
TABLES['climat_annuel'] = pd.DataFrame(lignes_an)
TABLES['climat_mensuel'] = t_mois
R['climat'] = {
    'methode': 'série data/raw/data_era5_complet.csv ; tendances par moindres carrés et '
    'test de Mann-Kendall ; mois comparés entre 1980-2009 et 2010-2025 par le '
    'test de Mann-Whitney bilatéral, p ajustées par la méthode de Holm sur les '
    '12 mois de chaque site',
    'par_site': climat,
    'mois': t_mois.to_dict(orient='records'),
}

# ---------------------------------------------------------------------------------------------
# 10. Début de saison des pluies (2.6.2, 4.2.2, Annexe D)
# ---------------------------------------------------------------------------------------------
print('10. Début de saison')


def detecter(p, dates, start_doy=1, seuil=20.0, max_sec=7, horizon=30):
    """Début de saison par année (critère de Sivakumar adapté, notebook 02), paramétrable."""
    annees = dates.dt.year.values
    doys = dates.dt.dayofyear.values
    res = {}
    for a in np.unique(annees):
        res[a] = np.nan
        for i in np.where(annees == a)[0]:
            if i < 2 or doys[i] < start_doy or p[i - 2 : i + 1].sum() < seuil:
                continue
            fin, mx, cur = min(i + horizon, len(p) - 1), 0, 0
            for j in range(i + 1, fin + 1):
                cur = cur + 1 if p[j] < 1.0 else 0
                mx = max(mx, cur)
            if mx <= max_sec:
                res[a] = doys[i]
                break
    return pd.Series(res)


def comparer_periodes(s):
    a, b = s.loc[:2009].dropna(), s.loc[2010:].dropna()
    return b.mean() - a.mean(), stats.mannwhitneyu(a, b, alternative='two-sided').pvalue


VARIANTES_DEBUT = {
    'recherche_des_le_1er_mars': dict(start_doy=60),
    'recherche_des_le_1er_mars_poche_10_jours': dict(start_doy=60, max_sec=10),
    'recherche_des_le_1er_mars_seuil_25_mm': dict(start_doy=60, seuil=25.0),
    'recherche_des_le_1er_mars_poche_5_jours': dict(start_doy=60, max_sec=5),
    'seuil_15_mm': dict(seuil=15.0),
    'seuil_25_mm': dict(seuil=25.0),
    'seuil_30_mm': dict(seuil=30.0),
    'poche_5_jours': dict(max_sec=5),
    'poche_10_jours': dict(max_sec=10),
}
debut, lignes = {}, []
for v in VILLES:
    ds = debuts[debuts.ville == v].copy()
    ds['doy'] = ds.debut_saison.dt.dayofyear
    s = ds.set_index('annee').doy.astype(float)
    b = brut[brut.ville == v].sort_values('date').reset_index(drop=True)
    controle = detecter(b.precipitation.values, b.date)
    a, bb = s.loc[:2009].dropna(), s.loc[2010:].dropna()
    rng = np.random.default_rng(0)
    boot = [
        rng.choice(bb.values, len(bb)).mean() - rng.choice(a.values, len(a)).mean()
        for _ in range(10000)
    ]
    dates_saison = ds.set_index('annee').debut_saison
    apres_1er_mars = [(d > pd.Timestamp(y, 3, 1)) for y, d in dates_saison.items()]
    des_1er_mars = [(d >= pd.Timestamp(y, 3, 1)) for y, d in dates_saison.items()]
    variantes = {}
    for nom, kw in VARIANTES_DEBUT.items():
        dec, p = comparer_periodes(detecter(b.precipitation.values, b.date, **kw))
        variantes[nom] = {'decalage_j': r3(dec, 1), 'p_mann_whitney': r3(p, 3)}
        lignes.append(
            {'ville': v, 'variante': nom, 'decalage_j': r3(dec, 1), 'p_mann_whitney': r3(p, 3)}
        )
    plus_precoce = ds.loc[ds.doy.idxmin()]
    debut[v] = {
        'reproduit_le_fichier_du_notebook_02': bool((controle.reindex(s.index) == s).all()),
        'moyenne_1980_2009_jour': r3(a.mean(), 1),
        'date_1980_2009': date_jour(a.mean()),
        'moyenne_2010_2025_jour': r3(bb.mean(), 1),
        'date_2010_2025': date_jour(bb.mean()),
        'decalage_j': r3(bb.mean() - a.mean(), 1),
        'ecart_type_1980_2009_j': r3(a.std(ddof=1), 1),
        'ecart_type_2010_2025_j': r3(bb.std(ddof=1), 1),
        'p_mann_whitney': r3(stats.mannwhitneyu(a, bb, alternative='two-sided').pvalue, 3),
        'p_welch': r3(stats.ttest_ind(a, bb, equal_var=False).pvalue, 3),
        'ic95_bootstrap_decalage_j': [
            r3(np.percentile(boot, 2.5), 1),
            r3(np.percentile(boot, 97.5), 1),
        ],
        'annees_apres_le_1er_mars': int(sum(apres_1er_mars)),
        'annees_des_le_1er_mars': int(sum(des_1er_mars)),
        'annees': int(len(dates_saison)),
        'date_mediane_1980_2025': date_jour(np.median([doy_2001(d) for d in dates_saison])),
        'debut_le_plus_precoce': plus_precoce.debut_saison.strftime('%Y-%m-%d'),
        'variantes': variantes,
        'plage_decalages_variantes_j': [
            r3(min(x['decalage_j'] for x in variantes.values()), 1),
            r3(max(x['decalage_j'] for x in variantes.values()), 1),
        ],
        'p_min_variantes': r3(min(x['p_mann_whitney'] for x in variantes.values()), 3),
    }
TABLES['debut_saison_variantes'] = pd.DataFrame(lignes)
TABLES['debut_saison'] = pd.DataFrame(
    [{'ville': v, **{k: val for k, val in d.items() if k != 'variantes'}} for v, d in debut.items()]
)
R['debut_saison'] = {
    'methode': 'dates du notebook 02 ; Mann-Whitney bilatéral, Welch ; intervalle du '
    'décalage par bootstrap des deux périodes (10 000 tirages, graine 0) ; '
    'variantes recalculées sur la pluie journalière',
    'par_site': debut,
}

# ---------------------------------------------------------------------------------------------
# 11. Fin de saison des pluies et saisons admissibles (4.2.2)
# ---------------------------------------------------------------------------------------------
print('11. Fin de saison')


def fin_de_saison(b, reserve_max=70.0, seuil=0.05):
    """Premier jour, dès le 1er octobre, où la réserve de 70 mm (pleine le 30 septembre) est vide."""
    fins = {}
    for a, g in b.groupby('annee'):
        g = g[g.date >= pd.Timestamp(a, 10, 1)]
        w, fin = reserve_max, pd.NaT
        for d, p, e in zip(g.date, g.precipitation, g.et0_fao_evapotranspiration):
            w = min(reserve_max, max(0.0, w + p - e))
            if w <= seuil:
                fin = d
                break
        fins[a] = fin
    return pd.Series(fins)


def annees_matures(fins, m, j, cycle):
    """Nombre d'années où un semis au (m, j) atteint la maturité au plus tard à la fin des pluies."""
    n = 0
    for a, fin in fins.items():
        maturite = pd.Timestamp(a, m, j) + pd.Timedelta(days=cycle)
        n += int(pd.isna(fin) or maturite <= fin)
    return n


def derniere_date(fins, cycle, minimum=37, debut=(4, 1), fin=(9, 30)):
    """Dernière date de semis qui laisse mûrir le cycle au moins `minimum` années."""
    meilleure = None
    for t in pd.date_range(pd.Timestamp(2001, *debut), pd.Timestamp(2001, *fin)):
        if annees_matures(fins, t.month, t.day, cycle) >= minimum:
            meilleure = t
    return None if meilleure is None else f'{meilleure.day} {MOIS_FR[meilleure.month - 1]}'


fin_saison, lignes = {}, []
for v in VILLES:
    b = brut[brut.ville == v].sort_values('date')
    fins = fin_de_saison(b)
    doys = pd.Series({a: doy_2001(f) for a, f in fins.items() if pd.notna(f)})
    fin_saison[v] = {
        'annees': int(len(fins)),
        'annees_sans_epuisement': int(fins.isna().sum()),
        'date_mediane': date_jour(doys.median()),
        'date_depassee_37_annees_sur_46': date_jour(np.sort(doys.values)[len(fins) - 37]),
        'date_la_plus_precoce': date_jour(doys.min()),
    }
    for a, f in fins.items():
        lignes.append(
            {
                'ville': v,
                'annee': int(a),
                'fin_saison': None if pd.isna(f) else f.strftime('%Y-%m-%d'),
            }
        )
    fs = fins
    if v == 'Bouaké':
        fin_saison[v]['controles'] = {
            'mais_105_j_seme_31_mai_annees_matures': annees_matures(fs, 5, 31, 105),
            'riz_110_j_seme_5_juillet_annees_matures': annees_matures(fs, 7, 5, 110),
            'riz_100_j_seme_5_juillet_annees_matures': annees_matures(fs, 7, 5, 100),
            'derniere_date_mais_105_j': derniere_date(fs, 105),
            'derniere_date_riz_110_j': derniere_date(fs, 110),
        }
    else:
        fin_saison[v]['controles'] = {
            'derniere_date_mais_105_j': derniere_date(fs, 105),
            'derniere_date_mais_95_j': derniere_date(fs, 95),
            'derniere_date_mais_90_j': derniere_date(fs, 90),
            'mais_90_j_seme_31_juillet_annees_matures': annees_matures(fs, 7, 31, 90),
            'derniere_date_riz_110_j': derniere_date(fs, 110),
            'riz_100_j_seme_4_juillet_annees_matures': annees_matures(fs, 7, 4, 100),
            'derniere_date_riz_120_j': derniere_date(fs, 120),
        }
# Part mensuelle de jours favorables selon la règle, 1980-2025 et 2015-2025 (4.2.2)
parts = []
for v, c in SERIES:
    f = df[df.ville == v]
    for per, g in [('1980-2025', f), ('2015-2025', f[f.annee > ANNEE_COUPURE])]:
        pm = g.groupby('mois')[f'cible_{c}'].mean()
        parts.append(
            {
                'ville': v,
                'culture': c,
                'periode': per,
                **{MOIS_FR[m - 1]: r3(100 * pm[m], 0) for m in range(1, 13)},
            }
        )
TABLES['fin_saison'] = pd.DataFrame(lignes)
TABLES['parts_mensuelles_favorables'] = pd.DataFrame(parts)
R['fin_saison'] = {
    'methode': "bilan d'une réserve de 70 mm pleine au 30 septembre, alimentée par la "
    "pluie et vidée par l'ETP ; fin au premier jour dès le 1er octobre où "
    'elle vaut 0,05 mm au plus ; maturité comptée si elle survient au plus '
    'tard à cette date',
    'par_site': fin_saison,
    'parts_mensuelles_favorables_pct': parts,
}

# ---------------------------------------------------------------------------------------------
# 12. Calendrier dérivé du modèle et comparaison des stratégies (4.2)
# ---------------------------------------------------------------------------------------------
print('12. Calendrier')


def premier(masque):
    idx = np.flatnonzero(masque)
    return int(idx[0]) if len(idx) else None


def calendrier(annees):
    """Même calcul que la fonction calendrier_derive du notebook 08."""
    lignes = []
    for v in VILLES:
        dv = df[df.ville == v].sort_values('date').dropna(subset=FEATURES).reset_index(drop=True)
        precip = dv.precipitation.values
        cumul2 = pd.Series(precip).rolling(JOURS_PAYSANNE).sum().values
        for c in CULTURES:
            proba = modeles[(v, c)].predict_proba(dv[FEATURES].values)[:, 1]
            cible = dv[f'cible_{c}'].values
            (m0, j0), (m1, j1) = SAISON[(v, c)]
            for a in annees:
                sais = (
                    (dv.date >= pd.Timestamp(a, m0, j0)) & (dv.date <= pd.Timestamp(a, m1, j1))
                ).values
                trad = ((dv.annee == a) & dv.mois.isin(TRAD[(v, c)])).values
                idx_s, idx_t = np.flatnonzero(sais), np.flatnonzero(trad)
                strat = {}
                for nom, sl in (('modele_0.5', 0.5), ('modele_F0.5', SEUIL_F05[(v, c)])):
                    k = premier(sais & (proba >= sl))
                    strat[nom] = (k if k is not None else idx_s[-1], k is None)
                k = premier(trad & (cumul2 >= PLUIE_PAYSANNE))
                strat['paysanne'] = (k if k is not None else idx_t[-1], k is None)
                strat['fixe'] = (idx_t[0], False)
                k_regle = premier(sais & (cible == 1))
                n_fav = int((sais & (cible == 1)).sum())
                for nom, (k, defaut) in strat.items():
                    lignes.append(
                        {
                            'ville': v,
                            'culture': c,
                            'annee': a,
                            'strategie': nom,
                            'jour_annee': doy_2001(dv.date.iloc[k]),
                            'sans_declenchement': defaut,
                            'reussite': int(cible[k] == 1 and not defaut),
                            'faux_depart': int(poche_seche(precip, k, REGLE[c][2])),
                            'ecart_jours_vs_regle': (k - k_regle)
                            if k_regle is not None
                            else np.nan,
                            'n_jours_favorables_saison': n_fav,
                        }
                    )
    return pd.DataFrame(lignes)


def doy_txt(x):
    return (pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=int(round(x)) - 1)).strftime('%d/%m')


def synthese(res):
    lignes = []
    for (v, c, st), g in res.groupby(['ville', 'culture', 'strategie'], sort=False):
        em = g[~g.sans_declenchement]
        lignes.append(
            {
                'ville': v,
                'culture': c,
                'strategie': st,
                'annees': len(g),
                'annees_avec_jour_favorable': int((g.n_jours_favorables_saison > 0).sum()),
                'semis_declenches': len(em),
                'reussites': int(g.reussite.sum()),
                'faux_departs': int(g.faux_depart.sum()),
                'sans_declenchement': int(g.sans_declenchement.sum()),
                'sans_declenchement_annee_sans_jour_favorable': int(
                    (g.sans_declenchement & (g.n_jours_favorables_saison == 0)).sum()
                ),
                'recommandation_annee_sans_jour_favorable': int(
                    (~g.sans_declenchement & (g.n_jours_favorables_saison == 0)).sum()
                ),
                'date_mediane': doy_txt(em.jour_annee.median()) if len(em) else None,
                'p25': doy_txt(em.jour_annee.quantile(0.25)) if len(em) else None,
                'p75': doy_txt(em.jour_annee.quantile(0.75)) if len(em) else None,
                'ecart_median_vs_regle_j': r3(em.ecart_jours_vs_regle.median(), 1)
                if len(em)
                else None,
            }
        )
    return pd.DataFrame(lignes)


def binomial(res, a, b, col):
    """Test binomial exact sur les cas où une seule des deux stratégies a l'issue `col`."""
    pa = res[res.strategie == a].set_index(['ville', 'culture', 'annee'])[col]
    pb = res[res.strategie == b].set_index(['ville', 'culture', 'annee'])[col]
    k_a, k_b = int(((pa == 1) & (pb == 0)).sum()), int(((pa == 0) & (pb == 1)).sum())
    p = stats.binomtest(k_a, k_a + k_b, 0.5).pvalue if k_a + k_b else 1.0
    return {'seulement_' + a: k_a, 'seulement_' + b: k_b, 'p': r3(p, 3)}


res_test = calendrier(range(2015, 2026))
res_appr = calendrier(range(1980, 2015))
syn_test, syn_appr = synthese(res_test), synthese(res_appr)
tests = []
for a, b in [
    ('modele_0.5', 'paysanne'),
    ('modele_F0.5', 'paysanne'),
    ('modele_0.5', 'fixe'),
    ('modele_F0.5', 'fixe'),
]:
    for col in ('reussite', 'faux_depart'):
        tests.append(
            {
                'comparaison': f'{a} contre {b}',
                'issue': col,
                'portee': '44 cas',
                **{
                    k.replace(a, 'strategie_1').replace(b, 'strategie_2'): val
                    for k, val in binomial(res_test, a, b, col).items()
                },
            }
        )
        for v, c in SERIES:
            sous = res_test[(res_test.ville == v) & (res_test.culture == c)]
            tests.append(
                {
                    'comparaison': f'{a} contre {b}',
                    'issue': col,
                    'portee': f'{v} {c}',
                    **{
                        k.replace(a, 'strategie_1').replace(b, 'strategie_2'): val
                        for k, val in binomial(sous, a, b, col).items()
                    },
                }
            )
t_tests = pd.DataFrame(tests)
totaux = syn_test.groupby('strategie')[['reussites', 'faux_departs', 'sans_declenchement']].sum()
p_serie = (
    t_tests[
        (t_tests.portee != '44 cas')
        & (t_tests.issue == 'reussite')
        & t_tests.comparaison.str.endswith('paysanne')
    ]
    .groupby('comparaison')
    .p.min()
)
faux_departs_annees = {
    f'{v} {c} {st}': g[g.faux_depart == 1].annee.tolist()
    for (v, c, st), g in res_test.groupby(['ville', 'culture', 'strategie'], sort=False)
    if g.faux_depart.sum()
}
sans_jour_favorable = {
    f'{v} {c}': g[g.n_jours_favorables_saison == 0].annee.tolist()
    for (v, c), g in res_test[res_test.strategie == 'fixe'].groupby(
        ['ville', 'culture'], sort=False
    )
}
# Contrôle : le calcul redonne-t-il le fichier écrit par le notebook 08 ?
f_nb08 = ROOT / 'data/outputs/results/calendrier_derive_2015_2025.csv'
accord_nb08 = None
if f_nb08.exists():
    nb08 = pd.read_csv(f_nb08)
    nb08 = nb08[nb08.annee.between(2015, 2025)]
    cles = ['ville', 'culture', 'annee', 'strategie']
    j = res_test.merge(nb08, on=cles, suffixes=('', '_nb08'))
    accord_nb08 = {
        'lignes_comparees': int(len(j)),
        'lignes_attendues': int(len(res_test)),
        'identiques': bool(
            len(j) == len(res_test)
            and all(
                (j[col].astype(int) == j[col + '_nb08'].astype(int)).all()
                for col in ['jour_annee', 'reussite', 'faux_depart', 'sans_declenchement']
            )
        ),
    }
syn_test.insert(0, 'periode', '2015-2025')
syn_appr.insert(0, 'periode', '1980-2014')
TABLES['calendrier'] = pd.concat([syn_test, syn_appr], ignore_index=True)
TABLES['calendrier_tests'] = t_tests
TABLES['calendrier_detail'] = pd.concat(
    [res_test.assign(periode='2015-2025'), res_appr.assign(periode='1980-2014')], ignore_index=True
)
R['calendrier'] = {
    'methode': 'stratégies du notebook 08 (seuil F0,5 lu dans seuil_decision_1980_2014.csv) ; test '
    'binomial exact bilatéral sur les cas où une seule des deux stratégies réussit (ou '
    'provoque un faux départ)',
    'seuils_F05': {f'{v} {c}': SEUIL_F05[(v, c)] for v, c in SERIES},
    'totaux_44_cas': totaux.to_dict(orient='index'),
    'par_serie_2015_2025': syn_test.to_dict(orient='records'),
    'controle_1980_2014': syn_appr.to_dict(orient='records'),
    'tests_binomiaux': t_tests.to_dict(orient='records'),
    'p_minimal_serie_par_serie_contre_pratique_paysanne': p_serie.to_dict(),
    'annees_de_faux_depart_2015_2025': faux_departs_annees,
    'annees_sans_jour_favorable_dans_la_saison_2015_2025': sans_jour_favorable,
    'reussites_1980_2014_par_strategie': {
        st: g.set_index(g.ville + ' ' + g.culture).reussites.to_dict()
        for st, g in syn_appr.groupby('strategie', sort=False)
    },
    'accord_avec_le_fichier_du_notebook_08': accord_nb08,
}

# ---------------------------------------------------------------------------------------------
# 13. Bulletin de prévision (2.7.2, 3.3.4)
# ---------------------------------------------------------------------------------------------
print('13. Bulletin')
# Le bulletin calcule la température de l'air comme (maximum + minimum) / 2 : écart à la moyenne
# journalière de l'apprentissage (1980-2014)
appr = brut[brut.annee <= ANNEE_COUPURE]
ecart_def = (
    ((appr.temperature_max + appr.temperature_min) / 2 - appr.temperature_2m)
    .groupby(appr.ville)
    .mean()
)
R['bulletin'] = {
    'ecart_tmax_tmin_sur_2_moins_moyenne_journaliere_1980_2014_c': {
        **{v: r3(ecart_def[v], 2) for v in VILLES},
        'moyenne_des_deux_sites': r3(ecart_def.mean(), 2),
    }
}
fichiers = sorted((ROOT / 'data/outputs/results').glob('bulletin_*.csv'))
if fichiers:
    bul = pd.read_csv(fichiers[-1], parse_dates=['date'])
    bul['cle'] = bul.culture.map({'Maïs': 'mais', 'Riz pluvial': 'riz'})
    compte, compar = {}, {}
    for v, c in SERIES:
        p = bul[(bul.ville == v) & (bul.cle == c)].proba_fav / 100
        compte[f'{v} {c}'] = {
            'jours': int(len(p)),
            'favorables_seuil_0_5': int((p >= 0.5).sum()),
            'favorables_seuil_F05': int((p >= SEUIL_F05[(v, c)]).sum()),
        }
    for v in VILLES:
        bv = bul[(bul.ville == v) & (bul.cle == 'mais')]
        md = set(zip(bv.date.dt.month, bv.date.dt.day))
        h = brut[(brut.ville == v) & (brut.annee <= ANNEE_COUPURE)]
        h = h[[(m, j) in md for m, j in zip(h.date.dt.month, h.date.dt.day)]]
        compar[v] = {'jours_historiques': int(len(h))}
        for nom, cb, ch in [
            ('temperature', 'temperature', 'temperature_2m'),
            ('etp', 'et0', 'et0_fao_evapotranspiration'),
            ('pluie', 'precipitation', 'precipitation'),
        ]:
            compar[v][nom] = {
                'bulletin': r3(bv[cb].mean(), 1),
                'apprentissage': r3(h[ch].mean(), 1),
                'p_kolmogorov_smirnov': r3(stats.ks_2samp(bv[cb], h[ch]).pvalue, 3),
            }
    R['bulletin'].update(
        {
            'fichier': fichiers[-1].name,
            'periode': [bul.date.min().strftime('%Y-%m-%d'), bul.date.max().strftime('%Y-%m-%d')],
            'jours_favorables': compte,
            'comparaison_aux_memes_jours_1980_2014': compar,
        }
    )

# ---------------------------------------------------------------------------------------------
# 14. Seuils de décision : reprise des sorties de seuil_decision.py (3.3.2, Tableau 16)
# ---------------------------------------------------------------------------------------------
print('14. Seuils de décision')
sd = seuils_csv.copy()
sd['regle'] = sd.critere.map(
    lambda x: (
        'seuil_0.5' if x.startswith('0,5') else ('max_F1' if x.startswith('max F1') else 'max_F0.5')
    )
)
ref_sd, f1_sd, f05_sd = (
    sd[sd.regle == k].set_index(['ville', 'culture']) for k in ('seuil_0.5', 'max_F1', 'max_F0.5')
)
# Contrôle : la ligne de référence du fichier doit redonner les scores recalculés au bloc 1
ecart_ref = max(
    abs(ref_sd.loc[(r.ville, r.culture), k] - getattr(r, k))
    for r in t_clf.itertuples()
    for k in ('precision', 'rappel', 'f1', 'mcc')
)
TABLES['seuils_decision'] = sd
R['seuils_decision'] = {
    'methode': 'sorties de seuil_decision.py : probabilités hors échantillon sur 1980-2014 '
    '(TimeSeriesSplit à 5 partitions), seuils de 0,05 à 0,95 au pas de 0,01, maximum du '
    'F1 et du F0,5, puis application unique au test 2015-2025',
    'fichier': 'data/outputs/results/seuil_decision_1980_2014.csv',
    'par_serie': sd.to_dict(orient='records'),
    'seuil_max_F1_plage': [r3(f1_sd.seuil.min(), 2), r3(f1_sd.seuil.max(), 2)],
    'ecart_f1_test_max_F1_moins_seuil_0_5_maximal': r3((f1_sd.f1 - ref_sd.f1).abs().max()),
    'seuil_max_F05_plage': [r3(f05_sd.seuil.min(), 2), r3(f05_sd.seuil.max(), 2)],
    'precision_seuil_0_5_plage': [r3(ref_sd.precision.min()), r3(ref_sd.precision.max())],
    'rappel_seuil_0_5_plage': [r3(ref_sd.rappel.min()), r3(ref_sd.rappel.max())],
    'precision_seuil_F05_plage': [r3(f05_sd.precision.min()), r3(f05_sd.precision.max())],
    'rappel_seuil_F05_plage': [r3(f05_sd.rappel.min()), r3(f05_sd.rappel.max())],
    'f1_seuil_F05_plage': [r3(f05_sd.f1.min()), r3(f05_sd.f1.max())],
    'variation_f1_seuil_F05_moins_seuil_0_5': {
        f'{v} {c}': r3(f05_sd.f1[(v, c)] - ref_sd.f1[(v, c)]) for v, c in SERIES
    },
    'variation_mcc_seuil_F05_moins_seuil_0_5': {
        f'{v} {c}': r3(f05_sd.mcc[(v, c)] - ref_sd.mcc[(v, c)]) for v, c in SERIES
    },
    'ecart_maximal_ligne_de_reference_au_bloc_classifieur': r3(ecart_ref),
}

# ---------------------------------------------------------------------------------------------
# 15. Projections 2026-2030 : reprise des fichiers du notebook 09 (2.10, 4.3)
# ---------------------------------------------------------------------------------------------
print('15. Projections')
RES = ROOT / 'data/outputs/results'
f_proj = {
    k: RES / n
    for k, n in [
        ('parts', 'resultats_scenarios_cmip6.csv'),
        ('reference', 'reference_classifieur_2015_2025.csv'),
        ('ecarts', 'cmip6_ecarts_1995_2014_biais_era5.csv'),
        ('imputation', 'controle_imputations_2015_2025.csv'),
        ('sensibilite', 'sensibilite_precip_cmip6.csv'),
    ]
}
if all(f.exists() for f in f_proj.values()):
    pr, rf_obs, ec, imp, sens = (
        pd.read_csv(f_proj[k])
        for k in ('parts', 'reference', 'ecarts', 'imputation', 'sensibilite')
    )
    obs = rf_obs.set_index(['ville', 'culture'])
    lignes = []
    for v, c in SERIES:
        g = pr[(pr.ville == v) & (pr.culture == c)].set_index('modele')
        ligne = {
            'ville': v,
            'culture': c,
            'observe_2015_2025_pct': float(obs.pct_favorable[(v, c)]),
            'observe_2015_2025_jours': int(obs.n_jours_favorables[(v, c)]),
            'observe_2015_2025_total': int(obs.n_jours_total[(v, c)]),
        }
        for mod in g.index:
            ligne[f'{mod}_pct'] = float(g.pct_favorable[mod])
            ligne[f'{mod}_jours'] = int(g.n_jours_favorables[mod])
            ligne[f'{mod}_total'] = int(g.n_jours_total[mod])
            ligne[f'{mod}_moins_observe_points'] = r3(
                100 * g.n_jours_favorables[mod] / g.n_jours_total[mod]
                - 100 * obs.n_jours_favorables[(v, c)] / obs.n_jours_total[(v, c)],
                1,
            )
        part = 100 * g.n_jours_favorables / g.n_jours_total
        ligne['ecart_entre_modeles_points'] = r3(part.max() - part.min(), 1)
        lignes.append(ligne)
    t_proj = pd.DataFrame(lignes)
    col_ecart = [k for k in t_proj.columns if k.endswith('_moins_observe_points')]
    imp_mod = imp[~imp.ecart_de.str.startswith('observé')].copy()
    imp_obs = imp[imp.ecart_de.str.startswith('observé')].copy()
    for t in (imp_mod, imp_obs):
        t['effet_points'] = (t.pct_avec_imputation - t.pct_sans_imputation).round(1)
    sens['ecart_pct_des_jours'] = (100 * sens.ecart_plus5_moins5 / 1826).round(2)
    TABLES['projections'] = t_proj
    R['projections'] = {
        'methode': 'fichiers écrits par le notebook 09, repris sans recalcul : classifieur appliqué '
        'aux sorties de deux modèles CMIP6 (2026-2030) et à la série observée 2015-2025 ; '
        "contrôle de l'imputation de la température du sol et de l'ETP sur 2015-2025 ; "
        'sensibilité à une variation de 5 % des pluies projetées',
        'fichiers': {k: f'data/outputs/results/{f.name}' for k, f in f_proj.items()},
        'parts_de_jours_predits_favorables': t_proj.to_dict(orient='records'),
        'part_projetee_plage_pct': [r3(pr.pct_favorable.min(), 1), r3(pr.pct_favorable.max(), 1)],
        'part_observee_2015_2025_plage_pct': [
            r3(rf_obs.pct_favorable.min(), 1),
            r3(rf_obs.pct_favorable.max(), 1),
        ],
        'projections_au_dessus_de_l_observe': f'{int((t_proj[col_ecart] > 0).sum().sum())} sur '
        f'{t_proj[col_ecart].size}',
        'ecarts_des_modeles': ec.round(3).to_dict(orient='records'),
        'rechauffement_2026_2030_plage_c': [
            r3(ec.dT_2026_2030_vs_1995_2014_C.min(), 2),
            r3(ec.dT_2026_2030_vs_1995_2014_C.max(), 2),
        ],
        'variation_pluie_2026_2030_plage_pct': [
            r3(ec.dP_2026_2030_vs_1995_2014_pct.min(), 1),
            r3(ec.dP_2026_2030_vs_1995_2014_pct.max(), 1),
        ],
        'ecart_type_pluie_annuelle_modeles_plage_pct': [
            r3(ec.ecart_type_P_annuelle_modele_1995_2014_pct.min(), 1),
            r3(ec.ecart_type_P_annuelle_modele_1995_2014_pct.max(), 1),
        ],
        'controle_imputation': imp.to_dict(orient='records'),
        'ecart_temperature_modeles_a_l_observe_plage_c': [
            r3(imp_mod.ecart_C.min(), 2),
            r3(imp_mod.ecart_C.max(), 2),
        ],
        'effet_imputation_avec_ecart_des_modeles_plage_points': [
            r3(imp_mod.effet_points.min(), 1),
            r3(imp_mod.effet_points.max(), 1),
        ],
        'effet_imputation_seule_plage_points': [
            r3(imp_obs.effet_points.min(), 1),
            r3(imp_obs.effet_points.max(), 1),
        ],
        'sensibilite_pluie': sens.to_dict(orient='records'),
        'sensibilite_pluie_plage_jours': [
            int(sens.ecart_plus5_moins5.min()),
            int(sens.ecart_plus5_moins5.max()),
        ],
        'sensibilite_pluie_maximale_pct_des_jours': r3(sens.ecart_pct_des_jours.max(), 2),
    }
else:
    print('   fichiers du notebook 09 absents : bloc ignoré')

# ---------------------------------------------------------------------------------------------
# 16. Série homogène contre ancienne série « best match » (2.2.1), si celle-ci est disponible
# ---------------------------------------------------------------------------------------------
f_bm = ROOT / 'data/raw/data_serie_best_match.csv'
if f_bm.exists():
    print('16. Comparaison à la série « best match »')
    bm = pd.read_csv(f_bm, parse_dates=['date']).sort_values(['ville', 'date'])
    bm['annee'] = bm.date.dt.year
    lignes, synth = [], {}
    for v in VILLES:
        h, a = brut[brut.ville == v].set_index('date'), bm[bm.ville == v].set_index('date')
        ch, ca = h.groupby('annee').precipitation.sum(), a.groupby('annee').precipitation.sum()
        for an in range(2015, 2026):
            lignes.append(
                {
                    'ville': v,
                    'annee': an,
                    'pluie_homogene_mm': r3(ch[an], 0),
                    'pluie_best_match_mm': r3(ca[an], 0),
                    'ecart_mm': r3(ch[an] - ca[an], 0),
                }
            )
        ident = (h.precipitation - a.precipitation).abs() < 1e-9
        synth[v] = {
            'jours_de_pluie_identique_1980_2016_pct': r3(100 * ident.loc[:'2016'].mean(), 1),
            'jours_de_pluie_identique_2017_2025_pct': r3(100 * ident.loc['2017':].mean(), 1),
            'correlation_etp_1980_2016': r3(
                h.et0_fao_evapotranspiration.loc[:'2016'].corr(
                    a.et0_fao_evapotranspiration.loc[:'2016']
                ),
                3,
            ),
            'ecart_moyen_etp_1980_2016_mm_j': r3(
                (h.et0_fao_evapotranspiration - a.et0_fao_evapotranspiration).loc[:'2016'].mean(), 3
            ),
            'pluie_moyenne_2017_2025_homogene_mm': r3(ch.loc[2017:].mean(), 0),
            'pluie_moyenne_2017_2025_best_match_mm': r3(ca.loc[2017:].mean(), 0),
        }
    TABLES['comparaison_series'] = pd.DataFrame(lignes)
    R['comparaison_series'] = {
        'methode': "série homogène (data_era5_complet.csv) contre série « best match » d'Open-Meteo "
        '(data_serie_best_match.csv : ERA5 et ERA5-Land, puis IFS dès 2017)',
        'par_site': synth,
        'cumuls_annuels_2015_2025': lignes,
    }

# ---------------------------------------------------------------------------------------------
# Écriture des résultats
# ---------------------------------------------------------------------------------------------
with open(SORTIE / 'resultats_complementaires.json', 'w', encoding='utf-8') as fh:
    json.dump(en_json(R), fh, ensure_ascii=False, indent=2)
for nom, t in TABLES.items():
    t.to_csv(SORTIE / f'resultats_complementaires_{nom}.csv', index=False)

pd.set_option('display.width', 200)
print('\nClassifieur (test 2015-2025, seuil 0,5)')
print(
    t_clf[
        [
            'ville',
            'culture',
            'prevalence_pct',
            'f1',
            'mcc',
            'pr_auc',
            'roc_auc',
            'ic95_f1_bas',
            'ic95_f1_haut',
        ]
    ].to_string(index=False)
)
print('\nF1 des références')
print(f1p.round(3).to_string())
print(f'\nÉcrit : {SORTIE / "resultats_complementaires.json"} et {len(TABLES)} fichiers CSV')

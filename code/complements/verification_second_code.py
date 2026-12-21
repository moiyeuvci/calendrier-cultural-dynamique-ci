"""Second code de vérification de l'essai final, écrit séparément de essai_final.py.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script refait l'essai à partir des fichiers bruts, sans rien reprendre de essai_final.py : la
cible (Sivakumar pour le maïs, Stern et al. pour le riz, pluie TAMSAT), les variables connues la
veille, la pluie prévue par le run GFS de J-1, puis les principales approches : climatologie (a),
règle sur prévision brute (b), règle sans prévision réglée (c), forêt aléatoire sans (e) et avec (f)
prévision, EBM et APLR avec prévision. Les réglages, le choix du modèle et les seuils sont faits sur
2015-2020. Le F1 est calculé sur 2021-2025, dans la saison de semis admissible. Le script compare
enfin ses chiffres à ceux de l'essai final : part des jours favorables, taille des jeux, F1 de test.

Section du mémoire : 3.3 et note du Tableau 15.
Entrées : data/raw/data_era5_complet.csv (notebook 01),
          data/raw/tamsat_v31/tamsat_v31_journalier.csv (telecharger_tamsat.py),
          data/raw/gfs/gfs_pluie_prevue_2015_2025.csv (assembler_gfs.py),
          data/outputs/results/essai_final_*.csv (essai_final.py), pour la comparaison.
Sorties : data/outputs/results/verification_second_code.csv.
Exécution, depuis la racine du dépôt (environ deux minutes) :
    python code/complements/verification_second_code.py
"""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from aplr import APLRClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings('ignore')
T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
RESULTATS = ROOT / 'data/outputs/results'
VILLES = ['Bouaké', 'Korhogo']
CULTURES = ['mais', 'riz']
JOURS = pd.date_range('1983-01-01', '2025-12-31')
APP, TEST = list(range(2015, 2021)), list(range(2021, 2026))
# Jours de décision : 2 février (jour 33) au 1er octobre (jour 274)
DEBUT_DECISION, FIN_DECISION = 33, 274
# Saisons de semis admissibles (2.9.5), bornées en jour de l'année comme dans essai_final.py.
# En 2024, année bissextile, elles commencent et finissent donc un jour plus tôt.
SAISON_DATES = {
    ('Bouaké', 'mais'): ((3, 1), (5, 31)),
    ('Bouaké', 'riz'): ((6, 1), (7, 5)),
    ('Korhogo', 'mais'): ((5, 21), (7, 9)),
    ('Korhogo', 'riz'): ((6, 1), (7, 4)),
}
SAISON = {
    k: (pd.Timestamp(2001, *d0).dayofyear, pd.Timestamp(2001, *d1).dayofyear)
    for k, (d0, d1) in SAISON_DATES.items()
}

# %% Données brutes
tam = pd.read_csv(ROOT / 'data/raw/tamsat_v31/tamsat_v31_journalier.csv', parse_dates=['date'])
tam = tam[tam['echelle'] == 'maille']
era = pd.read_csv(ROOT / 'data/raw/data_era5_complet.csv', parse_dates=['date'])
gfs = pd.read_csv(
    ROOT / 'data/raw/gfs/gfs_pluie_prevue_2015_2025.csv',
    parse_dates=['date_emission', 'date_valide'],
)
gfs['ville'] = gfs['ville'].replace({'Bouake': 'Bouaké'})


def plus_longue_suite_seche(x):
    meilleur = suite = 0
    for v in x:
        suite = suite + 1 if v < 1.0 else 0
        meilleur = max(meilleur, suite)
    return meilleur


# %% Cible, variables et prévision, jour par jour
def construire(ville):
    t = tam[tam['ville'] == ville].set_index('date').sort_index()
    p = t['rfe'].where(t['rfe'].notna(), t['rfe_filled']).reindex(JOURS).to_numpy(float)
    e = era[era['ville'] == ville].set_index('date').reindex(JOURS)
    n = len(p)
    df = pd.DataFrame({'date': JOURS, 'ville': ville})

    # Cible : condition de pluie R le jour J et pas de suite sèche éliminatoire S dans J+1..J+30
    r_mais, r_riz, s_mais, s_riz = (np.full(n, np.nan) for _ in range(4))
    for i in range(2, n - 30):
        suite = plus_longue_suite_seche(p[i + 1 : i + 31])
        r_mais[i] = float(p[i - 2 : i + 1].sum() >= 20)
        s_mais[i], s_riz[i] = float(suite <= 7), float(suite < 7)
        if i >= 4:
            fen = p[i - 4 : i + 1]
            r_riz[i] = float(fen.sum() >= 25 and (fen >= 1).sum() >= 3)
    df['y_mais'], df['y_riz'] = r_mais * s_mais, r_riz * s_riz
    df['S_mais'], df['S_riz'] = s_mais, s_riz

    # Variables observées : seulement les jours avant J
    sm, ta, ts, et = (
        e[c].to_numpy(float)
        for c in [
            'soil_moisture_0_to_7cm',
            'temperature_2m',
            'soil_temperature_0_to_7cm',
            'et0_fao_evapotranspiration',
        ]
    )
    an = JOURS.year.to_numpy()
    noms = [
        'pluie_j1',
        'pluie_2j',
        'pluie_4j',
        'jours_pluie_2j',
        'jours_pluie_4j',
        'pluie_7j',
        'pluie_30j',
        'jours_pluie_30j',
        'jours_depuis_pluie',
        'cumul_annee',
        'humidite_j1',
        'humidite_10j',
        'humidite_var3j',
        't_air_j1',
        't_sol_j1',
        'gradient_j1',
        'etp_j1',
        'etp_7j',
        'chaleur_mais_30j',
        'chaleur_riz_30j',
    ]
    F = {k: np.full(n, np.nan) for k in noms}
    F['cumul_annee'][0] = 0.0
    k = 99
    for i in range(1, n):
        x = p[i - 1]
        k = 0 if x >= 1 else min(k + 1, 99)
        F['jours_depuis_pluie'][i] = k
        F['pluie_j1'][i] = x
        if i >= 30:
            passe = p[:i]
            F['pluie_2j'][i] = passe[-2:].sum()
            F['pluie_4j'][i] = passe[-4:].sum()
            F['pluie_7j'][i] = passe[-7:].sum()
            F['pluie_30j'][i] = passe[-30:].sum()
            F['jours_pluie_2j'][i] = (passe[-2:] >= 1).sum()
            F['jours_pluie_4j'][i] = (passe[-4:] >= 1).sum()
            F['jours_pluie_30j'][i] = (passe[-30:] >= 1).sum()
            F['humidite_10j'][i] = sm[i - 10 : i].mean()
            F['humidite_var3j'][i] = sm[i - 1] - sm[i - 4]
            F['etp_7j'][i] = et[i - 7 : i].sum()
            F['chaleur_mais_30j'][i] = np.clip(ta[i - 30 : i] - 10, 0, None).sum()
            F['chaleur_riz_30j'][i] = np.clip(ta[i - 30 : i] - 12, 0, None).sum()
        debut = max(i - 400, 0)
        F['cumul_annee'][i] = p[debut:i][an[debut:i] == an[i]].sum()
        F['humidite_j1'][i] = sm[i - 1]
        F['t_air_j1'][i] = ta[i - 1]
        F['t_sol_j1'][i] = ts[i - 1]
        F['gradient_j1'][i] = ta[i - 1] - ts[i - 1]
        F['etp_j1'][i] = et[i - 1]
    for nom, valeurs in F.items():
        df[nom] = valeurs
    doy = JOURS.dayofyear.to_numpy()
    df['doy'] = doy
    df['jour_sin'], df['jour_cos'] = (
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
    )

    # Climatologie 1983-2014 de la cible et de S, lissée sur 15 jours
    hist = an <= 2014
    for c in CULTURES:
        for nom in ['y', 'S']:
            g = pd.Series(df[f'{nom}_{c}'].to_numpy()[hist])
            g = g.groupby(np.minimum(doy[hist], 365)).mean().reindex(range(1, 366))
            g = g.interpolate().bfill().ffill().to_numpy()
            lisse = np.convolve(np.concatenate([g[-7:], g, g[:7]]), np.ones(15) / 15, mode='valid')
            df[f'clim_{nom}_{c}'] = lisse[np.minimum(doy, 365) - 1]

    # Prévision : run émis à J-1, échéances 2 à 10 (J à J+8) ; à défaut run de J-2, échéances 3 à 11
    # (ce repli ne sert jamais dans les saisons de semis de 2015-2025)
    g = gfs[gfs['ville'] == ville].pivot(
        index='date_emission', columns='echeance_j', values='pluie_prevue_mm'
    )
    run1 = g.reindex(JOURS - pd.Timedelta(days=1)).reindex(columns=range(2, 11)).to_numpy(float)
    run2 = g.reindex(JOURS - pd.Timedelta(days=2)).reindex(columns=range(3, 12)).to_numpy(float)
    E = run1.copy()
    repli = np.isnan(E).any(1) & ~np.isnan(run2).any(1)
    E[repli] = run2[repli]
    df['repli'] = repli
    df['pp_j'], df['pp_j1'] = E[:, 0], E[:, 1]
    df['pp_5j'], df['pp_9j'] = E[:, :5].sum(1), E.sum(1)
    df['pp_jours_secs_9j'] = (E < 1).sum(1).astype(float)
    df['pp_suite_seche'] = [
        plus_longue_suite_seche(r[1:]) if not np.isnan(r).any() else np.nan for r in E
    ]
    manque = np.isnan(E).any(1)
    for col in ['pp_j', 'pp_j1', 'pp_5j', 'pp_9j', 'pp_jours_secs_9j', 'pp_suite_seche']:
        df.loc[manque, col] = np.nan
    df['cum_obs_prev_mais'] = df['pluie_2j'] + df['pp_j']
    df['cum_obs_prev_riz'] = df['pluie_4j'] + df['pp_j']

    # Règle (b) : critère de la cible appliqué à la pluie observée jusqu'à J-1 et à la prévision
    df['b_mais'] = (
        ((df['cum_obs_prev_mais'] >= 20) & (df['pp_suite_seche'] <= 7))
        .astype(float)
        .where(df['pp_j'].notna())
    )
    jours_pluie = df['jours_pluie_4j'] + (df['pp_j'] >= 1)
    df['b_riz'] = (
        ((df['cum_obs_prev_riz'] >= 25) & (jours_pluie >= 3) & (df['pp_suite_seche'] <= 6))
        .astype(float)
        .where(df['pp_j'].notna())
    )
    return df


TABLES = {v: construire(v) for v in VILLES}
print('tables construites en', round(time.time() - T0), 's')

OBS = [
    'pluie_j1',
    'pluie_2j',
    'pluie_4j',
    'jours_pluie_4j',
    'pluie_7j',
    'pluie_30j',
    'jours_pluie_30j',
    'jours_depuis_pluie',
    'cumul_annee',
    'humidite_j1',
    'humidite_10j',
    'humidite_var3j',
    't_air_j1',
    't_sol_j1',
    'gradient_j1',
    'etp_j1',
    'etp_7j',
    'jour_sin',
    'jour_cos',
]
PREVU = ['pp_j', 'pp_j1', 'pp_5j', 'pp_9j', 'pp_jours_secs_9j', 'pp_suite_seche']


def variables(c, avec_prevision):
    f = OBS + [f'chaleur_{c}_30j', f'clim_y_{c}', f'clim_S_{c}']
    if avec_prevision:
        f = f + PREVU + [f'cum_obs_prev_{c}']
    return f + ['site_korhogo']


def jeu(c, annees):
    morceaux = []
    for v in VILLES:
        d = TABLES[v]
        garde = (
            d['date'].dt.year.isin(annees)
            & (d['doy'] >= DEBUT_DECISION)
            & (d['doy'] <= FIN_DECISION)
        )
        g = d[garde].copy()
        g['site_korhogo'] = float(v == 'Korhogo')
        morceaux.append(g.dropna(subset=variables(c, True) + [f'y_{c}']))
    return pd.concat(morceaux).sort_values(['date', 'ville']).reset_index(drop=True)


JEUX = {(c, b): jeu(c, a) for c in CULTURES for b, a in (('app', APP), ('test', TEST))}


# %% Modèles, réglés et seuillés sur 2015-2020 seulement
def blocs(dates):
    u = np.array(sorted(pd.unique(dates)))
    return [
        (np.flatnonzero(np.isin(dates, u[tr])), np.flatnonzero(np.isin(dates, u[va])))
        for tr, va in TimeSeriesSplit(n_splits=5, gap=30).split(u)
    ]


def seuil_f1(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    i = int(np.argmax(f))
    return float((th[i] + th[i - 1]) / 2) if i > 0 else float(th[i])


def validation_croisee(fabrique, X, y, bl):
    hors_bloc, scores = np.full(len(y), np.nan), []
    for tr, va in bl:
        hors_bloc[va] = fabrique().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        scores.append(average_precision_score(y[va], hors_bloc[va]))
    return hors_bloc, np.mean(scores)


def foret(profondeur, feuille):
    return lambda: RandomForestClassifier(
        n_estimators=300,
        max_depth=profondeur,
        min_samples_leaf=feuille,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )


class APLRProba:
    """APLR avec predict_proba à deux colonnes, comme scikit-learn."""

    def __init__(self, interactions, noms):
        self.interactions, self.noms = interactions, noms

    def fit(self, X, y):
        self.m = APLRClassifier(
            random_state=0, verbosity=0, m=300, v=0.1, max_interaction_level=self.interactions
        )
        self.m.fit(X, [str(int(v)) for v in y], X_names=self.noms)
        return self

    def predict_proba(self, X):
        p = np.asarray(self.m.predict_class_probabilities(X))
        cats = list(self.m.get_categories())
        return p[:, [cats.index('0'), cats.index('1')]]


def choisir_et_predire(grille, Xa, ya, Xt, bl):
    """Garde le réglage de meilleure PR-AUC hors bloc, seuil au F1 maximal hors bloc."""
    res = [validation_croisee(fab, Xa, ya, bl) for fab in grille]
    j = int(np.argmax([s for _, s in res]))
    hors_bloc = res[j][0]
    ok = ~np.isnan(hors_bloc)
    seuil = seuil_f1(ya[ok], hors_bloc[ok])
    return grille[j]().fit(Xa, ya).predict_proba(Xt)[:, 1] >= seuil


def dans_la_saison(t, c):
    k = np.zeros(len(t), bool)
    jour = np.minimum(t['doy'].to_numpy(), 365)
    for v in VILLES:
        lo, hi = SAISON[(v, c)]
        k |= (t['ville'] == v).to_numpy() & (jour >= lo) & (jour <= hi)
    return k


scores = []
for c in CULTURES:
    app, test = JEUX[(c, 'app')], JEUX[(c, 'test')]
    ya, yt = app[f'y_{c}'].to_numpy(int), test[f'y_{c}'].to_numpy(int)
    bl = blocs(app['date'].to_numpy())
    P = {'(b)': test[f'b_{c}'].to_numpy() >= 0.5}

    # (c) : cumul k, jours de pluie n et fenêtre [a, b] au F1 maximal sur 2015-2020
    cumul = 'pluie_2j' if c == 'mais' else 'pluie_4j'
    nb_jours = 'jours_pluie_2j' if c == 'mais' else 'jours_pluie_4j'
    meilleur = (-1,)
    bornes = np.arange(DEBUT_DECISION, FIN_DECISION + 1, 5)
    for k in [0, 1, 2, 5, 8, 10, 12, 15, 18, 20, 25, 30, 40]:
        for n in [0] if c == 'mais' else [0, 1, 2, 3]:
            base = (app[cumul] >= k) & (app[nb_jours] >= n)
            for a in bornes:
                for b in bornes[bornes >= a]:
                    yp = (base & (app['doy'] >= a) & (app['doy'] <= b)).to_numpy()
                    vp = (yp & (ya == 1)).sum()
                    f = 2 * vp / max(yp.sum() + ya.sum(), 1)
                    if f > meilleur[0]:
                        meilleur = (f, k, n, a, b)
    _, k, n, a, b = meilleur
    print(c, '(c) réglée sur 2015-2020 :', dict(k=k, n=n, a=int(a), b=int(b)))
    P['(c)'] = (
        (test[cumul] >= k) & (test[nb_jours] >= n) & (test['doy'] >= a) & (test['doy'] <= b)
    ).to_numpy()

    # (a) climatologie, seuil au F1 maximal sur 2015-2020
    P['(a)'] = test[f'clim_y_{c}'].to_numpy() >= seuil_f1(ya, app[f'clim_y_{c}'].to_numpy())

    # Forêts aléatoires sans et avec prévision, modèle commun aux deux sites
    for avec in (False, True):
        F = variables(c, avec)
        grille = [foret(p, f) for p in (5, 10) for f in (3, 10)]
        nom = '(f) Forêt' if avec else '(e) Forêt'
        P[nom] = choisir_et_predire(grille, app[F].to_numpy(float), ya, test[F].to_numpy(float), bl)

    # EBM et APLR avec prévision
    F = variables(c, True)
    Xa, Xt = app[F].to_numpy(float), test[F].to_numpy(float)
    grille_ebm = [
        lambda i=i: ExplainableBoostingClassifier(
            feature_names=F, interactions=i, outer_bags=4, random_state=0, n_jobs=-1
        )
        for i in (0, 5)
    ]
    P['(f) EBM'] = choisir_et_predire(grille_ebm, Xa, ya, Xt, bl)
    P['(f) APLR'] = choisir_et_predire(
        [lambda i=i: APLRProba(i, F) for i in (0, 1)], Xa, ya, Xt, bl
    )

    saison = dans_la_saison(test, c)
    for v in VILLES + ['Deux sites']:
        kv = saison & ((test['ville'] == v).to_numpy() if v in VILLES else True)
        for nom, yp in P.items():
            scores.append(
                {
                    'Culture': c,
                    'Ville': v,
                    'Approche': nom,
                    'jours': int(kv.sum()),
                    'jours_fav': int(yt[kv].sum()),
                    'F1': f1_score(yt[kv], yp[kv]),
                }
            )
    print(c, 'modèles faits en', round(time.time() - T0), 's')
scores = pd.DataFrame(scores)

# %% Comparaison avec les fichiers de l'essai final
lignes = []


def ajouter(controle, culture, ville, element, second, essai):
    lignes.append(
        {
            'Contrôle': controle,
            'Culture': culture,
            'Ville': ville,
            'Élément': element,
            'second code': second,
            'essai final': essai,
            'écart': second - essai,
        }
    )


# Cible : part des jours favorables et jours sans cible, par période
parts = pd.read_csv(RESULTATS / 'essai_final_parts_favorables.csv')
parts = parts[parts['Source'] == 'TAMSAT']
for _, r in parts.iterrows():
    d = TABLES[r['Ville']]
    an = d['date'].dt.year
    garde = (an <= 2014) if r['Période'] == '1983-2014' else (an >= 2015)
    y = d.loc[garde, f'y_{r["Culture"]}']
    cle = ('cible', r['Culture'], r['Ville'])
    ajouter(*cle, f'part fav % {r["Période"]}', 100 * y.mean(), r['part_fav_%'])
    ajouter(*cle, f'jours sans cible {r["Période"]}', y.isna().sum(), r['jours_cible_NaN'])

# Jeux d'apprentissage et de test : lignes et jours favorables (deux sites)
tailles = pd.read_csv(RESULTATS / 'essai_final_tailles_jeux.csv')
tailles = tailles[tailles['Source'] == 'TAMSAT']
for r in tailles.itertuples():
    d = JEUX[(r.Culture, r.Bloc)]
    ajouter('jeux', r.Culture, 'Deux sites', f'lignes {r.Bloc}', len(d), r.lignes)
    y = d[f'y_{r.Culture}']
    ajouter('jeux', r.Culture, 'Deux sites', f'jours fav {r.Bloc}', y.sum(), r.positifs)

# Scores de test dans la saison de semis admissible
NOMS_ESSAI = {
    '(a)': '(a) Climatologie',
    '(b)': '(b) Règle sur prévision brute',
    '(c)': '(c) Règle sans prévision réglée',
    '(e) Forêt': '(e) Forêt aléatoire sans prévision',
    '(f) Forêt': '(f) Forêt aléatoire avec prévision',
    '(f) EBM': '(f) EBM avec prévision',
    '(f) APLR': '(f) APLR avec prévision',
}
essai = pd.read_csv(RESULTATS / 'essai_final_scores_test.csv')
essai = essai[(essai['Source'] == 'TAMSAT') & (essai['Périmètre'] == 'saison')]
essai = essai.set_index(['Culture', 'Ville', 'Approche'])
for r in scores.itertuples():
    nom = NOMS_ESSAI[r.Approche]
    e = essai.loc[(r.Culture, r.Ville, nom)]
    if r.Approche == '(a)':
        ajouter('test', r.Culture, r.Ville, 'jours fav en saison', r.jours_fav, e['jours fav'])
    ajouter('test', r.Culture, r.Ville, f'F1, {nom}', r.F1, e['F1'])

comparaison = pd.DataFrame(lignes)
comparaison.to_csv(RESULTATS / 'verification_second_code.csv', index=False)

cible = comparaison[comparaison['Contrôle'] != 'test']
f1 = comparaison[comparaison['Élément'].str.startswith('F1')]
ebm = f1['Élément'].str.contains('EBM')
print(f'cible et jeux : écart maximal {cible["écart"].abs().max():.2g}')
print(f'F1 hors EBM : écart maximal {f1.loc[~ebm, "écart"].abs().max():.3f}')
print(f"F1 de l'EBM : écart maximal {f1.loc[ebm, 'écart'].abs().max():.3f}")
print(f1.round(3).to_string(index=False))
print('durée', round(time.time() - T0), 's')

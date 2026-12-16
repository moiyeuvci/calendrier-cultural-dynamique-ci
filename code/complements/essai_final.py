"""Essai final : la pluie prévue par GFS comme variable de décision pour le semis.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Question : un modèle qui reçoit la pluie prévue par GFS identifie-t-il mieux les jours favorables au
semis que la même règle agroclimatique appliquée à la prévision brute, ou qu'une règle simple sans
prévision réglée sur l'apprentissage ?

Protocole :
- découpage fait en premier : apprentissage 2015-2020, test 2021-2025 ; 1983-2014 sert seulement
  d'historique (climatologies, saisons de semis), jamais de test ;
- cible publiée calculée avec la pluie TAMSAT v3.1 (maille ERA5 de 0,25 degré, jours manquants de
  1983-1996 remplis par le champ rfe_filled de TAMSAT) ; CHIRPS et ERA5 en variantes de contrôle ;
- variables connues pour décider du semis le jour J : pluie observée jusqu'à J-1, état ERA5-Land de
  J-1, climatologies 1983-2014 et pluie prévue par le run GFS de 00 h UTC émis le jour J-1 ;
- toute la mise au point (hyperparamètres, modèle par site ou commun, seuils des règles et seuil de
  décision) sur 2015-2020 ; empreinte du script écrite avant le test ; test lu une fois (section 9).

Sections du mémoire : 2.3 à 2.9, chapitres 3 et 4, Annexes A à C et G.5 à G.10.
Entrées : data/raw/data_era5_complet.csv (notebook 01), data/raw/tamsat_v31/ et data/raw/chirps_v2/
          (telecharger_tamsat.py, telecharger_chirps.py), data/raw/gfs/gfs_pluie_prevue_2015_2025.csv
          (scripts GFS de code/complements/).
Sorties : data/outputs/results/essai_final_*.csv et essai_final_protocole.txt (une ligne ajoutée à
          chaque exécution).
Exécution, depuis la racine du dépôt :
    python code/complements/essai_final.py
Mode de vérification du code (ESSAI_FINAL_MODE=dev) : prévisions simulées à partir de TAMSAT, découpage
interne 2015-2018 / 2019-2020, sorties dans data/outputs/results/essai_final_dev/ ; aucun de ses
chiffres n'est un résultat.
"""

# %%
import hashlib
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from aplr import APLRClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings('ignore')
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 60)
pd.set_option('display.max_rows', 400)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
FICHIER_PREV = ROOT / 'data/raw/gfs/gfs_pluie_prevue_2015_2025.csv'

MODE = os.environ.get('ESSAI_FINAL_MODE', 'reel')  # 'reel' ou 'dev' (prévisions simulées)
DECOUPAGE = os.environ.get('ESSAI_FINAL_DECOUPAGE', 'principal')  # 'principal' ou 'repli'
if MODE == 'dev':
    ANNEES_APP, ANNEES_TEST = list(range(2015, 2019)), [2019, 2020]
    SORTIE = ROOT / 'data/outputs/results/essai_final_dev'
elif DECOUPAGE == 'repli':  # seulement si les runs 2015-2020 restent indisponibles
    ANNEES_APP, ANNEES_TEST = [2021, 2022, 2023], [2024, 2025]
    SORTIE = ROOT / 'data/outputs/results/essai_final_repli'
else:
    ANNEES_APP, ANNEES_TEST = list(range(2015, 2021)), list(range(2021, 2026))
    SORTIE = ROOT / 'data/outputs/results'
SORTIE.mkdir(parents=True, exist_ok=True)
ANNEE_FIN_HIST = 2014  # 1983-2014 : historique (climatologies) ; jamais évalué

SEC_MM = 1.0
HORIZON = 30
VILLES = ['Bouaké', 'Korhogo']
CULTURES = ['mais', 'riz']
SOURCES = [
    'TAMSAT',
    'TAMSAT local',
    'CHIRPS',
    'ERA5',
]  # TAMSAT (maille) = source principale de la cible
H_PREV = 9  # jours prévus utilisés : J..J+8 (échéances 2 à 10 du run de J-1, disponibles pour toutes les versions)
RNG = np.random.default_rng(2026)
T0 = time.time()
print('mode', MODE, '| découpage', DECOUPAGE, '| apprentissage', ANNEES_APP, '| test', ANNEES_TEST)
if MODE == 'dev':
    print("*** MODE DÉVELOPPEMENT : PRÉVISIONS SIMULÉES, AUCUN CHIFFRE N'EST UN RÉSULTAT ***")

# %% [markdown]
# ## 1. Cible publiée, puis version paramétrable
#
# Maïs : Sivakumar (1988), au moins 20 mm sur J-2..J, pas de suite de plus de 7 jours secs dans
# J+1..J+30. Riz : Stern et al. (1981), définition du Tableau 1 de Kouadio et al. (2026), au moins
# 25 mm sur J-4..J dont au moins 3 jours de pluie, pas de suite de 7 jours secs ou plus dans J+1..J+30.
# Jour sec : moins de 1 mm. La cible se décompose en R (condition de pluie remplie le jour J) et
# S (pas de suite sèche éliminatoire dans les 30 jours suivants) : cible = R et S.

# %%


def plus_longue_suite_seche_suivante(p, sec_mm=SEC_MM, horizon=HORIZON):
    """Pour chaque jour i, plus longue suite de jours secs dans i+1..i+horizon (NaN si incomplet)."""
    n = len(p)
    sec = (np.asarray(p) < sec_mm).astype(int)
    out = np.full(n, np.nan)
    for i in range(n - horizon):
        run = best = 0
        for j in range(i + 1, i + horizon + 1):
            if sec[j]:
                run += 1
                if run > best:
                    best = run
            else:
                run = 0
        out[i] = best
    return out


def condition_pluie(p, culture, sec_mm=SEC_MM):
    """Condition de pluie publiée, évaluée sur la fenêtre qui se termine au jour de la série p."""
    s = pd.Series(np.asarray(p, float))
    if culture == 'mais':  # Sivakumar (1988) : 20 mm en 3 jours
        cumul = s.rolling(3).sum()
        ok = cumul >= 20
    else:  # Stern et al. (1981) : 25 mm en 5 jours, dont au moins 3 jours de pluie
        cumul = s.rolling(5).sum()
        jours = (s >= sec_mm).astype(float).rolling(5).sum()
        ok = (cumul >= 25) & (jours >= 3)
    ok = ok.astype(float).to_numpy()
    ok[cumul.isna().to_numpy()] = np.nan
    return ok


def cible(p, culture, sec_mm=SEC_MM):
    """1 si la condition de pluie est remplie le jour J et qu'aucune longue suite sèche ne suit."""
    suite = plus_longue_suite_seche_suivante(p, sec_mm)
    pluie_ok = condition_pluie(p, culture, sec_mm)
    sec_ok = suite <= 7 if culture == 'mais' else suite < 7  # plus de 7 jours / 7 jours ou plus
    y = ((pluie_ok == 1) & sec_ok).astype(float)
    y[np.isnan(suite) | np.isnan(pluie_ok)] = np.nan
    return y


# Paramètres de la cible (paramétrable si la définition de Stern devait changer)
PARAM = {
    'mais': {
        'fenetre': 3,
        'seuil_mm': 20.0,
        'n_jours_pluie': 0,
        'suite_max': 7,
    },  # suite <= 7 admise
    'riz': {
        'fenetre': 5,
        'seuil_mm': 25.0,
        'n_jours_pluie': 3,
        'suite_max': 6,
    },  # suite <= 6 admise
}


def composantes(p, culture, sec_mm=SEC_MM):
    """R, S et cible avec les paramètres de PARAM ; NaN dès qu'une pluie nécessaire manque."""
    q = PARAM[culture]
    s = pd.Series(np.asarray(p, float))
    cumul = s.rolling(q['fenetre']).sum()
    jours = (s >= sec_mm).astype(float).where(s.notna()).rolling(q['fenetre']).sum()
    R = ((cumul >= q['seuil_mm']) & (jours >= q['n_jours_pluie'])).astype(float).to_numpy()
    R[cumul.isna().to_numpy()] = np.nan
    suite = plus_longue_suite_seche_suivante(s.fillna(0).to_numpy(), sec_mm)
    manque_apres = s.isna()[::-1].astype(float).rolling(HORIZON).max()[::-1].shift(-1).to_numpy()
    suite[(manque_apres != 0) | np.isnan(manque_apres)] = np.nan
    S = (suite <= q['suite_max']).astype(float)
    S[np.isnan(suite)] = np.nan
    y = ((R == 1) & (S == 1)).astype(float)
    y[np.isnan(R) | np.isnan(S)] = np.nan
    return R, S, y, suite


# Contrôle : la version paramétrable redonne exactement la cible publiée
_p = RNG.gamma(0.4, 9.0, 3000) * (RNG.random(3000) < 0.5)
for _c in CULTURES:
    _R, _S, _y, _ = composantes(_p, _c)
    assert np.array_equal(np.nan_to_num(_y, nan=-1), np.nan_to_num(cible(_p, _c), nan=-1)), _c
    assert np.array_equal(
        np.nan_to_num(_R, nan=-1), np.nan_to_num(condition_pluie(_p, _c), nan=-1)
    ), _c
print('Cible paramétrable identique à la cible publiée.')

# %% [markdown]
# ## 2. Données brutes et découpage
#
# Pluie : TAMSAT v3.1 (maille ; fenêtre « local » de ±0,03° en sensibilité), CHIRPS v2 (maille), ERA5 (fichier du projet). État du sol et de
# l'air : ERA5 / ERA5-Land du fichier du projet. Prévisions : GFS 0,25 degré, runs 00Z.
# Le découpage par années est fixé ici, avant tout calcul ; les lignes de test ne servent qu'à la
# section 9.

# %%
era = pd.read_csv(ROOT / 'data/raw/data_era5_complet.csv', parse_dates=['date'])
era = era.sort_values(['ville', 'date']).reset_index(drop=True)
tam = pd.read_csv(ROOT / 'data/raw/tamsat_v31/tamsat_v31_journalier.csv', parse_dates=['date'])
tam_local = tam[tam['echelle'] == 'local']
tam = tam[tam['echelle'] == 'maille']
chi = pd.read_csv(ROOT / 'data/raw/chirps_v2/chirps_v2_journalier.csv', parse_dates=['date'])
chi = chi[chi['echelle'] == 'maille']
JOURS = pd.date_range('1983-01-01', '2025-12-31', freq='D')

PLUIE, MANQUANTS = {}, {}
for v in VILLES:
    t = tam[tam['ville'] == v].set_index('date').sort_index()
    MANQUANTS[v] = int(t['rfe'].reindex(JOURS).isna().sum())
    # Jours manquants de TAMSAT (tous en 1983-1996) : champ rfe_filled (climatologie TAMSAT)
    PLUIE[('TAMSAT', v)] = t['rfe'].fillna(t['rfe_filled']).reindex(JOURS)
    tl = tam_local[tam_local['ville'] == v].set_index('date').sort_index()
    PLUIE[('TAMSAT local', v)] = tl['rfe'].fillna(tl['rfe_filled']).reindex(JOURS)
    PLUIE[('CHIRPS', v)] = chi[chi['ville'] == v].set_index('date')['precipitation'].reindex(JOURS)
    PLUIE[('ERA5', v)] = era[era['ville'] == v].set_index('date')['precipitation'].reindex(JOURS)
for k, s in PLUIE.items():
    assert s.notna().all(), k
print(
    'Jours TAMSAT manquants remplis par rfe_filled :',
    MANQUANTS,
    '| années :',
    sorted(set(tam.loc[tam['rfe'].isna(), 'date'].dt.year)),
)
ETAT = {v: era[era['ville'] == v].set_index('date').reindex(JOURS) for v in VILLES}


def bloc_de(dates):
    a = pd.DatetimeIndex(dates).year
    return np.where(
        a <= ANNEE_FIN_HIST,
        'hist',
        np.where(np.isin(a, ANNEES_APP), 'app', np.where(np.isin(a, ANNEES_TEST), 'test', 'hors')),
    )


# %% [markdown]
# ### Prévisions GFS : définition des échéances et alignement
#
# D'après l'assemblage des prévisions GFS, le run 00Z émis le jour D couvre, pour l'échéance j,
# la fenêtre [D + (j-1) jours 00Z ; D + j jours 00Z[ : date_valide = D + (j-1) jours, et l'échéance 1
# est le jour d'émission lui-même. Le soir de J-1, le run le plus récent est celui émis à 00Z le jour
# J-1 (diffusé vers 04-05 h UTC). Ses échéances 2, 3, ..., 10 couvrent J, J+1, ..., J+8. On s'arrête à
# J+8 parce que les runs antérieurs à GFS v15 (12/06/2019) n'ont que 10 échéances : les cumuls
# « J..J+9 » demandés deviennent donc J..J+8 pour garder la même définition sur toutes les années.
# Si le run de J-1 manque, on prend celui de J-2 (échéances 3 à 11 si elles existent).
#
# Convention horaire retenue. Le jour TAMSAT est un cumul de 06 h à 06 h UTC (images infrarouges
# « from 06:00 to 06:00 the following day », Maidment et al., 2017, Scientific Data 4:170063). La
# décision est donc placée au matin du jour J, à 06 h UTC : on connaît la pluie TAMSAT jusqu'au jour
# J-1 complet, l'état ERA5 jusqu'au jour J-1 (jour civil UTC) et le run GFS émis à 00 h UTC le jour J-1.
# Le run de J 00 h UTC est souvent publié avant 06 h UTC, mais ce n'est pas garanti : on ne le prend pas.
# L'échéance 2 du run de J-1 (00 h UTC J -> 00 h UTC J+1) recouvre 18 h sur 24 du jour TAMSAT J ;
# ce décalage de 6 h est une source d'erreur de la prévision brute que le modèle peut en partie corriger.
# Les runs GFS du 1er février au 22 mars 2021 sont encore en v15 : le test est presque tout en v16.

# %%


def simuler_previsions():
    """Prévisions FACTICES pour le mode développement : TAMSAT bruité, biais de bruine. Jamais un résultat."""
    rng = np.random.default_rng(7)
    lignes = []
    for v in VILLES:
        p = PLUIE[('TAMSAT', v)]
        for a in range(2015, 2021):
            for d in pd.date_range(f'{a}-02-01', f'{a}-09-30'):
                nech = 10 if d <= pd.Timestamp('2019-06-12') else 16
                for j in range(1, nech + 1):
                    obs = p.get(d + pd.Timedelta(days=j - 1), 0.0)
                    bruit = rng.lognormal(0, 0.5 + 0.1 * j)
                    val = max(
                        0.0,
                        0.6 * obs * bruit
                        + rng.gamma(0.8, 2.0)
                        - 0.5
                        + (rng.random() < 0.1) * rng.gamma(1, 15),
                    )
                    lignes.append(
                        (v, d, j, d + pd.Timedelta(days=j - 1), round(val, 2), 'SIMULATION', 'sim')
                    )
    return pd.DataFrame(
        lignes,
        columns=[
            'ville',
            'date_emission',
            'echeance_j',
            'date_valide',
            'pluie_prevue_mm',
            'source',
            'version_gfs',
        ],
    )


if MODE == 'dev':
    PREV = simuler_previsions()
else:
    PREV = pd.read_csv(FICHIER_PREV, parse_dates=['date_emission', 'date_valide'])
    PREV['ville'] = PREV['ville'].replace({'Bouake': 'Bouaké'})
# Vérification de la définition des échéances
assert (
    PREV['date_valide'] == PREV['date_emission'] + pd.to_timedelta(PREV['echeance_j'] - 1, unit='D')
).all()
assert not PREV.duplicated(['ville', 'date_emission', 'echeance_j']).any()
assert set(PREV['ville']) <= set(VILLES), set(PREV['ville'])
PREV_LARGE = {
    v: g.pivot(index='date_emission', columns='echeance_j', values='pluie_prevue_mm').reindex(
        columns=range(1, 17)
    )
    for v, g in PREV.groupby('ville')
}
VERSION = PREV.drop_duplicates('date_emission').set_index('date_emission')['version_gfs']
cov = PREV.groupby([PREV['date_emission'].dt.year, 'ville'])['date_emission'].nunique().unstack()
print('runs disponibles par année et ville :')
print(cov.to_string())
print(
    'versions GFS :',
    PREV.groupby('version_gfs')['date_emission'].agg(['min', 'max']).astype(str).to_string(),
)

# %% [markdown]
# ## 3. Variables connues le soir de J-1

# %%


def variables_observees(p, etat, dates):
    """Variables du jour J calculées avec la pluie et l'état connus jusqu'à J-1."""
    p = pd.Series(np.asarray(p, float))
    pl = p.shift(1)
    f = pd.DataFrame(index=p.index)
    f['pluie_j1'] = pl
    f['pluie_2j'] = pl.rolling(2).sum()  # J-2..J-1
    f['pluie_4j'] = pl.rolling(4).sum()  # J-4..J-1
    f['jours_pluie_2j'] = (pl >= SEC_MM).astype(float).where(pl.notna()).rolling(2).sum()
    f['jours_pluie_4j'] = (pl >= SEC_MM).astype(float).where(pl.notna()).rolling(4).sum()
    f['pluie_7j'] = pl.rolling(7).sum()
    f['pluie_30j'] = pl.rolling(30).sum()
    f['jours_pluie_30j'] = (pl >= SEC_MM).astype(float).where(pl.notna()).rolling(30).sum()
    jours, k = [], 99
    for x in pl.to_numpy():
        if np.isnan(x):
            jours.append(np.nan)
            continue
        k = 0 if x >= SEC_MM else min(k + 1, 99)
        jours.append(k)
    f['jours_depuis_pluie'] = jours
    annee = pd.Series(pd.DatetimeIndex(dates).year)
    f['cumul_annee'] = p.groupby(annee).cumsum() - p
    sm = pd.Series(etat['soil_moisture_0_to_7cm'].to_numpy()).shift(1)
    f['humidite_j1'] = sm
    f['humidite_10j'] = sm.rolling(10).mean()
    f['humidite_var3j'] = sm - sm.shift(3)
    t = pd.Series(etat['temperature_2m'].to_numpy()).shift(1)
    f['t_air_j1'] = t
    f['t_sol_j1'] = pd.Series(etat['soil_temperature_0_to_7cm'].to_numpy()).shift(1)
    f['gradient_j1'] = f['t_air_j1'] - f['t_sol_j1']
    e = pd.Series(etat['et0_fao_evapotranspiration'].to_numpy()).shift(1)
    f['etp_j1'] = e
    f['etp_7j'] = e.rolling(7).sum()
    f['chaleur_mais_30j'] = (t - 10).clip(lower=0).rolling(30).sum()
    f['chaleur_riz_30j'] = (t - 12).clip(lower=0).rolling(30).sum()
    doy = pd.DatetimeIndex(dates).dayofyear
    f['jour_sin'] = np.sin(2 * np.pi * doy / 365.25)
    f['jour_cos'] = np.cos(2 * np.pi * doy / 365.25)
    return f


def suite_seche_max(M, sec_mm=SEC_MM):
    """Plus longue suite de valeurs < sec_mm sur chaque ligne (NaN si la ligne contient un NaN)."""
    out = np.zeros(len(M))
    run = np.zeros(len(M))
    for j in range(M.shape[1]):
        run = np.where(M[:, j] < sec_mm, run + 1, 0)
        out = np.maximum(out, run)
    out[np.isnan(M).any(1)] = np.nan
    return out


def variables_prevues(dates, prev_v):
    """Pluie prévue pour J..J+8 par le run émis le jour J-1 (repli : run de J-2)."""
    dates = pd.DatetimeIndex(dates)
    r1 = prev_v.reindex(dates - pd.Timedelta(days=1))
    E = r1[list(range(2, 2 + H_PREV))].to_numpy(float)  # échéances 2..10 -> J..J+8
    age = np.where(np.isnan(E).any(1), np.nan, 1.0)
    r2 = prev_v.reindex(dates - pd.Timedelta(days=2))
    E2 = r2[list(range(3, 3 + H_PREV))].to_numpy(float)  # échéances 3..11 -> J..J+8
    rep = np.isnan(age) & ~np.isnan(E2).any(1)
    E[rep], age[rep] = E2[rep], 2.0
    emis = np.where(
        age == 1,
        dates - pd.Timedelta(days=1),
        np.where(age == 2, dates - pd.Timedelta(days=2), pd.NaT),
    )
    f = pd.DataFrame(index=range(len(dates)))
    f['pp_j'] = E[:, 0]
    f['pp_j1'] = E[:, 1]
    f['pp_5j'] = E[:, :5].sum(1)  # J..J+4
    f['pp_9j'] = E[:, :H_PREV].sum(1)  # J..J+8
    f['pp_jours_secs_9j'] = (E < SEC_MM).sum(1).astype(float)
    f['pp_suite_seche'] = suite_seche_max(E[:, 1:])  # suite sèche prévue dans J+1..J+8
    f.loc[np.isnan(age), :] = np.nan
    f['pp_age_run'] = age
    return f, pd.to_datetime(pd.Series(emis))


class Climatologie:
    """Part des jours (cible, R ou S) par jour de l'année sur 1983-2014, lissée sur 15 jours."""

    def fit(self, y, doy):
        ok = ~np.isnan(y)
        t = pd.DataFrame({'doy': np.minimum(doy[ok], 365), 'y': y[ok]}).groupby('doy')['y'].mean()
        t = t.reindex(range(1, 366)).interpolate().bfill().ffill()
        ext = pd.concat([t.iloc[-7:], t, t.iloc[:7]])
        self.table = ext.rolling(15, center=True).mean().iloc[7:-7]
        return self

    def proba(self, doy):
        return self.table.reindex(np.minimum(np.asarray(doy), 365)).to_numpy()


def construire(source, ville, prev_v):
    """Tableau journalier 1983-2025 : variables (passé seul), prévision du run de J-1, R, S, cible."""
    p = PLUIE[(source, ville)].to_numpy(float)
    f = variables_observees(p, ETAT[ville], JOURS)
    g, emis = variables_prevues(JOURS, prev_v)
    d = pd.concat([pd.DataFrame({'date': JOURS, 'ville': ville, 'pluie_obs': p}), f, g], axis=1)
    d['emission_run'] = emis.to_numpy()
    d['doy'] = JOURS.dayofyear
    d['bloc'] = bloc_de(JOURS)
    for c in CULTURES:
        R, S, y, suite = composantes(p, c)
        d[f'R_{c}'], d[f'S_{c}'], d[f'cible_{c}'], d[f'suite_{c}'] = R, S, y, suite
        # Climatologies estimées sur 1983-2014 seulement
        h = (d['bloc'] == 'hist').to_numpy()
        for nom in ('cible', 'R', 'S'):
            d[f'clim_{nom}_{c}'] = (
                Climatologie()
                .fit(d[f'{nom}_{c}'].to_numpy()[h], d['doy'].to_numpy()[h])
                .proba(d['doy'].to_numpy())
            )
        q = PARAM[c]
        cum_obs = d['pluie_2j' if q['fenetre'] == 3 else 'pluie_4j']
        nj_obs = d['jours_pluie_2j' if q['fenetre'] == 3 else 'jours_pluie_4j']
        d[f'cum_obs_{c}'], d[f'nj_obs_{c}'] = cum_obs, nj_obs
        # Cumul observé jusqu'à J-1 + pluie prévue pour J : la fenêtre de la condition de pluie
        d[f'cum_obs_prev_{c}'] = cum_obs + d['pp_j']
        d[f'nj_obs_prev_{c}'] = nj_obs + (d['pp_j'] >= SEC_MM).astype(float).where(
            d['pp_j'].notna()
        )
        # (b) règle conventionnelle sur la prévision brute : la pluie prévue pour J complète la condition
        # de pluie et aucune suite sèche éliminatoire n'est prévue sur J+1..J+8
        Rb = (d[f'cum_obs_prev_{c}'] >= q['seuil_mm']) & (
            d[f'nj_obs_prev_{c}'] >= q['n_jours_pluie']
        )
        Sb = d['pp_suite_seche'] <= q['suite_max']
        d[f'regle_brute_{c}'] = (Rb & Sb).astype(float).where(d['pp_j'].notna())
    return d


# %% [markdown]
# ### Contrôle automatique de fuite par perturbation
#
# On modifie toutes les mesures (pluie, humidité, températures, ETP) à partir d'un jour J et tous
# les runs émis le jour J ou après, puis on vérifie que les variables et la règle (b) des jours
# 0..J restent identiques. Un second contrôle vérifie que chaque ligne n'utilise qu'un run émis
# au plus tard la veille.

# %%
v0 = 'Bouaké'
d0 = construire('TAMSAT', v0, PREV_LARGE[v0])
COLS_X = [
    c
    for c in d0.columns
    if c not in ('date', 'ville', 'pluie_obs', 'bloc', 'emission_run', 'doy')
    and not c.startswith(('R_', 'S_', 'cible_', 'suite_'))
]
mesures = [
    'soil_moisture_0_to_7cm',
    'temperature_2m',
    'soil_temperature_0_to_7cm',
    'et0_fao_evapotranspiration',
]
idx_prev = np.flatnonzero(d0['pp_j'].notna().to_numpy())
for J in RNG.choice(idx_prev[idx_prev > 400], 12, replace=False):
    dJ = JOURS[J]
    p_sauv, e_sauv = PLUIE[('TAMSAT', v0)].copy(), ETAT[v0].copy()
    PLUIE[('TAMSAT', v0)] = p_sauv.where(
        p_sauv.index < dJ, p_sauv * RNG.uniform(0, 5) + RNG.uniform(1, 40)
    )
    e2 = e_sauv.copy()
    e2.loc[e2.index >= dJ, mesures] = e2.loc[e2.index >= dJ, mesures] * RNG.uniform(0.5, 2) + 3
    ETAT[v0] = e2
    pv = PREV_LARGE[v0].copy()
    pv.loc[pv.index >= dJ] = pv.loc[pv.index >= dJ] * RNG.uniform(0, 5) + RNG.uniform(1, 40)
    d2 = construire('TAMSAT', v0, pv)
    PLUIE[('TAMSAT', v0)], ETAT[v0] = p_sauv, e_sauv
    a, b = d0.loc[:J, COLS_X].to_numpy(float), d2.loc[:J, COLS_X].to_numpy(float)
    assert np.allclose(a, b, equal_nan=True), (
        J,
        [c for c in COLS_X if not np.allclose(d0.loc[:J, c], d2.loc[:J, c], equal_nan=True)],
    )
ok = d0['emission_run'].notna()
assert (d0.loc[ok, 'emission_run'] <= d0.loc[ok, 'date'] - pd.Timedelta(days=1)).all()
assert (d0.loc[ok, 'pp_age_run'] >= 1).all()
print(
    "Contrôle de fuite réussi : 12 perturbations ; aucun run émis le jour J ou après n'entre dans les variables de J."
)

# %%
TAB = {
    (s, v): construire(s, v, PREV_LARGE.get(v, pd.DataFrame(columns=range(1, 17))))
    for s in SOURCES
    for v in VILLES
}
parts = []
for (s, v), d in TAB.items():
    for c in CULTURES:
        for nom, k in (
            ('1983-2014', d['bloc'] == 'hist'),
            ('2015-2025', d['date'].dt.year >= 2015),
        ):
            parts.append(
                {
                    'Source': s,
                    'Ville': v,
                    'Culture': c,
                    'Période': nom,
                    'part_fav_%': 100 * d.loc[k, f'cible_{c}'].mean(),
                    'jours_cible_NaN': int(d.loc[k, f'cible_{c}'].isna().sum()),
                }
            )
parts = pd.DataFrame(parts)
parts.to_csv(SORTIE / 'essai_final_parts_favorables.csv', index=False)
print(
    parts.pivot_table(index=['Source', 'Ville', 'Culture'], columns='Période', values='part_fav_%')
    .round(1)
    .to_string()
)
# Recoupement avec les parts calculées par les contrôles de la cible (TAMSAT maille comblé)
ATTENDU = {
    ('Bouaké', 'mais'): (11.0, 11.4),
    ('Bouaké', 'riz'): (12.1, 14.1),
    ('Korhogo', 'mais'): (16.2, 16.2),
    ('Korhogo', 'riz'): (20.6, 19.7),
}
for (v, c), (h, t) in ATTENDU.items():
    x = parts[(parts.Source == 'TAMSAT') & (parts.Ville == v) & (parts.Culture == c)].set_index(
        'Période'
    )['part_fav_%']
    assert abs(x['1983-2014'] - h) < 0.15 and abs(x['2015-2025'] - t) < 0.15, (v, c, x.to_dict())
print('Parts favorables TAMSAT conformes aux contrôles de la cible.')

# %% [markdown]
# ## 4. Saisons de semis admissibles, vérifiées sur 1983-2020 (sans regarder le test)
#
# Bornes de départ : saisons du mémoire (4.2.2), fixées d'après le CNRA et les pratiques publiées.
# Vérification par la durée du cycle, refaite sur 1983-2020 seulement, avec la méthode du mémoire
# (Kouassi et al., 2020) : réserve de 70 mm pleine au 30 septembre, remplie par la pluie (TAMSAT) et
# vidée par l'ETP (ERA5) ; la saison des pluies finit le premier jour, dès le 1er octobre, où la
# réserve est vide. Un semis au dernier jour de la saison doit arriver à maturité (maïs 105 j, riz
# 110 j) avant cette fin au moins 4 années sur 5 ; sinon la fin de la saison est avancée à la
# dernière date qui respecte ce critère. Variante descriptive : « fenêtre de démarrage », entre les
# 10e et 90e centiles du premier jour favorable (cible TAMSAT) à partir du 2 février, 1983-2020.

# %%
SAISON_CNRA = {
    ('Bouaké', 'mais'): ((3, 1), (5, 31)),
    ('Bouaké', 'riz'): ((6, 1), (7, 5)),
    ('Korhogo', 'mais'): ((5, 21), (7, 9)),
    ('Korhogo', 'riz'): ((6, 1), (7, 4)),
}
CYCLE = {'mais': 105, 'riz': 110}
TRAD = {'mais': {'Bouaké': [3, 4], 'Korhogo': [6, 7]}, 'riz': {'Bouaké': [6], 'Korhogo': [6]}}
DEBUT_DECISION, FIN_DECISION = (
    33,
    274,
)  # 2 février - 1er octobre (runs émis du 1er février au 30 septembre)
ANNEES_SAISON = list(range(1983, min(ANNEES_TEST)))


def fin_de_saison(pluie, etp, annees, reserve_max=70.0, seuil=0.05):
    """Premier jour, dès le 1er octobre, où la réserve de 70 mm (pleine le 30 septembre) est vide."""
    fins = {}
    for a in annees:
        k = (pluie.index >= pd.Timestamp(a, 10, 1)) & (pluie.index.year == a)
        w, fin = reserve_max, pd.NaT
        for d, p, e in zip(pluie.index[k], pluie[k], etp[k]):
            w = min(reserve_max, max(0.0, w + p - e))
            if w <= seuil:
                fin = d
                break
        fins[a] = fin
    return pd.Series(fins)


def annees_matures(fins, m, j, cycle):
    return sum(
        int(pd.isna(f) or pd.Timestamp(a, m, j) + pd.Timedelta(days=cycle) <= f)
        for a, f in fins.items()
    )


SAISON, FENETRE_DEMARRAGE, sais_lignes = {}, {}, []
for v in VILLES:
    etp = ETAT[v]['et0_fao_evapotranspiration']
    fins = {src: fin_de_saison(PLUIE[(src, v)], etp, ANNEES_SAISON) for src in ('TAMSAT', 'ERA5')}
    minimum = int(np.ceil(0.8 * len(ANNEES_SAISON)))
    for c in CULTURES:
        (m0, j0), (m1, j1) = SAISON_CNRA[(v, c)]
        fin_ok = None
        for t in pd.date_range(pd.Timestamp(2001, m0, j0), pd.Timestamp(2001, m1, j1)):
            if annees_matures(fins['TAMSAT'], t.month, t.day, CYCLE[c]) >= minimum:
                fin_ok = t
        assert fin_ok is not None, (v, c)
        SAISON[(v, c)] = (pd.Timestamp(2001, m0, j0).dayofyear, fin_ok.dayofyear)
        # Fenêtre de démarrage (variante descriptive)
        d = TAB[('TAMSAT', v)]
        dem = []
        for a in ANNEES_SAISON:
            g = d[
                (d['date'].dt.year == a) & (d['doy'] >= DEBUT_DECISION) & (d['doy'] <= FIN_DECISION)
            ]
            k = np.flatnonzero(g[f'cible_{c}'].to_numpy() == 1)
            if len(k):
                dem.append(int(g['doy'].iloc[k[0]]))
        lo, hi = np.percentile(dem, [10, 90]).round().astype(int)
        FENETRE_DEMARRAGE[(v, c)] = (lo, hi)
        jj = lambda x: (pd.Timestamp('2001-01-01') + pd.Timedelta(days=int(x) - 1)).strftime(  # noqa: E731
            '%d/%m'
        )
        sais_lignes.append(
            {
                'Ville': v,
                'Culture': c,
                'saison CNRA (mémoire)': f'{j0:02d}/{m0:02d}-{j1:02d}/{m1:02d}',
                'années matures au dernier jour (TAMSAT)': f'{annees_matures(fins["TAMSAT"], m1, j1, CYCLE[c])}/{len(ANNEES_SAISON)}',
                'années matures au dernier jour (ERA5)': f'{annees_matures(fins["ERA5"], m1, j1, CYCLE[c])}/{len(ANNEES_SAISON)}',
                'saison retenue': f'{jj(SAISON[(v, c)][0])}-{jj(SAISON[(v, c)][1])}',
                'fin des pluies médiane TAMSAT': jj(fins['TAMSAT'].dropna().dt.dayofyear.median()),
                'fin des pluies médiane ERA5': jj(fins['ERA5'].dropna().dt.dayofyear.median()),
                'fenêtre de démarrage P10-P90': f'{jj(lo)}-{jj(hi)}',
                'démarrage médian': jj(np.median(dem)),
            }
        )
sais_tab = pd.DataFrame(sais_lignes)
sais_tab.to_csv(SORTIE / 'essai_final_saisons_admissibles.csv', index=False)
print(sais_tab.to_string())


def dans_saison(dates, v, c, variante='saison'):
    doy = np.minimum(pd.DatetimeIndex(dates).dayofyear, 365)
    lo, hi = SAISON[(v, c)] if variante == 'saison' else FENETRE_DEMARRAGE[(v, c)]
    return (doy >= lo) & (doy <= hi)


# %% [markdown]
# ## 5. Jeux d'apprentissage et de test
#
# Lignes retenues : jours de décision du 2 février au 1er octobre, dont la prévision du run de la
# veille, toutes les variables et la cible sont disponibles. Les approches avec et sans prévision
# sont apprises et évaluées sur les mêmes lignes.

# %%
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


def variables(c, avec_prev, commun=False):
    f = OBS + [f'chaleur_{c}_30j', f'clim_cible_{c}', f'clim_S_{c}']
    if avec_prev:
        f = f + PREVU + [f'cum_obs_prev_{c}']
    return f + (['site_korhogo'] if commun else [])


def jeu(source, c, bloc):
    parts_ = []
    for v in VILLES:
        d = TAB[(source, v)]
        k = (d['bloc'] == bloc) & (d['doy'] >= DEBUT_DECISION) & (d['doy'] <= FIN_DECISION)
        g = d[k].copy()
        g['site_korhogo'] = float(v == 'Korhogo')
        parts_.append(g.dropna(subset=variables(c, True) + [f'cible_{c}']))
    return pd.concat(parts_).sort_values(['date', 'ville']).reset_index(drop=True)


JEUX = {(s, c, b): jeu(s, c, b) for s in SOURCES for c in CULTURES for b in ('app', 'test')}
taille = pd.DataFrame(
    [
        {
            'Source': s,
            'Culture': c,
            'Bloc': b,
            'lignes': len(d),
            'positifs': int(d[f'cible_{c}'].sum()),
            'part_fav': d[f'cible_{c}'].mean(),
            'repli_run_J-2': int((d['pp_age_run'] == 2).sum()),
            'années': f'{d["date"].dt.year.min()}-{d["date"].dt.year.max()}' if len(d) else '-',
        }
        for (s, c, b), d in JEUX.items()
    ]
)
taille.to_csv(SORTIE / 'essai_final_tailles_jeux.csv', index=False)
print(taille.round(3).to_string())
for c in CULTURES:
    assert len(JEUX[('TAMSAT', c, 'app')]) > 500, (
        'apprentissage trop petit : prévisions 2015-2020 absentes ?'
    )

# %% [markdown]
# ### Qualité de la prévision brute sur l'apprentissage (TAMSAT pris comme référence)
#
# Biais, corrélation, détection des jours de pluie (>= 1 mm) et des cumuls ; lu uniquement sur
# 2015-2020 pour ne pas regarder le test.

# %%
qual = []
for v in VILLES:
    d = TAB[('TAMSAT', v)]
    k = ((d['bloc'] == 'app') & d['pp_j'].notna()).to_numpy()
    obs_j = d['pluie_obs'].to_numpy()
    o5 = pd.Series(obs_j).rolling(5).sum().shift(-4).to_numpy()  # J..J+4
    o9 = pd.Series(obs_j).rolling(H_PREV).sum().shift(-(H_PREV - 1)).to_numpy()
    for nom, pr, ob in (
        ('jour J', d['pp_j'].to_numpy(), obs_j),
        ('J..J+4', d['pp_5j'].to_numpy(), o5),
        ('J..J+8', d['pp_9j'].to_numpy(), o9),
    ):
        m = k & ~np.isnan(ob)
        pluie_o, pluie_p = (
            ob[m] >= SEC_MM * (1 if nom == 'jour J' else 5),
            pr[m] >= SEC_MM * (1 if nom == 'jour J' else 5),
        )
        qual.append(
            {
                'Ville': v,
                'Quantité': nom,
                'n': int(m.sum()),
                'moy prévue': pr[m].mean(),
                'moy TAMSAT': ob[m].mean(),
                'rapport': pr[m].mean() / ob[m].mean(),
                'corrélation': np.corrcoef(pr[m], ob[m])[0, 1],
                'corr. rangs': pd.Series(pr[m]).corr(pd.Series(ob[m]), method='spearman'),
                'POD pluie': (pluie_o & pluie_p).sum() / max(pluie_o.sum(), 1),
                'FAR pluie': (~pluie_o & pluie_p).sum() / max(pluie_p.sum(), 1),
                'part jours prévus secs': 1 - pluie_p.mean(),
                'part jours obs secs': 1 - pluie_o.mean(),
            }
        )
qual = pd.DataFrame(qual)
qual.to_csv(SORTIE / 'essai_final_qualite_prevision_brute_app.csv', index=False)
# Biais par version GFS (apprentissage seulement) : le test est en v15/v16, l'apprentissage mélange v12-v15
ver = []
for v in VILLES:
    d = TAB[('TAMSAT', v)]
    k = (d['bloc'] == 'app') & d['pp_j'].notna()
    g = d[k].assign(version=d.loc[k, 'emission_run'].map(VERSION))
    o5 = pd.Series(d['pluie_obs'].to_numpy()).rolling(5).sum().shift(-4).to_numpy()[k.to_numpy()]
    g = g.assign(obs5=o5)
    for vv, h in g.groupby('version'):
        ver.append(
            {
                'Ville': v,
                'version': vv,
                'n': len(h),
                'pp_j moyen': h['pp_j'].mean(),
                'TAMSAT J moyen': h['pluie_obs'].mean(),
                'rapport J': h['pp_j'].mean() / h['pluie_obs'].mean(),
                'corr. rangs J': h['pp_j'].corr(h['pluie_obs'], method='spearman'),
                'rapport J..J+4': h['pp_5j'].mean() / h['obs5'].mean(),
                'corr. J..J+4': h['pp_5j'].corr(h['obs5']),
            }
        )
ver = pd.DataFrame(ver)
ver.to_csv(SORTIE / 'essai_final_qualite_prevision_par_version_app.csv', index=False)
print(ver.round(3).to_string())
print(qual.round(3).to_string())

# Fiabilité : pluie observée moyenne par classe de pluie prévue pour J (apprentissage)
fia = []
for v in VILLES:
    d = TAB[('TAMSAT', v)]
    k = (d['bloc'] == 'app') & d['pp_j'].notna()
    g = d[k]
    cl = pd.cut(g['pp_j'], [-0.01, 0.5, 1, 2.5, 5, 10, 20, 400])
    t = g.groupby(cl, observed=True).agg(
        n=('pluie_obs', 'size'),
        prevu=('pp_j', 'mean'),
        observe=('pluie_obs', 'mean'),
        p_obs_1mm=('pluie_obs', lambda x: (x >= 1).mean()),
    )
    fia.append(t.assign(Ville=v))
fia = pd.concat(fia)
fia.to_csv(SORTIE / 'essai_final_fiabilite_pp_j_app.csv')
print(fia.round(2).to_string())

# %% [markdown]
# ## 6. Règles réglées sur l'apprentissage
#
# (c) Règle simple sans prévision : cumul observé J-2..J-1 (maïs) ou
#     J-4..J-1 avec n jours de pluie (riz) au moins égal à k, et jour dans une fenêtre de dates [a, b].
# (d) Règle (b) réglée : cumul observé + pluie prévue pour J >= k (et n jours de pluie pour le riz),
#     plus longue suite sèche prévue sur J+1..J+8 <= L, cumul prévu J..J+8 >= m, fenêtre [a, b].
# Paramètres choisis en maximisant le F1 sur 2015-2020. Variante (c') : (c) réglée sur 1983-2020
# (pas besoin de prévision, l'historique est légitime).

# %%
KS = [0, 1, 2, 5, 8, 10, 12, 15, 18, 20, 25, 30, 40]
BORNES = np.arange(DEBUT_DECISION, FIN_DECISION + 1, 5)


def regle_fenetre(base, y, doy):
    """Pour un masque de base, meilleure fenêtre [a, b] au sens du F1 (comptes cumulés par jour)."""
    P = y.sum()
    tp_d = np.bincount(doy, weights=(base & (y == 1)), minlength=367)
    pp_d = np.bincount(doy, weights=base, minlength=367)
    ctp, cpp = np.concatenate([[0], np.cumsum(tp_d)]), np.concatenate([[0], np.cumsum(pp_d)])
    A, B = np.meshgrid(BORNES, BORNES, indexing='ij')
    ok = A <= B
    tp = ctp[B + 1] - ctp[A]
    pp = cpp[B + 1] - cpp[A]
    f1 = np.where(ok, 2 * tp / np.maximum(pp + P, 1), -1)
    i = np.unravel_index(np.argmax(f1), f1.shape)
    return f1[i], int(A[i]), int(B[i])


def regler_c(d, c):
    y, doy = d[f'cible_{c}'].to_numpy(int), np.minimum(d['doy'].to_numpy(), 366)
    best = (-1,)
    for k in KS:
        for n in [0] if PARAM[c]['n_jours_pluie'] == 0 else [0, 1, 2, 3]:
            base = (d[f'cum_obs_{c}'].to_numpy() >= k) & (d[f'nj_obs_{c}'].to_numpy() >= n)
            f1, a, b = regle_fenetre(base, y, doy)
            if f1 > best[0]:
                best = (f1, {'k': k, 'n': n, 'a': a, 'b': b})
    return best


def appliquer_c(d, c, q):
    return (
        (d[f'cum_obs_{c}'] >= q['k'])
        & (d[f'nj_obs_{c}'] >= q['n'])
        & (d['doy'] >= q['a'])
        & (d['doy'] <= q['b'])
    ).to_numpy(float)


def regler_d(d, c):
    y, doy = d[f'cible_{c}'].to_numpy(int), np.minimum(d['doy'].to_numpy(), 366)
    best = (-1,)
    for k in KS:
        for n in [0] if PARAM[c]['n_jours_pluie'] == 0 else [0, 1, 2, 3]:
            for L in (2, 3, 4, 5, 6, 8):
                for m in (0, 5, 10, 20, 40, 60):
                    base = (
                        (d[f'cum_obs_prev_{c}'].to_numpy() >= k)
                        & (d[f'nj_obs_prev_{c}'].to_numpy() >= n)
                        & (d['pp_suite_seche'].to_numpy() <= L)
                        & (d['pp_9j'].to_numpy() >= m)
                    )
                    f1, a, b = regle_fenetre(base, y, doy)
                    if f1 > best[0]:
                        best = (f1, {'k': k, 'n': n, 'L': L, 'm': m, 'a': a, 'b': b})
    return best


def appliquer_d(d, c, q):
    return (
        (d[f'cum_obs_prev_{c}'] >= q['k'])
        & (d[f'nj_obs_prev_{c}'] >= q['n'])
        & (d['pp_suite_seche'] <= q['L'])
        & (d['pp_9j'] >= q['m'])
        & (d['doy'] >= q['a'])
        & (d['doy'] <= q['b'])
    ).to_numpy(float)


def jeu_historique(source, c):
    """1983-2020 (hors test) pour la variante (c') : pas de prévision nécessaire."""
    parts_ = []
    for v in VILLES:
        d = TAB[(source, v)]
        k = (
            (d['date'].dt.year < min(ANNEES_TEST))
            & (d['doy'] >= DEBUT_DECISION)
            & (d['doy'] <= FIN_DECISION)
        )
        parts_.append(
            d[k].dropna(subset=[f'cum_obs_{c}', f'nj_obs_{c}', f'cible_{c}']).assign(ville=v)
        )
    return parts_


# %% [markdown]
# ## 7. Modèles : grilles, validation croisée dans le temps et choix sur l'apprentissage
#
# Découpage TimeSeriesSplit à 5 blocs sur les dates de décision triées (écart de 30 jours entre
# apprentissage et validation, car la cible regarde le mois suivant). Hyperparamètres choisis sur la
# PR-AUC moyenne des blocs ; seuil de décision = F1 maximal sur les prédictions hors bloc. Pour chaque
# famille, on compare un modèle par site et un modèle commun aux deux sites (indicatrice de site),
# sur la PR-AUC hors bloc des mêmes lignes, et on garde le meilleur.

# %%


class Aplr:
    """Enveloppe d'APLRClassifier (aplr 10.27) : cible en chaînes, probabilité de la classe '1'."""

    def __init__(self, noms=None, **kw):
        self.noms, self.kw = noms, kw

    def fit(self, X, y):
        self.m = APLRClassifier(random_state=0, verbosity=0, **self.kw)
        self.m.fit(np.asarray(X, float), [str(int(v)) for v in y], X_names=list(self.noms or []))
        return self

    def predict_proba(self, X):
        p = np.asarray(self.m.predict_class_probabilities(np.asarray(X, float)))
        cats = list(self.m.get_categories())
        return p[:, [cats.index('0'), cats.index('1')]]


def copie(modele):
    return Aplr(modele.noms, **modele.kw) if isinstance(modele, Aplr) else clone(modele)


def grilles(noms):
    return {
        'Régression logistique': [
            make_pipeline(
                StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=5000)
            )
            for C in (0.01, 0.1, 1.0)
        ],
        'Arbre de décision': [
            DecisionTreeClassifier(
                max_depth=md, min_samples_leaf=l, class_weight='balanced', random_state=0
            )
            for md in (2, 3, 4)
            for l in (10, 30)  # noqa: E741
        ],
        # outer_bags=4 au lieu de 14 : même modèle additif, temps de calcul divisé par 4 environ
        'EBM': [
            ExplainableBoostingClassifier(
                feature_names=noms, interactions=i, outer_bags=4, random_state=0, n_jobs=-1
            )
            for i in (0, 5)
        ],
        'APLR': [Aplr(noms, m=300, v=0.1, max_interaction_level=k) for k in (0, 1)],
        'Forêt aléatoire': [
            RandomForestClassifier(
                n_estimators=300,
                max_depth=md,
                min_samples_leaf=l,
                max_features='sqrt',
                class_weight='balanced',
                random_state=42,
                n_jobs=-1,
            )
            for md in (5, 10)
            for l in (3, 10)  # noqa: E741
        ],
    }


FAMILLES = list(grilles(['x']).keys())


def plis(dates):
    """Blocs TimeSeriesSplit sur les dates distinctes (les deux sites d'une même date restent ensemble)."""
    u = np.array(sorted(pd.unique(dates)))
    out = []
    for tr, va in TimeSeriesSplit(n_splits=5, gap=HORIZON).split(u):
        out.append((np.flatnonzero(np.isin(dates, u[tr])), np.flatnonzero(np.isin(dates, u[va]))))
    return out


def meilleur_seuil(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    i = int(np.argmax(f1))
    return float((thr[i] + thr[i - 1]) / 2) if i > 0 else float(thr[i])


def oof(modele, X, y, folds):
    o = np.full(len(y), np.nan)
    sc = []
    for tr, va in folds:
        if (
            len(np.unique(y[tr])) < 2
        ):  # bloc d'apprentissage sans jour favorable : probabilité constante
            o[va] = y[tr].mean()
            sc.append(np.nan)
            continue
        m = copie(modele)
        m.fit(X[tr], y[tr])
        o[va] = m.predict_proba(X[va])[:, 1]
        sc.append(average_precision_score(y[va], o[va]) if 0 < y[va].sum() < len(va) else np.nan)
    return o, np.nanmean(sc)


def ajuster_famille(app, c, famille, avec_prev, cible_col=None, feats=None):
    """Grille + structure (par site / commune). Renvoie dict : structure, modèles finaux, seuils, OOF."""
    ycol = cible_col or f'cible_{c}'
    vars_ = (
        (lambda commun: feats + (['site_korhogo'] if commun else []))
        if feats
        else (lambda commun: variables(c, avec_prev, commun))
    )
    res = {}
    # Modèle par site
    oof_site, choix_site, fin_site = np.full(len(app), np.nan), {}, {}
    for v in VILLES:
        k = np.flatnonzero((app['ville'] == v).to_numpy())
        F = vars_(False)
        X, y = app.loc[k, F].to_numpy(float), app.loc[k, ycol].to_numpy(int)
        folds = plis(app.loc[k, 'date'].to_numpy())
        best = None
        for j, mod in enumerate(grilles(F)[famille]):
            o, sc = oof(mod, X, y, folds)
            if best is None or sc > best[0]:
                best = (sc, j, mod, o)
        sc, j, mod, o = best
        oof_site[k] = o
        m = copie(mod).fit(X, y)
        okk = ~np.isnan(o)
        fin_site[v] = (m, meilleur_seuil(y[okk], o[okk]), F)
        choix_site[v] = (j, sc)
    # Modèle commun
    F = vars_(True)
    X, y = app[F].to_numpy(float), app[ycol].to_numpy(int)
    folds = plis(app['date'].to_numpy())
    best = None
    for j, mod in enumerate(grilles(F)[famille]):
        o, sc = oof(mod, X, y, folds)
        if best is None or sc > best[0]:
            best = (sc, j, mod, o)
    sc_c, j_c, mod_c, oof_c = best
    m_c = copie(mod_c).fit(X, y)
    okk = ~np.isnan(oof_c)
    seuil_c = meilleur_seuil(y[okk], oof_c[okk])
    # Comparaison sur les mêmes lignes hors bloc (présentes dans les deux schémas)
    ok2 = ~np.isnan(oof_c) & ~np.isnan(oof_site)
    pr_site = average_precision_score(y[ok2], oof_site[ok2])
    pr_comm = average_precision_score(y[ok2], oof_c[ok2])
    structure = 'commun' if pr_comm >= pr_site else 'par site'
    if structure == 'commun':
        oof_fin, seuils_oof = oof_c, np.full(len(app), seuil_c)
    else:
        oof_fin = oof_site
        seuils_oof = np.where(
            (app['ville'] == 'Bouaké').to_numpy(), fin_site['Bouaké'][1], fin_site['Korhogo'][1]
        )
    res.update(
        {
            'oof': oof_fin,
            'seuils_oof': seuils_oof,
            'structure': structure,
            'pr_site': pr_site,
            'pr_commun': pr_comm,
            'site': fin_site,
            'commun': (m_c, seuil_c, F),
            'config_commun': j_c,
            'config_site': choix_site,
            'cv': pr_comm if structure == 'commun' else pr_site,
        }
    )
    return res


def predire(res, d, structure=None):
    """Probabilités et décisions pour un tableau d (lignes des deux sites)."""
    structure = structure or res['structure']
    p, s = np.full(len(d), np.nan), np.full(len(d), np.nan)
    if structure == 'commun':
        m, seuil, F = res['commun']
        p[:] = m.predict_proba(d[F].to_numpy(float))[:, 1]
        s[:] = seuil
    else:
        for v in VILLES:
            k = (d['ville'] == v).to_numpy()
            if k.any():
                m, seuil, F = res['site'][v]
                p[k] = m.predict_proba(d.loc[k, F].to_numpy(float))[:, 1]
                s[k] = seuil
    return p, s


# %%
FITS, REGLES, CLIM_SEUIL, MEILLEURE, GLASS, FITS_LONG, choix_lignes = {}, {}, {}, {}, {}, {}, []
DELTA = 0.05  # marge de F1 tolérée (hypothèses d'interprétabilité et de généralisation)
B = 500  # tirages du bootstrap par année, partout
for s in SOURCES:
    for c in CULTURES:
        app = JEUX[(s, c, 'app')]
        y = app[f'cible_{c}'].to_numpy(int)
        # (a) climatologie 1983-2014 ; seuil choisi sur 2015-2020
        CLIM_SEUIL[(s, c)] = meilleur_seuil(y, app[f'clim_cible_{c}'].to_numpy())
        # (c), (c') et (d)
        f1c, qc = regler_c(app, c)
        hist = pd.concat(jeu_historique(s, c))
        f1c2, qc2 = regler_c(hist, c)
        f1d, qd = regler_d(app, c)
        REGLES[(s, c)] = {'c': qc, "c'": qc2, 'd': qd}
        for nom, f1, q in (
            ('(c) règle sans prévision', f1c, qc),
            ("(c') même règle réglée sur 1983-2020", f1c2, qc2),
            ('(d) règle avec prévision réglée', f1d, qd),
        ):
            choix_lignes.append(
                {'Source': s, 'Culture': c, 'Approche': nom, 'F1 app': f1, 'paramètres': str(q)}
            )
        # Modèles : toutes les familles pour TAMSAT ; pour les variantes de contrôle, les familles
        # retenues pour TAMSAT seulement (choix fait sur l'apprentissage TAMSAT)
        for famille in FAMILLES if s == 'TAMSAT' else [MEILLEURE[c]]:
            for avec in (False, True):
                t0 = time.time()
                r = ajuster_famille(app, c, famille, avec)
                FITS[(s, c, famille, avec)] = r
                choix_lignes.append(
                    {
                        'Source': s,
                        'Culture': c,
                        'Approche': f'{famille} {"avec" if avec else "sans"} prévision',
                        'CV PR-AUC': r['cv'],
                        'structure': r['structure'],
                        'PR-AUC par site': r['pr_site'],
                        'PR-AUC commun': r['pr_commun'],
                        'config commun': r['config_commun'],
                        'config site': str(r['config_site']),
                    }
                )
                print(
                    f'{s} {c} {famille:22s} {"avec" if avec else "sans"} prévision : structure {r["structure"]:8s}'
                    f' PR-AUC site {r["pr_site"]:.3f} commun {r["pr_commun"]:.3f} ({time.time() - t0:.0f} s)'
                )
        if s == 'TAMSAT':
            # Meilleur modèle avec prévision choisi sur l'apprentissage (PR-AUC hors bloc)
            cvs = {f: FITS[(s, c, f, True)]['cv'] for f in FAMILLES}
            MEILLEURE[c] = max(cvs, key=cvs.get)
            GLASS[c] = max([f for f in FAMILLES if f != 'Forêt aléatoire'], key=cvs.get)
            print(
                f'   -> meilleur modèle avec prévision ({c}) : {MEILLEURE[c]} ; meilleur glassbox : {GLASS[c]}'
            )
            # (e') même famille, sans prévision, apprise sur 1983-2020 (38 saisons) ; sans les variables
            # de climatologie, estimées sur 1983-2014 et donc vues à l'apprentissage
            t0 = time.time()
            long_ = pd.concat(
                [
                    g.assign(site_korhogo=float(v == 'Korhogo'))
                    for v, g in ((v, TAB[(s, v)]) for v in VILLES)
                ]
            )
            long_ = long_[
                (long_['date'].dt.year < min(ANNEES_TEST))
                & (long_['doy'] >= DEBUT_DECISION)
                & (long_['doy'] <= FIN_DECISION)
            ]
            F_long = OBS + [f'chaleur_{c}_30j']
            long_ = (
                long_.dropna(subset=F_long + [f'cible_{c}'])
                .sort_values(['date', 'ville'])
                .reset_index(drop=True)
            )
            r = ajuster_famille(long_, c, MEILLEURE[c], False, feats=F_long)
            FITS_LONG[c] = r
            choix_lignes.append(
                {
                    'Source': s,
                    'Culture': c,
                    'Approche': f"(e') {MEILLEURE[c]} sans prévision 1983-2020",
                    'CV PR-AUC': r['cv'],
                    'structure': r['structure'],
                    'PR-AUC par site': r['pr_site'],
                    'PR-AUC commun': r['pr_commun'],
                    'lignes': len(long_),
                }
            )
            print(
                f"   (e') {MEILLEURE[c]} sans prévision 1983-2020 : {len(long_)} lignes, structure {r['structure']},"
                f' PR-AUC {r["cv"]:.3f} ({time.time() - t0:.0f} s)'
            )
choix = pd.DataFrame(choix_lignes)
choix.to_csv(SORTIE / 'essai_final_choix_apprentissage.csv', index=False)
print(choix.round(3).to_string())
print('Fin de la mise au point :', round(time.time() - T0), 's')

# %% [markdown]
# ## 8. Protocole figé avant le test
#
# Empreinte SHA-256 du script et du fichier de prévisions, écrite avec l'heure avant tout calcul
# sur les lignes de test.

# %%
empreinte = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
emp_prev = (
    hashlib.sha256(FICHIER_PREV.read_bytes()).hexdigest()
    if MODE != 'dev'
    else 'prévisions simulées'
)
with open(SORTIE / 'essai_final_protocole.txt', 'a', encoding='utf-8') as fh:
    fh.write(
        f'{time.strftime("%Y-%m-%d %H:%M:%S %Z")} | mode {MODE} | découpage {DECOUPAGE} | '
        f'apprentissage {ANNEES_APP[0]}-{ANNEES_APP[-1]} | test {ANNEES_TEST[0]}-{ANNEES_TEST[-1]}\n'
        f'  SHA-256 essai_final.py : {empreinte}\n  SHA-256 prévisions : {emp_prev}\n'
        f"  meilleur modèle avec prévision (choisi sur l'apprentissage) : {MEILLEURE}\n"
        f'  meilleur modèle glassbox avec prévision : {GLASS}\n'
        f"  saisons retenues (jour de l'année) : {SAISON}\n"
        f"  convention : décision le jour J à 06 h UTC ; pluie TAMSAT (cumul 06 h-06 h UTC) connue jusqu'au "
        f"jour J-1 complet ; ERA5 jusqu'à J-1 ; run GFS 00 h UTC émis le jour J-1 (disponible vers 03-04 h UTC le jour J-1), "
        f'échéances 2 à 10 (date_valide J..J+8) ; repli si une de ces échéances manque : run de J-2, échéances 3 à 11 ; '
        f'jamais le run de J ; échéances 11-16 non utilisées (absentes avant le 13/06/2019) ; échéance manquante = '
        f"absente (jamais 0) ; pas d'indicatrice de version GFS (apprentissage v12-v15, test v15 jusqu'au 22/03/2021 puis v16) ; "
        f"marge delta = {DELTA} de F1 pour les hypothèses d'interprétabilité et de généralisation ; "
        f'bootstrap par année : {B} tirages partout (graine 12345) ; H2 : F1 de chaque année de test (saison) '
        f'au-dessus de celui de la climatologie et F1 de test (saison) dans la plage des F1 des 5 blocs de validation\n'
        f'  passage unique sur le test : après cette ligne\n'
    )
print(open(SORTIE / 'essai_final_protocole.txt', encoding='utf-8').read()[-900:])

# %% [markdown]
# ## 9. Passage unique sur le test
#
# Toutes les décisions et probabilités de test sont calculées ici, une seule fois.

# %%
NOMS_REGLES = {
    'a': '(a) Climatologie',
    'b': '(b) Règle sur prévision brute',
    'c': '(c) Règle sans prévision réglée',
    "c'": "(c') Règle sans prévision réglée 1983-2020",
    'd': '(d) Règle avec prévision réglée',
}
PRED = {}  # (source, culture) -> (test, {approche: (proba ou décision, seuil, probabiliste)})
for s in SOURCES:
    for c in CULTURES:
        test = JEUX[(s, c, 'test')]
        P = {
            NOMS_REGLES['a']: (
                test[f'clim_cible_{c}'].to_numpy(),
                np.full(len(test), CLIM_SEUIL[(s, c)]),
                True,
            ),
            NOMS_REGLES['b']: (test[f'regle_brute_{c}'].to_numpy(), np.full(len(test), 0.5), False),
            NOMS_REGLES['c']: (
                appliquer_c(test, c, REGLES[(s, c)]['c']),
                np.full(len(test), 0.5),
                False,
            ),
            NOMS_REGLES["c'"]: (
                appliquer_c(test, c, REGLES[(s, c)]["c'"]),
                np.full(len(test), 0.5),
                False,
            ),
            NOMS_REGLES['d']: (
                appliquer_d(test, c, REGLES[(s, c)]['d']),
                np.full(len(test), 0.5),
                False,
            ),
        }
        for (s2, c2, famille, avec), r in FITS.items():
            if (s2, c2) == (s, c):
                p, se = predire(r, test)
                P[
                    f'{"(f)" if avec else "(e)"} {famille} {"avec" if avec else "sans"} prévision'
                ] = (p, se, True)
        if s == 'TAMSAT':
            p, se = predire(FITS_LONG[c], test)
            P[f"(e') {MEILLEURE[c]} sans prévision 1983-2020"] = (p, se, True)
        PRED[(s, c)] = (test, P)
ORDRE = (
    list(NOMS_REGLES.values())
    + [f'(e) {f} sans prévision' for f in FAMILLES]
    + sorted({f"(e') {MEILLEURE[c]} sans prévision 1983-2020" for c in CULTURES})
    + [f'(f) {f} avec prévision' for f in FAMILLES]
)
# Versions GFS des runs utilisés sur le test
for c in CULTURES:
    t = JEUX[('TAMSAT', c, 'test')]
    print(
        c, 'runs du test par version GFS :', t['emission_run'].map(VERSION).value_counts().to_dict()
    )


def metriques(y, p, s, proba):
    yp = p >= s
    m = {
        'F1': f1_score(y, yp, zero_division=0),
        'Précision': precision_score(y, yp, zero_division=0),
        'Rappel': recall_score(y, yp, zero_division=0),
        'MCC': matthews_corrcoef(y, yp) if yp.any() and (~yp).any() else 0.0,
        'PR-AUC': average_precision_score(y, p) if proba and 0 < y.sum() < len(y) else np.nan,
        'jours prédits': int(yp.sum()),
    }
    return m


scores = []
for (s, c), (test, P) in PRED.items():
    y_all = test[f'cible_{c}'].to_numpy(int)
    for perim in ('saison', 'fenêtre de démarrage', 'toutes dates'):
        for v in VILLES + ['Deux sites']:
            kv = np.ones(len(test), bool) if v == 'Deux sites' else (test['ville'] == v).to_numpy()
            if perim == 'saison':
                kp = np.zeros(len(test), bool)
                for vv in VILLES:
                    kk = (test['ville'] == vv).to_numpy()
                    kp |= kk & dans_saison(test['date'], vv, c)
            elif perim == 'fenêtre de démarrage':
                kp = np.zeros(len(test), bool)
                for vv in VILLES:
                    kk = (test['ville'] == vv).to_numpy()
                    kp |= kk & dans_saison(test['date'], vv, c, 'demarrage')
            else:
                kp = np.ones(len(test), bool)
            k = kv & kp
            for nom in ORDRE:
                if nom not in P:
                    continue
                p, se, proba = P[nom]
                scores.append(
                    {
                        'Source': s,
                        'Culture': c,
                        'Ville': v,
                        'Périmètre': perim,
                        'Approche': nom,
                        'jours': int(k.sum()),
                        'jours fav': int(y_all[k].sum()),
                        **metriques(y_all[k], p[k], se[k], proba),
                    }
                )
scores = pd.DataFrame(scores)
scores.to_csv(SORTIE / 'essai_final_scores_test.csv', index=False)
for perim in ('saison', 'toutes dates'):
    for col in ('F1', 'MCC'):
        print(f'=== TAMSAT, {perim}, {col} ===')
        t = scores[(scores.Source == 'TAMSAT') & (scores['Périmètre'] == perim)]
        print(
            t.pivot_table(index='Approche', columns=['Ville', 'Culture'], values=col, sort=False)
            .reindex([o for o in ORDRE if o in set(t.Approche)])
            .round(3)
            .to_string()
        )
t = scores[(scores['Périmètre'] == 'saison') & (scores.Ville != 'Deux sites')]
print(t.groupby(['Source', 'Ville', 'Culture'])[['jours', 'jours fav']].first().to_string())

# %% [markdown]
# ## 10. Bootstrap par année des écarts (500 tirages)
#
# On tire les années de test avec remise ; pour chaque tirage on recalcule F1 et MCC des deux
# approches sur les mêmes jours (matrices de confusion additionnées), puis l'écart. Avec 5 années de
# test, l'intervalle reste large : il dit surtout si l'écart change de signe d'une année à l'autre.

# %%
ANS = np.array(ANNEES_TEST)
IDX_BOOT = np.random.default_rng(12345).integers(0, len(ANS), size=(B, len(ANS)))


def comptes(y, yp, an):
    out = np.zeros((len(ANS), 4))
    for i, a in enumerate(ANS):
        k = an == a
        t, q = y[k] == 1, yp[k]
        out[i] = [(t & q).sum(), (~t & q).sum(), (t & ~q).sum(), (~t & ~q).sum()]
    return out


def f1_mcc(C):
    tp, fp, fn, tn = C[..., 0], C[..., 1], C[..., 2], C[..., 3]
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    den = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    return f1, (tp * tn - fp * fn) / den


def masque_saison(test, c):
    k = np.zeros(len(test), bool)
    for vv in VILLES:
        k |= (test['ville'] == vv).to_numpy() & dans_saison(test['date'], vv, c)
    return k


boot = []
for s in SOURCES:
    for c in CULTURES:
        test, P = PRED[(s, c)]
        fam = MEILLEURE[c]
        m1 = f'(f) {fam} avec prévision'
        paires = [
            (m1, NOMS_REGLES['b']),
            (m1, NOMS_REGLES['c']),
            (m1, NOMS_REGLES["c'"]),
            (m1, NOMS_REGLES['d']),
            (m1, f'(e) {fam} sans prévision'),
            (NOMS_REGLES['d'], NOMS_REGLES['c']),
            (NOMS_REGLES['b'], NOMS_REGLES['c']),
            (m1, NOMS_REGLES['a']),
        ]
        if s == 'TAMSAT':
            paires += [
                (m1, f"(e') {fam} sans prévision 1983-2020"),
                (f'(f) {GLASS[c]} avec prévision', '(f) Forêt aléatoire avec prévision'),
            ]
        y = test[f'cible_{c}'].to_numpy(int)
        an = test['date'].dt.year.to_numpy()
        for perim in ('saison', 'toutes dates'):
            kp = masque_saison(test, c) if perim == 'saison' else np.ones(len(test), bool)
            for v in VILLES + ['Deux sites']:
                k = kp & (
                    np.ones(len(test), bool)
                    if v == 'Deux sites'
                    else (test['ville'] == v).to_numpy()
                )
                for a1, a2 in paires:
                    p1, s1, _ = P[a1]
                    p2, s2, _ = P[a2]
                    C1, C2 = (
                        comptes(y[k], (p1 >= s1)[k], an[k]),
                        comptes(y[k], (p2 >= s2)[k], an[k]),
                    )
                    fa, ma = f1_mcc(C1.sum(0))
                    fb, mb = f1_mcc(C2.sum(0))
                    F1a, MCa = f1_mcc(C1[IDX_BOOT].sum(1))
                    F1b, MCb = f1_mcc(C2[IDX_BOOT].sum(1))
                    dF, dM = F1a - F1b, MCa - MCb
                    boot.append(
                        {
                            'Source': s,
                            'Culture': c,
                            'Ville': v,
                            'Périmètre': perim,
                            'Approche 1': a1,
                            'Approche 2': a2,
                            'dF1': fa - fb,
                            'dF1 IC2.5': np.percentile(dF, 2.5),
                            'dF1 IC97.5': np.percentile(dF, 97.5),
                            'P(dF1<=0)': (dF <= 0).mean(),
                            'dMCC': ma - mb,
                            'dMCC IC2.5': np.percentile(dM, 2.5),
                            'dMCC IC97.5': np.percentile(dM, 97.5),
                            'P(dMCC<=0)': (dM <= 0).mean(),
                        }
                    )
boot = pd.DataFrame(boot)
boot.to_csv(SORTIE / 'essai_final_bootstrap_ecarts.csv', index=False)
print(boot[(boot.Source == 'TAMSAT')].round(3).to_string())

# %% [markdown]
# ## 11. Décomposition R / S : où la prévision apporte-t-elle quelque chose ?
#
# Modèles dédiés (régression logistique et EBM sans interaction, mêmes grilles et même sélection),
# appris pour R (condition de pluie remplie le jour J) et pour S (pas de suite sèche éliminatoire
# dans les 30 jours), avec et sans prévision. Score de Brier sur le test et score de compétence
# (BSS) par rapport à la climatologie 1983-2014 de R ou de S : BSS = 1 - Brier / Brier climatologie.

# %%
dec = []
for s in ['TAMSAT']:
    for c in CULTURES:
        app, test = JEUX[(s, c, 'app')], JEUX[(s, c, 'test')]
        ks = masque_saison(test, c)
        for comp in ('R', 'S'):
            yt = test[f'{comp}_{c}'].to_numpy(int)
            pclim = test[f'clim_{comp}_{c}'].to_numpy()
            for famille in ('Régression logistique', 'EBM'):
                for avec in (False, True):
                    r = ajuster_famille(app, c, famille, avec, cible_col=f'{comp}_{c}')
                    p, _ = predire(r, test)
                    for perim, k in (('saison', ks), ('toutes dates', np.ones(len(test), bool))):
                        for v in VILLES + ['Deux sites']:
                            kk = k & (
                                np.ones(len(test), bool)
                                if v == 'Deux sites'
                                else (test['ville'] == v).to_numpy()
                            )
                            bm, bc = (
                                brier_score_loss(yt[kk], p[kk]),
                                brier_score_loss(yt[kk], pclim[kk]),
                            )
                            bc = bc if bc > 1e-9 else np.nan
                            dec.append(
                                {
                                    'Culture': c,
                                    'Composante': comp,
                                    'Famille': famille,
                                    'Prévision': 'avec' if avec else 'sans',
                                    'Périmètre': perim,
                                    'Ville': v,
                                    'part': yt[kk].mean(),
                                    'Brier': bm,
                                    'Brier clim': bc,
                                    'BSS': 1 - bm / bc,
                                    'PR-AUC': average_precision_score(yt[kk], p[kk])
                                    if 0 < yt[kk].sum() < kk.sum()
                                    else np.nan,
                                    'structure': r['structure'],
                                }
                            )
dec = pd.DataFrame(dec)
dec.to_csv(SORTIE / 'essai_final_decomposition_R_S.csv', index=False)
print(
    dec[dec.Ville == 'Deux sites']
    .pivot_table(
        index=['Culture', 'Composante', 'Famille', 'Périmètre'], columns='Prévision', values='BSS'
    )
    .round(3)
    .to_string()
)
print(
    dec.pivot_table(
        index=['Culture', 'Composante', 'Ville', 'Périmètre'],
        columns=['Famille', 'Prévision'],
        values='BSS',
    )
    .round(3)
    .to_string()
)

# %% [markdown]
# ## 12. Robustesse dans le temps : F1 par année de test (saison de semis et toutes dates)

# %%
annuel = []
for (s, c), (test, P) in PRED.items():
    if s != 'TAMSAT':
        continue
    y = test[f'cible_{c}'].to_numpy(int)
    ks = masque_saison(test, c)
    for nom in [o for o in ORDRE if o in P]:
        p, se, _ = P[nom]
        for a in ANNEES_TEST:
            for perim, kp in (('saison', ks), ('toutes dates', np.ones(len(test), bool))):
                k = kp & (test['date'].dt.year == a).to_numpy()
                annuel.append(
                    {
                        'Culture': c,
                        'Approche': nom,
                        'Année': a,
                        'Périmètre': perim,
                        'jours fav': int(y[k].sum()),
                        'F1': f1_score(y[k], (p >= se)[k], zero_division=0)
                        if y[k].sum() + (p >= se)[k].sum()
                        else np.nan,
                    }
                )
annuel = pd.DataFrame(annuel)
annuel.to_csv(SORTIE / 'essai_final_f1_par_annee.csv', index=False)
print(
    annuel[annuel['Périmètre'] == 'saison']
    .pivot_table(index=['Culture', 'Approche'], columns='Année', values='F1', sort=False)
    .round(2)
    .to_string()
)
print(
    annuel[annuel['Périmètre'] == 'toutes dates']
    .pivot_table(index=['Culture', 'Approche'], columns='Année', values='F1', sort=False)
    .round(2)
    .to_string()
)

# %% [markdown]
# ## 13. Généralisation entre zones
#
# Modèles par site (meilleure famille, avec et sans prévision) appris sur un site et appliqués tels
# quels, avec leur seuil, au test de l'autre site ; comparaison au modèle local et au modèle commun.

# %%
gen = []
for c in CULTURES:
    test = JEUX[('TAMSAT', c, 'test')]
    y = test[f'cible_{c}'].to_numpy(int)
    ks = masque_saison(test, c)
    for avec in (False, True):
        r = FITS[('TAMSAT', c, MEILLEURE[c], avec)]
        for src, dst in (('Bouaké', 'Korhogo'), ('Korhogo', 'Bouaké')):
            kd = (test['ville'] == dst).to_numpy()
            m, se, F = r['site'][src]
            p_tr = m.predict_proba(test.loc[kd, F].to_numpy(float))[:, 1]
            m2, se2, F2 = r['site'][dst]
            p_lo = m2.predict_proba(test.loc[kd, F2].to_numpy(float))[:, 1]
            mc, sec, Fc = r['commun']
            p_co = mc.predict_proba(test.loc[kd, Fc].to_numpy(float))[:, 1]
            an_d = test.loc[kd, 'date'].dt.year.to_numpy()
            for perim, kp in (('saison', ks[kd]), ('toutes dates', np.ones(kd.sum(), bool))):
                yy = y[kd][kp]
                C1 = comptes(yy, p_tr[kp] >= se, an_d[kp])
                C2 = comptes(yy, p_lo[kp] >= se2, an_d[kp])
                dF = f1_mcc(C1[IDX_BOOT].sum(1))[0] - f1_mcc(C2[IDX_BOOT].sum(1))[0]
                gen.append(
                    {
                        'dF1 IC2.5 (transféré - local)': np.percentile(dF, 2.5),
                        'dF1 IC97.5 (transféré - local)': np.percentile(dF, 97.5),
                        'Culture': c,
                        'Modèle': f'{MEILLEURE[c]} {"avec" if avec else "sans"} prévision',
                        'Appris sur': src,
                        'Testé sur': dst,
                        'Périmètre': perim,
                        'F1 transféré': f1_score(yy, p_tr[kp] >= se, zero_division=0),
                        'F1 local': f1_score(yy, p_lo[kp] >= se2, zero_division=0),
                        'F1 commun': f1_score(yy, p_co[kp] >= sec, zero_division=0),
                        'PR-AUC transféré': average_precision_score(yy, p_tr[kp])
                        if 0 < yy.sum() < len(yy)
                        else np.nan,
                        'PR-AUC local': average_precision_score(yy, p_lo[kp])
                        if 0 < yy.sum() < len(yy)
                        else np.nan,
                    }
                )
gen = pd.DataFrame(gen)
gen.to_csv(SORTIE / 'essai_final_generalisation.csv', index=False)
print(gen.round(3).to_string())

# %% [markdown]
# ## 14. Interprétabilité
#
# Arbre (règles), EBM (termes principaux et effet appris de la pluie prévue), régression
# logistique (coefficients standardisés), APLR (importances). Modèles avec prévision, TAMSAT.

# %%


def modele_affiche(r, v='Bouaké'):
    return (r['commun'], 'commun') if r['structure'] == 'commun' else (r['site'][v], f'site {v}')


for c in CULTURES:
    r = FITS[('TAMSAT', c, 'Arbre de décision', True)]
    for v in VILLES if r['structure'] == 'par site' else ['Bouaké']:
        (m, se, F), nom = modele_affiche(r, v)
        print(f'--- Arbre {c}, {nom}, profondeur {m.get_depth()}, seuil {se:.2f} ---')
        print(export_text(m, feature_names=F, decimals=1, show_weights=False))

ebm_lignes, forme = [], []
for c in CULTURES:
    r = FITS[('TAMSAT', c, 'EBM', True)]
    for v in VILLES if r['structure'] == 'par site' else ['Bouaké']:
        (m, se, F), nom = modele_affiche(r, v)
        g = m.explain_global().data()
        imp = pd.Series(g['scores'], index=g['names']).sort_values(ascending=False)
        for rang, (k, val) in enumerate(imp.head(10).items()):
            ebm_lignes.append(
                {'Culture': c, 'Modèle': nom, 'rang': rang + 1, 'terme': k, 'importance': val}
            )
        print(f'EBM {c} {nom} :', ', '.join(f'{k} {val:.2f}' for k, val in imp.head(8).items()))
        for var in (
            'pp_j',
            'pp_5j',
            'pp_9j',
            'pp_suite_seche',
            f'cum_obs_prev_{c}',
            f'clim_cible_{c}',
        ):
            i = m.term_names_.index(var)
            dd = m.explain_global().data(i)
            bornes, sc = np.asarray(dd['names'], float), np.asarray(dd['scores'], float)
            for x in (0, 0.5, 1, 2, 5, 10, 20, 30, 50):
                j = int(np.clip(np.searchsorted(bornes, x, side='right') - 1, 0, len(sc) - 1))
                forme.append(
                    {
                        'Culture': c,
                        'Modèle': nom,
                        'variable': var,
                        'valeur': x,
                        'score_logit': sc[j],
                    }
                )
pd.DataFrame(ebm_lignes).to_csv(SORTIE / 'essai_final_ebm_termes.csv', index=False)
forme = pd.DataFrame(forme)
forme.to_csv(SORTIE / 'essai_final_ebm_formes_pluie_prevue.csv', index=False)
print(
    forme.pivot_table(
        index=['Culture', 'Modèle', 'variable'], columns='valeur', values='score_logit'
    )
    .round(2)
    .to_string()
)

coef = []
for c in CULTURES:
    r = FITS[('TAMSAT', c, 'Régression logistique', True)]
    for v in VILLES if r['structure'] == 'par site' else ['Bouaké']:
        (m, se, F), nom = modele_affiche(r, v)
        for k, val in zip(F, m[-1].coef_[0]):
            coef.append({'Culture': c, 'Modèle': nom, 'variable': k, 'coef_standardise': val})
coef = pd.DataFrame(coef)
coef.to_csv(SORTIE / 'essai_final_logistique_coefficients.csv', index=False)
print(
    coef.pivot_table(index='variable', columns=['Culture', 'Modèle'], values='coef_standardise')
    .round(2)
    .to_string()
)

for c in CULTURES:
    r = FITS[('TAMSAT', c, 'APLR', True)]
    for v in VILLES if r['structure'] == 'par site' else ['Bouaké']:
        (m, se, F), nom = modele_affiche(r, v)
        imp = pd.Series(
            m.m.get_feature_importance(), index=m.m.get_unique_term_affiliations()
        ).sort_values(ascending=False)
        print(f'APLR {c} {nom} :', ', '.join(f'{k} {val:.2f}' for k, val in imp.head(8).items()))

# %% [markdown]
# ## 15. Stratégies de semis dans la saison admissible (test)
#
# Chaque stratégie donne, pour chaque année, le premier jour de la saison où elle se déclenche
# (à défaut le dernier jour, compté « sans déclenchement »). Critères : faux départ (suite sèche
# observée éliminatoire dans les 30 jours suivant la date, même seuil que S ; il ne dépend pas de la
# condition de pluie R) et délai de semis (jours après le début de la saison, et écart au premier jour
# favorable observé après coup). Pratique paysanne : premier jour des mois traditionnels qui suit
# 10 mm en 2 jours (J-2..J-1, Marteau et al., 2011) ; calendrier fixe : premier jour des mois traditionnels.

# %%
strat = []
for c in CULTURES:
    test, P = PRED[('TAMSAT', c)]
    fam = MEILLEURE[c]
    retenues = [NOMS_REGLES[k] for k in ('a', 'b', 'c', 'd')] + [
        f'(e) {fam} sans prévision',
        f'(f) {fam} avec prévision',
    ]
    for v in VILLES:
        kv = (test['ville'] == v).to_numpy()
        T = test[kv].reset_index(drop=True)
        dv = TAB[('TAMSAT', v)].set_index('date')
        lo, hi = SAISON[(v, c)]
        for a in ANNEES_TEST:
            sais = ((T['date'].dt.year == a) & dans_saison(T['date'], v, c)).to_numpy()
            if not sais.any():
                continue
            idx_s = np.flatnonzero(sais)
            y = T[f'cible_{c}'].to_numpy()
            ok_fav = np.flatnonzero(sais & (y == 1))
            premier_fav = T.loc[ok_fav[0], 'date'] if len(ok_fav) else pd.NaT
            choix_ = {}
            for nom in retenues:
                p, se, _ = P[nom]
                dec_ = p[kv] >= se[kv]
                i = np.flatnonzero(sais & dec_)
                choix_[nom] = (
                    (T.loc[i[0], 'date'], False) if len(i) else (T.loc[idx_s[-1], 'date'], True)
                )
            # Pratique paysanne et calendrier fixe : sur la série journalière complète de l'année
            g = dv[(dv.index.year == a) & dv.index.month.isin(TRAD[c][v])]
            i = np.flatnonzero(g['pluie_2j'].to_numpy() >= 10)
            choix_['Pratique paysanne'] = (g.index[i[0]], False) if len(i) else (g.index[-1], True)
            choix_['Calendrier fixe'] = (g.index[0], False)
            for nom, (dte, defaut) in choix_.items():
                suite = dv.loc[dte, f'suite_{c}']
                strat.append(
                    {
                        'Culture': c,
                        'Ville': v,
                        'Année': a,
                        'Stratégie': nom,
                        'date': dte.date(),
                        'sans_declenchement': defaut,
                        'faux_depart': bool(suite > PARAM[c]['suite_max']),
                        'cible_le_jour': bool(dv.loc[dte, f'cible_{c}'] == 1),
                        'delai_depuis_debut_saison': int(min(dte.dayofyear, 365) - lo),
                        'ecart_premier_jour_favorable': (dte - premier_fav).days
                        if pd.notna(premier_fav)
                        else np.nan,
                    }
                )
strat = pd.DataFrame(strat)
strat.to_csv(SORTIE / 'essai_final_strategies_semis.csv', index=False)
syn = strat.groupby(['Culture', 'Stratégie']).agg(
    cas=('faux_depart', 'size'),
    faux_departs=('faux_depart', 'sum'),
    sans_declenchement=('sans_declenchement', 'sum'),
    cible_le_jour=('cible_le_jour', 'sum'),
    delai_median=('delai_depuis_debut_saison', 'median'),
    ecart_median_1er_fav=('ecart_premier_jour_favorable', 'median'),
)
syn.to_csv(SORTIE / 'essai_final_strategies_synthese.csv')
print(syn.to_string())

# %% [markdown]
# ## 16. Hypothèses : verdicts (test, TAMSAT, saison de semis, deux sites réunis)
#
# H1 performance : le meilleur modèle avec prévision a un F1 supérieur à (b), (c) et (d) ; retenue si la
# borne basse de l'intervalle bootstrap de l'écart est > 0. H1' apport propre de la prévision : même
# famille avec contre sans prévision (et contre (e') appris sur 1983-2020). H3 interprétabilité : le
# meilleur glassbox ne perd pas plus de delta = 0,05 de F1 face à la forêt aléatoire (borne basse > -delta).
# H4 généralisation : le modèle transféré ne perd pas plus de delta face au modèle local (borne basse
# > -delta). H2 robustesse temporelle (saison de semis) : retenue si le F1 de chaque année de test dépasse
# celui de la climatologie (années sans jour favorable ni déclenchement écartées) et si le F1 de test
# tombe dans la plage des F1 des 5 blocs de validation croisée de l'apprentissage.

# %%
hyp = []
bt = boot[(boot.Source == 'TAMSAT') & (boot['Périmètre'] == 'saison')]
for c in CULTURES:
    for v in VILLES + ['Deux sites']:
        b = bt[(bt.Culture == c) & (bt.Ville == v)]
        for _, r in b.iterrows():
            seuil_h = -DELTA if r['Approche 2'] == '(f) Forêt aléatoire avec prévision' else 0.0
            nom_h = (
                'H3 interprétabilité'
                if seuil_h
                else (
                    "H1' apport de la prévision"
                    if r['Approche 2'].startswith('(e')
                    else 'H1 performance'
                )
            )
            if r['Approche 1'] == r['Approche 2'] or not r['Approche 1'].startswith('(f)'):
                continue
            hyp.append(
                {
                    'Hypothèse': nom_h,
                    'Culture': c,
                    'Ville': v,
                    'comparaison': f'{r["Approche 1"]} - {r["Approche 2"]}',
                    'dF1': r['dF1'],
                    'IC2.5': r['dF1 IC2.5'],
                    'IC97.5': r['dF1 IC97.5'],
                    'retenue': bool(r['dF1 IC2.5'] > seuil_h),
                }
            )
g = gen[gen['Périmètre'] == 'saison']
for _, r in g.iterrows():
    hyp.append(
        {
            'Hypothèse': 'H4 généralisation',
            'Culture': r['Culture'],
            'Ville': f'{r["Appris sur"]} -> {r["Testé sur"]}',
            'comparaison': f'{r["Modèle"]} transféré - local',
            'dF1': r['F1 transféré'] - r['F1 local'],
            'IC2.5': r['dF1 IC2.5 (transféré - local)'],
            'IC97.5': r['dF1 IC97.5 (transféré - local)'],
            'retenue': bool(r['dF1 IC2.5 (transféré - local)'] > -DELTA),
        }
    )
# H2 robustesse temporelle : critère formel (saison de semis)
h2 = []
for c in CULTURES:
    app = JEUX[('TAMSAT', c, 'app')]
    test, P = PRED[('TAMSAT', c)]
    y_a, y_t = app[f'cible_{c}'].to_numpy(int), test[f'cible_{c}'].to_numpy(int)
    ks_a, ks_t = masque_saison(app, c), masque_saison(test, c)
    pc, sc_ = P[NOMS_REGLES['a']][:2]
    for fam, avec in ((MEILLEURE[c], True), (MEILLEURE[c], False)):
        r = FITS[('TAMSAT', c, fam, avec)]
        nom = f'{"(f)" if avec else "(e)"} {fam} {"avec" if avec else "sans"} prévision'
        p, se, _ = P[nom]
        for v in VILLES + ['Deux sites']:
            kv_a = np.ones(len(app), bool) if v == 'Deux sites' else (app['ville'] == v).to_numpy()
            kv_t = (
                np.ones(len(test), bool) if v == 'Deux sites' else (test['ville'] == v).to_numpy()
            )
            f1_cv = []
            for _, va in plis(app['date'].to_numpy()):
                k = np.zeros(len(app), bool)
                k[va] = True
                k &= ks_a & kv_a & ~np.isnan(r['oof'])
                if y_a[k].sum() + (r['oof'][k] >= r['seuils_oof'][k]).sum():
                    f1_cv.append(
                        f1_score(y_a[k], r['oof'][k] >= r['seuils_oof'][k], zero_division=0)
                    )
            k = ks_t & kv_t
            f1_test = f1_score(y_t[k], (p >= se)[k], zero_division=0)
            an = test['date'].dt.year.to_numpy()
            par_an = []
            for a in ANNEES_TEST:
                ka = k & (an == a)
                if y_t[ka].sum() + (p >= se)[ka].sum() + (pc >= sc_)[ka].sum() == 0:
                    continue  # année sans jour favorable ni déclenchement : non informative
                par_an.append(
                    (
                        a,
                        f1_score(y_t[ka], (p >= se)[ka], zero_division=0),
                        f1_score(y_t[ka], (pc >= sc_)[ka], zero_division=0),
                    )
                )
            au_dessus = all(fm > fc for _, fm, fc in par_an)
            dans_plage = bool(len(f1_cv) and min(f1_cv) <= f1_test <= max(f1_cv))
            h2.append(
                {
                    'Culture': c,
                    'Ville': v,
                    'Modèle': nom,
                    'F1 test saison': f1_test,
                    'F1 CV min': min(f1_cv) if f1_cv else np.nan,
                    'F1 CV max': max(f1_cv) if f1_cv else np.nan,
                    'années au-dessus de la climatologie': f'{sum(fm > fc for _, fm, fc in par_an)}/{len(par_an)}',
                    'F1 par année (modèle/clim.)': '; '.join(
                        f'{a}: {fm:.2f}/{fc:.2f}' for a, fm, fc in par_an
                    ),
                    'retenue': au_dessus and dans_plage,
                }
            )
            hyp.append(
                {
                    'Hypothèse': 'H2 robustesse',
                    'Culture': c,
                    'Ville': v,
                    'comparaison': nom,
                    'dF1': np.nan,
                    'IC2.5': np.nan,
                    'IC97.5': np.nan,
                    'retenue': au_dessus and dans_plage,
                }
            )
h2 = pd.DataFrame(h2)
h2.to_csv(SORTIE / 'essai_final_h2_robustesse.csv', index=False)
print(h2.round(3).to_string())
hyp = pd.DataFrame(hyp)
hyp.to_csv(SORTIE / 'essai_final_hypotheses.csv', index=False)
print(hyp.round(3).to_string())
print('Durée totale :', round(time.time() - T0), 's')

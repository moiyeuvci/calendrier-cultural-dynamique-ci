"""Bilan hydrique du sol (« seau ») et cible de semis : maïs et riz pluvial, Bouaké et Korhogo.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Les règles de pluie (Sivakumar, 1988 ; Stern et al., 1981) sont des raccourcis de l'eau disponible
dans le sol. Le script simule la réserve du sol jour par jour (réservoir unique, type FAO-56) avec la
pluie TAMSAT v3.1 et l'ETP FAO-56 d'ERA5, puis : (1) compare le seau aux sources indépendantes
(ESA CCI, station de Yamoussoukro, M'bé, CNRA) ; (2) définit une cible « bilan hydrique » et la compare
à la cible règle ; (3) évalue en validation croisée sur 2015-2020 un APLR qui prédit cette cible ;
(4) calcule l'indicateur « jours d'autonomie ». Toutes les séries s'arrêtent au 31 décembre 2020 :
les années de test 2021-2025 ne sont pas lues (assertion sur chaque tableau). Les fonctions de cible,
de variables et de validation croisée sont lues dans le texte de essai_final.py, sans l'exécuter.

Section du mémoire : 2.1.3 et 4.4.
Entrées : data/raw/data_era5_complet.csv, data/raw/tamsat_v31/, data/raw/esacci_sm/,
          data/raw/gfs/gfs_pluie_prevue_2015_2025.csv, data/raw/soilgrids/*.json
          (telecharger_soilgrids.py), code/complements/essai_final.py.
Sorties : data/outputs/results/bilan_hydrique_*.csv.
Exécution, depuis la racine du dépôt :
    python code/complements/bilan_hydrique.py
"""

# Les fonctions de essai_final.py sont définies par exec : ruff ne les voit pas.
# ruff: noqa: F821
# %%
import ast
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)


warnings.filterwarnings('ignore')
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 60)

FIN = pd.Timestamp('2020-12-31')
ANNEES_INTERDITES = set(range(2021, 2026))


def verifier_sans_test(nom, dates):
    """Assertion de la règle absolue : aucune date après le 31/12/2020."""
    dates = pd.DatetimeIndex(pd.Series(dates).dropna())
    assert len(dates) == 0 or dates.max() <= FIN, (
        f'{nom} contient des dates de test ({dates.max()})'
    )
    assert not (set(dates.year) & ANNEES_INTERDITES), nom


ROOT = Path(__file__).resolve().parents[2]
RESULTATS = ROOT / 'data/outputs/results'
SOILGRIDS = ROOT / 'data/raw/soilgrids'
FICHIER_PREV = ROOT / 'data/raw/gfs/gfs_pluie_prevue_2015_2025.csv'
T0 = time.time()

# Constantes reprises de l'essai final (mêmes valeurs)
SEC_MM, HORIZON, H_PREV = 1.0, 30, 9
VILLES, CULTURES = ['Bouaké', 'Korhogo'], ['mais', 'riz']
ANNEE_FIN_HIST = 2014
ANNEES_APP, ANNEES_TEST = list(range(2015, 2021)), []  # aucune année de test ici
DEBUT_DECISION, FIN_DECISION = 33, 274
SAISON = {
    ('Bouaké', 'mais'): (60, 151),
    ('Bouaké', 'riz'): (152, 186),
    ('Korhogo', 'mais'): (141, 190),
    ('Korhogo', 'riz'): (152, 185),
}

# Extraction des fonctions de l'essai final (texte source, sans exécuter le script)
_src = (ROOT / 'code/complements/essai_final.py').read_text()
_arbre = ast.parse(_src)
_NOMS = {
    'plus_longue_suite_seche_suivante',
    'condition_pluie',
    'cible',
    'composantes',
    'variables_observees',
    'suite_seche_max',
    'variables_prevues',
    'Climatologie',
    'construire',
    'bloc_de',
    'regle_fenetre',
    'regler_c',
    'appliquer_c',
    'Aplr',
    'copie',
    'plis',
    'meilleur_seuil',
    'oof',
    'variables',
    'PARAM',
    'KS',
    'BORNES',
    'OBS',
    'PREVU',
}
_morceaux = []
for n in _arbre.body:
    nom = (
        n.name
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        else (
            n.targets[0].id
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            else None
        )
    )
    if nom in _NOMS:
        _morceaux.append(ast.get_source_segment(_src, n))
from aplr import APLRClassifier  # noqa: E402,F401  (utilisé par la classe Aplr extraite)
from sklearn.base import clone  # noqa: E402,F401
from sklearn.metrics import precision_recall_curve  # noqa: E402,F401
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402,F401

exec('\n\n'.join(_morceaux), globals())
assert all(k in globals() for k in _NOMS), _NOMS - set(globals())
print('fonctions extraites de essai_final.py :', len(_morceaux))

# %% [markdown]
# ## 1. Données, coupées au 31/12/2020

# %%
JOURS = pd.date_range('1983-01-01', FIN, freq='D')
era = pd.read_csv(ROOT / 'data/raw/data_era5_complet.csv', parse_dates=['date'])
era = era[era['date'] <= FIN].sort_values(['ville', 'date'])
tam = pd.read_csv(ROOT / 'data/raw/tamsat_v31/tamsat_v31_journalier.csv', parse_dates=['date'])
tam = tam[(tam['echelle'] == 'maille') & (tam['date'] <= FIN)]
cci = pd.read_csv(ROOT / 'data/raw/esacci_sm/esacci_sm_journalier.csv', parse_dates=['date'])
cci = cci[cci['date'] <= FIN]
prev = pd.read_csv(FICHIER_PREV, parse_dates=['date_emission', 'date_valide'])
prev['ville'] = prev['ville'].replace({'Bouake': 'Bouaké'})
prev = prev[(prev['date_emission'] <= FIN) & (prev['date_valide'] <= FIN)]
for nom, d in (
    ('ERA5', era['date']),
    ('TAMSAT', tam['date']),
    ('CCI', cci['date']),
    ('GFS émission', prev['date_emission']),
    ('GFS validité', prev['date_valide']),
):
    verifier_sans_test(nom, d)

PLUIE, ETAT = {}, {}
for v in VILLES:
    t = tam[tam['ville'] == v].set_index('date').sort_index()
    PLUIE[('TAMSAT', v)] = t['rfe'].fillna(t['rfe_filled']).reindex(JOURS)
    PLUIE[('ERA5', v)] = era[era['ville'] == v].set_index('date')['precipitation'].reindex(JOURS)
    ETAT[v] = era[era['ville'] == v].set_index('date').reindex(JOURS)
    assert (
        PLUIE[('TAMSAT', v)].notna().all() and ETAT[v]['et0_fao_evapotranspiration'].notna().all()
    )
PREV_LARGE = {
    v: g.pivot(index='date_emission', columns='echeance_j', values='pluie_prevue_mm').reindex(
        columns=range(1, 17)
    )
    for v, g in prev.groupby('ville')
}
print('pluie annuelle moyenne 1983-2020 (mm) et jours >= 1 mm par an :')
for v in VILLES:
    for s in ('TAMSAT', 'ERA5'):
        p = PLUIE[(s, v)]
        print(
            f'  {v:8s} {s:7s} {p.groupby(p.index.year).sum().mean():6.0f} mm  '
            f'{(p >= 1).groupby(p.index.year).sum().mean():5.0f} jours'
        )

# %% [markdown]
# ## 2. Capacité utile (SoilGrids 2.0) et paramètres du seau
#
# SoilGrids 2.0 (Poggio et al., 2021) donne la teneur en eau à -33 kPa (wv0033, capacité au champ) et
# à -1500 kPa (wv1500, point de flétrissement). Les pixels des villes sont masqués (zone urbaine) : on a
# interrogé l'API REST (16/12/2026) en deux points ruraux à 10-15 km de chaque site (fichiers data/raw/soilgrids/*.json, telecharger_soilgrids.py).
# Réserve utile = somme sur les couches de (wv0033 - wv1500) x épaisseur. Les éléments grossiers
# (gravillons latéritiques fréquents) ne sont pas retirés : la valeur est un majorant.

# %%
EP = np.array([50, 100, 150, 300, 400])  # épaisseurs (mm) : 0-5, 5-15, 15-30, 30-60, 60-100 cm
ru = []
for f in sorted(SOILGRIDS.glob('*.json')):
    d = json.load(open(f))
    L = {
        x['name']: np.array([y['values']['mean'] for y in x['depths']], float)
        for x in d['properties']['layers']
    }
    awc = (L['wv0033'] - L['wv1500']) / 1000  # (10-2 cm3/cm3)*10 -> m3/m3
    ru.append(
        {
            'point': f.stem,
            'lon': d['geometry']['coordinates'][0],
            'lat': d['geometry']['coordinates'][1],
            'argile_0_30cm_%': (L['clay'][:3] * EP[:3]).sum() / EP[:3].sum() / 10,
            'sable_0_30cm_%': (L['sand'][:3] * EP[:3]).sum() / EP[:3].sum() / 10,
            'eau_utile_0_30cm_%vol': 100 * (awc[:3] * EP[:3]).sum() / EP[:3].sum(),
            'RU_0_30cm_mm': (awc[:3] * EP[:3]).sum(),
            'RU_0_60cm_mm': (awc[:4] * EP[:4]).sum(),
            'RU_0_100cm_mm': (awc * EP).sum(),
        }
    )
ru = pd.DataFrame(ru)
ru.to_csv(RESULTATS / 'bilan_hydrique_soilgrids_reserve_utile.csv', index=False)
print(ru.round(1).to_string())

# Paramètres du seau (cas de base et sensibilité)
# p : FAO-56, tableau 22 (maïs 0,55 ; riz pluvial : valeur générale 0,50, la valeur 0,20 du tableau vaut
# pour le riz inondé). Seuil de stress = (1 - p) x cap (équation 83 : RAW = p x TAW).
# Installation : durée de la phase initiale, FAO-56 tableau 11 (maïs, Nigeria humide : 20 j ; riz, tropiques : 30 j).
# Kc : Kc ini calculé par la procédure FAO-56 (figures 29 et 30b, équation 59, annexe 7 éq. 7-1, 7-3, 7-4),
# avec la pluie TAMSAT et l'ET0 ERA5 de la saison de semis, 1983-2020.
P_EPUISE = {'mais': 0.55, 'riz': 0.50}
N_INST = {'mais': 20, 'riz': 30}


def kc_courbe(tw, eto, tew, rew):
    """Kc ini de FAO-56 (annexe 7, éq. 7-3 et 7-4) pour un intervalle tw entre humectations."""
    eso = 1.15 * eto  # éq. 7-1
    t1 = rew / eso
    if tw <= t1:
        return 1.15
    k = (tew - (tew - rew) * np.exp(-(tw - t1) * eso * (1 + rew / (tew - rew)) / tew)) / (tw * eto)
    return min(k, 1.15)


def kc_ini(pluie, etp, v, c):
    """Humectation : pluie >= 0,2 ET0 (annexe 7), jours consécutifs regroupés ; sols moyens à fins (fig. 30b)."""
    d = pd.DataFrame({'p': pluie, 'e': etp}, index=JOURS)
    lo, hi = SAISON[(v, c)]
    doy = np.minimum(d.index.dayofyear, 365)
    d = d[(doy >= lo) & (doy <= hi)]
    n_ev, lame, eto, long_ = [], [], [], []
    for _, g in d.groupby(d.index.year):
        hum = (g['p'] >= 0.2 * g['e']).to_numpy()
        n = int((hum & ~np.r_[False, hum[:-1]]).sum())
        (
            n_ev.append(n),
            lame.append(g['p'][hum].sum()),
            eto.append(g['e'].mean()),
            long_.append(len(g)),
        )
    tw, e, i_moy = np.mean(long_) / np.mean(n_ev), np.mean(eto), np.sum(lame) / np.sum(n_ev)
    k29 = kc_courbe(tw, e, 10.0, min(max(2.5, 6 / e**0.5), 7))
    tew = min(28, 13 * e**0.5)
    k30 = kc_courbe(tw, e, tew, min(9, tew - 0.01))
    k = (
        k29 if i_moy <= 10 else k30 if i_moy >= 40 else k29 + (i_moy - 10) / 30 * (k30 - k29)
    )  # éq. 59
    return {
        'ville': v,
        'culture': c,
        'intervalle tw (j)': tw,
        'ET0 (mm/j)': e,
        'lame par humectation (mm)': i_moy,
        'Kc ini fig. 29': k29,
        'Kc ini fig. 30b': k30,
        'Kc ini': round(k, 2),
    }


kci = pd.DataFrame(
    [
        kc_ini(PLUIE[('TAMSAT', v)], ETAT[v]['et0_fao_evapotranspiration'], v, c)
        for v in VILLES
        for c in CULTURES
    ]
)
kci.to_csv(RESULTATS / 'bilan_hydrique_kc_ini_fao56.csv', index=False)
print(kci.round(2).to_string())
KC_INI = {(r['ville'], r['culture']): r['Kc ini'] for _, r in kci.iterrows()}

BASE = {
    'cap': 40.0,
    'kc': None,
    'n_inst': None,
}  # None : Kc ini et durée FAO-56 propres à chaque série
SENS = [
    ('base', BASE),
    ('cap 30', {**BASE, 'cap': 30.0}),
    ('cap 60', {**BASE, 'cap': 60.0}),
    ('cap 100 (zone racinaire)', {**BASE, 'cap': 100.0}),
    ('Kc 0,5', {**BASE, 'kc': 0.5}),
    ('Kc 1,0', {**BASE, 'kc': 1.0}),
    ('Kc 1,2', {**BASE, 'kc': 1.2}),
    ('installation 20 j', {**BASE, 'n_inst': 20}),
    ('installation 30 j', {**BASE, 'n_inst': 30}),
]


def kc_de(q, v, c):
    return KC_INI[(v, c)] if q['kc'] is None else q['kc']


def n_de(q, c):
    return N_INST[c] if q['n_inst'] is None else q['n_inst']


# %% [markdown]
# ## 3. Le seau
#
# W(t) = min(cap, max(0, W(t-1) + P(t) - ETR(t))), ETR(t) = Kc x ETP(t) x Ks(t),
# Ks = min(1, (W(t-1) + P(t)) / ((1 - p) x cap)) (FAO-56, éq. 84, écrite avec la réserve au lieu de
# l'épuisement). L'excédent au-dessus de cap est perdu (ruissellement et drainage). Départ à vide le
# 1er janvier 1983 (saison sèche) ; la réserve est vidée chaque saison sèche, donc le départ n'a plus
# d'effet après quelques mois.

# %%


def seau(pluie, etp, cap, kc, p, w0=0.0):
    pluie, etp = np.asarray(pluie, float), np.asarray(etp, float)
    w, out, seuil = w0, np.empty(len(pluie)), (1 - p) * cap
    for i in range(len(pluie)):
        dispo = w + pluie[i]
        ks = min(1.0, dispo / seuil) if seuil > 0 else 1.0
        w = min(cap, max(0.0, dispo - kc * etp[i] * ks))
        out[i] = w
    return out


def cible_seau(W, cap, p, n_inst):
    """1 si la réserve du jour J (pluie de J comprise) est au-dessus du seuil de stress (1-p)cap
    ET qu'elle ne passe jamais sous ce seuil dans J+1..J+n_inst ; NaN si la fenêtre sort des données."""
    seuil = (1 - p) * cap
    s = pd.Series(W)
    mini = s[::-1].rolling(n_inst, min_periods=n_inst).min()[::-1].shift(-1)  # min de J+1..J+n
    y = ((s >= seuil) & (mini >= seuil)).astype(float)
    y[mini.isna()] = np.nan
    return y.to_numpy()


def dans_saison(dates, v, c):
    doy = np.minimum(pd.DatetimeIndex(dates).dayofyear, 365)
    lo, hi = SAISON[(v, c)]
    return (doy >= lo) & (doy <= hi)


SEAU = {}  # (source pluie, ville, nom config, culture) -> (W, cible)
for v in VILLES:
    etp = ETAT[v]['et0_fao_evapotranspiration'].to_numpy()
    for nom, q in SENS:
        for c in CULTURES:
            for s in ('TAMSAT', 'ERA5'):
                if s == 'ERA5' and nom != 'base':
                    continue
                W = seau(PLUIE[(s, v)], etp, q['cap'], kc_de(q, v, c), P_EPUISE[c])
                SEAU[(s, v, nom, c)] = (W, cible_seau(W, q['cap'], P_EPUISE[c], n_de(q, c)))
# Cible règle (TAMSAT), reprise de l'essai final
REGLE = {}
for v in VILLES:
    for c in CULTURES:
        R, S, y, suite = composantes(PLUIE[('TAMSAT', v)].to_numpy(float), c)
        REGLE[(v, c)] = {'R': R, 'S': S, 'y': y, 'suite': suite}
print('seau calculé :', len(SEAU), 'séries')

# %% [markdown]
# ## 4. Validation du seau (a) : humidité satellite ESA CCI (2002-2020)
#
# Anomalies par rapport à la moyenne du jour de l'année 2002-2020 (lissée sur 31 jours), comme dans
# controle_cible_humidite_satellite.py. On compare la corrélation de l'anomalie CCI avec : l'anomalie de la réserve du
# seau TAMSAT, du seau ERA5 (même seau, pluie ERA5) et de l'humidité ERA5 0-7 cm (Open-Meteo).
# CCI mesure les premiers centimètres : on donne aussi la corrélation des moyennes sur 10 jours.


# %%
def anomalie(s):
    s = pd.Series(s, index=JOURS) if not isinstance(s, pd.Series) else s
    s = s[(s.index >= '2002-01-01') & (s.index <= FIN)]
    doy = s.index.dayofyear
    clim = s.groupby(doy).mean().reindex(range(1, 367))
    clim = (
        pd.concat([clim.iloc[-15:], clim, clim.iloc[:15]])
        .rolling(31, center=True, min_periods=10)
        .mean()
        .iloc[15:-15]
    )
    return s - clim.reindex(doy).to_numpy()


cor = []
for ech in ('2x2', 'cellule'):
    for v in VILLES:
        sm = (
            cci[(cci['ville'] == v) & (cci['echelle'] == ech)]
            .set_index('date')['sm']
            .reindex(JOURS)
        )
        a_cci = anomalie(sm)
        cands = {
            'seau TAMSAT (base)': SEAU[('TAMSAT', v, 'base', 'mais')][0],
            'seau TAMSAT cap 60': SEAU[('TAMSAT', v, 'cap 60', 'mais')][0],
            'seau TAMSAT cap 100': SEAU[('TAMSAT', v, 'cap 100 (zone racinaire)', 'mais')][0],
            'seau ERA5 (base)': SEAU[('ERA5', v, 'base', 'mais')][0],
            'humidité ERA5 0-7 cm': ETAT[v]['soil_moisture_0_to_7cm'].to_numpy(),
        }
        for nom, x in cands.items():
            a_x = anomalie(pd.Series(x, index=JOURS))
            for per, mois in (('année', range(1, 13)), ('mars-octobre', range(3, 11))):
                k = a_cci.notna() & a_x.notna() & a_cci.index.month.isin(list(mois))
                r = stats.spearmanr(a_cci[k], a_x[k])[0]
                r10 = (
                    pd.concat(
                        [
                            a_cci.where(k).rolling(10, min_periods=5).mean(),
                            a_x.where(k).rolling(10, min_periods=5).mean(),
                        ],
                        axis=1,
                    )
                    .dropna()
                    .corr()
                    .iloc[0, 1]
                )
                rb = stats.spearmanr(
                    sm.reindex(a_cci.index)[k], pd.Series(x, index=JOURS).reindex(a_cci.index)[k]
                )[0]
                cor.append(
                    {
                        'échelle CCI': ech,
                        'ville': v,
                        'série': nom,
                        'période': per,
                        'n jours': int(k.sum()),
                        'rho anomalies': r,
                        'r anomalies 10 j': r10,
                        'rho valeurs brutes': rb,
                    }
                )
cor = pd.DataFrame(cor)
cor.to_csv(RESULTATS / 'bilan_hydrique_validation_cci_correlations.csv', index=False)
print(cor[cor['échelle CCI'] == '2x2'].round(3).to_string())

# Jours « sol humide » : part des jours de la saison des pluies où la réserve dépasse le seuil de stress
hum = []
for v in VILLES:
    for s in ('TAMSAT', 'ERA5'):
        W = pd.Series(SEAU[(s, v, 'base', 'mais')][0], index=JOURS)
        hum.append(
            {
                'ville': v,
                'pluie': s,
                'jours >= 1 mm par an': (PLUIE[(s, v)] >= 1).groupby(JOURS.year).sum().mean(),
                'part des jours mars-octobre réserve >= seuil': (
                    W[JOURS.month.isin(range(3, 11))] >= (1 - P_EPUISE['mais']) * BASE['cap']
                ).mean(),
            }
        )
pd.DataFrame(hum).to_csv(RESULTATS / 'bilan_hydrique_jours_sol_humide_par_source.csv', index=False)
print(pd.DataFrame(hum).round(3).to_string())

# %% [markdown]
# ## 5. Validation du seau (b) : station de Yamoussoukro, M'bé, calendrier CNRA
#
# Station (Kouassi et al., 2020, 1980-2017, valeurs publiées) : risque d'une suite sèche de plus de 7 jours
# dans les 30 jours après le semis : 3 % fin mai, 66 % à la mi-juillet, nul à la mi-septembre, plus de 80 %
# de novembre à mi-février. Bouaké est à environ 90 km au nord-est (même régime bimodal du Centre).
# Équivalent seau : parmi les jours où la réserve est au-dessus du seuil, part de ceux où elle passe sous le
# seuil dans les 30 jours suivants (1983-2017). Équivalent règle : risque de suite sèche > 7 j (TAMSAT).

# %%
q_lignes = []
v = 'Bouaké'
k_per = (JOURS.year >= 1983) & (JOURS.year <= 2017)
quinz = pd.Series(
    JOURS.month.astype(str).str.zfill(2) + np.where(JOURS.day <= 15, '-1', '-2'), index=JOURS
)
W = SEAU[('TAMSAT', v, 'base', 'mais')][0]
y30 = cible_seau(W, BASE['cap'], P_EPUISE['mais'], 30)
ok_depart = W >= (1 - P_EPUISE['mais']) * BASE['cap']
suite = REGLE[(v, 'mais')]['suite']
df = pd.DataFrame(
    {
        'q': quinz,
        'echec_seau': np.where(ok_depart & ~np.isnan(y30), 1 - y30, np.nan),
        'suite_sup7': np.where(np.isnan(suite), np.nan, (suite > 7).astype(float)),
    },
    index=JOURS,
)[k_per]
prof = df.groupby('q').mean()
prof.to_csv(RESULTATS / 'bilan_hydrique_station_profil_risque_bouake.csv')
STATION = {'05-2': 0.03, '07-1': 0.66, '09-1': 0.0}
stat_cmp = pd.DataFrame(
    [
        {
            'quinzaine': q,
            'station Yamoussoukro (publié)': s,
            'règle TAMSAT Bouaké : suite > 7 j': prof.loc[q, 'suite_sup7'],
            'seau TAMSAT Bouaké : réserve sous le seuil dans 30 j': prof.loc[q, 'echec_seau'],
        }
        for q, s in STATION.items()
    ]
)
stat_cmp.to_csv(RESULTATS / 'bilan_hydrique_station_comparaison.csv', index=False)
print(stat_cmp.round(2).to_string())

# M'bé (riz, Bouaké) et CNRA : part des jours favorables par mois, 1983-2020, cible règle et cible seau
mois_lignes = []
for v in VILLES:
    for c in CULTURES:
        ys = SEAU[('TAMSAT', v, 'base', c)][1]
        yr = REGLE[(v, c)]['y']
        d = pd.DataFrame(
            {'seau': ys, 'regle': yr, 'mois': JOURS.month, 'an': JOURS.year}, index=JOURS
        )
        for m in range(2, 10):
            g = d[d['mois'] == m]
            mois_lignes.append(
                {
                    'ville': v,
                    'culture': c,
                    'mois': m,
                    'cible règle %': 100 * g['regle'].mean(),
                    'cible seau %': 100 * g['seau'].mean(),
                }
            )
mois = pd.DataFrame(mois_lignes)
mois.to_csv(RESULTATS / 'bilan_hydrique_parts_par_mois_1983_2020.csv', index=False)
# Test M'bé : juin contre mars et juin contre juillet-août, Wilcoxon apparié par année (riz, Bouaké)
mbe = []
d = pd.DataFrame(
    {
        'seau': SEAU[('TAMSAT', 'Bouaké', 'base', 'riz')][1],
        'regle': REGLE[('Bouaké', 'riz')]['y'],
        'mois': JOURS.month,
        'an': JOURS.year,
    }
)
for cib in ('regle', 'seau'):
    a = d.groupby(['an', 'mois'])[cib].mean().unstack()
    juin, mars, ja = a[6], a[3], (a[7] + a[8]) / 2
    for nom, x in (('juin > mars', mars), ('juin > juillet-août', ja)):
        mbe.append(
            {
                'cible': cib,
                'test': nom,
                'juin %': 100 * juin.mean(),
                'autre %': 100 * x.mean(),
                'années juin > autre': int((juin > x).sum()),
                'années': len(juin),
                'p Wilcoxon': stats.wilcoxon(juin, x).pvalue if (juin != x).any() else 1.0,
            }
        )
mbe = pd.DataFrame(mbe)
mbe.to_csv(RESULTATS / 'bilan_hydrique_mbe_tests.csv', index=False)
print(mbe.round(3).to_string())
print(
    mois.pivot_table(
        index=['ville', 'culture'], columns='mois', values=['cible règle %', 'cible seau %']
    )
    .round(0)
    .to_string()
)

# %% [markdown]
# ## 6. « Est-ce une copie de la règle ? » Accord entre cible seau et cible règle (dans la saison)

# %%
acc = []
for v in VILLES:
    for c in CULTURES:
        yr = REGLE[(v, c)]['y']
        Rr = REGLE[(v, c)]['R']
        for nom, _ in SENS:
            ys = SEAU[('TAMSAT', v, nom, c)][1]
            for per, k_an in (
                ('1983-2014', (JOURS.year <= 2014)),
                ('2015-2020', (JOURS.year >= 2015)),
            ):
                k = k_an & dans_saison(JOURS, v, c) & ~np.isnan(yr) & ~np.isnan(ys)
                a, b = yr[k].astype(int), ys[k].astype(int)
                acc.append(
                    {
                        'ville': v,
                        'culture': c,
                        'config seau': nom,
                        'période': per,
                        'jours': int(k.sum()),
                        'part règle %': 100 * a.mean(),
                        'part seau %': 100 * b.mean(),
                        'kappa': cohen_kappa_score(a, b),
                        'accord %': 100 * (a == b).mean(),
                        'règle=1 seau=1': int(((a == 1) & (b == 1)).sum()),
                        'règle=1 seau=0': int(((a == 1) & (b == 0)).sum()),
                        'règle=0 seau=1': int(((a == 0) & (b == 1)).sum()),
                        'règle=0 seau=0': int(((a == 0) & (b == 0)).sum()),
                        'jours règle rejetés par le seau %': 100 * (b[a == 1] == 0).mean()
                        if (a == 1).any()
                        else np.nan,
                        'jours seau sans la règle %': 100 * (a[b == 1] == 0).mean()
                        if (b == 1).any()
                        else np.nan,
                        'jours seau sans pluie de semis (R=0) %': 100 * (Rr[k][b == 1] == 0).mean()
                        if (b == 1).any()
                        else np.nan,
                    }
                )
acc = pd.DataFrame(acc)
acc.to_csv(RESULTATS / 'bilan_hydrique_accord_regle_seau.csv', index=False)
print(acc[acc['config seau'] == 'base'].round(2).to_string())
print(
    acc.pivot_table(index=['ville', 'culture', 'période'], columns='config seau', values='kappa')
    .round(2)
    .to_string()
)

# %% [markdown]
# ## 7. « Les jours d'entraînement sont-ils de bons jours ? » et arbitrage par l'humidité CCI
#
# Pour chaque jour de la saison (2002-2020), anomalie CCI moyenne sur J+10..J+30 (au moins 5 mesures).
# AUC de Mann-Whitney : jours positifs contre jours négatifs, pour chaque cible. Arbitrage : jours de
# désaccord « règle oui, seau non » contre « règle non, seau oui ».

# %%
arb, preuves = [], []
for v in VILLES:
    sm = cci[(cci['ville'] == v) & (cci['echelle'] == '2x2')].set_index('date')['sm'].reindex(JOURS)
    a_cci = anomalie(sm).reindex(JOURS)
    fut = a_cci[::-1].rolling(21, min_periods=5).mean()[::-1].shift(-10)  # J+10..J+30
    for c in CULTURES:
        yr = REGLE[(v, c)]['y']
        ys = SEAU[('TAMSAT', v, 'base', c)][1]
        k = (
            dans_saison(JOURS, v, c)
            & (JOURS.year >= 2002)
            & fut.notna().to_numpy()
            & ~np.isnan(yr)
            & ~np.isnan(ys)
        )
        f = fut.to_numpy()
        for nom, y in (('règle', yr), ('seau', ys)):
            pos, neg = f[k & (y == 1)], f[k & (y == 0)]
            u = stats.mannwhitneyu(pos, neg, alternative='greater')
            arb.append(
                {
                    'ville': v,
                    'culture': c,
                    'cible': nom,
                    'n pos': len(pos),
                    'n neg': len(neg),
                    'anomalie CCI J+10..J+30 pos': pos.mean(),
                    'neg': neg.mean(),
                    'AUC': u.statistic / (len(pos) * len(neg)),
                    'p': u.pvalue,
                }
            )
        g1, g2 = f[k & (yr == 1) & (ys == 0)], f[k & (yr == 0) & (ys == 1)]
        if len(g1) >= 3 and len(g2) >= 3:
            u = stats.mannwhitneyu(g2, g1, alternative='greater')
            arb.append(
                {
                    'ville': v,
                    'culture': c,
                    'cible': 'désaccord : seau seul (pos) contre règle seule (neg)',
                    'n pos': len(g2),
                    'n neg': len(g1),
                    'anomalie CCI J+10..J+30 pos': g2.mean(),
                    'neg': g1.mean(),
                    'AUC': u.statistic / (len(g1) * len(g2)),
                    'p': u.pvalue,
                }
            )
        # Part des jours « règle » qui ont vraiment une réserve suffisante pendant toute l'installation
        for per, k_an in (('1983-2014', JOURS.year <= 2014), ('2015-2020', JOURS.year >= 2015)):
            kk = k_an & dans_saison(JOURS, v, c) & (yr == 1) & ~np.isnan(ys)
            preuves.append(
                {
                    'ville': v,
                    'culture': c,
                    'période': per,
                    'jours règle': int(kk.sum()),
                    'part avec réserve suffisante (seau base) %': 100 * ys[kk].mean(),
                    **{
                        f'idem {n} %': 100 * np.nanmean(SEAU[('TAMSAT', v, n, c)][1][kk])
                        for n, _ in SENS[1:]
                    },
                }
            )
arb = pd.DataFrame(arb)
arb.to_csv(RESULTATS / 'bilan_hydrique_cci_arbitrage_cibles.csv', index=False)
preuves = pd.DataFrame(preuves)
preuves.to_csv(RESULTATS / 'bilan_hydrique_jours_regle_bons_jours.csv', index=False)
print(arb.round(3).to_string())
print(preuves.round(1).to_string())

# %% [markdown]
# ## 8. « Est-ce meilleur ? » Validation croisée sur 2015-2020 seulement
#
# Cible : cible seau (base). Lignes : jours de décision du 2 février au 1er octobre 2015-2020 avec la
# prévision du run de J-1 (comme l'essai final). TimeSeriesSplit 5 blocs, écart de 30 jours (fonction plis de
# l'essai final), modèle commun aux deux sites (indicatrice de site). Variables connues le matin de J :
# variables de l'essai final, état du seau à J-1, pluie prévue GFS (J..J+8).
# Comparaisons : (i) règle de pluie sans prévision (cumul observé >= k + fenêtre de dates, réglée sur les
# blocs d'apprentissage), (ii) seau seul (réserve à J-1 simulée sur J..J+8 avec la prévision corrigée de
# son biais ; règle « minimum >= s x seuil » + fenêtre), (iii) climatologie 1983-2014 de la cible seau.
# Le biais de la prévision (rapport des cumuls TAMSAT / GFS sur J..J+8) est appris sur 2015-2020 : un
# seul nombre par site, sans regarder le test.

# %%
TAB = {}
for v in VILLES:
    d = construire('TAMSAT', v, PREV_LARGE[v])
    verifier_sans_test('TAB', d['date'])
    for c in CULTURES:
        W, ys = SEAU[('TAMSAT', v, 'base', c)]
        d[f'cible_seau_{c}'] = ys
        h = (d['bloc'] == 'hist').to_numpy()
        d[f'clim_seau_{c}'] = (
            Climatologie().fit(ys[h], d['doy'].to_numpy()[h]).proba(d['doy'].to_numpy())
        )
        d[f'W_j1_{c}'] = pd.Series(W).shift(1).to_numpy()
    d['W_j1'] = d['W_j1_mais']
    d['W_j1_moy7'] = pd.Series(d['W_j1']).rolling(7).mean()
    d['W_j1_var3'] = d['W_j1'] - pd.Series(d['W_j1']).shift(3)
    TAB[v] = d

# Correction du biais GFS : rapport des cumuls sur J..J+8, jours de 2015-2020 en saison de décision
RAPPORT = {}
for v in VILLES:
    d = TAB[v]
    o9 = pd.Series(d['pluie_obs']).rolling(H_PREV).sum().shift(-(H_PREV - 1))
    k = (
        (d['bloc'] == 'app')
        & d['pp_9j'].notna()
        & o9.notna()
        & (d['doy'] >= DEBUT_DECISION)
        & (d['doy'] <= FIN_DECISION)
    )
    RAPPORT[v] = o9[k].sum() / d.loc[k, 'pp_9j'].sum()
print('rapport TAMSAT / GFS (J..J+8), 2015-2020 :', {k: round(x, 2) for k, x in RAPPORT.items()})
ETP_CLIM = {}
for v in VILLES:
    e = ETAT[v]['et0_fao_evapotranspiration']
    e = e[e.index.year <= ANNEE_FIN_HIST]
    ETP_CLIM[v] = e.groupby(e.index.dayofyear).mean().reindex(range(1, 367)).ffill()


def prevision_corrigee(v, J):
    """Pluie prévue pour J..J+8 par le run émis à J-1 (repli J-2), multipliée par le rapport appris sur 2015-2020."""
    pv = PREV_LARGE[v]
    for age, e0 in ((1, 2), (2, 3)):
        r = pv.reindex([J - pd.Timedelta(days=age)])
        E = r[list(range(e0, e0 + H_PREV))].to_numpy(float).ravel()
        if not np.isnan(E).any():
            return E * RAPPORT[v]
    return None


def simuler_avant(w0, pluie, etp, cap, kc, p):
    w, traj = w0, []
    seuil = (1 - p) * cap
    for pj, ej in zip(pluie, etp):
        dispo = w + pj
        w = min(cap, max(0.0, dispo - kc * ej * min(1.0, dispo / seuil)))
        traj.append(w)
    return np.array(traj)


for v in VILLES:
    d = TAB[v]
    for c in CULTURES:
        mins = np.full(len(d), np.nan)
        W = SEAU[('TAMSAT', v, 'base', c)][0]
        for i in np.flatnonzero(d['pp_j'].notna().to_numpy()):
            J = d['date'].iloc[i]
            E = prevision_corrigee(v, J)
            if E is None or i == 0:
                continue
            doys = [min((J + pd.Timedelta(days=t)).dayofyear, 366) for t in range(H_PREV)]
            traj = simuler_avant(
                W[i - 1],
                E,
                ETP_CLIM[v].reindex(doys).to_numpy(),
                BASE['cap'],
                KC_INI[(v, c)],
                P_EPUISE[c],
            )
            mins[i] = traj.min() / (
                (1 - P_EPUISE[c]) * BASE['cap']
            )  # >= 1 : reste au-dessus du seuil
        d[f'seau_prevu_min_{c}'] = mins

FEAT_SEAU = ['W_j1', 'W_j1_moy7', 'W_j1_var3']


def jeu_app(c):
    parts_ = []
    for v in VILLES:
        d = TAB[v]
        k = (d['bloc'] == 'app') & (d['doy'] >= DEBUT_DECISION) & (d['doy'] <= FIN_DECISION)
        g = d[k].copy()
        g['site_korhogo'] = float(v == 'Korhogo')
        parts_.append(
            g.dropna(
                subset=variables(c, True)
                + FEAT_SEAU
                + [f'seau_prevu_min_{c}', f'cible_seau_{c}', f'cible_{c}']
            )
        )
    out = pd.concat(parts_).sort_values(['date', 'ville']).reset_index(drop=True)
    verifier_sans_test('jeu apprentissage', out['date'])
    assert out['date'].dt.year.between(2015, 2020).all()
    return out


def oof_aplr(app, F, y, folds):
    best = None
    for lvl in (0, 1):
        o, sc = oof(
            Aplr(F, m=300, v=0.1, max_interaction_level=lvl), app[F].to_numpy(float), y, folds
        )
        if best is None or sc > best[1]:
            best = (o, sc, lvl)
    return best


def regle_oof(app, c, y, folds, score_col=None, grille=None):
    """Règle réglée sur chaque bloc d'apprentissage (F1), appliquée au bloc de validation."""
    o = np.full(len(app), np.nan)
    doy = np.minimum(app['doy'].to_numpy(), 366)
    for tr, va in folds:
        t, w = app.iloc[tr], app.iloc[va]
        if score_col is None:  # (i) règle de pluie sans prévision : regler_c de l'essai final
            d_tr = t.assign(**{f'cible_{c}': y[tr]})
            _, q = regler_c(d_tr, c)
            o[va] = appliquer_c(w, c, q)
        else:  # (ii) seau seul : score >= s et fenêtre [a, b]
            best = (-1,)
            for s in grille:
                base = t[score_col].to_numpy() >= s
                f1, a, b = regle_fenetre(base, y[tr], doy[tr])
                if f1 > best[0]:
                    best = (f1, s, a, b)
            _, s, a, b = best
            o[va] = ((w[score_col].to_numpy() >= s) & (doy[va] >= a) & (doy[va] <= b)).astype(float)
    return o


def scores(y, pred_bin=None, proba=None, seuil=None):
    if proba is not None:
        ok = ~np.isnan(proba)
        y, proba = y[ok], proba[ok]
        s = seuil if seuil is not None else meilleur_seuil(y, proba)
        pred_bin = (proba >= s).astype(int)
        pr = average_precision_score(y, proba)
    else:
        ok = ~np.isnan(pred_bin)
        y, pred_bin, pr = y[ok], pred_bin[ok].astype(int), np.nan
    return {
        'n': len(y),
        'part positifs': y.mean(),
        'PR-AUC': pr,
        'F1': f1_score(y, pred_bin, zero_division=0),
        'précision': precision_score(y, pred_bin, zero_division=0),
        'rappel': recall_score(y, pred_bin, zero_division=0),
    }


cv_lignes, OOF = [], {}
for c in CULTURES:
    t0 = time.time()
    app = jeu_app(c)
    y = app[f'cible_seau_{c}'].to_numpy(int)
    folds = plis(app['date'].to_numpy())
    val = np.zeros(len(app), bool)
    for _, va in folds:
        val[va] = True
    sais = np.array([dans_saison([dd], vv, c)[0] for dd, vv in zip(app['date'], app['ville'])])
    B_OBS = OBS + [
        f'chaleur_{c}_30j',
        f'clim_cible_{c}',
        f'clim_S_{c}',
        f'clim_seau_{c}',
        'site_korhogo',
    ]
    B_PREV = PREVU + [f'cum_obs_prev_{c}']
    S_SEAU = FEAT_SEAU + [f'seau_prevu_min_{c}']
    modeles = {
        'APLR complet (essai final + seau J-1 + prévision)': B_OBS + B_PREV + S_SEAU,
        'APLR sans prévision (essai final + seau J-1)': B_OBS + FEAT_SEAU,
        'APLR sans seau (variables essai final + prévision)': B_OBS + B_PREV,
        'APLR ni seau ni prévision (variables essai final)': B_OBS,
    }
    preds = {}
    for nom, F in modeles.items():
        o, sc, lvl = oof_aplr(app, F, y, folds)
        preds[nom] = ('proba', o)
        print(f'  {c} {nom} : PR-AUC moyenne des blocs {sc:.3f} (interactions {lvl})')
    preds['(i) règle de pluie sans prévision'] = ('bin', regle_oof(app, c, y, folds))
    preds['(ii) seau seul : réserve J-1 + prévision corrigée'] = (
        'bin',
        regle_oof(
            app,
            c,
            y,
            folds,
            f'seau_prevu_min_{c}',
            [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0],
        ),
    )
    preds['(ii) seau seul, score continu'] = (
        'proba',
        np.where(val, app[f'seau_prevu_min_{c}'].to_numpy(), np.nan),
    )
    preds['(iii) climatologie de la cible seau'] = (
        'proba',
        np.where(val, app[f'clim_seau_{c}'].to_numpy(), np.nan),
    )
    preds['cible règle publiée (TAMSAT, connue après coup)'] = (
        'bin',
        np.where(val, app[f'cible_{c}'].to_numpy(), np.nan),
    )
    OOF[c] = (app, preds, val, sais)
    for nom, (typ, o) in preds.items():
        for zone, kz in (('2 fév.-1er oct.', val), ('saison de semis', val & sais)):
            o2 = np.where(kz, o, np.nan)
            r = (
                scores(y.astype(float), proba=o2)
                if typ == 'proba'
                else scores(y.astype(float), pred_bin=o2)
            )
            cv_lignes.append({'culture': c, 'approche': nom, 'lignes': zone, **r})
    print(f'  {c} : {time.time() - t0:.0f} s')
cv = pd.DataFrame(cv_lignes)
cv.to_csv(RESULTATS / 'bilan_hydrique_cv_2015_2020_cible_seau.csv', index=False)
print(cv.round(3).to_string())

# %% [markdown]
# ## 9. Indicateur « jours d'autonomie » (pour la démo)
#
# Pour un jour J : réserve connue à J-1 (seau TAMSAT), pluie prévue J..J+8 du run de J-1 corrigée du
# biais appris sur 2015-2020, ETP climatologique 1983-2014 ; puis, au-delà de J+8, zéro pluie (variante
# prudente) ou pluie climatologique 1983-2014 (variante moyenne). Résultat : nombre de jours, comptés
# depuis J, pendant lesquels la réserve reste au-dessus du seuil de stress (plafonné à 60).

# %%
PLUIE_CLIM = {}
for v in VILLES:
    p = PLUIE[('TAMSAT', v)]
    p = p[p.index.year <= ANNEE_FIN_HIST]
    c_ = p.groupby(p.index.dayofyear).mean().reindex(range(1, 367)).ffill()
    PLUIE_CLIM[v] = (
        pd.concat([c_.iloc[-15:], c_, c_.iloc[:15]]).rolling(31, center=True).mean().iloc[15:-15]
    )


def jours_autonomie(ville, J, culture='mais', cap=BASE['cap'], kc=None, apres='zero', plafond=60):
    """Nombre de jours (depuis J) où la réserve reste au-dessus du seuil de stress, avec la prévision GFS
    corrigée pour J..J+8 puis zéro pluie ('zero') ou la pluie climatologique ('clim')."""
    J = pd.Timestamp(J)
    assert J <= FIN, 'règle absolue : pas de jour après le 31/12/2020'
    p = P_EPUISE[culture]
    seuil = (1 - p) * cap
    base = cap == BASE['cap'] and kc is None
    kc = KC_INI[(ville, culture)] if kc is None else kc
    W = (
        SEAU[('TAMSAT', ville, 'base', culture)][0]
        if base
        else seau(PLUIE[('TAMSAT', ville)], ETAT[ville]['et0_fao_evapotranspiration'], cap, kc, p)
    )
    i = JOURS.get_loc(J)
    E = prevision_corrigee(ville, J)
    if E is None:
        return {
            'date': J,
            'réserve J-1 (mm)': W[i - 1],
            'autonomie (jours)': np.nan,
            'prévision': 'absente',
        }
    jours = [J + pd.Timedelta(days=t) for t in range(plafond)]
    doys = [min(x.dayofyear, 366) for x in jours]
    pl = np.concatenate(
        [
            E,
            np.zeros(plafond - H_PREV)
            if apres == 'zero'
            else PLUIE_CLIM[ville].reindex(doys[H_PREV:]).to_numpy(),
        ]
    )
    traj = simuler_avant(W[i - 1], pl, ETP_CLIM[ville].reindex(doys).to_numpy(), cap, kc, p)
    sous = np.flatnonzero(traj < seuil)
    auto = int(sous[0]) if len(sous) else plafond
    return {
        'date': J,
        'réserve J-1 (mm)': W[i - 1],
        'seuil (mm)': seuil,
        'pluie prévue corrigée J..J+8 (mm)': E.sum(),
        'réserve à J+8 (mm)': traj[H_PREV - 1],
        'autonomie (jours)': auto,
        'tient au-delà de la prévision': auto >= H_PREV,
    }


# Exemple : saison de maïs 2018 à Bouaké (apprentissage)
ex = pd.DataFrame(
    [
        jours_autonomie('Bouaké', J, 'mais', apres=a) | {'variante': a}
        for J in pd.date_range('2018-03-01', '2018-05-31')
        for a in ('zero', 'clim')
    ]
)
ex.to_csv(RESULTATS / 'bilan_hydrique_autonomie_exemple_bouake_mais_2018.csv', index=False)
# Contrôle ex post sur 2015-2020 : réussite réelle (cible seau) selon la classe d'autonomie
ctrl = []
for v in VILLES:
    for c in CULTURES:
        d = TAB[v]
        k = (
            (d['bloc'] == 'app')
            & d['pp_j'].notna()
            & dans_saison(d['date'], v, c)
            & d[f'cible_seau_{c}'].notna()
        )
        for i in np.flatnonzero(k.to_numpy()):
            r = jours_autonomie(v, d['date'].iloc[i], c)
            ctrl.append(
                {
                    'ville': v,
                    'culture': c,
                    'autonomie': r['autonomie (jours)'],
                    'cible seau': d[f'cible_seau_{c}'].iloc[i],
                    'cible règle': d[f'cible_{c}'].iloc[i],
                }
            )
ctrl = pd.DataFrame(ctrl).dropna(subset=['autonomie'])
ctrl['classe'] = pd.cut(
    ctrl['autonomie'], [-1, 0, 4, 8, 14, 20, 60], labels=['0', '1-4', '5-8', '9-14', '15-20', '21+']
)
tab_auto = ctrl.groupby(['culture', 'classe'], observed=True).agg(
    jours=('cible seau', 'size'),
    reussite_seau=('cible seau', 'mean'),
    cible_regle=('cible règle', 'mean'),
)
tab_auto.to_csv(RESULTATS / 'bilan_hydrique_autonomie_controle_2015_2020.csv')
print(tab_auto.round(2).to_string())
print(
    'rho de Spearman autonomie / réussite seau :',
    ctrl.groupby('culture')
    .apply(lambda g: round(stats.spearmanr(g['autonomie'], g['cible seau'])[0], 3))
    .to_dict(),
)

# %% [markdown]
# ## 11. Contrôle final de la règle absolue

# %%
for v in VILLES:
    verifier_sans_test(f'TAB {v}', TAB[v]['date'])
verifier_sans_test('autonomie', ex['date'])
for c in CULTURES:
    verifier_sans_test(f'jeu {c}', OOF[c][0]['date'])
print(
    'Règle absolue vérifiée : aucune donnée postérieure au 31/12/2020. Durée :',
    round(time.time() - T0),
    's',
)

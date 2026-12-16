"""Sites, chemins et fonctions communes aux scripts de contrôle de la cible.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Module importé par les scripts controle_cible_*.py, telecharger_*.py et analyse_exploratoire_1983_2020.py.
Il fixe les coordonnées des sites, les fenêtres spatiales, les chemins des données téléchargées
(data/raw/, hors dépôt) et la cible publiée (Sivakumar, 1988 pour le maïs ; Stern et al., 1981 pour
le riz). Les séries s'arrêtent au 31 décembre 2020 : les années de test 2021-2025 ne sont pas lues.

La pluie ERA5 d'Open-Meteo correspond à la maille de 0,25 degré la plus proche : (7,75 ; -5,00) pour
Bouaké et (9,50 ; -5,75) pour Korhogo. Deux fenêtres par site pour CHIRPS (0,05 degré) et TAMSAT
(0,0375 degré) : « maille », le carré de 0,25 degré de la maille ERA5 (fenêtre principale), et
« local », un carré de +/- 0,03 degré autour du site. Boundiali, Lamto et Yamoussoukro servent aux
comparaisons avec des études publiées (Dekoula et al., 2018 ; Kouadio et al., 2026 ; Kouassi et al., 2020).

Section du mémoire : 2.6 et Annexe F.2.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTATS = ROOT / 'data/outputs/results'
FIGURES = ROOT / 'data/outputs/figures'

# Données téléchargées par les scripts telecharger_*.py (hors dépôt)
DOSSIER_TAMSAT = ROOT / 'data/raw/tamsat_v31'
DOSSIER_CHIRPS = ROOT / 'data/raw/chirps_v2'
DOSSIER_ESACCI = ROOT / 'data/raw/esacci_sm'
DOSSIER_ERA5_POINTS = ROOT / 'data/raw/era5_points_validation'
FICHIER_TAMSAT = DOSSIER_TAMSAT / 'tamsat_v31_journalier.csv'
FICHIER_CHIRPS = DOSSIER_CHIRPS / 'chirps_v2_journalier.csv'
FICHIER_ESACCI = DOSSIER_ESACCI / 'esacci_sm_journalier.csv'
FICHIER_ERA5_POINTS = DOSSIER_ERA5_POINTS / 'era5_openmeteo_4sites_1950_2025.csv'

FIN_ANNEE = 2020  # dernière année lue

# site : (lat, lon) du site, (lat, lon) de la maille ERA5 Open-Meteo
SITES = {
    'Bouaké': {'site': (7.69, -5.03), 'era5': (7.75, -5.00)},
    'Korhogo': {'site': (9.45, -5.63), 'era5': (9.50, -5.75)},
    'Boundiali': {'site': (9.52, -6.49), 'era5': (9.50, -6.50)},
    'Lamto': {'site': (6.22, -5.03), 'era5': (6.25, -5.00)},
    # station SODEXAM de Yamoussoukro (Kouassi et al., 2020)
    'Yamoussoukro': {'site': (6.90, -5.37), 'era5': (7.00, -5.25)},
}


def fenetre(ville, echelle):
    """(lat_min, lat_max, lon_min, lon_max) de la fenêtre demandée."""
    if echelle == 'maille':
        la, lo = SITES[ville]['era5']
        d = 0.125
    else:
        la, lo = SITES[ville]['site']
        d = 0.03
    return (la - d, la + d, lo - d, lo + d)


SEC_MM = 1.0
HORIZON = 30
CULTURES = ['mais', 'riz']
NOM_CULTURE = {'mais': 'maïs', 'riz': 'riz'}

# Saisons de semis admissibles (mémoire 4.2.2)
SAISON = {
    ('Bouaké', 'mais'): ((3, 1), (5, 31)),
    ('Bouaké', 'riz'): ((6, 1), (7, 5)),
    ('Korhogo', 'mais'): ((5, 21), (7, 9)),
    ('Korhogo', 'riz'): ((6, 1), (7, 4)),
}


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


def cible_serie(s, culture, sec_mm=SEC_MM):
    """Cible d'une série datée continue ; NaN si un jour manque dans J-4..J+30."""
    s = s.asfreq('D')
    y = cible(s.to_numpy(), culture, sec_mm)
    manque = s.isna().astype(float)
    trou = (manque.rolling(5).max().fillna(1).to_numpy() > 0) | (
        manque[::-1].rolling(HORIZON).max()[::-1].shift(-1).fillna(1).to_numpy() > 0
    )  # J+1..J+30
    y[trou] = np.nan
    return pd.Series(y, index=s.index)


def suite_seche_serie(s, sec_mm=SEC_MM):
    s = s.asfreq('D')
    return pd.Series(
        plus_longue_suite_seche_suivante(s.fillna(0).to_numpy(), sec_mm), index=s.index
    )


def condition_serie(s, culture, sec_mm=SEC_MM):
    s = s.asfreq('D')
    return pd.Series(condition_pluie(s.to_numpy(), culture, sec_mm), index=s.index)


def charger_pluies():
    """Dictionnaire {(source, ville): série journalière de pluie en mm}.

    ERA5 : fichier du projet pour Bouaké et Korhogo (1980-2025), complété avant 1980 et pour
    Boundiali et Lamto par la même pluie ERA5 lue sur Open-Meteo (identique sur 1980-2025).
    Toutes les séries s'arrêtent au 31 décembre 2020 (FIN_ANNEE).
    """
    out = {}
    projet = pd.read_csv(ROOT / 'data/raw/data_era5_complet.csv', parse_dates=['date'])
    om = pd.read_csv(FICHIER_ERA5_POINTS, parse_dates=['date'])
    for v, g in om.groupby('ville'):
        s = g.set_index('date')['precipitation'].astype(float)
        if v in ('Bouaké', 'Korhogo'):
            p = projet[projet.ville == v].set_index('date')['precipitation']
            s = pd.concat([s[s.index < p.index.min()], p])
        out[('ERA5', v)] = s.sort_index().asfreq('D')
    f = FICHIER_CHIRPS
    if f.exists():
        ch = pd.read_csv(f, parse_dates=['date'])
        for (v, e), g in ch.groupby(['ville', 'echelle']):
            out[(f'CHIRPS {e}', v)] = g.set_index('date')['precipitation'].sort_index().asfreq('D')
    f = FICHIER_TAMSAT
    if f.exists():
        tm = pd.read_csv(f, parse_dates=['date'])
        for (v, e), g in tm.groupby(['ville', 'echelle']):
            t = g.set_index('date')['rfe'].sort_index().asfreq('D')
            out[(f'TAMSAT {e}', v)] = t
            # Jours manquants remplis par le champ rfe_filled de TAMSAT (égal à rfe les jours présents)
            out[(f'TAMSAT {e} comblé', v)] = (
                g.set_index('date')['rfe_filled'].sort_index().asfreq('D')
            )
    fin = pd.Timestamp(FIN_ANNEE, 12, 31)
    return {k: s[s.index <= fin] for k, s in out.items()}


def jour_vers_date(j):
    """Jour de l'année (année non bissextile) en texte « 24 mars »."""
    if not np.isfinite(j):
        return '-'
    mois = [
        'janv.',
        'févr.',
        'mars',
        'avril',
        'mai',
        'juin',
        'juil.',
        'août',
        'sept.',
        'oct.',
        'nov.',
        'déc.',
    ]
    d = pd.Timestamp('2001-01-01') + pd.Timedelta(days=int(round(j)) - 1)
    return f'{d.day} {mois[d.month - 1]}'


def holm(p):
    """Valeurs p corrigées par la méthode de Holm."""
    p = np.asarray(p, float)
    ordre = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    cour = 0.0
    for k, i in enumerate(ordre):
        cour = max(cour, min(1.0, (m - k) * p[i]))
        adj[i] = cour
    return adj

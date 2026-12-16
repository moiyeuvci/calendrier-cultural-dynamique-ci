"""Humidité du sol ESA CCI après un jour favorable et après un faux départ.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Un faux départ est un jour où la condition de pluie de la cible est remplie mais où une suite
sèche éliminatoire suit. On compare, sur 2002-2020 (1er mars - 31 août), l'humidité de surface
ESA CCI SM (COMBINED) qui suit les jours favorables et les faux départs, en anomalie par rapport
à la climatologie 2002-2020 du même jour (lissée sur 31 jours). Premier jour de chaque épisode
seulement. Indicateurs sur J+10..J+30 : anomalie moyenne et minimale, part des jours sous le
25e centile ; écart-type sur J+1..J+30. Tests de Mann-Whitney (correction de Holm), AUC, et
Wilcoxon apparié sur les moyennes annuelles. Cible calculée avec ERA5, CHIRPS et TAMSAT.

Section du mémoire : 2.6 et Annexe F.2 (Tableau 37).
Entrées : data/raw/esacci_sm/esacci_sm_journalier.csv (telecharger_esacci_sm.py, hors dépôt),
          data/raw/data_era5_complet.csv et séries de pluie téléchargées.
Sorties : data/outputs/results/controle_cible_humidite_episodes.csv,
          controle_cible_humidite_tests.csv
Exécution, depuis la racine du dépôt :
    python code/complements/controle_cible_humidite_satellite.py
"""

import numpy as np
import pandas as pd
from scipy import stats

from outils_cible import (
    CULTURES,
    FICHIER_ESACCI,
    FIN_ANNEE,
    RESULTATS,
    charger_pluies,
    cible_serie,
    condition_serie,
    holm,
)


VILLES = ['Bouaké', 'Korhogo']


def preparer_sm(echelle):
    sm = pd.read_csv(FICHIER_ESACCI, parse_dates=['date'])
    sm = sm[
        (sm.echelle == echelle) & (sm.date.dt.year <= FIN_ANNEE)
    ]  # climatologie sans les années de test
    out = {}
    for v, g in sm.groupby('ville'):
        s = g.set_index('date')['sm'].sort_index()
        s = s.reindex(pd.date_range(f'{s.index.year.min()}-01-01', f'{s.index.year.max()}-12-31'))
        doy = s.index.dayofyear
        clim = s.groupby(doy).mean().reindex(range(1, 367))
        clim = (
            pd.concat([clim.iloc[-15:], clim, clim.iloc[:15]])
            .rolling(31, center=True, min_periods=10)
            .mean()
            .iloc[15:-15]
        )
        q25 = (
            s.groupby(doy)
            .quantile(0.25)
            .reindex(range(1, 367))
            .rolling(31, center=True, min_periods=10)
            .mean()
        )
        out[v] = pd.DataFrame(
            {'sm': s, 'anom': s - clim.reindex(doy).to_numpy(), 'q25': q25.reindex(doy).to_numpy()},
            index=s.index,
        )
    return out


def indicateurs(sm, j):
    """Indicateurs d'humidité après le jour j (index de date)."""
    a = sm.loc[j + pd.Timedelta(days=10) : j + pd.Timedelta(days=30)]
    b = sm.loc[j + pd.Timedelta(days=1) : j + pd.Timedelta(days=30)]
    if a['sm'].notna().sum() < 10:
        return None
    ok = a['sm'].notna()
    return {
        'anom_moy_J10_J30': a['anom'].mean(),
        'anom_min_J10_J30': a['anom'].min(),
        'ecart_type_J1_J30': b['sm'].std(),
        'part_sous_P25_J10_J30': (a['sm'][ok] < a['q25'][ok]).mean(),
        'jours_mesures_J10_J30': int(ok.sum()),
    }


def main():
    P = charger_pluies()
    lignes, evenements = [], []
    for echelle in ('2x2', 'cellule'):
        SM = preparer_sm(echelle)
        for ville in VILLES:
            sm = SM[ville]
            for src in ('ERA5', 'CHIRPS maille', 'TAMSAT maille comblé'):
                p = P[(src, ville)]
                for culture in CULTURES:
                    y = cible_serie(p, culture)
                    c = condition_serie(p, culture)
                    d = pd.DataFrame({'y': y, 'c': c}).dropna()
                    d = d[
                        (d.index.year >= 2002)
                        & (d.index.year <= FIN_ANNEE)
                        & d.index.month.isin(range(3, 9))
                    ]
                    d = d[d.c == 1]
                    d['groupe'] = np.where(d.y == 1, 'favorable', 'faux départ')
                    # premier jour de chaque épisode (jours consécutifs de même groupe)
                    nouveau = (d.index.to_series().diff().dt.days != 1) | (
                        d['groupe'] != d['groupe'].shift()
                    )
                    d = d[nouveau.to_numpy()]
                    for j, r in d.iterrows():
                        ind = indicateurs(sm, j)
                        if ind is None:
                            continue
                        evenements.append(
                            {
                                'echelle': echelle,
                                'ville': ville,
                                'source_pluie': src,
                                'culture': culture,
                                'date': j,
                                'groupe': r['groupe'],
                                **ind,
                            }
                        )
    ev = pd.DataFrame(evenements)
    ev.to_csv(RESULTATS / 'controle_cible_humidite_episodes.csv', index=False)
    mesures = ['anom_moy_J10_J30', 'anom_min_J10_J30', 'ecart_type_J1_J30', 'part_sous_P25_J10_J30']
    for (ech, v, src, cu), g in ev.groupby(['echelle', 'ville', 'source_pluie', 'culture']):
        f, fd = g[g.groupe == 'favorable'], g[g.groupe == 'faux départ']
        for m in mesures:
            u = (
                stats.mannwhitneyu(f[m], fd[m], alternative='two-sided')
                if len(f) and len(fd)
                else None
            )
            an = g.groupby([g.date.dt.year, 'groupe'])[m].mean().unstack().dropna()
            w = stats.wilcoxon(an['favorable'], an['faux départ']) if len(an) >= 6 else None
            lignes.append(
                {
                    'echelle': ech,
                    'ville': v,
                    'source_pluie': src,
                    'culture': cu,
                    'mesure': m,
                    'episodes_favorables': len(f),
                    'episodes_faux_depart': len(fd),
                    'mediane_favorable': f[m].median(),
                    'mediane_faux_depart': fd[m].median(),
                    'AUC_fav_sup_faux': u.statistic / (len(f) * len(fd)) if u else np.nan,
                    'mannwhitney_p': u.pvalue if u else np.nan,
                    'annees_appariees': len(an),
                    'wilcoxon_annees_p': w.pvalue if w else np.nan,
                    'annees_fav_sup': int((an['favorable'] > an['faux départ']).sum()),
                }
            )
    res = pd.DataFrame(lignes)
    ok = res['mannwhitney_p'].notna()
    res.loc[ok, 'mannwhitney_p_holm'] = holm(res.loc[ok, 'mannwhitney_p'])
    res.to_csv(RESULTATS / 'controle_cible_humidite_tests.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(res.round(4).to_string())


if __name__ == '__main__':
    main()

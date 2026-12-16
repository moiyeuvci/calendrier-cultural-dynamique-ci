"""Quand ERA5 et une autre pluie ne voient pas la même suite sèche, que dit l'humidité ESA CCI ?

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

1. Lien jour par jour (1er mars - 31 août, 2002-2020) entre la plus longue suite sèche des
   30 jours suivants selon chaque source et l'anomalie d'humidité ESA CCI sur J+1..J+30
   (Spearman ; différence entre sources, intervalle à 95 % par tirage des années).
2. Jours où la cible ERA5 vaut 1, séparés selon que CHIRPS ou TAMSAT voit, ou non, une suite
   sèche éliminatoire dans les mêmes 30 jours ; humidité qui suit comparée par Mann-Whitney sur
   les premiers jours d'épisode (correction de Holm).

Section du mémoire : 2.6 et Annexe F.2 (humidité du sol ESA CCI).
Entrées : data/raw/esacci_sm/esacci_sm_journalier.csv et séries de pluie (data/raw/, hors dépôt).
Sorties : data/outputs/results/controle_cible_arbitrage_correlations.csv,
          controle_cible_arbitrage_desaccords.csv
Exécution, depuis la racine du dépôt :
    python code/complements/controle_cible_arbitrage_sources.py
"""

import numpy as np
import pandas as pd
from scipy import stats

from outils_cible import (
    CULTURES,
    FIN_ANNEE,
    RESULTATS,
    charger_pluies,
    cible_serie,
    holm,
    suite_seche_serie,
)

from controle_cible_humidite_satellite import indicateurs, preparer_sm

RNG = np.random.default_rng(1)
AUTRES = ['CHIRPS maille', 'TAMSAT maille']


def anomalie_suivante(sm):
    """Anomalie moyenne de J+1 à J+30 (au moins 15 jours mesurés)."""
    a = sm['anom']
    moy = a[::-1].rolling(30, min_periods=15).mean()[::-1].shift(-1)
    return moy


def main():
    P = charger_pluies()
    SM = preparer_sm('2x2')
    cor, des = [], []
    for ville in ('Bouaké', 'Korhogo'):
        anom = anomalie_suivante(SM[ville])
        base = {'ERA5': suite_seche_serie(P[('ERA5', ville)])}
        for src in AUTRES:
            if (src, ville) in P:
                s = suite_seche_serie(P[(src, ville)])
                s[P[(src, ville)].asfreq('D').isna()] = np.nan
                base[src] = s
        d = pd.DataFrame(base)
        d['anom'] = anom
        d = d[
            (d.index.year >= 2002) & (d.index.year <= FIN_ANNEE) & d.index.month.isin(range(3, 9))
        ].dropna()
        annees = d.index.year.unique().to_numpy()
        for src in base:
            r = stats.spearmanr(d[src], d['anom'])[0]
            ligne = {
                'ville': ville,
                'source': src,
                'jours': len(d),
                'spearman_suite_vs_anomalie': r,
            }
            if src != 'ERA5':
                diff = []
                for _ in range(2000):
                    tir = RNG.choice(annees, len(annees))
                    e = pd.concat([d[d.index.year == a] for a in tir])
                    diff.append(
                        stats.spearmanr(e[src], e['anom'])[0]
                        - stats.spearmanr(e['ERA5'], e['anom'])[0]
                    )
                ligne['diff_avec_ERA5'] = r - stats.spearmanr(d['ERA5'], d['anom'])[0]
                ligne['diff_IC95'] = '%.3f à %.3f' % tuple(np.percentile(diff, [2.5, 97.5]))
            cor.append(ligne)

        for culture in CULTURES:
            lim = 7 if culture == 'mais' else 6
            y = cible_serie(P[('ERA5', ville)], culture)
            for src in AUTRES:
                if (src, ville) not in P:
                    continue
                e = pd.DataFrame({'y': y, 'autre_suite': base[src]}).dropna()
                e = e[
                    (e.index.year >= 2002)
                    & (e.index.year <= FIN_ANNEE)
                    & e.index.month.isin(range(3, 9))
                    & (e.y == 1)
                ]
                e['groupe'] = np.where(
                    e['autre_suite'] > lim,
                    'autre source : suite sèche',
                    'autre source : pas de suite sèche',
                )
                nouveau = (e.index.to_series().diff().dt.days != 1) | (
                    e['groupe'] != e['groupe'].shift()
                )
                e = e[nouveau.to_numpy()]
                rows = []
                for j, r in e.iterrows():
                    ind = indicateurs(SM[ville], j)
                    if ind is not None:
                        rows.append({'groupe': r['groupe'], **ind})
                rows = pd.DataFrame(rows)
                a = rows[rows.groupe == 'autre source : suite sèche']
                b = rows[rows.groupe == 'autre source : pas de suite sèche']
                for m in ('anom_moy_J10_J30', 'anom_min_J10_J30', 'part_sous_P25_J10_J30'):
                    u = stats.mannwhitneyu(a[m], b[m]) if len(a) and len(b) else None
                    des.append(
                        {
                            'ville': ville,
                            'culture': culture,
                            'autre_source': src,
                            'mesure': m,
                            'episodes_ERA5_fav_autre_suite_seche': len(a),
                            'episodes_ERA5_fav_autre_sans_suite': len(b),
                            'mediane_autre_suite_seche': a[m].median(),
                            'mediane_autre_sans_suite': b[m].median(),
                            'mannwhitney_p': u.pvalue if u else np.nan,
                        }
                    )
    cor = pd.DataFrame(cor)
    des = pd.DataFrame(des)
    des['mannwhitney_p_holm'] = holm(des['mannwhitney_p'].fillna(1))
    cor.to_csv(RESULTATS / 'controle_cible_arbitrage_correlations.csv', index=False)
    des.to_csv(RESULTATS / 'controle_cible_arbitrage_desaccords.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(cor.round(3).to_string())
    print(des.round(4).to_string())


if __name__ == '__main__':
    main()

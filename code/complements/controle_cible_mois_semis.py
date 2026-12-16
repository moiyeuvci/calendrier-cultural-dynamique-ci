"""Mois de semis selon la cible, comparés aux essais de M'bé et aux calendriers recommandés.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Pour chaque site, culture, source de pluie et mois ou quinzaine : part des jours favorables,
risque d'une suite sèche éliminatoire dans les 30 jours (plus de 7 jours pour le maïs, 7 jours
ou plus pour le riz), réussite après la condition de pluie et pluie de la phase reproductive du
riz (J+60 à J+100). Riz à Bouaké : mars, juin et juillet-août comparés aux essais de Husson et
al. (2022), sur 2017-2020 et sur toute la série, par des tests de Wilcoxon appariés par année
(correction de Holm). Mois de mars à août comparés aux conseils du CNRA. Séries arrêtées au
31 décembre 2020.

Section du mémoire : 2.6 et Annexe F.2 (essais de M'bé, mois conseillés par le CNRA).
Entrées : data/raw/data_era5_complet.csv et séries téléchargées (data/raw/, hors dépôt).
Sorties : data/outputs/results/controle_cible_indicateurs_par_mois.csv,
          controle_cible_indicateurs_par_quinzaine.csv, controle_cible_husson_tests.csv,
          controle_cible_husson_classes_semis.csv
Exécution, depuis la racine du dépôt :
    python code/complements/controle_cible_mois_semis.py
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
    condition_serie,
    holm,
    suite_seche_serie,
)


VILLES = ['Bouaké', 'Korhogo']
SOURCES = [
    'ERA5',
    'CHIRPS maille',
    'CHIRPS local',
    'TAMSAT maille',
    'TAMSAT local',
    'TAMSAT maille comblé',
]
LIM = {'mais': 7, 'riz': 6}  # suite éliminatoire : > 7 j (maïs), >= 7 j (riz)


def table_jours(p, culture, a0, a1):
    """Indicateurs journaliers pour les années a0..a1."""
    y = cible_serie(p, culture)
    c = condition_serie(p, culture)
    s = suite_seche_serie(p)
    repro = p.asfreq('D')[::-1].rolling(41, min_periods=41).sum()[::-1].shift(-60)  # J+60..J+100
    d = pd.DataFrame({'cible': y, 'condition': c, 'suite': s, 'pluie_J60_J100': repro})
    d = d[(d.index.year >= a0) & (d.index.year <= a1)].dropna(subset=['cible'])
    d['suite_eliminatoire'] = (d['suite'] > LIM[culture]).astype(float)
    d['mois'] = d.index.month
    d['quinzaine'] = d.index.month.astype(str).str.zfill(2) + np.where(
        d.index.day <= 15, '-1', '-2'
    )
    d['année'] = d.index.year
    return d


def resume(d, cle):
    g = d.groupby(cle)
    out = pd.DataFrame(
        {
            'part_fav': g['cible'].mean(),
            'risque_suite_seche': g['suite_eliminatoire'].mean(),
            'jours_condition_pluie': g['condition'].sum(),
            'reussite_si_condition': d[d['condition'] == 1]
            .groupby(cle)['suite_eliminatoire']
            .apply(lambda x: 1 - x.mean()),
            'pluie_J60_J100_mediane': g['pluie_J60_J100'].median(),
        }
    )
    return out


def main():
    P = charger_pluies()
    mois_l, quinz_l, tests = [], [], []
    for ville in VILLES:
        for culture in CULTURES:
            for src in SOURCES:
                if (src, ville) not in P:
                    continue
                p = P[(src, ville)]
                a_deb = max(1981, p.first_valid_index().year)
                for periode, (a0, a1) in (
                    ('série complète', (a_deb, FIN_ANNEE)),
                    ('2017-2020', (2017, 2020)),
                ):
                    d = table_jours(p, culture, a0, a1)
                    if d['année'].nunique() < (a1 - a0 + 1):  # source incomplète sur la période
                        continue
                    r = resume(d, 'mois').reset_index()
                    r.insert(0, 'années', f'{a0}-{a1}')
                    r.insert(0, 'période', periode)
                    r.insert(0, 'source', src)
                    r.insert(0, 'culture', culture)
                    r.insert(0, 'ville', ville)
                    mois_l.append(r)
                    q = resume(d, 'quinzaine').reset_index()
                    q.insert(0, 'période', periode)
                    q.insert(0, 'source', src)
                    q.insert(0, 'culture', culture)
                    q.insert(0, 'ville', ville)
                    quinz_l.append(q)
                    # Riz à Bouaké : classes de semis des essais de M'bé
                    if ville == 'Bouaké' and culture == 'riz':
                        d['classe'] = np.select(
                            [d.mois == 3, d.mois == 6, d.mois.isin([7, 8])],
                            ['mars', 'juin', 'juillet-août'],
                            'autre',
                        )
                        par_an = (
                            d[d.classe != 'autre']
                            .groupby(['année', 'classe'])[
                                ['cible', 'suite_eliminatoire', 'pluie_J60_J100']
                            ]
                            .mean()
                            .unstack()
                        )
                        for var in ('cible', 'suite_eliminatoire'):
                            for autre in ('mars', 'juillet-août'):
                                a, b = par_an[(var, 'juin')], par_an[(var, autre)]
                                ligne = {
                                    'source': src,
                                    'période': periode,
                                    'années_réelles': f'{a0}-{a1}',
                                    'indicateur': var,
                                    'comparaison': f'juin - {autre}',
                                    'années': len(a),
                                    'moyenne_juin': a.mean(),
                                    'moyenne_autre': b.mean(),
                                    'annees_juin_superieur': int((a > b).sum()),
                                    'annees_egal': int((a == b).sum()),
                                }
                                if periode == 'série complète':
                                    ligne['wilcoxon_p'] = stats.wilcoxon(a, b).pvalue
                                tests.append(ligne)
    mois = pd.concat(mois_l, ignore_index=True)
    quinz = pd.concat(quinz_l, ignore_index=True)
    mois.to_csv(RESULTATS / 'controle_cible_indicateurs_par_mois.csv', index=False)
    quinz.to_csv(RESULTATS / 'controle_cible_indicateurs_par_quinzaine.csv', index=False)
    t = pd.DataFrame(tests)
    ok = t['wilcoxon_p'].notna()
    t.loc[ok, 'wilcoxon_p_holm'] = holm(t.loc[ok, 'wilcoxon_p'])
    t.to_csv(RESULTATS / 'controle_cible_husson_tests.csv', index=False)

    # Classes de semis des essais de M'bé
    husson = []
    for src in SOURCES:
        for periode in ('série complète', '2017-2020'):
            m = mois[
                (mois.ville == 'Bouaké')
                & (mois.culture == 'riz')
                & (mois.source == src)
                & (mois['période'] == periode)
            ]
            if m.empty:
                continue
            m = m.set_index('mois')
            # juillet-août : moyenne simple des deux mois (même nombre de jours)
            for nom, ms in (('mars', [3]), ('juin', [6]), ('juillet-août', [7, 8])):
                husson.append(
                    {
                        'source': src,
                        'période': periode,
                        'semis': nom,
                        'part_fav': m.loc[ms, 'part_fav'].mean(),
                        'risque_suite_seche': m.loc[ms, 'risque_suite_seche'].mean(),
                        'reussite_si_condition': m.loc[ms, 'reussite_si_condition'].mean(),
                        'pluie_J60_J100_mediane': m.loc[ms, 'pluie_J60_J100_mediane'].mean(),
                    }
                )
    h = pd.DataFrame(husson)
    h.to_csv(RESULTATS / 'controle_cible_husson_classes_semis.csv', index=False)

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(h.round(3).to_string())
    print(t.round(4).to_string())
    m = mois[(mois['période'] == 'série complète') & mois.mois.between(3, 9)]
    for var in ('part_fav', 'risque_suite_seche', 'reussite_si_condition'):
        print('---', var)
        print(
            (m.pivot_table(index=['ville', 'culture', 'source'], columns='mois', values=var) * 100)
            .round(0)
            .to_string()
        )


if __name__ == '__main__':
    main()

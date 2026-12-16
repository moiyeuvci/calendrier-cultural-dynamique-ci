"""Dernière date de semis à Korhogo refaite sur 1980-2020.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Même calcul que resultats_complementaires.py (partie 11) : réserve de 70 mm pleine au
30 septembre, pluie et ETP d'ERA5, fin des pluies au premier jour dès le 1er octobre où la
réserve vaut 0,05 mm au plus. La dernière date de semis est la dernière date où un cycle de
105 jours (maïs) ou de 110 jours (riz) arrive à maturité avant la fin des pluies au moins
quatre années sur cinq. Le calcul est fait sur 1980-2025 et sur 1980-2020. Il ne change
aucun choix de l'essai final.

Section du mémoire : 4.2.1 et Annexe F.9.
Entrées : data/raw/data_era5_complet.csv (notebook 01).
Sorties : data/outputs/results/controle_bornes_korhogo.csv.
Exécution, depuis la racine du dépôt :
    python code/complements/controle_bornes_korhogo.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MOIS = [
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
CYCLES = {'maïs': (105, '9 juillet'), 'riz': (110, '4 juillet')}


def fin_des_pluies(b, reserve_max=70.0, seuil=0.05):
    fins = {}
    for a, g in b.groupby(b.date.dt.year):
        g = g[g.date >= pd.Timestamp(a, 10, 1)]
        w, fin = reserve_max, pd.NaT
        for d, p, e in zip(g.date, g.precipitation, g.et0_fao_evapotranspiration):
            w = min(reserve_max, max(0.0, w + p - e))
            if w <= seuil:
                fin = d
                break
        fins[a] = fin
    return pd.Series(fins)


def annees_matures(fins, jour, cycle):
    return sum(
        int(pd.isna(f) or pd.Timestamp(a, jour.month, jour.day) + pd.Timedelta(days=cycle) <= f)
        for a, f in fins.items()
    )


def derniere_date(fins, cycle, minimum):
    retenue = None
    for t in pd.date_range('2001-04-01', '2001-09-30'):
        if annees_matures(fins, t, cycle) >= minimum:
            retenue = t
    return f'{retenue.day} {MOIS[retenue.month - 1]}'


era5 = pd.read_csv(ROOT / 'data/raw/data_era5_complet.csv', parse_dates=['date'])
korhogo = era5[era5.ville == 'Korhogo'].sort_values('date')
fins_toutes = fin_des_pluies(korhogo)

lignes = []
for periode, derniere in (('1980-2025', 2025), ('1980-2020', 2020)):
    fins = fins_toutes[fins_toutes.index <= derniere]
    minimum = int(np.ceil(0.8 * len(fins)))
    for culture, (cycle, borne) in CYCLES.items():
        lignes.append(
            {
                'culture': culture,
                'cycle_j': cycle,
                'periode': periode,
                'annees': len(fins),
                'minimum_annees': minimum,
                'derniere_date_calculee': derniere_date(fins, cycle, minimum),
                'borne_retenue': borne,
            }
        )

res = pd.DataFrame(lignes)
res.to_csv(ROOT / 'data/outputs/results/controle_bornes_korhogo.csv', index=False)
print(res.to_string(index=False))

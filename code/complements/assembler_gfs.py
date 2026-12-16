"""Assemblage de la pluie prévue par le GFS, 2015-2025.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script réunit les fichiers partiels des deux archives (NCAR GDEX jusqu'au 30 avril 2021,
dynamical.org ensuite) en une seule table. date_valide est le jour civil UTC (heure locale en
Côte d'Ivoire) couvert par l'échéance : le run de 00 h du jour D couvre, pour J+1, la fenêtre
[D 00 h, D+1 00 h[, donc date_valide = D + (j - 1) jours. version_gfs suit les dates de mise en
service du NCEP (le run de 00 h du jour de bascule est encore l'ancienne version).

Section du mémoire : 2.2.3.
Entrées : data/raw/gfs/partiel/gdex_AAAA.csv et dyn_AAAA-MM.csv (telecharger_gfs_gdex.py,
          telecharger_gfs_dynamical.py).
Sorties : data/raw/gfs/gfs_pluie_prevue_2015_2025.csv (hors dépôt), lu par essai_final.py.
Exécution, depuis la racine du dépôt :
    python code/complements/assembler_gfs.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/raw/gfs'
PART = OUT / 'partiel'
BASCULES = [
    ('2016-05-11', 'v12'),
    ('2017-07-19', 'v13'),
    ('2019-06-12', 'v14'),
    ('2021-03-22', 'v15'),
]


def version(d):
    for lim, v in BASCULES:
        if d <= pd.Timestamp(lim):
            return v
    return 'v16'


parts = []
for f in sorted(PART.glob('gdex_*.csv')):
    parts.append(pd.read_csv(f).assign(source='NCAR GDEX d084001 (NCSS)'))
for f in sorted(PART.glob('dyn_*.csv')):
    parts.append(pd.read_csv(f).assign(source='dynamical.org noaa-gfs-forecast'))
df = pd.concat(parts, ignore_index=True)
df['date_emission'] = pd.to_datetime(df.date_emission)
df = df.drop_duplicates(['ville', 'date_emission', 'echeance_j'], keep='last')
df['date_valide'] = df.date_emission + pd.to_timedelta(df.echeance_j - 1, unit='D')
df['version_gfs'] = df.date_emission.map(version)
df['pluie_prevue_mm'] = df.pluie_prevue_mm.clip(lower=0).round(2)
df = df.sort_values(['ville', 'date_emission', 'echeance_j'])
cols = [
    'ville',
    'date_emission',
    'echeance_j',
    'date_valide',
    'pluie_prevue_mm',
    'source',
    'version_gfs',
]
df[cols].to_csv(OUT / 'gfs_pluie_prevue_2015_2025.csv', index=False, date_format='%Y-%m-%d')

# Couverture : runs attendus (1er février - 30 septembre, 2015-2025) et runs manquants
att = pd.DatetimeIndex([d for d in pd.date_range('2015-02-01', '2025-09-30') if 2 <= d.month <= 9])
runs = df.groupby('date_emission').echeance_j.max()
manq = att.difference(runs.index)
print(f'{len(df)} lignes ; {runs.size}/{len(att)} runs ; {len(manq)} manquants')
print('échéance max par version :', df.groupby('version_gfs').echeance_j.max().to_dict())
print(
    'runs incomplets (J+10 absent) :', [d.strftime('%Y-%m-%d') for d in runs[runs < 10].index][:50]
)
print('runs manquants :', [d.strftime('%Y-%m-%d') for d in manq][:100])

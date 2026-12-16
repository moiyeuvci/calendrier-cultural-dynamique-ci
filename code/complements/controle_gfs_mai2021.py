"""Contrôle croisé des deux archives du GFS sur 5 runs de mai 2021.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Les runs de 00 h UTC du 1er au 5 mai 2021 sont présents dans les deux archives (NCAR GDEX et
dynamical.org, même maille de 0,25 degré). Le script relit ces runs sur GDEX et compare la pluie
prévue, échéance par échéance, à celle de dynamical.org (160 valeurs).

Section du mémoire : 2.2.3.
Entrées : data/raw/gfs/partiel/dyn_2021-05.csv (telecharger_gfs_dynamical.py) ; archive GDEX
          lue en ligne par les fonctions de telecharger_gfs_gdex.py.
Sorties : data/outputs/results/controle_gfs_mai2021.csv.
Exécution, depuis la racine du dépôt :
    python code/complements/controle_gfs_mai2021.py
"""

from pathlib import Path

import pandas as pd

from telecharger_gfs_gdex import run

ROOT = Path(__file__).resolve().parents[2]

rows = []
for d in pd.date_range('2021-05-01', '2021-05-05'):
    rows += run(d)[1]
a = pd.DataFrame(rows, columns=['ville', 'date_emission', 'echeance_j', 'gdex'])
b = pd.read_csv(ROOT / 'data/raw/gfs/partiel/dyn_2021-05.csv').rename(
    columns={'pluie_prevue_mm': 'dynamical'}
)
m = a.merge(b, on=['ville', 'date_emission', 'echeance_j'])
m['ecart'] = (m.gdex - m.dynamical).abs()
m.to_csv(ROOT / 'data/outputs/results/controle_gfs_mai2021.csv', index=False)
print(
    len(m),
    'couples ; écart absolu max',
    round(m.ecart.max(), 3),
    'mm ; moyen',
    round(m.ecart.mean(), 4),
    'mm ; corrélation',
    round(m.gdex.corr(m.dynamical), 5),
)
print(m.sort_values('ecart').tail(5).to_string(index=False))

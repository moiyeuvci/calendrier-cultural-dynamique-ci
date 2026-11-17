"""Régime des pluies de Bouaké (ERA5) : profil mensuel moyen et creux de juillet-août.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Un « creux net » est un mois de juillet ou d'août qui reçoit au moins 30 % de pluie de moins que
le moins arrosé de juin et de septembre. Le script donne le profil mensuel moyen sur 1980-2025 et
sur 1980-2004, puis, année par année, le mois le moins arrosé de juillet-août et s'il forme un
creux net.

Section du mémoire : 2.11 (régime des pluies de Bouaké).
Entrées : data/raw/data_era5_complet.csv (notebook 01, pluie ERA5 1980-2025).
Sorties : data/outputs/results/regime_bouake.csv.
Exécution, depuis la racine du dépôt :
    python code/complements/regime_bouake.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SORTIE = ROOT / 'data/outputs/results/regime_bouake.csv'

d = pd.read_csv(ROOT / 'data/raw/data_era5_complet.csv', parse_dates=['date'])
b = d[d['ville'] == 'Bouaké']
m = b.groupby([b['date'].dt.year, b['date'].dt.month])['precipitation'].sum().unstack()

lignes = []
# Profils mensuels moyens
for debut, fin in [(1980, 2025), (1980, 2004)]:
    profil = m.loc[debut:fin].mean().round(1)
    for mois, valeur in profil.items():
        lignes.append(
            {
                'type': f'profil_moyen_{debut}_{fin}',
                'annee': '',
                'mois': mois,
                'valeur_mm': valeur,
                'creux_net': '',
            }
        )

# Creux net année par année
creux = m[[7, 8]].min(axis=1)
mois_creux = m[[7, 8]].idxmin(axis=1)
reference = m[[6, 9]].min(axis=1)
net = creux < 0.7 * reference
for annee in m.index:
    lignes.append(
        {
            'type': 'creux_juillet_aout',
            'annee': annee,
            'mois': int(mois_creux[annee]),
            'valeur_mm': round(creux[annee], 1),
            'creux_net': bool(net[annee]),
        }
    )

lignes.append(
    {
        'type': 'resume_creux_net',
        'annee': f'{m.index.min()}-{m.index.max()}',
        'mois': ';'.join(str(x) for x in sorted(mois_creux[net].unique())),
        'valeur_mm': '',
        'creux_net': int(net.sum()),
    }
)

pd.DataFrame(lignes).to_csv(SORTIE, index=False)
print(
    'Années à creux net :',
    int(net.sum()),
    list(net[net].index),
    'mois :',
    mois_creux[net].value_counts().to_dict(),
)
print('Sortie :', SORTIE)

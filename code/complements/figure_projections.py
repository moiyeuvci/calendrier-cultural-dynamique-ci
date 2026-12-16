"""Climat mois par mois : données 1983-2020 et projections CMIP6 2026-2030.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script compare, mois par mois, la pluie, l'humidité du sol et la température des données
ERA5 et ERA5-Land de 1983-2020 aux projections 2026-2030 de deux modèles CMIP6 (MRI-AGCM3-2-S,
EC-Earth3P-HR) et à leur période historique 1995-2014. Il relit les réponses de l'API Climat
d'Open-Meteo déjà enregistrées. La référence observée s'arrête en 2020 (aucune année de test).

Section du mémoire : 2.10, 4.3 et Annexe E (Figure 15).
Entrées : data/raw/cmip6_openmeteo/ (notebook 09), data/raw/data_era5_complet.csv.
Sorties : data/outputs/figures/fig15_projections_1983_2020.png, titrée ensuite par figures_memoire.py.
Exécution, depuis la racine du dépôt :
    python code/complements/figure_projections.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/raw/cmip6_openmeteo'
SORTIE = ROOT / 'data/outputs/figures/fig15_projections_1983_2020.png'
MODELES = {
    'MRI-AGCM3-2-S': ('MRI_AGCM3_2_S', '#E69F00', '--', '5var'),
    'EC-Earth3P-HR': ('EC_Earth3P_HR', '#0072B2', ':', '4var'),
}


def lire(f):
    d = pd.DataFrame(json.loads(f.read_text(encoding='utf-8'))['daily'])
    d['time'] = pd.to_datetime(d['time'])
    d['mois'], d['annee'] = d['time'].dt.month, d['time'].dt.year
    d['T'] = (d['temperature_2m_max'] + d['temperature_2m_min']) / 2
    return d


era = pd.read_csv(ROOT / 'data/raw/data_era5_complet.csv', parse_dates=['date'])
era['T'] = (era['temperature_max'] + era['temperature_min']) / 2
era['mois'] = era['date'].dt.month
plt.rcParams.update(
    {'font.size': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 9, 'savefig.dpi': 300}
)
fig, axes = plt.subplots(2, 3, figsize=(14.8 / 2.54, 5.2), sharex=True, sharey='col')
x = np.arange(1, 13)
for i, v in enumerate(['Bouaké', 'Korhogo']):
    ref = era[(era['ville'] == v) & era['date'].dt.year.between(1983, 2020)]
    for j, (col_ref, col_mod) in enumerate(
        (
            ('precipitation', 'precipitation_sum'),
            ('soil_moisture_0_to_7cm', 'soil_moisture_0_to_7cm_mean'),
            ('T', 'T'),
        )
    ):
        ax = axes[i, j]
        ax.plot(
            x,
            ref.groupby('mois')[col_ref].mean().reindex(x),
            color='black',
            lw=1.8,
            zorder=5,
            label='Données ERA5 et ERA5-Land, 1983-2020' if i == 0 and j == 0 else None,
        )
        for nom, (api, coul, style, nv) in MODELES.items():
            fut = lire(RAW / f'{v}_{api}_2026-01-01_2030-12-31_{nv}.json')
            if col_mod in fut:
                ax.plot(
                    x,
                    fut.groupby('mois')[col_mod].mean().reindex(x),
                    color=coul,
                    lw=1.5,
                    ls=style,
                    label=f'{nom} 2026-2030' if i == 0 and j == 0 else None,
                )
            if col_mod != 'soil_moisture_0_to_7cm_mean':
                lg = lire(RAW / f'{v}_{api}_1980-01-01_2030-12-31_3var.json')
                h = lg[lg['annee'].between(1995, 2014)].groupby('mois')[col_mod].mean().reindex(x)
                ax.plot(
                    x,
                    h,
                    color=coul,
                    lw=0.8,
                    alpha=0.6,
                    label=f'{nom} 1995-2014' if i == 0 and j == 0 else None,
                )
        ax.set_xticks([1, 3, 5, 7, 9, 11])
        ax.set_xticklabels(['J', 'M', 'M', 'J', 'S', 'N'])
        ax.set_xticks(x, minor=True)
    axes[i, 0].set_ylabel(v, fontweight='bold')
for ax, t in zip(axes[0], ('Précipitations (mm/j)', 'Humidité du sol (m³/m³)', 'Température (°C)')):
    ax.set_title(t, fontweight='bold')
for ax in axes.flat:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:g}'.replace('.', ',')))
plt.tight_layout(rect=(0, 0.2, 1, 1))
h, lab = axes[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.19))
plt.savefig(SORTIE, bbox_inches='tight')
print('Figure écrite :', SORTIE)

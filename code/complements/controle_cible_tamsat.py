"""Part des jours favorables selon la pluie utilisée et traitement des jours manquants de TAMSAT.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

1. Part des jours favorables par site, culture et période (1983-2014 et 2015-2020) avec TAMSAT
   (case et point), ERA5 et CHIRPS ; accord jour par jour avec la cible ERA5 (kappa de Cohen).
2. Jours manquants de TAMSAT (104 par site, entre 1983 et 1996) : cible laissée manquante,
   jours remplis par CHIRPS ou par le champ rfe_filled de TAMSAT ; jours de cible perdus et
   jours dont la cible change.

Section du mémoire : 2.6 et Annexe G.2 (Tableau 35, jours manquants de TAMSAT).
Entrées : data/raw/tamsat_v31/tamsat_v31_journalier.csv et séries de pluie (data/raw/, hors dépôt).
Sorties : data/outputs/results/controle_cible_tamsat_parts_favorables.csv,
          controle_cible_tamsat_jours_manquants.csv
Exécution, depuis la racine du dépôt :
    python code/complements/controle_cible_tamsat.py
"""

import numpy as np
import pandas as pd

from outils_cible import CULTURES, FICHIER_TAMSAT, FIN_ANNEE, RESULTATS, charger_pluies, cible_serie


VILLES = ['Bouaké', 'Korhogo']
PERIODES = {'1983-2014': (1983, 2014), f'2015-{FIN_ANNEE}': (2015, FIN_ANNEE)}


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe)


def main():
    P = charger_pluies()
    tm = pd.read_csv(FICHIER_TAMSAT, parse_dates=['date'])
    tm = tm[tm.date.dt.year <= FIN_ANNEE]
    parts, manq = [], []
    for ville in VILLES:
        for culture in CULTURES:
            cibles = {
                src: cible_serie(P[(src, ville)], culture)
                for src in (
                    'ERA5',
                    'CHIRPS maille',
                    'TAMSAT maille',
                    'TAMSAT maille comblé',
                    'TAMSAT local',
                    'TAMSAT local comblé',
                )
            }
            for nom, (a0, a1) in PERIODES.items():
                for src, y in cibles.items():
                    z = y[(y.index.year >= a0) & (y.index.year <= a1)]
                    if src == 'ERA5' or src.startswith('CHIRPS'):
                        z = z[z.index.year >= 1983]
                    ligne = {
                        'ville': ville,
                        'culture': culture,
                        'période': nom,
                        'source': src,
                        'jours_cible': int(z.notna().sum()),
                        'part_fav': z.mean(),
                    }
                    if src != 'ERA5':
                        e = pd.concat({'a': cibles['ERA5'], 'b': y}, axis=1).dropna()
                        e = e[(e.index.year >= max(a0, 1983)) & (e.index.year <= a1)]
                        ligne['kappa_avec_ERA5'] = kappa(e['a'], e['b'])
                    parts.append(ligne)
            # traitement des jours manquants (fenêtre maille)
            for ech in ('maille', 'local'):
                g = tm[(tm.ville == ville) & (tm.echelle == ech)].set_index('date').sort_index()
                brut = g['rfe'].asfreq('D')
                rempli_clim = g['rfe_filled'].asfreq('D')
                rempli_chirps = brut.fillna(P[(f'CHIRPS {ech}', ville)].reindex(brut.index))
                ya = cible_serie(brut, culture)
                yb = cible_serie(rempli_chirps, culture)
                yc = cible_serie(rempli_clim, culture)
                saison = brut.index.month.isin(range(3, 11))
                manq.append(
                    {
                        'ville': ville,
                        'culture': culture,
                        'fenêtre': ech,
                        'jours_pluie_manquants': int(brut.isna().sum()),
                        'dont_mars_octobre': int(brut[saison].isna().sum()),
                        'jours_cible_perdus_si_manquant': int(ya.isna().sum() - yb.isna().sum()),
                        'dont_mars_octobre_cible': int((ya.isna() & yb.notna() & saison).sum()),
                        'jours_fav_perdus_si_manquant': int(np.nansum(yb[ya.isna()])),
                        'cible_differente_chirps_vs_climatologie': int(
                            (yb != yc)[yb.notna() & yc.notna()].sum()
                        ),
                        'part_fav_rempli_chirps': yb.mean(),
                        'part_fav_rempli_climatologie': yc.mean(),
                    }
                )
    pa = pd.DataFrame(parts)
    pa.to_csv(RESULTATS / 'controle_cible_tamsat_parts_favorables.csv', index=False)
    ma = pd.DataFrame(manq)
    ma.to_csv(RESULTATS / 'controle_cible_tamsat_jours_manquants.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    t = pa.pivot_table(
        index=['ville', 'culture', 'source'],
        columns='période',
        values=['part_fav', 'kappa_avec_ERA5'],
    )
    print((t * 100).round(1).to_string())
    print(ma.round(4).to_string())


if __name__ == '__main__':
    main()

"""Risque de période sèche après le semis à Yamoussoukro, comparé à la station (Kouassi et al., 2020).

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Kouassi et al. (2020) donnent, pour la station SODEXAM de Yamoussoukro sur 1980-2017 (jour sec
<= 0,85 mm), le début de saison moyen (28 mars), la pluie annuelle et la probabilité d'une suite
sèche de plus de 7 jours (ou de plus de 5 jours) dans les 30 jours qui suivent un semis : 3 %
fin mai, 66 % à la mi-juillet, 0 % à la mi-septembre. Les mêmes calculs sont refaits avec ERA5,
CHIRPS et TAMSAT (case de 0,25 degré et point de la station), et à Bouaké pour comparaison.

Section du mémoire : 2.6 et Annexe G.2 (Tableau 36).
Entrées : data/raw/data_era5_complet.csv et séries téléchargées (data/raw/, hors dépôt).
Sorties : data/outputs/results/controle_cible_yamoussoukro_risque_quinzaine.csv,
          controle_cible_yamoussoukro_resume.csv
Exécution, depuis la racine du dépôt :
    python code/complements/controle_cible_yamoussoukro.py
"""

import numpy as np
import pandas as pd

from outils_cible import RESULTATS, charger_pluies, jour_vers_date, plus_longue_suite_seche_suivante


SEC = 0.85 + 1e-9  # jour sec : pluie <= 0,85 mm
SOURCES = [
    'ERA5',
    'CHIRPS maille',
    'CHIRPS local',
    'TAMSAT maille',
    'TAMSAT local',
    'TAMSAT maille comblé',
    'TAMSAT local comblé',
]


def debut_kouassi(p, a):
    s = p[(p.index >= pd.Timestamp(a, 2, 27)) & (p.index <= pd.Timestamp(a, 12, 31))]
    if s.isna().any() or len(s) < 200:
        return None
    v = s.to_numpy()
    i0 = int(np.searchsorted(s.index, pd.Timestamp(a, 3, 1)))
    for i in range(i0, len(v) - 31):
        if v[i] + v[i - 1] <= 20:
            continue
        run = best = 0
        for j in range(i + 1, i + 31):
            run = run + 1 if v[j] < SEC else 0
            best = max(best, run)
        if best <= 7:
            return s.index[i].dayofyear
    return np.nan


def main():
    P = charger_pluies()
    lignes, resume = [], []
    for ville in ('Yamoussoukro', 'Lamto', 'Bouaké'):  # Lamto et Bouaké pour comparaison
        for src in SOURCES:
            if (src, ville) not in P:
                continue
            p = P[(src, ville)]
            p = p[(p.index.year >= 1980) & (p.index.year <= 2017)]
            # TAMSAT commence en 1983 : la période réelle est donnée dans la colonne « période »
            suite = pd.Series(
                plus_longue_suite_seche_suivante(p.fillna(0).to_numpy(), SEC), index=p.index
            )
            suite[p.isna()] = np.nan
            d = pd.DataFrame({'suite': suite})
            d['q'] = d.index.month.astype(str).str.zfill(2) + np.where(
                d.index.day <= 15, '-1', '-2'
            )
            d = d.dropna()
            r = d.groupby('q')['suite'].agg(
                sup5=lambda x: (x > 5).mean(), sup7=lambda x: (x > 7).mean()
            )
            r = r.reset_index()
            r.insert(0, 'source', src)
            r.insert(0, 'ville', ville)
            lignes.append(r)
            deb = pd.Series(
                {a: debut_kouassi(P[(src, ville)], a) for a in range(1980, 2018)}
            ).dropna()
            an = p.groupby(p.index.year).sum(min_count=360).dropna()
            rq = r.set_index('q')
            resume.append(
                {
                    'ville': ville,
                    'source': src,
                    'période': f'{p.first_valid_index().year}-2017',
                    'pluie_annuelle_moy_mm': an.mean(),
                    'debut_moyen': jour_vers_date(deb.mean()),
                    'debut_P20': jour_vers_date(deb.quantile(0.2)),
                    'debut_min': jour_vers_date(deb.min()),
                    'debut_max': jour_vers_date(deb.max()),
                    'risque_sup7_fin_mai': rq.loc['05-2', 'sup7'],
                    'risque_sup7_min_mars_juin': rq.loc['03-1':'06-2', 'sup7'].min(),
                    'quinzaine_min_mars_juin': rq.loc['03-1':'06-2', 'sup7'].idxmin(),
                    'risque_sup7_mi_juillet': rq.loc['07-1', 'sup7'],
                    'risque_sup7_max_juin_aout': rq.loc['06-1':'08-2', 'sup7'].max(),
                    'risque_sup7_mi_septembre': rq.loc['09-1', 'sup7'],
                    'risque_sup5_fin_juin': rq.loc['06-2', 'sup5'],
                    'risque_sup5_mi_septembre': rq.loc['09-1', 'sup5'],
                    'risque_sup7_janvier': rq.loc['01-1', 'sup7'],
                }
            )
    tab = pd.concat(lignes, ignore_index=True)
    tab.to_csv(RESULTATS / 'controle_cible_yamoussoukro_risque_quinzaine.csv', index=False)
    res = pd.DataFrame(resume)
    publie = {
        'ville': 'Yamoussoukro',
        'source': 'station (Kouassi et al., 2020)',
        'période': '1980-2017',
        'pluie_annuelle_moy_mm': 1139,
        'debut_moyen': '28 mars',
        'debut_P20': '11 mars',
        'debut_min': '1 mars',
        'debut_max': '21 mai',
        'risque_sup7_fin_mai': 0.03,
        'risque_sup7_min_mars_juin': 0.03,
        'quinzaine_min_mars_juin': '05-2',
        'risque_sup7_mi_juillet': 0.66,
        'risque_sup7_max_juin_aout': 0.66,
        'risque_sup7_mi_septembre': 0.0,
        'risque_sup5_fin_juin': 1.0,
        'risque_sup5_mi_septembre': 0.07,
        'risque_sup7_janvier': '> 0,80',
    }
    res = pd.concat([pd.DataFrame([publie]), res], ignore_index=True)
    res.to_csv(RESULTATS / 'controle_cible_yamoussoukro_resume.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(res.round(2).T.to_string())


if __name__ == '__main__':
    main()

"""Débuts de saison publiés en Côte d'Ivoire, recalculés avec ERA5, CHIRPS et TAMSAT.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Conventions reprises des études (début = premier jour qui remplit la condition à partir de la
date de départ de l'étude ; jour sec < 1 mm sauf mention) :
- Kouamé et al. (2018), Bouaké, 1961-2000 : dès le 1er février, 20 mm en 3 jours, pas de suite
  sèche de plus de 7 jours dans les 30 jours suivants (moyenne publiée : 24 mars) ;
- Dekoula et al. (2018), Boundiali, 1950-1975 et 1976-2000 : dès le 15 mars, 20 mm en 2 jours,
  même suite sèche (médianes publiées : 24 et 27 avril) ; calcul à Boundiali et à Korhogo ;
- Kouadio et al. (2026), Lamto, station, 1964-2023, dès le 15 mars : Sivakumar (moyenne
  8 avril) et Stern (moyenne 20 avril), selon la convention de l'article et selon la cible riz.
Recherche jusqu'au 31 juillet (Bouaké, Lamto) ou au 30 septembre (Nord). Séries arrêtées au
31 décembre 2020.

Section du mémoire : 2.6 et Annexe F.2 (dates de début de saison).
Entrées : data/raw/data_era5_complet.csv et séries téléchargées (data/raw/, hors dépôt).
Sorties : data/outputs/results/controle_cible_debuts_saison.csv,
          controle_cible_debuts_saison_par_annee.csv, controle_cible_debuts_saison_accord_sources.csv
Exécution, depuis la racine du dépôt :
    python code/complements/controle_cible_debuts_saison.py
"""

import numpy as np
import pandas as pd
from scipy import stats

from outils_cible import FIN_ANNEE, RESULTATS, charger_pluies, holm, jour_vers_date


def debut(
    p,
    annee,
    depart,
    fin,
    cumul_j,
    seuil,
    sec_mm=1.0,
    suite_max=7,
    strict=True,
    jours_pluie=0,
    fenetre_avant=True,
    pluie_mm=1.0,
    premier_jour_pluvieux=False,
):
    """Jour de l'année du début de saison (NaN si non trouvé, None si données manquantes).

    fenetre_avant : la fenêtre de cumul se termine au jour du début (sinon elle y commence).
    strict : suite sèche éliminatoire si > suite_max jours (sinon si >= suite_max).
    """
    s = p[
        (p.index >= pd.Timestamp(annee, 1, 1) - pd.Timedelta(days=10))
        & (p.index <= pd.Timestamp(annee, 12, 31) + pd.Timedelta(days=40))
    ]
    utile = s[s.index <= pd.Timestamp(annee, *fin) + pd.Timedelta(days=31)]
    if len(s) < 300 or s[s.index.year == annee].size < 365 or utile.isna().any():
        return None  # année hors de la source ou jours manquants
    v = s.to_numpy()
    idx = s.index
    i0 = int(np.searchsorted(idx, pd.Timestamp(annee, *depart)))
    i1 = int(np.searchsorted(idx, pd.Timestamp(annee, *fin)))
    for i in range(i0, i1 + 1):
        w = v[i - cumul_j + 1 : i + 1] if fenetre_avant else v[i : i + cumul_j]
        if w.sum() < seuil:
            continue
        if jours_pluie and (w >= pluie_mm).sum() < jours_pluie:
            continue
        if premier_jour_pluvieux and v[i] < pluie_mm:
            continue
        run = best = 0
        for j in range(i + 1, i + 31):
            run = run + 1 if v[j] < sec_mm else 0
            best = max(best, run)
        if (best > suite_max) if strict else (best >= suite_max):
            continue
        return idx[i].dayofyear
    return np.nan


CONVENTIONS = {
    'Kouamé 2018 (Sivakumar, 1er févr., 20 mm/3 j)': dict(
        depart=(2, 1), fin=(7, 31), cumul_j=3, seuil=20
    ),
    'Dekoula 2018 (15 mars, 20 mm/2 j)': dict(depart=(3, 15), fin=(9, 30), cumul_j=2, seuil=20),
    'Kouadio 2026 Sivakumar (15 mars, 20 mm/3 j)': dict(
        depart=(3, 15), fin=(7, 31), cumul_j=3, seuil=20
    ),
    'Kouadio 2026 Stern (convention article, 0,1 mm)': dict(
        depart=(3, 15),
        fin=(7, 31),
        cumul_j=5,
        seuil=25,
        jours_pluie=3,
        pluie_mm=0.1,
        sec_mm=0.1,
        strict=False,
        fenetre_avant=False,
        premier_jour_pluvieux=True,
    ),
    'Stern selon la cible riz (15 mars, J-4..J, 1 mm)': dict(
        depart=(3, 15),
        fin=(7, 31),
        cumul_j=5,
        seuil=25,
        jours_pluie=3,
        pluie_mm=1.0,
        sec_mm=1.0,
        strict=False,
    ),
}

PUBLIE = {  # (convention, site, période) -> valeurs publiées
    (
        'Kouamé 2018 (Sivakumar, 1er févr., 20 mm/3 j)',
        'Bouaké',
        '1961-2000',
    ): 'moyenne 24 mars ; médiane 21 mars ; P20-P80 11 mars-10 avril',
    ('Dekoula 2018 (15 mars, 20 mm/2 j)', 'Boundiali', '1950-1975'): 'médiane 24 avril',
    ('Dekoula 2018 (15 mars, 20 mm/2 j)', 'Boundiali', '1976-2000'): 'médiane 27 avril',
    (
        'Kouadio 2026 Sivakumar (15 mars, 20 mm/3 j)',
        'Lamto',
        f'1964-{FIN_ANNEE}',
    ): 'station, 1964-2023 : moyenne 8 avril ; écart-type 22,7 j',
    (
        'Kouadio 2026 Stern (convention article, 0,1 mm)',
        'Lamto',
        f'1964-{FIN_ANNEE}',
    ): 'station, 1964-2023 : moyenne 20 avril ; écart-type 23,5 j ; médiane vers le 18 avril',
    (
        'Stern selon la cible riz (15 mars, J-4..J, 1 mm)',
        'Lamto',
        f'1964-{FIN_ANNEE}',
    ): '(comparer à Stern : moyenne 20 avril)',
}

CAS = [  # convention, site, périodes
    (
        'Kouamé 2018 (Sivakumar, 1er févr., 20 mm/3 j)',
        'Bouaké',
        [(1961, 2000), (1981, 2000), (1983, 2000), (1981, FIN_ANNEE)],
    ),
    (
        'Dekoula 2018 (15 mars, 20 mm/2 j)',
        'Boundiali',
        [(1950, 1975), (1976, 2000), (1981, 2000), (1983, 2000)],
    ),
    (
        'Dekoula 2018 (15 mars, 20 mm/2 j)',
        'Korhogo',
        [(1976, 2000), (1981, 2000), (1983, 2000), (1981, FIN_ANNEE)],
    ),
    (
        'Kouadio 2026 Sivakumar (15 mars, 20 mm/3 j)',
        'Lamto',
        [(1964, FIN_ANNEE), (1981, FIN_ANNEE), (1983, FIN_ANNEE)],
    ),
    (
        'Kouadio 2026 Stern (convention article, 0,1 mm)',
        'Lamto',
        [(1964, FIN_ANNEE), (1981, FIN_ANNEE), (1983, FIN_ANNEE)],
    ),
    (
        'Stern selon la cible riz (15 mars, J-4..J, 1 mm)',
        'Lamto',
        [(1964, FIN_ANNEE), (1981, FIN_ANNEE), (1983, FIN_ANNEE)],
    ),
]
SOURCES = [
    'ERA5',
    'CHIRPS maille',
    'CHIRPS local',
    'TAMSAT maille',
    'TAMSAT local',
    'TAMSAT maille comblé',
    'TAMSAT local comblé',
]


def main():
    P = charger_pluies()
    lignes, par_an = [], []
    for conv, ville, periodes in CAS:
        for src in SOURCES:
            if (src, ville) not in P:
                continue
            p = P[(src, ville)]
            serie = {}
            for a in range(1950, 2026):
                r = debut(p, a, **CONVENTIONS[conv])
                if r is not None:
                    serie[a] = r
            serie = pd.Series(serie, dtype=float)
            for a, v in serie.items():
                par_an.append(
                    {'convention': conv, 'site': ville, 'source': src, 'année': a, 'jour': v}
                )
            for a0, a1 in periodes:
                s = serie[(serie.index >= a0) & (serie.index <= a1)]
                if len(s) < (a1 - a0 + 1) * 0.9:  # source qui ne couvre pas la période
                    continue
                d = s.dropna()
                q = d.quantile([0.2, 0.5, 0.8])
                lignes.append(
                    {
                        'convention': conv,
                        'site': ville,
                        'période': f'{a0}-{a1}',
                        'source': src,
                        'années': len(s),
                        'non_détecté': int(s.isna().sum()),
                        'moyenne': jour_vers_date(d.mean()),
                        'médiane': jour_vers_date(q[0.5]),
                        'P20': jour_vers_date(q[0.2]),
                        'P80': jour_vers_date(q[0.8]),
                        'écart_type_j': d.std(),
                        'moyenne_jour': d.mean(),
                        'médiane_jour': q[0.5],
                        'publié': PUBLIE.get((conv, ville, f'{a0}-{a1}'), ''),
                    }
                )
    res = pd.DataFrame(lignes)
    res.to_csv(RESULTATS / 'controle_cible_debuts_saison.csv', index=False)
    pa = pd.DataFrame(par_an)
    pa.to_csv(RESULTATS / 'controle_cible_debuts_saison_par_annee.csv', index=False)

    # Accord année par année entre ERA5 et les autres sources (années communes)
    acc = []
    for (conv, ville), g in pa.groupby(['convention', 'site']):
        w = g.pivot_table(index='année', columns='source', values='jour')
        for src in SOURCES[1:]:
            if src not in w:
                continue
            x = w[['ERA5', src]].dropna()
            x = x[(x.index >= 1981)]
            if len(x) < 10:
                continue
            e = x[src] - x['ERA5']
            r, pv = stats.spearmanr(x['ERA5'], x[src])
            acc.append(
                {
                    'convention': conv,
                    'site': ville,
                    'source': src,
                    'années': len(x),
                    'période': f'{x.index.min()}-{x.index.max()}',
                    'écart_médian_source_moins_ERA5_j': e.median(),
                    'écart_absolu_moyen_j': e.abs().mean(),
                    'années_à_10j_ou_moins': int((e.abs() <= 10).sum()),
                    'spearman_rho': r,
                    'spearman_p': pv,
                }
            )
    acc = pd.DataFrame(acc)
    acc['spearman_p_holm'] = holm(acc['spearman_p'])
    acc.to_csv(RESULTATS / 'controle_cible_debuts_saison_accord_sources.csv', index=False)

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(res.drop(columns=['moyenne_jour', 'médiane_jour']).round(1).to_string())
    print(acc.round(3).to_string())


if __name__ == '__main__':
    main()

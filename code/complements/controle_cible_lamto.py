"""Début de saison à Lamto selon le critère de Stern : variantes de la définition.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Kouadio et al. (2026) trouvent à la station de Lamto, sur 1964-2023, un début moyen le 20 avril
avec le critère de Stern et le 8 avril avec celui de Sivakumar. Le script recalcule ces dates
avec ERA5, CHIRPS et TAMSAT en faisant varier un à un, puis ensemble, les points de la définition :
seuil du jour pluvieux (0,1 ou 1 mm), seuil du jour sec (0,1 à 5 mm), jour retenu (premier ou
dernier de la fenêtre de 5 jours), premier jour pluvieux exigé ou non, suite sèche éliminatoire
(7 jours ou plus, plus de 7 jours), point de départ des 30 jours de contrôle, date de départ de la
recherche (1er mars, 15 mars, 1er avril) et variante « 25 mm en 2 jours ». Séries arrêtées au
31 décembre 2020.

Section du mémoire : 2.6 et Annexe F.2 (dates de début de saison).
Entrées : data/raw/data_era5_complet.csv et séries téléchargées (data/raw/, hors dépôt).
Sorties : data/outputs/results/controle_cible_lamto_stern_variantes.csv,
          controle_cible_lamto_stern_resume.csv
Exécution, depuis la racine du dépôt :
    python code/complements/controle_cible_lamto.py
"""

import itertools

import numpy as np
import pandas as pd

from outils_cible import FIN_ANNEE, RESULTATS, charger_pluies, jour_vers_date


SOURCES = ['ERA5', 'CHIRPS maille', 'CHIRPS local', 'TAMSAT maille', 'TAMSAT local']


def debut(
    v,
    idx,
    annee,
    depart,
    n_fen=5,
    cumul=25.0,
    pluie_mm=0.1,
    n_pluie=3,
    premier_pluvieux=True,
    sec_mm=0.1,
    suite_lim=7,
    strict=False,
    jour='premier',
    controle='apres_debut',
    fin=(7, 31),
):
    """Jour de l'année du début selon les paramètres (NaN si non trouvé, None si manque)."""
    if idx[0] > pd.Timestamp(annee, 1, 1) - pd.Timedelta(days=1) or idx[-1] < pd.Timestamp(
        annee, 12, 31
    ):
        return None  # année hors de la période couverte par la source
    k0 = int(np.searchsorted(idx, pd.Timestamp(annee, *depart)))
    k1 = int(np.searchsorted(idx, pd.Timestamp(annee, *fin)))
    if k1 + n_fen + 31 > len(v) or np.isnan(v[k0 : k1 + n_fen + 31]).any():
        return None
    for d in range(k0, k1 + 1):
        w = v[d : d + n_fen]  # fenêtre qui commence au jour d
        if w.sum() < cumul or (w >= pluie_mm).sum() < n_pluie:
            continue
        if premier_pluvieux and w[0] < pluie_mm:
            continue
        j_debut = d if jour == 'premier' else d + n_fen - 1
        a = j_debut if controle == 'apres_debut' else d + n_fen - 1
        run = best = 0
        for x in v[a + 1 : a + 31]:
            run = run + 1 if x < sec_mm else 0
            best = max(best, run)
        if (best > suite_lim) if strict else (best >= suite_lim):
            continue
        return idx[j_debut].dayofyear
    return np.nan


BASE = dict(
    depart=(3, 15),
    n_fen=5,
    cumul=25.0,
    pluie_mm=0.1,
    n_pluie=3,
    premier_pluvieux=True,
    sec_mm=0.1,
    suite_lim=7,
    strict=False,
    jour='premier',
    controle='apres_debut',
)
SIVAKUMAR = dict(
    n_fen=3,
    cumul=20.0,
    pluie_mm=0.0,
    n_pluie=0,
    premier_pluvieux=False,
    suite_lim=7,
    strict=True,
    jour='dernier',
    controle='apres_debut',
)

VARIANTES = {
    'Stern, convention Kouadio (base)': {},
    'jour pluvieux 1 mm': dict(pluie_mm=1.0),
    'sec < 1 mm': dict(sec_mm=1.0),
    'sec < 2,5 mm': dict(sec_mm=2.5),
    'sec < 5 mm': dict(sec_mm=5.0),
    'début = dernier jour de la fenêtre': dict(jour='dernier'),
    'premier jour pluvieux non exigé': dict(premier_pluvieux=False),
    'suite éliminatoire > 7 j': dict(strict=True),
    '30 j après la fin de la fenêtre': dict(controle='apres_fenetre'),
    'départ 1er mars': dict(depart=(3, 1)),
    'départ 1er avril': dict(depart=(4, 1)),
    '25 mm en 2 jours successifs': dict(n_fen=2, n_pluie=2),
    'cible riz du projet (1 mm, fin de fenêtre, sans 1er jour pluvieux)': dict(
        pluie_mm=1.0, sec_mm=1.0, jour='dernier', premier_pluvieux=False
    ),
}


def main():
    P = charger_pluies()
    lignes = []
    for src in SOURCES:
        s = P[(src, 'Lamto')]
        s = s[(s.index >= '1963-12-01')]
        v, idx = s.to_numpy(float), s.index
        for (nom, var), sec_combi in itertools.chain(
            ((x, None) for x in VARIANTES.items()),
            (
                (
                    (
                        'combinaison sec %s mm, > 7 j, fin de fenêtre' % sm,
                        dict(sec_mm=sm, strict=True, controle='apres_fenetre'),
                    ),
                    sm,
                )
                for sm in (1.0, 2.5, 5.0)
            ),
        ):
            p = {**BASE, **var}
            sv = {**SIVAKUMAR, 'sec_mm': p['sec_mm'], 'depart': p['depart']}
            for a in range(1964, FIN_ANNEE + 1):
                st = debut(v, idx, a, **p)
                si = debut(v, idx, a, **sv)
                if st is None or si is None:
                    continue
                lignes.append(
                    {'source': src, 'variante': nom, 'année': a, 'stern': st, 'sivakumar': si}
                )
    d = pd.DataFrame(lignes)
    d.to_csv(RESULTATS / 'controle_cible_lamto_stern_variantes.csv', index=False)

    res = []
    for (src, nom), g in d.groupby(['source', 'variante'], sort=False):
        for per, (a0, a1) in (
            (f'1964-{FIN_ANNEE}', (1964, FIN_ANNEE)),
            (f'1983-{FIN_ANNEE}', (1983, FIN_ANNEE)),
        ):
            h = g[(g['année'] >= a0) & (g['année'] <= a1)]
            if len(h) < (a1 - a0 + 1) * 0.85:
                continue
            st, si = h['stern'].dropna(), h['sivakumar'].dropna()
            dep = BASE['depart'] if 'départ' not in nom else ((3, 1) if 'mars' in nom else (4, 1))
            j_dep = pd.Timestamp(2001, *dep).dayofyear
            res.append(
                {
                    'source': src,
                    'variante': nom,
                    'période': per,
                    'années': len(h),
                    'stern_moyenne': jour_vers_date(st.mean()),
                    'stern_moyenne_jour': st.mean(),
                    'stern_médiane': jour_vers_date(st.median()),
                    'stern_écart_type': st.std(),
                    'écart_au_20_avril_j': st.mean() - 110,
                    'part_débuts_dans_les_7_j_du_départ': (st <= j_dep + 6).mean(),
                    'stern_non_trouvé': int(h['stern'].isna().sum()),
                    'sivakumar_moyenne': jour_vers_date(si.mean()),
                    'écart_au_8_avril_j': si.mean() - 98,
                    'stern_moins_sivakumar_j': (h['stern'] - h['sivakumar']).mean(),
                }
            )
    r = pd.DataFrame(res)
    r.to_csv(RESULTATS / 'controle_cible_lamto_stern_resume.csv', index=False)
    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 30)
    pd.set_option('display.max_colwidth', 45)
    print(r.drop(columns=['stern_moyenne_jour']).round(2).to_string())


if __name__ == '__main__':
    main()

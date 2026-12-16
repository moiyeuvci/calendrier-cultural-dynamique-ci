"""Premier jour favorable de l'année comparé au reverdissement MODIS, 2001-2020.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Reverdissement MODIS MCD12Q2 (bande Greenup.Num_Modes_01), relu dans les réponses de l'API de
l'ORNL DAAC enregistrées dans data/raw/modis_mcd12q2/ (aucun nouvel appel). Même traitement que
comparaison_modis.py : fenêtre de 21 x 21 pixels, pixels urbains et en eau retirés (MCD12Q1
2020), médiane des pixels de qualité 0 ou 1. Côté cible : premier jour favorable de chaque année
(dès le 1er janvier, ou dès le 1er février à Bouaké et le 15 mars à Korhogo), maïs et riz, avec
ERA5, CHIRPS et TAMSAT. Corrélations de Pearson et de Spearman, correction de Holm.

Section du mémoire : 2.6 et Annexe G.2 (Tableau 38).
Entrées : data/raw/modis_mcd12q2/, data/raw/data_era5_complet.csv et séries téléchargées.
Sorties : data/outputs/results/controle_cible_modis_par_annee.csv,
          controle_cible_modis_resume.csv
Exécution, depuis la racine du dépôt :
    python code/complements/controle_cible_modis.py
"""

import json

import numpy as np
import pandas as pd
from scipy import stats

from outils_cible import (
    CULTURES,
    FIN_ANNEE,
    RESULTATS,
    ROOT,
    charger_pluies,
    cible_serie,
    holm,
    jour_vers_date,
)


CACHE = ROOT / 'data/raw/modis_mcd12q2'
ANNEES = list(range(2001, FIN_ANNEE + 1))
FILL = 32767
EXCLUS_IGBP = {13, 17}
DEPART = {'Bouaké': (2, 1), 'Korhogo': (3, 15)}


def lire_bande(produit, ville, bande, blocs):
    out = {}
    for a0, a1 in blocs:
        data = json.loads((CACHE / f'{produit}_{ville}_{bande}_{a0}_{a1}_km5.json').read_text())
        n = data['nrows']
        for s in data['subset']:
            out[int(s['calendar_date'][:4])] = np.array(s['data'], dtype=float).reshape(n, n)
    return out


def greenup(ville):
    blocs = [(2001, 2010), (2011, 2020)]  # années de test non lues
    g = lire_bande('MCD12Q2', ville, 'Greenup.Num_Modes_01', blocs)
    qa = lire_bande('MCD12Q2', ville, 'QA_Overall.Num_Modes_01', blocs)
    lc = lire_bande('MCD12Q1', ville, 'LC_Type1', [(2020, 2020)])[2020]
    sol = ~np.isin(lc, list(EXCLUS_IGBP))
    out = {}
    for a in ANNEES:
        jours = g[a]
        doy = jours - (pd.Timestamp(a, 1, 1) - pd.Timestamp(1970, 1, 1)).days + 1
        ok = (jours != FILL) & (qa[a] <= 1) & sol
        out[a] = float(np.median(doy[ok])) if ok.sum() else np.nan
    return pd.Series(out)


def premier(y, depart=(1, 1)):
    out = {}
    for a in ANNEES:
        g = y[(y.index >= pd.Timestamp(a, *depart)) & (y.index.year == a)]
        k = g[g == 1]
        out[a] = k.index[0].dayofyear if len(k) else np.nan
    return pd.Series(out)


def main():
    P = charger_pluies()
    lignes, annuel = [], []
    for ville in ('Bouaké', 'Korhogo'):
        gu = greenup(ville)
        for src in ('ERA5', 'CHIRPS maille', 'TAMSAT maille comblé'):
            for culture in CULTURES:
                y = cible_serie(P[(src, ville)], culture)
                for nom_dep, dep in (('1er janvier', (1, 1)), ('départ des études', DEPART[ville])):
                    pj = premier(y, dep)
                    x = pd.concat({'greenup': gu, 'premier': pj}, axis=1).dropna()
                    e = x['greenup'] - x['premier']
                    r, p = stats.pearsonr(x['premier'], x['greenup'])
                    rho, ps = stats.spearmanr(x['premier'], x['greenup'])
                    lignes.append(
                        {
                            'ville': ville,
                            'source_pluie': src,
                            'culture': culture,
                            'recherche_depuis': nom_dep,
                            'années': len(x),
                            'pearson_r': r,
                            'pearson_p': p,
                            'spearman_rho': rho,
                            'spearman_p': ps,
                            'écart_médian_greenup_moins_cible_j': e.median(),
                            'années_à_15j_ou_moins': int((e.abs() <= 15).sum()),
                            'greenup_avant': int((e < 0).sum()),
                            'greenup_médian': jour_vers_date(x['greenup'].median()),
                            'premier_jour_médian': jour_vers_date(x['premier'].median()),
                        }
                    )
                    for a, row in x.iterrows():
                        annuel.append(
                            {
                                'ville': ville,
                                'source_pluie': src,
                                'culture': culture,
                                'recherche_depuis': nom_dep,
                                'année': a,
                                **row.to_dict(),
                            }
                        )
    res = pd.DataFrame(lignes)
    princ = (res.source_pluie == 'ERA5') & (res.recherche_depuis == '1er janvier')
    res.loc[princ, 'pearson_p_holm_tableau'] = holm(res.loc[princ, 'pearson_p'])
    # Holm sur les 8 tests distincts ERA5 et CHIRPS (dès le 1er janvier), puis sur les 12 avec TAMSAT ;
    # avec le départ des études
    # (1er février, 15 mars), les premiers jours sont les mêmes en 2001-2020, d'où des lignes identiques
    jan = (res.recherche_depuis == '1er janvier') & res.source_pluie.isin(['ERA5', 'CHIRPS maille'])
    res.loc[jan, 'pearson_p_holm_8_tests'] = holm(res.loc[jan, 'pearson_p'])
    jan = res.recherche_depuis == '1er janvier'
    res.loc[jan, 'pearson_p_holm_12_tests'] = holm(res.loc[jan, 'pearson_p'])
    res.to_csv(RESULTATS / 'controle_cible_modis_resume.csv', index=False)
    pd.DataFrame(annuel).to_csv(RESULTATS / 'controle_cible_modis_par_annee.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(res.round(4).to_string())


if __name__ == '__main__':
    main()

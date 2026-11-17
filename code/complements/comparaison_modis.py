"""Comparaison de la règle de la cible aux dates de reverdissement MODIS (MCD12Q2).

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Source satellite : produit MODIS MCD12Q2 version 6.1 (dynamique de la végétation, 500 m, un
fichier par an), lu par l'API REST de l'ORNL DAAC (sans compte). Bande utilisée :
Greenup.Num_Modes_01 (début de la hausse du verdissement du premier cycle de l'année), avec son
contrôle qualité QA_Overall.Num_Modes_01 (0 = meilleur, 1 = bon, 2 = moyen, 3 = médiocre) et
NumCycles.

Comme un pixel de 500 m ne représente pas une maille ERA5-Land (environ 9 km), on lit une
fenêtre de 21 x 21 pixels de 463 m (environ 9,7 km de côté) centrée sur chaque point de grille,
on retire les pixels urbains et en eau (occupation du sol MCD12Q1, type IGBP) et on prend la
médiane des pixels valides (QA 0 ou 1). Le pixel central seul est aussi gardé.

Côté règle : premier jour de l'année où cible_mais (ou cible_riz) vaut 1, et début de saison
des pluies du notebook 02.

Greenup mesure le reverdissement de la végétation naturelle (savane, mosaïques), pas la date de
semis. La comparaison dit seulement si la règle et la végétation réagissent aux mêmes pluies, et
avec quel décalage.

Partie optionnelle GDHY (Iizumi, 2019 ; rendements maillés 0,5 degré, 1981-2016,
https://doi.org/10.1594/PANGAEA.909132, archive zip de 15 Mo à décompresser) : on lit la maille
qui contient chaque point, on retire la tendance linéaire du rendement et on corrèle l'anomalie
au premier jour favorable, au nombre de jours favorables et au cumul annuel de pluie. Cette
partie demande le paquet h5py.

Section du mémoire : 2.11 et Annexe G.6 (Tableau 34).
Entrées : data/processed/data_features.csv, data/processed/data_debuts_saison.csv,
          API de l'ORNL DAAC (réponses gardées dans data/raw/modis_mcd12q2/*.json),
          dossier GDHY décompressé (option --gdhy).
Sorties : data/outputs/results/comparaison_modis.csv (année par année),
          data/outputs/results/comparaison_modis_resume.csv,
          data/outputs/results/comparaison_gdhy.csv (avec --gdhy).
Exécution, depuis la racine du dépôt :
    python code/complements/comparaison_modis.py [--gdhy DOSSIER_GDHY]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RACINE = Path(__file__).resolve().parents[2]
CACHE = RACINE / 'data' / 'raw' / 'modis_mcd12q2'
SORTIES = RACINE / 'data' / 'outputs' / 'results'
API = 'https://modis.ornl.gov/rst/api/v1'

SITES = {  # coordonnées exactes de code/01_acquisition_donnees.ipynb
    'Bouaké': (7.69, -5.03),
    'Korhogo': (9.45, -5.63),
}
ANNEES = list(range(2001, 2024))
KM = 5  # l'API rend 21 x 21 pixels de 463 m, environ 9,7 km de côté
BANDES = ['Greenup.Num_Modes_01', 'QA_Overall.Num_Modes_01', 'NumCycles']
FILL = 32767
EXCLUS_IGBP = {13, 17}  # urbain, eau


def _get(url: str, fichier: Path) -> dict:
    """Réponse JSON de l'API, relue dans le cache si elle y est déjà."""
    if fichier.exists():
        return json.loads(fichier.read_text())
    for essai in range(5):
        try:
            req = urllib.request.Request(url, headers={'Accept': 'application/json'})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode())
            fichier.write_text(json.dumps(data))
            return data
        except Exception as exc:  # réseau instable : on réessaie
            print('  nouvelle tentative', essai + 1, exc)
            time.sleep(5 * (essai + 1))
    raise RuntimeError(url)


def lire_bande(produit: str, ville: str, bande: str, annees: list[int]) -> dict[int, np.ndarray]:
    """Fenêtre de pixels d'une bande MODIS autour d'un site, pour chaque année demandée."""
    lat, lon = SITES[ville]
    out: dict[int, np.ndarray] = {}
    for i in range(0, len(annees), 10):  # l'API accepte 10 dates par requête
        bloc = annees[i : i + 10]
        url = (
            f'{API}/{produit}/subset?latitude={lat}&longitude={lon}&band={bande}'
            f'&startDate=A{bloc[0]}001&endDate=A{bloc[-1]}001'
            f'&kmAboveBelow={KM}&kmLeftRight={KM}'
        )
        f = CACHE / f'{produit}_{ville}_{bande}_{bloc[0]}_{bloc[-1]}_km{KM}.json'
        data = _get(url, f)
        n = data['nrows']
        for s in data['subset']:
            out[int(s['calendar_date'][:4])] = np.array(s['data'], dtype=float).reshape(n, n)
    return out


def premier_jour(df: pd.DataFrame, col: str) -> pd.Series:
    """Premier jour de chaque année où la colonne col vaut 1."""
    return df[df[col] == 1].groupby('annee')['date'].min()


def main() -> None:
    """Compare, année par année, le reverdissement MODIS aux repères de la règle."""
    CACHE.mkdir(parents=True, exist_ok=True)
    feat = pd.read_csv(
        RACINE / 'data/processed/data_features.csv',
        usecols=['date', 'ville', 'annee', 'cible_mais', 'cible_riz'],
        parse_dates=['date'],
    )
    debuts = pd.read_csv(
        RACINE / 'data/processed/data_debuts_saison.csv', parse_dates=['debut_saison']
    )

    lignes = []
    for ville in SITES:
        print(ville)
        g = lire_bande('MCD12Q2', ville, BANDES[0], ANNEES)
        qa = lire_bande('MCD12Q2', ville, BANDES[1], ANNEES)
        nc = lire_bande('MCD12Q2', ville, BANDES[2], ANNEES)
        lc = lire_bande('MCD12Q1', ville, 'LC_Type1', [2020])[2020]
        masque_sol = ~np.isin(lc, list(EXCLUS_IGBP))
        c = lc.shape[0] // 2
        fv = feat[feat.ville == ville]
        pm, pr = premier_jour(fv, 'cible_mais'), premier_jour(fv, 'cible_riz')
        ds = debuts[debuts.ville == ville].set_index('annee')['debut_saison']
        for a in ANNEES:
            jours = g[a]
            debut_annee = (pd.Timestamp(a, 1, 1) - pd.Timestamp(1970, 1, 1)).days
            doy = jours - debut_annee + 1  # jour de l'année (peut être < 1 si l'an d'avant)
            ok_qa = (jours != FILL) & (qa[a] <= 1)
            ok_qa2 = (jours != FILL) & (qa[a] <= 2)
            valide = ok_qa & masque_sol
            valide2 = ok_qa2 & masque_sol
            ligne = {
                'ville': ville,
                'annee': a,
                'pixels_fenetre': jours.size,
                'pixels_hors_urbain_eau': int(masque_sol.sum()),
                'pixels_valides_qa01': int(valide.sum()),
                'pixels_valides_qa012': int(valide2.sum()),
                'part_pixels_2_cycles': float(np.mean(nc[a][masque_sol & (nc[a] != FILL)] >= 2)),
                'greenup_jour_mediane_qa01': float(np.median(doy[valide]))
                if valide.sum()
                else np.nan,
                'greenup_jour_p25_qa01': float(np.percentile(doy[valide], 25))
                if valide.sum()
                else np.nan,
                'greenup_jour_p75_qa01': float(np.percentile(doy[valide], 75))
                if valide.sum()
                else np.nan,
                'greenup_jour_mediane_qa012': float(np.median(doy[valide2]))
                if valide2.sum()
                else np.nan,
                'greenup_jour_pixel_central': float(doy[c, c]) if ok_qa2[c, c] else np.nan,
                'qa_pixel_central': float(qa[a][c, c]) if qa[a][c, c] != FILL else np.nan,
                'igbp_pixel_central': int(lc[c, c]),
                'premier_jour_favorable_mais': pm.get(a).dayofyear if a in pm.index else np.nan,
                'premier_jour_favorable_riz': pr.get(a).dayofyear if a in pr.index else np.nan,
                'debut_saison_jour': ds.get(a).dayofyear if a in ds.index else np.nan,
            }
            lignes.append(ligne)

    df = pd.DataFrame(lignes)
    g = df['greenup_jour_mediane_qa01']
    for col, nom in [
        ('premier_jour_favorable_mais', 'mais'),
        ('premier_jour_favorable_riz', 'riz'),
        ('debut_saison_jour', 'debut_saison'),
    ]:
        df[f'ecart_greenup_moins_{nom}_j'] = g - df[col]
    df.to_csv(SORTIES / 'comparaison_modis.csv', index=False)

    resume = []
    for ville, d in df.groupby('ville'):
        for nom, col in [
            ('mais', 'premier_jour_favorable_mais'),
            ('riz', 'premier_jour_favorable_riz'),
            ('debut_saison', 'debut_saison_jour'),
        ]:
            x = d[[col, 'greenup_jour_mediane_qa01']].dropna()
            r, p = stats.pearsonr(x[col], x.greenup_jour_mediane_qa01)
            rho, ps = stats.spearmanr(x[col], x.greenup_jour_mediane_qa01)
            e = x.greenup_jour_mediane_qa01 - x[col]
            resume.append(
                {
                    'ville': ville,
                    'repere_regle': nom,
                    'n_annees': len(x),
                    'pearson_r': round(r, 3),
                    'pearson_p': round(p, 4),
                    'spearman_rho': round(rho, 3),
                    'spearman_p': round(ps, 4),
                    'ecart_median_greenup_moins_regle_j': float(np.median(e)),
                    'ecart_p25_j': float(np.percentile(e, 25)),
                    'ecart_p75_j': float(np.percentile(e, 75)),
                    'ecart_absolu_moyen_j': round(float(np.abs(e).mean()), 1),
                    'annees_ecart_15j_ou_moins': int((np.abs(e) <= 15).sum()),
                    'annees_greenup_apres_regle': int((e > 0).sum()),
                    'greenup_jour_median': float(x.greenup_jour_mediane_qa01.median()),
                    'regle_jour_median': float(x[col].median()),
                }
            )
    res = pd.DataFrame(resume)
    res.to_csv(SORTIES / 'comparaison_modis_resume.csv', index=False)
    pd.set_option('display.width', 250)
    print(res.to_string(index=False))


def comparer_gdhy(dossier: Path) -> None:
    """Corrèle les anomalies de rendement GDHY aux repères de la règle (partie optionnelle)."""
    import h5py  # les fichiers .nc4 de GDHY sont au format HDF5

    feat = pd.read_csv(
        RACINE / 'data/processed/data_features.csv',
        usecols=['date', 'ville', 'annee', 'cible_mais', 'cible_riz', 'precipitation'],
        parse_dates=['date'],
    )
    annees = list(range(1981, 2017))
    lignes = []
    for culture, cible in [('maize', 'cible_mais'), ('rice', 'cible_riz')]:
        for ville, (lat, lon) in SITES.items():
            rdt, maille = [], None
            for a in annees:
                with h5py.File(dossier / culture / f'yield_{a}.nc4', 'r') as f:
                    i = int(np.argmin(np.abs(f['lat'][:] - lat)))
                    j = int(np.argmin(np.abs(f['lon'][:] - lon % 360)))
                    maille = (float(f['lat'][i]), float(f['lon'][j]) - 360)
                    rdt.append(float(f['var'][i, j]))
            s = pd.Series(rdt, index=annees)
            t = np.arange(len(s))
            anomalie = s - np.polyval(np.polyfit(t, s, 1), t)
            x = feat[feat.ville == ville]
            reperes = {
                'premier_jour_favorable': x[x[cible] == 1]
                .groupby('annee')['date']
                .min()
                .dt.dayofyear,
                'nombre_jours_favorables': x.groupby('annee')[cible].sum(),
                'pluie_annuelle_mm': x.groupby('annee')['precipitation'].sum(),
            }
            for nom, z in reperes.items():
                z = z.reindex(annees)
                r, p = stats.pearsonr(z, anomalie)
                lignes.append(
                    {
                        'culture': culture,
                        'ville': ville,
                        'maille_centre_lat': maille[0],
                        'maille_centre_lon': maille[1],
                        'annees_valides': int(np.isfinite(s).sum()),
                        'r_rendement_annee': round(stats.pearsonr(t, s)[0], 2),
                        'repere': nom,
                        'pearson_r_anomalie': round(r, 2),
                        'pearson_p': round(p, 3),
                    }
                )
    out = pd.DataFrame(lignes)
    out.to_csv(SORTIES / 'comparaison_gdhy.csv', index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='Comparaison de la règle de la cible aux dates de reverdissement MODIS (MCD12Q2).'
    )
    ap.add_argument('--gdhy', type=Path, default=None, help='dossier GDHY décompressé (optionnel)')
    args = ap.parse_args()
    main()
    if args.gdhy is not None:
        comparer_gdhy(args.gdhy)

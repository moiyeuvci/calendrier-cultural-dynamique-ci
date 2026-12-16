"""Téléchargement de l'humidité du sol ESA CCI SM v09.2 (COMBINED, journalière, 0,25 degré).

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le produit COMBINED fusionne des capteurs micro-ondes actifs et passifs ; il ne dépend pas de la
pluie ERA5. Le script lit en mémoire les fichiers journaliers publics du CEDA (sans compte, environ
2,3 Mo par jour), garde les valeurs utiles et n'enregistre que celles-ci. Fenêtres par site :
« cellule » (la cellule qui contient le site) et « 2x2 » (les quatre cellules qui recouvrent la
maille ERA5 du site). Période : 1er mars - 30 septembre, 2002-2023.
Source : Dorigo et al. (2017) ; Gruber et al. (2019), ESA Climate Change Initiative (CC BY 4.0).

Section du mémoire : 2.6, 4.4, Annexe F.2.
Sorties : data/raw/esacci_sm/esacci_sm_journalier.csv et data/raw/esacci_sm/par_annee/ (hors dépôt).
Exécution, depuis la racine du dépôt (années facultatives) :
    python code/complements/telecharger_esacci_sm.py [an0 an1]
"""

import io
import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import requests

from outils_cible import DOSSIER_ESACCI, FICHIER_ESACCI, SITES


URL = (
    'https://dap.ceda.ac.uk/neodc/esacci/soil_moisture/data/daily_files/COMBINED/v09.2/{a}/'
    'ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-{a}{m:02d}{j:02d}000000-fv09.2.nc'
)
CACHE = DOSSIER_ESACCI / 'par_annee'
VILLES = ['Bouaké', 'Korhogo']
SESSION = requests.Session()


def indices(lat, lon):
    """Indices (lignes, colonnes) des fenêtres « cellule » et « 2x2 » de chaque site."""
    out = {}
    for v in VILLES:
        la, lo = SITES[v]['site']
        i, j = int(np.argmin(np.abs(lat - la))), int(np.argmin(np.abs(lon - lo)))
        out[(v, 'cellule')] = ([i], [j])
        la, lo = SITES[v]['era5']  # maille ERA5 : centres CCI à +/- 0,125 degré
        ii = sorted(int(np.argmin(np.abs(lat - x))) for x in (la - 0.125, la + 0.125))
        jj = sorted(int(np.argmin(np.abs(lon - x))) for x in (lo - 0.125, lo + 0.125))
        out[(v, '2x2')] = (ii, jj)
    return out


IDX = {}


def lire_jour(date):
    url = URL.format(a=date.year, m=date.month, j=date.day)
    for essai in range(5):
        try:
            r = SESSION.get(url, timeout=180)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            break
        except Exception:
            if essai == 4:
                return None
    lignes = []
    with h5py.File(io.BytesIO(r.content), 'r') as f:
        if not IDX:
            IDX.update(indices(f['lat'][:], f['lon'][:]))
        sm = f['sm']
        fill = sm.attrs.get('_FillValue', np.array([-9999.0]))[0]
        for (v, ech), (ii, jj) in IDX.items():
            bloc = sm[0, min(ii) : max(ii) + 1, min(jj) : max(jj) + 1].astype(float)
            bloc[(bloc == fill) | (bloc < 0)] = np.nan
            lignes.append(
                {
                    'date': date,
                    'ville': v,
                    'echelle': ech,
                    'sm': np.nanmean(bloc) if np.isfinite(bloc).any() else np.nan,
                    'cellules': int(np.isfinite(bloc).sum()),
                }
            )
    return lignes


def main(a0=2002, a1=2023):
    CACHE.mkdir(parents=True, exist_ok=True)
    lire_jour(pd.Timestamp('2010-06-01'))
    print('cellules :', IDX, flush=True)
    for a in range(a0, a1 + 1):
        f = CACHE / f'esacci_sm_{a}.csv'
        if f.exists():
            continue
        jours = pd.date_range(f'{a}-03-01', f'{a}-09-30')
        with ThreadPoolExecutor(12) as ex:
            res = list(ex.map(lire_jour, jours))
        lignes = [x for r in res if r for x in r]
        pd.DataFrame(lignes).to_csv(f, index=False)
        print(a, 'jours lus', sum(r is not None for r in res), '/', len(jours), flush=True)
    tout = pd.concat([pd.read_csv(p) for p in sorted(CACHE.glob('esacci_sm_*.csv'))])
    tout.to_csv(FICHIER_ESACCI, index=False)


if __name__ == '__main__':
    main(*[int(x) for x in sys.argv[1:3]])

"""Pluie prévue par le GFS à Bouaké et à Korhogo, archive dynamical.org, mai 2021 à 2025.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script lit le jeu noaa-gfs-forecast de dynamical.org (format Icechunk, accès anonyme) : runs
de 00 h UTC du GFS à 0,25 degré, du 1er mai 2021 au 30 septembre 2025, jours d'émission de
février à septembre, échéances J+1 à J+16. La variable precipitation_surface est un taux moyen
(mm/s) depuis le pas précédent : pluie du pas = taux x durée du pas ; le jour j est la somme des
pas qui finissent dans ]24(j-1) h, 24j h]. Un fichier partiel par mois : une relance saute les
mois déjà faits.

Section du mémoire : 2.2.3.
Entrées : aucune (téléchargement).
Sorties : data/raw/gfs/partiel/dyn_AAAA-MM.csv (hors dépôt), assemblés par assembler_gfs.py.
Exécution, depuis la racine du dépôt :
    python code/complements/telecharger_gfs_dynamical.py [nombre de connexions]
"""

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import icechunk
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
PART = ROOT / 'data/raw/gfs/partiel'

URL = 'https://dynamical-noaa-gfs.s3.us-west-2.amazonaws.com/noaa-gfs-forecast/v0.2.7.icechunk'
VILLES = {'Bouake': (7.69, -5.03), 'Korhogo': (9.46, -5.63)}
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 6

repo = icechunk.Repository.open(icechunk.http_storage(URL))
ds = xr.open_zarr(repo.readonly_session('main').store, chunks=None)
pr = ds['precipitation_surface'].sel(lead_time=slice(None, np.timedelta64(16, 'D')))
lt = pr.lead_time.values / np.timedelta64(1, 's')
dt = np.diff(np.concatenate([[0.0], lt]))
jour = np.ceil(lt / 86400).astype(int)  # 0 pour l'échéance 0
ilat = {p: int(np.abs(ds.latitude.values - la).argmin()) for p, (la, lo) in VILLES.items()}
ilon = {p: int(np.abs(ds.longitude.values - lo).argmin()) for p, (la, lo) in VILLES.items()}
INITS = pd.DatetimeIndex(ds.init_time.values)


def mois(m):
    """Lignes (ville, date d'émission, échéance, pluie) des runs du mois m."""
    days = pd.date_range(m, m + pd.offsets.MonthEnd(0))
    days = days[(days >= '2021-05-01') & (days <= '2025-09-30')]
    present = days[days.isin(INITS)]
    rows = []
    if len(present):
        x = (
            pr.sel(init_time=present)
            .isel(latitude=sorted(set(ilat.values())), longitude=sorted(set(ilon.values())))
            .load()
        )
        for p in VILLES:
            v = x.sel(
                latitude=ds.latitude.values[ilat[p]], longitude=ds.longitude.values[ilon[p]]
            ).values
            mm = np.nan_to_num(v) * dt  # (run, échéance)
            ok = ~np.isnan(v)
            for k, d in enumerate(present):
                for j in range(1, 17):
                    sel = jour == j
                    if ok[k, sel].all():  # jour complet seulement
                        rows.append(
                            [p, d.strftime('%Y-%m-%d'), j, round(float(mm[k, sel].sum()), 3)]
                        )
    return m, rows, len(present)


def main():
    PART.mkdir(parents=True, exist_ok=True)
    ms = [
        m
        for y in range(2021, 2026)
        for m in pd.date_range(f'{y}-02-01', f'{y}-09-01', freq='MS')
        if m >= pd.Timestamp('2021-05-01')
    ]
    todo = [m for m in ms if not (PART / f'dyn_{m:%Y-%m}.csv').exists()]
    with ThreadPoolExecutor(NW) as ex:
        futs = {ex.submit(mois, m): m for m in todo}
        for fu in as_completed(futs):
            m = futs[fu]
            try:
                m, rows, n = fu.result()
            except Exception as e:
                print(m, 'ECHEC', e, file=sys.stderr, flush=True)
                continue
            pd.DataFrame(
                rows, columns=['ville', 'date_emission', 'echeance_j', 'pluie_prevue_mm']
            ).to_csv(PART / f'dyn_{m:%Y-%m}.csv', index=False)
            print(f'{m:%Y-%m} ok ({n} runs)', flush=True)


if __name__ == '__main__':
    main()

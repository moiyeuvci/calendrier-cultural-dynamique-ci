"""Pluie prévue par le GFS à Bouaké et à Korhogo, archive NCAR GDEX, 2015 à avril 2021.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script extrait côté serveur, par le NetCDF Subset Service du THREDDS NCAR GDEX (jeu d084001,
sans compte), la pluie des runs de 00 h UTC du GFS à 0,25 degré, pour les jours d'émission du
1er février au 30 septembre, de 2015 au 30 avril 2021 (la suite vient de dynamical.org, voir
telecharger_gfs_dynamical.py). Avant GFS v15 (runs jusqu'au 12 juin 2019), la pluie est lue par
seaux de 6 h, échéances J+1 à J+10 ; à partir de v15, par cumuls depuis l'émission, J+1 à J+16.
Chaque requête porte sur une petite boîte qui contient les deux villes. Un fichier partiel par
année : une relance saute les runs déjà faits.

Section du mémoire : 2.2.3.
Entrées : aucune (téléchargement).
Sorties : data/raw/gfs/partiel/gdex_AAAA.csv (hors dépôt), assemblés par assembler_gfs.py.
Exécution, depuis la racine du dépôt :
    python code/complements/telecharger_gfs_gdex.py [année ...]
"""

import csv
import io
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.io import netcdf_file  # lecteur pur Python, sûr en multi-thread

ROOT = Path(__file__).resolve().parents[2]
PART = ROOT / 'data/raw/gfs/partiel'

VILLES = {'Bouake': (7.69, -5.03), 'Korhogo': (9.46, -5.63)}
BOX = dict(north=9.75, south=7.5, west=-5.75, east=-4.75)
V_MIX = 'Total_precipitation_surface_Mixed_intervals_Accumulation'
V_6H = 'Total_precipitation_surface_6_Hour_Accumulation'
BASCULE_V15 = pd.Timestamp('2019-06-12')  # le run de 00 h du 12/06/2019 est encore en v14
FIN = pd.Timestamp('2021-04-30')

LOCK = threading.Lock()
GATE = threading.Semaphore(4)  # 4 connexions simultanées, ramenées à 2 si les refus 429 abondent
CONNEXIONS = {'n': 4}
RECENT_REQ = deque()
_local = threading.local()


def session():
    if not hasattr(_local, 's'):
        _local.s = requests.Session()
    return _local.s


def noter(code):
    now = time.time()
    with LOCK:
        RECENT_REQ.append((now, code == 429))
        while RECENT_REQ and now - RECENT_REQ[0][0] > 120:
            RECENT_REQ.popleft()


def reduire_si_besoin():
    with LOCK:
        n = len(RECENT_REQ)
        n429 = sum(x[1] for x in RECENT_REQ)
        if CONNEXIONS['n'] == 4 and n >= 60 and n429 / n > 0.3:
            CONNEXIONS['n'] = 2
            for _ in range(2):
                threading.Thread(target=GATE.acquire, daemon=True).start()


def lire(body, var):
    """Liste (début, fin, {ville: valeur}) des pas de temps d'une réponse netCDF."""
    nc = netcdf_file(io.BytesIO(body), mmap=False)
    v = nc.variables[var]
    tdim = [x for x in v.dimensions if x.startswith('time')][0]
    bnd = np.array(nc.variables[nc.variables[tdim].bounds.decode()][:], dtype=float)
    lat = np.array(nc.variables['latitude'][:], dtype=float)
    lon = np.array(nc.variables['longitude'][:], dtype=float)
    data = np.array(v[:], dtype=float)
    fill = getattr(v, '_FillValue', None)
    if fill is not None:
        data[data == fill] = np.nan
    out = []
    for i in range(data.shape[0]):
        vals = {}
        for p, (la, lo) in VILLES.items():
            lo2 = lo % 360 if lon.max() > 180 else lo
            vals[p] = data[i, int(np.abs(lat - la).argmin()), int(np.abs(lon - lo2).argmin())]
        out.append((float(bnd[i][0]), float(bnd[i][1]), vals))
    nc.close()
    return out


def ncss(d, f, var):
    """Une requête NCSS pour le run d et l'échéance f (heures), avec relances."""
    url = (
        f'https://tds.gdex.ucar.edu/thredds/ncss/grid/files/d084001/'
        f'{d[:4]}/{d}/gfs.0p25.{d}00.f{f:03d}.grib2'
    )
    for k in range(10):
        with GATE:
            try:
                r = session().get(
                    url, params=dict(var=var, accept='netcdf', temporal='all', **BOX), timeout=120
                )
                code, body = r.status_code, r.content
            except requests.RequestException:
                code, body = 0, b''
        noter(code)
        if code == 400 and b'Variable' in body[:300]:
            return None  # variable absente de ce fichier (autre version du GFS)
        if code == 404 and k >= 2:
            return None  # fichier absent
        if code == 200 and body[:3] == b'CDF':
            try:
                out = lire(body, var)
                break
            except Exception:  # réponse tronquée : nouvelle demande
                code = 598
        if code == 429:
            reduire_si_besoin()
        time.sleep(min(60, 2**k))
    else:
        raise RuntimeError(f'echec {url}')
    return out


def run(day):
    """Pluie journalière prévue par le run de 00 h du jour day, pour chaque échéance."""
    d = day.strftime('%Y%m%d')
    acc = {0.0: {p: 0.0 for p in VILLES}}
    if day > BASCULE_V15:
        for f in range(24, 385, 24):
            for a, b, vals in ncss(d, f, V_MIX) or ncss(d, f, V_6H) or []:
                if a == 0:
                    acc[b] = vals
        jmax = 16
    else:
        # seaux de 6 h ; chaque jour est calculé à part
        seaux = {}
        for f in range(6, 241, 6):
            for a, b, vals in ncss(d, f, V_6H) or ncss(d, f, V_MIX) or []:
                if b - a == 6:
                    seaux[b] = vals
                elif a == 0 and b == 6:
                    seaux[6] = vals
        for j in range(1, 11):
            fins = [24 * (j - 1) + 6 * k for k in range(1, 5)]
            if all(x in seaux for x in fins):
                acc[24 * j] = {p: sum(seaux[x][p] for x in fins) for p in VILLES}
                acc.setdefault(24 * (j - 1), None)
        jmax = 10
    rows = []
    for j in range(1, jmax + 1):
        if day > BASCULE_V15:
            ok = 24 * j in acc and 24 * (j - 1) in acc
            val = (lambda p: acc[24 * j][p] - acc[24 * (j - 1)][p]) if ok else None
        else:
            ok = 24 * j in acc and acc[24 * j] is not None
            val = (lambda p: acc[24 * j][p]) if ok else None
        if ok:
            for p in VILLES:
                rows.append([p, day.strftime('%Y-%m-%d'), j, round(val(p), 3)])
    if len(rows) < 2 * jmax:
        msg = f'run incomplet ({len(rows) // 2}/{jmax} jours)'
        if not os.environ.get('ACCEPTER_PARTIEL'):
            raise RuntimeError(msg)
        print(day.date(), 'PARTIEL', msg, file=sys.stderr, flush=True)
    return d, rows


def main(annees):
    PART.mkdir(parents=True, exist_ok=True)
    jobs = []
    for y in annees:
        days = [x for x in pd.date_range(f'{y}-02-01', f'{y}-09-30') if x <= FIN]
        path = PART / f'gdex_{y}.csv'
        done = set()
        if path.exists():  # run fait = toutes ses échéances présentes (20 ou 32 lignes)
            n = pd.read_csv(path, dtype=str).groupby('date_emission').size()
            done = {d for d, k in n.items() if k >= (32 if pd.Timestamp(d) > BASCULE_V15 else 20)}
        jobs += [(y, x) for x in days if x.strftime('%Y-%m-%d') not in done]
    files = {}
    with ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(run, day): (y, day) for y, day in jobs}
        for fu in as_completed(futs):
            y, day = futs[fu]
            try:
                d, rows = fu.result()
            except Exception as e:
                print(day.date(), 'ECHEC', e, file=sys.stderr, flush=True)
                continue
            path = PART / f'gdex_{y}.csv'
            if y not in files:
                new = not path.exists()
                files[y] = open(path, 'a', newline='')
                if new:
                    csv.writer(files[y]).writerow(
                        ['ville', 'date_emission', 'echeance_j', 'pluie_prevue_mm']
                    )
            csv.writer(files[y]).writerows(rows)
            files[y].flush()
    for fh in files.values():
        fh.close()


if __name__ == '__main__':
    main([int(a) for a in sys.argv[1:]] or list(range(2015, 2022)))

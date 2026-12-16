"""Téléchargement de la pluie journalière TAMSAT v3.1 (0,0375 degré) aux sites de l'étude.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

TAMSAT ne propose pas d'extraction par point sans compte. Le script lit les fichiers journaliers
publics (un fichier netCDF d'environ 0,8 Mo par jour pour l'Afrique) sur le serveur JASMIN de
l'université de Reading, garde les valeurs des fenêtres « maille » et « local » de chaque site
(voir outils_cible.py) et n'enregistre que ces valeurs, année par année (reprise possible).
Variables : rfe (estimation) et rfe_filled (jours manquants remplis par TAMSAT).
Source : Maidment et al. (2017), TAMSAT, université de Reading (données ouvertes, à citer).

Section du mémoire : 2.2.1, 2.6.
Sorties : data/raw/tamsat_v31/tamsat_v31_journalier.csv et data/raw/tamsat_v31/par_annee/ (hors dépôt).
Exécution, depuis la racine du dépôt (années et sites facultatifs) :
    python code/complements/telecharger_tamsat.py [an0 an1 [site ...]]
"""

import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import requests

from outils_cible import DOSSIER_TAMSAT, FICHIER_TAMSAT, SITES, fenetre


URL = 'https://gws-access.jasmin.ac.uk/public/tamsat/rfe/data/v3.1/daily/{a}/{m:02d}/rfe{a}_{m:02d}_{j:02d}.v3.1.nc'
CACHE = DOSSIER_TAMSAT / 'par_annee'
SESSION = requests.Session()
INDICES = {}  # (ville, echelle) -> (tranche lat, tranche lon)
VILLES = list(SITES)  # restreint par la ligne de commande


def preparer_indices(lat, lon):
    """Pixels retenus pour chaque fenêtre (centres de pixel dans la fenêtre)."""
    for ville in VILLES:
        for echelle in ('maille', 'local'):
            la0, la1, lo0, lo1 = fenetre(ville, echelle)
            il = np.flatnonzero((lat >= la0) & (lat <= la1))
            jl = np.flatnonzero((lon >= lo0) & (lon <= lo1))
            if len(il) == 0:  # aucun centre dans la fenêtre : pixel le plus proche
                la, lo = SITES[ville]['site']
                il = np.array([np.argmin(np.abs(lat - la))])
            if len(jl) == 0:
                la, lo = SITES[ville]['site']
                jl = np.array([np.argmin(np.abs(lon - lo))])
            INDICES[(ville, echelle)] = (
                slice(il.min(), il.max() + 1),
                slice(jl.min(), jl.max() + 1),
            )


def lire_jour(date):
    """Valeurs moyennes des fenêtres pour un jour ; None si le fichier n'existe pas."""
    url = URL.format(a=date.year, m=date.month, j=date.day)
    for essai in range(5):
        try:
            r = SESSION.get(url, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            break
        except Exception:
            if essai == 4:
                raise
            time.sleep(10 * (essai + 1))  # serveur ou réseau momentanément indisponible
    with h5py.File(io.BytesIO(r.content), 'r') as f:
        if not INDICES:
            preparer_indices(f['lat'][:], f['lon'][:])
        out = []
        for (ville, echelle), (sl, sc) in INDICES.items():
            ligne = {'date': date, 'ville': ville, 'echelle': echelle}
            for var in ('rfe', 'rfe_filled'):
                v = f[var][0, sl, sc].astype(float)
                v[v < -1] = np.nan
                ligne[var] = np.nanmean(v) if np.isfinite(v).any() else np.nan
                if var == 'rfe':
                    ligne['pixels'] = int(np.isfinite(v).sum())
            out.append(ligne)
    return out


def main(a0=1983, a1=2025, villes=None):
    global CACHE
    if villes:  # ajout de sites : dossier séparé, puis fusion avec le fichier existant
        VILLES[:] = villes
        CACHE = DOSSIER_TAMSAT / ('par_annee_' + '_'.join(v.lower() for v in villes))
    CACHE.mkdir(parents=True, exist_ok=True)
    lire_jour(pd.Timestamp('2000-06-01'))  # initialise la grille
    for a in range(a0, a1 + 1):
        f = CACHE / f'tamsat_{a}.csv'
        if f.exists():
            continue
        jours = pd.date_range(f'{a}-01-01', f'{a}-12-31')
        with ThreadPoolExecutor(12) as ex:
            res = list(ex.map(lire_jour, jours))
        lignes = [x for r in res if r for x in r]
        manquants = sum(r is None for r in res)
        pd.DataFrame(lignes).to_csv(f, index=False)
        print(a, 'jours lus', len(jours) - manquants, 'fichiers absents', manquants, flush=True)
    tout = pd.concat([pd.read_csv(p) for p in sorted(CACHE.glob('tamsat_*.csv'))])
    f = FICHIER_TAMSAT
    if villes and f.exists():
        ancien = pd.read_csv(f)
        tout = pd.concat([ancien[~ancien.ville.isin(villes)], tout], ignore_index=True)
    tout.to_csv(f, index=False)


if __name__ == '__main__':
    args = [int(x) for x in sys.argv[1:3]]
    main(*args, villes=sys.argv[3:] or None)

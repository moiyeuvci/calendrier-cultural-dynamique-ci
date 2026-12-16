"""Téléchargement de la pluie journalière CHIRPS v2.0 (0,05 degré) par l'API ClimateSERV.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

ClimateSERV (NASA-USAID SERVIR) calcule sans compte la moyenne journalière de CHIRPS sur un
polygone (jeu de données 0, opération 5 = moyenne). Pour chaque site, le script demande la
fenêtre « maille » (maille ERA5 de 0,25 degré) et la fenêtre « local » (+/- 0,03 degré), sur
1981-2025, par blocs de cinq ans, six requêtes à la fois. Les réponses JSON sont gardées.
Source : Funk et al. (2015), CHIRPS, Climate Hazards Center (domaine public).

Section du mémoire : 2.2.1, 2.6.
Sorties : data/raw/chirps_v2/chirps_v2_journalier.csv et data/raw/chirps_v2/climateserv/ (hors dépôt).
Exécution, depuis la racine du dépôt :
    python code/complements/telecharger_chirps.py
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from outils_cible import DOSSIER_CHIRPS, FICHIER_CHIRPS, SITES, fenetre


API = 'https://climateserv.servirglobal.net/api'
CACHE = DOSSIER_CHIRPS / 'climateserv'
BLOCS = [(a, min(a + 4, 2025)) for a in range(1981, 2026, 5)]


def polygone(ville, echelle):
    la0, la1, lo0, lo1 = fenetre(ville, echelle)
    return json.dumps(
        {
            'type': 'Polygon',
            'coordinates': [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]],
        }
    )


def demande(ville, echelle, a0, a1, jeu=0):
    """Envoie la requête, attend la fin du calcul et renvoie la réponse JSON."""
    params = {
        'datatype': jeu,
        'begintime': f'01/01/{a0}',
        'endtime': f'12/31/{a1}',
        'intervaltype': 0,
        'operationtype': 5,
        'dateType_Category': 'default',
        'isZip_CurrentDataType': 'false',
        'geometry': polygone(ville, echelle),
    }
    for essai in range(6):
        try:
            ident = requests.get(f'{API}/submitDataRequest/', params=params, timeout=120).json()[0]
            for _ in range(240):
                prog = requests.get(
                    f'{API}/getDataRequestProgress/', params={'id': ident}, timeout=60
                ).json()[0]
                if prog == 100:
                    break
                if prog < 0:
                    raise RuntimeError(f'échec côté serveur ({prog})')
                time.sleep(5)
            return requests.get(
                f'{API}/getDataFromRequest/', params={'id': ident}, timeout=300
            ).json()
        except Exception as exc:  # réseau ou serveur instable : nouvelle tentative
            print('   nouvelle tentative', essai + 1, exc, flush=True)
            time.sleep(20 * (essai + 1))
    raise RuntimeError((ville, echelle, a0, a1))


def telecharger(tache):
    """Une requête (site, fenêtre, bloc d'années), gardée en cache."""
    ville, echelle, a0, a1 = tache
    f = CACHE / f'chirps_{ville}_{echelle}_{a0}_{a1}.json'
    if not f.exists():
        rep = demande(ville, echelle, a0, a1)
        f.write_text(json.dumps(rep))
        print('reçu', ville, echelle, a0, a1, flush=True)
    return f


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    taches = [(v, e, a0, a1) for v in SITES for e in ('maille', 'local') for a0, a1 in BLOCS]
    with ThreadPoolExecutor(6) as ex:  # quelques requêtes en parallèle
        fichiers = list(ex.map(telecharger, taches))
    lignes = []
    for (ville, echelle, a0, a1), f in zip(taches, fichiers):
        for d in json.loads(f.read_text())['data']:
            lignes.append(
                {
                    'date': pd.Timestamp(d['year'], d['month'], d['day']),
                    'ville': ville,
                    'echelle': echelle,
                    'precipitation': d['value']['avg'],
                }
            )
    df = pd.DataFrame(lignes).sort_values(['ville', 'echelle', 'date'])
    # ClimateSERV code l'absence de donnée par -9999
    df.loc[df['precipitation'] < -1, 'precipitation'] = float('nan')
    df.to_csv(FICHIER_CHIRPS, index=False)
    print(df.groupby(['ville', 'echelle'])['precipitation'].agg(['count', 'mean', 'max']))
    print('jours manquants :', int(df['precipitation'].isna().sum()))


if __name__ == '__main__':
    main()

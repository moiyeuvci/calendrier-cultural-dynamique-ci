"""Pluie journalière ERA5 (Open-Meteo, models=era5) aux sites de contrôle, 1950-2025.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le fichier data/raw/data_era5_complet.csv ne couvre que Bouaké et Korhogo depuis 1980. Les
comparaisons aux études publiées demandent aussi Boundiali (Dekoula et al., 2018), Lamto
(Kouadio et al., 2026) et Yamoussoukro (Kouassi et al., 2020), et les années avant 1980. Le script
vérifie que la pluie renvoyée par l'API est identique à celle du fichier du projet (écart maximal
affiché pour Bouaké et Korhogo sur 1980-2025).
Source : Hersbach et al. (2020), ERA5, par l'API historique d'Open-Meteo (CC BY 4.0).

Section du mémoire : 2.6, Annexe G.2.
Entrées : data/raw/data_era5_complet.csv (notebook 01).
Sorties : data/raw/era5_points_validation/era5_openmeteo_4sites_1950_2025.csv (hors dépôt ; cinq
          sites malgré le nom du fichier).
Exécution, depuis la racine du dépôt (sites facultatifs) :
    python code/complements/telecharger_era5_points.py [site ...]
"""

import sys
import time

import pandas as pd
import requests

from outils_cible import FICHIER_ERA5_POINTS, ROOT, SITES


URL = 'https://archive-api.open-meteo.com/v1/archive'


def main(villes):
    sortie = []
    for ville in villes:
        d = SITES[ville]
        la, lo = d['site']
        for a0, a1 in ((1950, 1979), (1980, 2002), (2003, 2025)):
            params = {
                'latitude': la,
                'longitude': lo,
                'start_date': f'{a0}-01-01',
                'end_date': f'{a1}-12-31',
                'daily': 'precipitation_sum',
                'models': 'era5',
                'timezone': 'GMT',
            }
            for essai in range(6):
                r = requests.get(URL, params=params, timeout=300)
                if r.ok:
                    break
                print('  attente', r.status_code, flush=True)
                time.sleep(60 * (essai + 1))
            j = r.json()
            sortie.append(
                pd.DataFrame(
                    {
                        'date': pd.to_datetime(j['daily']['time']),
                        'ville': ville,
                        'precipitation': j['daily']['precipitation_sum'],
                        'maille_lat': j['latitude'],
                        'maille_lon': j['longitude'],
                    }
                )
            )
            print(ville, a0, a1, 'maille', j['latitude'], j['longitude'], flush=True)
            time.sleep(10)
    df = pd.concat(sortie, ignore_index=True)
    f = FICHIER_ERA5_POINTS
    if f.exists():  # ajout de sites à un fichier existant
        ancien = pd.read_csv(f, parse_dates=['date'])
        df = pd.concat([ancien[~ancien.ville.isin(villes)], df], ignore_index=True)
    FICHIER_ERA5_POINTS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FICHIER_ERA5_POINTS, index=False)
    projet = pd.read_csv(ROOT / 'data/raw/data_era5_complet.csv', parse_dates=['date'])
    for v in ('Bouaké', 'Korhogo'):
        a = df[df.ville == v].set_index('date')['precipitation']
        b = projet[projet.ville == v].set_index('date')['precipitation']
        print(
            v,
            'écart maximal avec le fichier du projet :',
            float((a.reindex(b.index) - b).abs().max()),
        )


if __name__ == '__main__':
    main(sys.argv[1:] or list(SITES))

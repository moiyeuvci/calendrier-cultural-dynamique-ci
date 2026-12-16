"""Téléchargement des profils de sol SoilGrids 2.0 autour de Bouaké et de Korhogo.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script interroge l'API REST de SoilGrids 2.0 (Poggio et al., 2021 ; licence CC BY 4.0) en deux
points ruraux à 10-15 km de chaque ville, car les pixels urbains sont masqués. Il demande l'argile,
le sable et la teneur en eau à -33 kPa (wv0033) et à -1500 kPa (wv1500), valeur moyenne, de 0 à
100 cm. Les réponses JSON sont lues par bilan_hydrique.py (réserve utile sur 0-30 cm).

Section du mémoire : 2.1.3 et 4.4.
Entrées : aucune (API https://rest.isric.org).
Sorties : data/raw/soilgrids/<point>.json (hors dépôt).
Exécution, depuis la racine du dépôt :
    python code/complements/telecharger_soilgrids.py
"""

import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
SORTIE = ROOT / 'data/raw/soilgrids'
URL = 'https://rest.isric.org/soilgrids/v2.0/properties/query'

# point : (longitude, latitude)
POINTS = {
    'bouake_a': (-5.0, 7.8),
    'bouake_b': (-5.1, 7.6),
    'korhogo_a': (-5.7, 9.55),
    'korhogo_b': (-5.55, 9.35),
}
PROPRIETES = ['clay', 'sand', 'wv0033', 'wv1500']
PROFONDEURS = ['0-5cm', '5-15cm', '15-30cm', '30-60cm', '60-100cm']

SORTIE.mkdir(parents=True, exist_ok=True)
for nom, (lon, lat) in POINTS.items():
    params = [('lon', lon), ('lat', lat), ('value', 'mean')]
    params += [('property', p) for p in PROPRIETES] + [('depth', d) for d in PROFONDEURS]
    for tentative in range(5):
        r = requests.get(URL, params=params, timeout=120)
        if r.status_code == 200:
            break
        time.sleep(10 * (tentative + 1))  # l'API limite le nombre de requêtes par minute
    r.raise_for_status()
    (SORTIE / f'{nom}.json').write_text(json.dumps(r.json()), encoding='utf-8')
    print(nom, 'écrit')
    time.sleep(12)

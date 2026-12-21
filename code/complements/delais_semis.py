"""Délai médian entre le début de la saison de semis et la date de semis de chaque stratégie.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Pour chaque culture, site, année de test et stratégie, le délai est le nombre de jours du
calendrier entre le début de la saison de semis et la date de semis. Débuts de saison (2.9.5) :
maïs le 1er mars à Bouaké et le 21 mai à Korhogo, riz le 1er juin aux deux sites. La médiane est
prise par culture et par stratégie, sur les deux sites et les cinq années (dix cas).
La colonne de délai des fichiers de l'essai est comptée en jour de l'année, ce qui ajoute un jour
aux cas de 2024. Ici, le délai est compté sur les dates. L'essai borne aussi la saison par le jour
de l'année, qui tombe un jour plus tôt en 2024 : la climatologie y sème le riz le 31 mai à
Korhogo, soit un délai de -1 jour.

Section du mémoire : 4.2.2, Tableau 23.
Entrées : data/outputs/results/essai_final_strategies_semis.csv (essai_final.py).
Sorties : data/outputs/results/delais_semis.csv.
Exécution, depuis la racine du dépôt :
    python code/complements/delais_semis.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTATS = ROOT / 'data/outputs/results'

# (culture, ville) -> (mois, jour) du début de la saison de semis
DEBUT_SAISON = {
    ('mais', 'Bouaké'): (3, 1),
    ('mais', 'Korhogo'): (5, 21),
    ('riz', 'Bouaké'): (6, 1),
    ('riz', 'Korhogo'): (6, 1),
}
ORDRE = [
    '(a) Climatologie',
    '(b) Règle sur prévision brute',
    '(c) Règle sans prévision réglée',
    '(d) Règle avec prévision réglée',
    '(e) Forêt aléatoire sans prévision',
    '(f) Forêt aléatoire avec prévision',
    'Pratique paysanne',
    'Calendrier fixe',
]

semis = pd.read_csv(RESULTATS / 'essai_final_strategies_semis.csv', parse_dates=['date'])


def debut(ligne):
    mois, jour = DEBUT_SAISON[(ligne['Culture'], ligne['Ville'])]
    return pd.Timestamp(year=ligne['Année'], month=mois, day=jour)


semis['debut_saison'] = semis.apply(debut, axis=1)
semis['delai_jours'] = (semis['date'] - semis['debut_saison']).dt.days

delais = (
    semis.groupby(['Culture', 'Stratégie'])['delai_jours']
    .agg(cas='size', delai_median_jours='median')
    .reset_index()
)
delais['Stratégie'] = pd.Categorical(delais['Stratégie'], ORDRE, ordered=True)
delais = delais.sort_values(['Culture', 'Stratégie']).reset_index(drop=True)
delais.to_csv(RESULTATS / 'delais_semis.csv', index=False)
print(delais.to_string(index=False))

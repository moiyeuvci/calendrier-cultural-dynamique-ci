"""Sensibilité de la règle de semis au seuil d'humidité du sol, vers le bas.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le Tableau 32 teste l'humidité vers le haut (limites calculées 0,21 et 0,25 m³/m³). Ce script
teste l'autre sens : un seuil plus bas (0,18 m³/m³, valeur d'un essai de l'analyse
exploratoire) et la règle sans condition d'humidité. Les seuils de pluie et de poche sèche
restent ceux de la règle.

Pour chaque variante et chaque série, la cible est recalculée avec la fonction de
resultats_complementaires.py, puis le classifieur est réentraîné sur 1980-2014 avec les 9
variables et les réglages du modèle enregistré (Annexe B), et testé sur 2015-2025 au seuil de
0,5, comme dans sensibilite_regle.py. On compare aussi à la climatologie non lissée au meilleur
seuil (G.9).

Section du mémoire : 2.9 et Annexe G.5 (texte qui suit le Tableau 32).
Entrées : data/processed/data_features.csv (notebook 02), models/rf_*.pkl (notebook 04),
          fonctions reprises de code/complements/resultats_complementaires.py.
Sorties : data/outputs/results/sensibilite_humidite.csv.
Exécution, depuis la racine du dépôt :
    python code/complements/sensibilite_humidite.py
"""

import ast
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier  # noqa: F401 (utilisé par le code repris)
from sklearn.metrics import f1_score

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
SORTIE = ROOT / 'data/outputs/results/sensibilite_humidite.csv'

REPRIS = {
    'FEATURES',
    'VILLES',
    'CULTURES',
    'SERIES',
    'ANNEE_COUPURE',
    'REGLE',
    'r3',
    'poche_seche',
    'construire_cible',
    'rf_meme_reglage',
    'climatologie',
}
source = ROOT / 'code/complements/resultats_complementaires.py'
arbre = ast.parse(source.read_text(encoding='utf-8'))
noeuds = [
    n
    for n in arbre.body
    if (isinstance(n, ast.FunctionDef) and n.name in REPRIS)
    or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in REPRIS for t in n.targets))
]
exec(compile(ast.Module(body=noeuds, type_ignores=[]), str(source), 'exec'))

F1_MEMOIRE = {
    ('Bouaké', 'mais'): 0.611,
    ('Bouaké', 'riz'): 0.535,
    ('Korhogo', 'mais'): 0.658,
    ('Korhogo', 'riz'): 0.538,
}  # Tableau 11
GRILLE_CLIM = np.round(np.arange(0.01, 1.00, 0.01), 2)  # comme en G.9
VARIANTES = [('sans condition', -np.inf), ('0,18', 0.18), ('regle', None)]

modeles = {(v, c): joblib.load(ROOT / f'models/rf_{v.lower()}_{c}.pkl') for v, c in SERIES}
df = pd.read_csv(ROOT / 'data/processed/data_features.csv', parse_dates=['date'])
df = df.sort_values(['ville', 'date']).reset_index(drop=True)

lignes = []
for v, c in SERIES:
    dv = df[df.ville == v].sort_values('date').reset_index(drop=True)
    pl0, so0, sec0 = REGLE[c]
    base = construire_cible(dv, pl0, so0, sec0)
    assert (base == dv[f'cible_{c}'].values).all(), f'cible recalculée différente : {v} {c}'
    garde = dv[FEATURES].notna().all(axis=1).values
    app = garde & (dv.annee <= ANNEE_COUPURE).values
    test = garde & (dv.annee > ANNEE_COUPURE).values
    X_app, X_test = dv.loc[app, FEATURES].values, dv.loc[test, FEATURES].values
    for nom, so in VARIANTES:
        cible = base if so is None else construire_cible(dv, pl0, so, sec0)
        y_app, y = cible[app], cible[test]
        yp = rf_meme_reglage(modeles[(v, c)]).fit(X_app, y_app).predict(X_test)
        tr = pd.DataFrame({'jour_annee': dv.loc[app, 'jour_annee'].values, 'y': y_app})
        te = pd.DataFrame({'jour_annee': dv.loc[test, 'jour_annee'].values})
        brute = climatologie(tr, te, 'y', lissage=False)
        f1_clim = max(f1_score(y, (brute >= g).astype(int), zero_division=0) for g in GRILLE_CLIM)
        f1_rf = f1_score(y, yp, zero_division=0)
        lignes.append(
            {
                'ville': v,
                'culture': c,
                'variante_humidite': nom if so is not None else f'regle ({so0:g})',
                'jours_favorables_1980_2025': int(cible.sum()),
                'hausse_vs_regle_pct': r3(100 * (cible.sum() / base.sum() - 1), 1),
                'part_favorables_test_pct': r3(100 * y.mean(), 1),
                'jaccard_avec_regle_1980_2025': r3((cible & base).sum() / (cible | base).sum()),
                'rf_f1': r3(f1_rf),
                'climatologie_meilleur_seuil_f1': r3(f1_clim),
                'ecart_f1_rf_moins_climatologie_meilleur_seuil': r3(f1_rf - f1_clim),
            }
        )
        print(f'{v} {c} humidité {nom} : F1 RF {f1_rf:.3f}, climatologie {f1_clim:.3f}')
    ref = [l for l in lignes if l['ville'] == v and l['culture'] == c][-1]
    assert ref['rf_f1'] == F1_MEMOIRE[(v, c)], f'F1 de référence non retrouvé : {v} {c}'

pd.DataFrame(lignes).to_csv(SORTIE, index=False)
print(f'\nEnregistré : {SORTIE.relative_to(ROOT)}')

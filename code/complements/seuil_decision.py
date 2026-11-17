"""Choix du seuil de décision sur la période d'apprentissage.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Pour chaque série (site et culture), le script calcule des probabilités hors échantillon sur
1980-2014 (TimeSeriesSplit, 5 partitions), choisit sur ces probabilités le seuil qui maximise
le F1 et celui qui maximise le F0,5, puis applique une seule fois chaque seuil au test
2015-2025. Le seuil de 0,5 sert de référence.

Section du mémoire : 3.3.2 (Tableau 16).
Entrées : data/processed/data_features.csv (notebook 02), models/rf_*.pkl (notebook 04).
Sorties : data/outputs/results/seuil_decision_1980_2014.csv, lu par figures_calendrier.py et
          resultats_complementaires.py (le notebook 08 reprend ces valeurs dans SEUIL_F05).
Exécution, depuis la racine du dépôt :
    python code/complements/seuil_decision.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, fbeta_score, matthews_corrcoef, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[2]

# Les 9 variables explicatives du classifieur (notebook 04)
FEATURES = [
    'temperature_2m',
    'precipitation',
    'soil_temperature_0_to_7cm',
    'et0_fao_evapotranspiration',
    'gradient_air_sol',
    'djc_mais',
    'djc_riz',
    'mois',
    'jour_annee',
]
ANNEE_COUPURE = 2014  # apprentissage 1980-2014, test 2015-2025
GRILLE_SEUILS = np.round(np.arange(0.05, 0.96, 0.01), 2)


def evaluer(seuil, y_vrai, proba):
    """Précision, rappel, F1 et MCC de la règle « favorable si proba >= seuil »."""
    y_pred = (proba >= seuil).astype(int)
    return {
        'precision': precision_score(y_vrai, y_pred, zero_division=0),
        'rappel': recall_score(y_vrai, y_pred),
        'f1': f1_score(y_vrai, y_pred),
        'mcc': matthews_corrcoef(y_vrai, y_pred),
    }


df = pd.read_csv(ROOT / 'data/processed/data_features.csv', parse_dates=['date'])
lignes = []

for ville in ['Bouaké', 'Korhogo']:
    for culture in ['mais', 'riz']:
        cible = f'cible_{culture}'
        donnees = df[df['ville'] == ville].dropna(subset=FEATURES + [cible])
        app = donnees[donnees['annee'] <= ANNEE_COUPURE]
        test = donnees[donnees['annee'] > ANNEE_COUPURE]
        X_app, y_app = app[FEATURES].values, app[cible].values
        X_test, y_test = test[FEATURES].values, test[cible].values

        # Modèle du notebook 04 (hyperparamètres retenus, entraîné sur 1980-2014)
        rf = joblib.load(ROOT / f'models/rf_{ville.lower()}_{culture}.pkl')

        # Probabilités hors échantillon sur 1980-2014 : chaque partition de validation
        # est prédite par un modèle entraîné sur les années qui la précèdent
        proba_hors_ech = np.full(len(y_app), np.nan)
        for idx_app, idx_val in TimeSeriesSplit(n_splits=5).split(X_app):
            modele = clone(rf).fit(X_app[idx_app], y_app[idx_app])
            proba_hors_ech[idx_val] = modele.predict_proba(X_app[idx_val])[:, 1]
        predit = ~np.isnan(proba_hors_ech)  # la première partition n'est jamais prédite
        proba_val, y_val = proba_hors_ech[predit], y_app[predit]

        # Choix des seuils sur 1980-2014 seulement : maximum du F1 et du F0,5
        f1_grille = [f1_score(y_val, proba_val >= s) for s in GRILLE_SEUILS]
        f05_grille = [fbeta_score(y_val, proba_val >= s, beta=0.5) for s in GRILLE_SEUILS]
        seuils = {
            '0,5 (référence)': 0.5,
            'max F1 (1980-2014)': GRILLE_SEUILS[np.argmax(f1_grille)],
            'max F0,5 (1980-2014)': GRILLE_SEUILS[np.argmax(f05_grille)],
        }

        # Application unique de chaque seuil au test 2015-2025
        proba_test = rf.predict_proba(X_test)[:, 1]
        for critere, seuil in seuils.items():
            scores = evaluer(seuil, y_test, proba_test)
            lignes.append(
                {
                    'ville': ville,
                    'culture': culture,
                    'critere': critere,
                    'seuil': seuil,
                    **{nom: round(val, 3) for nom, val in scores.items()},
                }
            )

resultats = pd.DataFrame(lignes)
print(resultats.to_string(index=False))
resultats.to_csv(ROOT / 'data/outputs/results/seuil_decision_1980_2014.csv', index=False)

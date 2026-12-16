"""Formes (courbes d'effet) et importances de l'APLR retenu (TAMSAT, avec prévision, modèle commun).

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script réentraîne, sur les seules lignes d'apprentissage 2015-2020 de essai_final.py, le modèle
APLR final (configuration commune choisie dans essai_final_choix_apprentissage.csv), puis extrait
l'importance de chaque terme et l'effet des principales variables (échelle log-cote). Seules les
sections de l'essai qui construisent les jeux et définissent les modèles sont exécutées, sans le
contrôle de fuite : aucun calcul ne porte sur le test. Les fichiers que ces sections écrivent vont
dans un dossier temporaire.

Section du mémoire : 4.1.2 et Annexe E (Figures 11, 12 et 14, tracées par figures_memoire.py).
Entrées : code/complements/essai_final.py et ses entrées,
          data/outputs/results/essai_final_choix_apprentissage.csv.
Sorties : data/outputs/results/formes_aplr.csv, data/outputs/results/importances_aplr.csv.
Exécution, depuis la racine du dépôt :
    python code/complements/formes_aplr.py
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTATS = ROOT / 'data/outputs/results'
os.environ['ESSAI_FINAL_MODE'] = 'reel'
os.environ['ESSAI_FINAL_DECOUPAGE'] = 'principal'
FICHIER_ESSAI = ROOT / 'code/complements/essai_final.py'
SRC = FICHIER_ESSAI.read_text(encoding='utf-8')
TMP = Path(tempfile.mkdtemp())

# 1. Partie de l'essai exécutée : en-tête -> construction des jeux (section 5), sans le contrôle de fuite
debut_fuite = SRC.index("v0 = 'Bouaké'\nd0 = construire(")
fin_fuite = SRC.index('TAB = {\n')
fin_jeux = SRC.index('# ### Qualité de la prévision brute')
partie1 = SRC[:debut_fuite] + SRC[fin_fuite:fin_jeux]
cible_sortie = "    SORTIE = ROOT / 'data/outputs/results'\n"
assert partie1.count(cible_sortie) == 1
partie1 = partie1.replace(cible_sortie, f'    SORTIE = Path({str(TMP)!r})\n')
# 2. Cellule des modèles : classe Aplr ... predire (définitions seulement)
d_mod = SRC.index('class Aplr:')
f_mod = SRC.index('FITS, REGLES, CLIM_SEUIL')
partie2 = SRC[d_mod:f_mod]
G = {'__name__': 'essai_final_partiel', '__file__': str(FICHIER_ESSAI)}
exec(compile(partie1, 'essai_final.py[jeux]', 'exec'), G)
exec(compile(partie2, 'essai_final.py[modeles]', 'exec'), G)
assert G['MODE'] == 'reel' and G['ANNEES_APP'] == list(range(2015, 2021))
assert str(G['SORTIE']) == str(TMP)

choix = pd.read_csv(RESULTATS / 'essai_final_choix_apprentissage.csv')
VARS_PRINC = {
    'mais': [
        'pluie_2j',
        'cum_obs_prev_mais',
        'clim_cible_mais',
        'pp_jours_secs_9j',
        'jours_pluie_30j',
        'pp_j1',
    ],
    'riz': [
        'pluie_4j',
        'jours_pluie_4j',
        'cum_obs_prev_riz',
        'jours_pluie_30j',
        'clim_cible_riz',
        'pp_jours_secs_9j',
    ],
}

lignes_formes, lignes_imp, resume = [], [], []
for c in G['CULTURES']:
    app = G['JEUX'][('TAMSAT', c, 'app')]
    # Garde-fou : aucune ligne hors 2015-2020
    assert app['date'].min() >= pd.Timestamp('2015-01-01'), app['date'].min()
    assert app['date'].max() <= pd.Timestamp('2020-12-31'), app['date'].max()
    assert set(app['date'].dt.year) <= set(range(2015, 2021))
    assert (app['bloc'] == 'app').all()
    ligne = choix[
        (choix.Source == 'TAMSAT')
        & (choix.Culture == c)
        & (choix.Approche == 'APLR avec prévision')
    ].iloc[0]
    assert ligne['structure'] == 'commun'
    j = int(ligne['config commun'])
    F = G['variables'](c, True, True)  # avec prévision, commun (indicatrice site_korhogo)
    mod = G['grilles'](F)['APLR'][j]
    X, y = app[F].to_numpy(float), app[f'cible_{c}'].to_numpy(int)
    m = G['copie'](mod).fit(X, y)  # même ajustement que dans l'essai, sur tout l'apprentissage
    aff = m.m.get_unique_term_affiliations()
    imp = pd.Series(m.m.get_feature_importance(), index=aff).sort_values(ascending=False)
    print(f'APLR {c} commun :', ', '.join(f'{a} {val:.2f}' for a, val in imp.head(8).items()))
    for rang, (a, val) in enumerate(imp.items()):
        lignes_imp.append({'Culture': c, 'rang': rang + 1, 'terme': a, 'importance': val})
    resume.append(
        {
            'Culture': c,
            'lignes': len(app),
            'positifs': int(y.sum()),
            'config_commun': j,
            'max_interaction_level': mod.kw['max_interaction_level'],
            'n_variables': len(F),
        }
    )
    # Contrôle : la probabilité de la classe 1 est la sigmoïde du modèle logit de la catégorie 1
    lm = m.m.get_logit_model('1')
    p1 = m.predict_proba(X)[:, 1]
    lp = np.asarray(lm.predict(X, False))
    print(f'  écart max proba / logit catégorie 1 : {np.max(np.abs(p1 - lp)):.2e}')
    # Formes : dépendance partielle de la contribution de chaque variable (log-cote), la variable
    # parcourant une grille, les autres fixées aux valeurs observées
    contrib = np.asarray(lm.calculate_local_feature_contribution(X))
    assert contrib.shape == (len(X), len(aff)), contrib.shape
    for var in VARS_PRINC[c]:
        i = F.index(var)
        x = app[var].to_numpy(float)
        grille = np.unique(
            np.concatenate(
                [
                    np.unique(x)
                    if len(np.unique(x)) <= 40
                    else np.quantile(x, np.linspace(0, 1, 201))
                ]
            )
        )
        effets_princ, effets_tot = [], []
        col_main = aff.index(var) if var in aff else None
        cols_var = [q for q, a in enumerate(aff) if var in a.split(' & ')]
        for g in grille:
            Xg = X.copy()
            Xg[:, i] = g
            cg = np.asarray(lm.calculate_local_feature_contribution(Xg))
            effets_princ.append(cg[0, col_main] if col_main is not None else 0.0)
            effets_tot.append(cg[:, cols_var].sum(1).mean() if cols_var else 0.0)
        ep, et = np.array(effets_princ), np.array(effets_tot)
        # Centrage : effet moyen nul sur les lignes d'apprentissage
        ref_p = contrib[:, col_main].mean() if col_main is not None else 0.0
        ref_t = contrib[:, cols_var].sum(1).mean() if cols_var else 0.0
        for g, a1, a2 in zip(grille, ep - ref_p, et - ref_t):
            lignes_formes.append(
                {
                    'Culture': c,
                    'variable': var,
                    'valeur': g,
                    'effet_principal_logcote': a1,
                    'effet_total_moyen_logcote': a2,
                }
            )

pd.DataFrame(lignes_formes).to_csv(RESULTATS / 'formes_aplr.csv', index=False)
pd.DataFrame(lignes_imp).to_csv(RESULTATS / 'importances_aplr.csv', index=False)
print(pd.DataFrame(resume).to_string())
print('formes_aplr.csv et importances_aplr.csv écrits dans', RESULTATS)

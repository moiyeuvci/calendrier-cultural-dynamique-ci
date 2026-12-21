"""Écart de F1 entre les cinq modèles avec prévision, en validation croisée sur 2015-2020.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script reprend les sections de essai_final.py qui préparent les données et définissent les
modèles, puis réentraîne les cinq modèles avec prévision (TAMSAT) comme dans l'essai, avec les
mêmes réglages candidats et le même choix entre modèle par site et modèle commun. Comme dans
l'essai, ces sections construisent aussi les jeux de 2021-2025, mais aucune ligne de ces années
n'entre dans le calcul des F1, des seuils ni des écarts (contrôle par assertion). Leurs affichages
et leurs fichiers, déjà produits par essai_final.py, ne sont pas répétés : ils vont dans un dossier
temporaire supprimé à la fin.

Le F1 est lu sur les prédictions hors bloc de la validation croisée (chaque bloc est prédit par un
modèle appris sans lui), en saison de semis et sur tous les jours de décision (2 février au
1er octobre). Les blocs de validation vont de 2016 à 2020 ; 2015 n'est jamais prédite hors bloc et
sert seulement à l'apprentissage. Le réglage, la structure et le seuil sont choisis sur ces mêmes
prédictions, comme dans l'essai. Le seuil maximise le F1 sur tous les jours de décision : ce F1
est donc un maximum, celui de la saison de semis ne l'est pas. La PR-AUC de validation croisée
(aire sous la courbe précision-rappel, qui sert au choix du modèle) est donnée pour comparaison ;
la marge porte sur le F1. L'écart entre la valeur la plus haute et la plus basse des cinq modèles
donne un ordre de grandeur à comparer avec la marge de 0,05 de F1 (2.9.4).

Section du mémoire : 2.9.4.
Entrées : code/complements/essai_final.py et ses entrées.
Sorties : data/outputs/results/marge_f1_validation_croisee.csv.
Exécution, depuis la racine du dépôt :
    python code/complements/marge_f1_validation_croisee.py
"""

import atexit
import contextlib
import io
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
FICHIER_SORTIE = ROOT / 'data/outputs/results/marge_f1_validation_croisee.csv'
os.environ['ESSAI_FINAL_MODE'] = 'reel'
os.environ['ESSAI_FINAL_DECOUPAGE'] = 'principal'
FICHIER_ESSAI = ROOT / 'code/complements/essai_final.py'
SRC = FICHIER_ESSAI.read_text(encoding='utf-8')
TMP = Path(tempfile.mkdtemp())
# Dossier temporaire supprimé à la sortie, y compris en cas d'erreur
atexit.register(shutil.rmtree, TMP, ignore_errors=True)

# 1. Essai exécuté de l'en-tête aux jeux (section 5), sans le contrôle de fuite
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
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(partie1, 'essai_final.py[jeux]', 'exec'), G)
    exec(compile(partie2, 'essai_final.py[modeles]', 'exec'), G)
assert G['MODE'] == 'reel' and G['ANNEES_APP'] == list(range(2015, 2021))
assert str(G['SORTIE']) == str(TMP)

# 3. F1 hors bloc de chaque famille, avec le seuil choisi en validation croisée
lignes = []
for c in G['CULTURES']:
    app = G['JEUX'][('TAMSAT', c, 'app')]
    # Garde-fou : aucune ligne hors 2015-2020
    assert set(app['date'].dt.year) <= set(range(2015, 2021)), sorted(set(app['date'].dt.year))
    assert (app['bloc'] == 'app').all()
    y = app[f'cible_{c}'].to_numpy(int)
    saison = np.zeros(len(app), bool)
    for ville in G['VILLES']:
        masque = (app['ville'] == ville).to_numpy()
        saison[masque] = G['dans_saison'](app.loc[masque, 'date'], ville, c)
    for famille in G['FAMILLES']:
        r = G['ajuster_famille'](app, c, famille, True)
        ok = ~np.isnan(r['oof'])
        yp = (r['oof'] >= r['seuils_oof']).astype(int)
        ligne = {
            'Culture': c,
            'Modèle': famille,
            'Structure': r['structure'],
            'PR-AUC validation croisée': r['cv'],
            'F1 saison de semis': f1_score(y[ok & saison], yp[ok & saison]),
            'F1 tous les jours de décision': f1_score(y[ok], yp[ok]),
            'Lignes hors bloc saison de semis': int((ok & saison).sum()),
            'Lignes hors bloc tous les jours de décision': int(ok.sum()),
        }
        lignes.append(ligne)
        print(
            f'{c} {famille} : F1 saison de semis {ligne["F1 saison de semis"]:.3f}, '
            f'F1 tous les jours de décision {ligne["F1 tous les jours de décision"]:.3f}',
            flush=True,
        )

# 4. Écart entre la valeur la plus haute et la plus basse des cinq modèles, par culture et mesure
tab = pd.DataFrame(lignes)
METRIQUES = ['PR-AUC validation croisée', 'F1 saison de semis', 'F1 tous les jours de décision']
ecarts = (
    tab.groupby('Culture', sort=False)[METRIQUES]
    .agg(lambda x: x.max() - x.min())
    .reset_index()
    .assign(Modèle='Écart (plus haut - plus bas)')
)
sortie = pd.concat([tab, ecarts], ignore_index=True)
for col in ('Lignes hors bloc saison de semis', 'Lignes hors bloc tous les jours de décision'):
    sortie[col] = sortie[col].astype('Int64')
sortie['ordre'] = sortie['Culture'].map({c: i for i, c in enumerate(G['CULTURES'])})
sortie = sortie.sort_values('ordre', kind='stable').drop(columns='ordre')
sortie.to_csv(FICHIER_SORTIE, index=False)
print(sortie.round(3).to_string(index=False))
print('écrit :', FICHIER_SORTIE.relative_to(ROOT))

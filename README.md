# Calendrier cultural dynamique en Côte d'Ivoire

Analyse prédictive du climat pour l'élaboration d'un calendrier cultural dynamique adapté aux cultures vivrières en Côte d'Ivoire. Cas du maïs (*Zea mays*) et du riz pluvial (*Oryza sativa*) à Bouaké (Centre) et Korhogo (Nord).

Mémoire de master de Kouassi Moiyé Othniel Josué, Master Big Data Analytics, Université Virtuelle de Côte d'Ivoire (UVCI), année universitaire 2025-2026. Encadreur : Docteur AROUNA Traoré Gogbé Yves. Ce dépôt et son contenu (code, données traitées, modèles) sont la propriété de l'auteur.

Le dépôt contient le code, les données et les résultats du mémoire. Le texte du mémoire n'y est pas publié. Les numéros de section, de tableau et de figure cités ici et dans les notebooks (par exemple 2.2.1, Tableau 11, Figure 6) renvoient au mémoire.

## Organisation du dépôt

```
code/                    notebooks 01 à 09, numérotés dans l'ordre d'exécution
code/complements/        scripts complémentaires (seuil de décision, figures du calendrier,
                         chiffres cités dans le mémoire, contrôles de sensibilité, MODIS)
data/raw/                séries journalières 1980-2025 des deux sites, série de comparaison,
                         réponses enregistrées des API CMIP6 (cmip6_openmeteo/) et MODIS (modis_mcd12q2/)
data/processed/          variables dérivées, cibles et débuts de saison
data/outputs/figures/    figures produites par les notebooks et les scripts
data/outputs/results/    tableaux de résultats (CSV et JSON)
models/                  modèles entraînés (forêts aléatoires et LSTM)
requirements.txt         dépendances Python
```

## Notebooks

| Ordre | Notebook | Contenu | Principales sorties | Mémoire |
|---|---|---|---|---|
| 01 | `01_acquisition_donnees.ipynb` | Séries journalières 1980-2025 de Bouaké et Korhogo (API historique Open-Meteo, source fixée par variable) ; figure de la rupture de source | `data/raw/data_era5_complet.csv`, `data/raw/data_serie_best_match.csv`, `fig_rupture_source.png` (Figure 1) | 2.2.1, 2.4.1, 2.4.2 |
| 02 | `02_preprocessing_features.ipynb` | Contrôle de continuité, variables dérivées (cumuls, gradient air-sol, chaleur cumulée), cible agroclimatique, début de saison | `data/processed/data_features.csv`, `data/processed/data_debuts_saison.csv` | 2.4 à 2.6, 2.7.4, 2.9 |
| 03 | `03_analyse_exploratoire.ipynb` | Tendances des pluies et des températures, répartition mensuelle, humidité du sol, début de saison | Figures 2, 3, 4 et 8 | 3.1, Annexe D |
| 04 | `04_modele_random_forest.ipynb` | Forêts aléatoires : recherche sur grille, validation croisée temporelle, test 2015-2025, régression logistique de référence, importance des variables | `models/rf_*.pkl`, Figures 5, 9 et 10 | 2.7.3, 2.8, 3.3, 4.1, Annexes B, C et F |
| 05 | `05_modele_sarima.ipynb` | SARIMA des pluies mensuelles, comparé à la climatologie (modèle écarté) | figures SARIMA (hors mémoire) | 1.4.1, Annexe E |
| 06 | `06_modele_lstm.ipynb` | LSTM des pluies journalières, comparé aux références (modèle écarté) | `models/lstm_*.keras`, `projections_lstm_2026_2030.csv` | 1.4.2, Annexe E |
| 07 | `07_previsions_meteo.ipynb` | Bulletin de prévision à 16 jours (API de prévision Open-Meteo) passé au classifieur ; relecture du bulletin du 29 septembre 2026 | `bulletin_AAAAMMJJ.csv`, `bulletin_20260929.csv` | 2.7.1, 2.7.2, 3.3.4 |
| 08 | `08_calendrier_cultural.ipynb` | Dates de semis dans la saison admissible : modèle, pratique paysanne simulée, calendrier fixe | `calendrier_derive_2015_2025.csv` (Figures 6 et 7 tracées par `figures_calendrier.py`) | 4.2 |
| 09 | `09_scenarios_futurs.ipynb` | Projections 2026-2030 de deux modèles CMIP6 (MRI-AGCM3-2-S, EC-Earth3P-HR) passées au classifieur | `resultats_scenarios_cmip6.csv`, Figure 11 | 2.10, 4.3 |

Chaque notebook commence par un en-tête qui donne son rôle, ses entrées, ses sorties et les sections du mémoire concernées.

## Scripts complémentaires

| Script | Contenu | Sorties | Mémoire |
|---|---|---|---|
| `seuil_decision.py` | Seuil de décision choisi sur 1980-2014 (critères F1 et F0,5), appliqué une fois au test | `seuil_decision_1980_2014.csv` | 3.3.2 (Tableau 16) |
| `figures_calendrier.py` | Figures 6 et 7 du mémoire, tracées à partir du calendrier du notebook 08, sans recharger les modèles | `fig_calendrier_mais.png`, `fig_calendrier_riz.png` | 4.2.3, 4.2.4 |
| `resultats_complementaires.py` | Chiffres du mémoire que les notebooks n'affichent pas : intervalles de confiance, références, ablations, hypothèse H1, mode dégradé du bulletin, tests sur le calendrier, tendances du climat, comparaison des deux séries | `resultats_complementaires.json` et un fichier `resultats_complementaires_<bloc>.csv` par bloc | chapitres 3 et 4, Annexes C, D et G |
| `sensibilite_regle.py` | Sensibilité de la cible et du classifieur aux seuils de pluie et de poche sèche | `sensibilite_regle.csv` | 2.9, Annexe G.5 (Tableau 33) |
| `sensibilite_humidite.py` | Sensibilité à un seuil d'humidité plus bas (0,18 m³/m³) et à une règle sans humidité | `sensibilite_humidite.csv` | 2.9, Annexe G.5 |
| `comparaison_modis.py` | Premier jour favorable de la règle comparé au reverdissement MODIS (MCD12Q2) ; partie optionnelle sur les rendements GDHY | `comparaison_modis.csv`, `comparaison_modis_resume.csv`, `comparaison_gdhy.csv` | 2.11, Annexe G.6 (Tableau 34) |
| `regime_bouake.py` | Profil mensuel des pluies de Bouaké et creux de juillet-août | `regime_bouake.csv` | 2.11 |

Les scripts se trouvent dans `code/complements/`. Chacun commence par un en-tête qui donne son rôle, ses entrées, ses sorties et la section du mémoire concernée. Ils écrivent leurs tableaux dans `data/outputs/results/` et leurs figures dans `data/outputs/figures/`.

## Ordre d'exécution

Les notebooks s'exécutent de 01 à 09, chacun lisant les sorties des précédents. Le notebook 01 lit par défaut le fichier `data/raw/data_era5_complet.csv` fourni avec le dépôt ; un nouveau téléchargement (option `TELECHARGER = True`) prend du temps à cause des limites de l'API. Le notebook 06 (LSTM) est le plus long ; son entraînement n'est pas strictement déterministe, et ses scores varient légèrement d'une exécution à l'autre. Les notebooks 07 et 09 appellent les API Open-Meteo et demandent une connexion internet ; le notebook 09 relit les réponses déjà enregistrées dans `data/raw/cmip6_openmeteo/`.

Les scripts se lancent ensuite depuis la racine du dépôt, dans cet ordre :

```bash
python code/complements/seuil_decision.py
python code/complements/figures_calendrier.py
python code/complements/resultats_complementaires.py
python code/complements/sensibilite_regle.py
python code/complements/sensibilite_humidite.py
python code/complements/comparaison_modis.py
python code/complements/regime_bouake.py
```

`comparaison_modis.py` relit les réponses MODIS enregistrées dans `data/raw/modis_mcd12q2/`. Son option `--gdhy DOSSIER` ajoute la comparaison aux rendements GDHY (Iizumi, 2019), à télécharger séparément.

## Exécution en local

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
jupyter notebook code/
```

## Exécution sur Google Colab

Sous l'en-tête, chaque notebook a une cellule qui clone le dépôt et installe les dépendances lorsqu'il tourne sur Colab ; elle reste sans effet en local. Ouvrir un lien, puis Exécution > Tout exécuter :

- [01, acquisition des données](https://colab.research.google.com/github/moiyeuvci/calendrier-cultural-dynamique-ci/blob/main/code/01_acquisition_donnees.ipynb)
- [02, prétraitement et variables](https://colab.research.google.com/github/moiyeuvci/calendrier-cultural-dynamique-ci/blob/main/code/02_preprocessing_features.ipynb)
- [03, analyse exploratoire](https://colab.research.google.com/github/moiyeuvci/calendrier-cultural-dynamique-ci/blob/main/code/03_analyse_exploratoire.ipynb)
- [04, forêts aléatoires](https://colab.research.google.com/github/moiyeuvci/calendrier-cultural-dynamique-ci/blob/main/code/04_modele_random_forest.ipynb)
- [05, SARIMA](https://colab.research.google.com/github/moiyeuvci/calendrier-cultural-dynamique-ci/blob/main/code/05_modele_sarima.ipynb)
- [06, LSTM](https://colab.research.google.com/github/moiyeuvci/calendrier-cultural-dynamique-ci/blob/main/code/06_modele_lstm.ipynb)
- [07, prévisions à 16 jours](https://colab.research.google.com/github/moiyeuvci/calendrier-cultural-dynamique-ci/blob/main/code/07_previsions_meteo.ipynb)
- [08, calendrier cultural](https://colab.research.google.com/github/moiyeuvci/calendrier-cultural-dynamique-ci/blob/main/code/08_calendrier_cultural.ipynb)
- [09, projections 2026-2030](https://colab.research.google.com/github/moiyeuvci/calendrier-cultural-dynamique-ci/blob/main/code/09_scenarios_futurs.ipynb)

## Données

Série journalière 1980-2025 (16 802 jours par site), obtenue par l'API historique d'Open-Meteo. La source de chaque variable est la même sur toute la période :

- précipitations et évapotranspiration de référence : réanalyse ERA5 ;
- température de l'air, température et humidité du sol (0-7 cm) : ERA5-Land.

Par défaut (mode « best match »), l'API combine deux sources : ERA5 et ERA5-Land, puis IFS, le modèle de prévision de l'ECMWF, à partir de 2017. Nous fixons donc la source par le paramètre `models` de l'API. Avec le mode par défaut, les pluies annuelles font un saut en 2017 : sur 2017-2025, il donne en moyenne 1 367 mm par an à Bouaké, contre 1 179 mm avec ERA5. À Korhogo, les deux moyennes sont proches (1 019 contre 1 004 mm). Le notebook 01 trace cette comparaison (Figure 1 du mémoire, section 2.2.1) :

![Cumuls annuels de pluie à Bouaké et à Korhogo selon la source, 1980-2025](data/outputs/figures/fig_rupture_source.png)

Une différence de source demeure : le bulletin de prévision (notebook 07) donne au classifieur des prévisions (IFS ou un autre modèle), alors qu'il a appris sur ERA5 et ERA5-Land. Nous n'avons pas mesuré l'effet de cet écart (2.11).

## Protocole d'évaluation

- La cible (jour favorable au semis) est une règle agroclimatique : cumul de pluie sur 3 jours, humidité du sol et absence de poche sèche dans les 30 jours suivants, avec des seuils propres au maïs et au riz.
- Le cumul de pluie sur 3 jours et l'humidité du sol entrent dans la cible : ils sont exclus des variables explicatives. Le classifieur utilise 9 variables du jour (pluie, températures de l'air et du sol, évapotranspiration, gradient air-sol, degrés-jours, mois, jour de l'année).
- Découpage chronologique : apprentissage sur 1980-2014, test sur 2015-2025.
- Hyperparamètres réglés par validation croisée temporelle (`TimeSeriesSplit`, 5 partitions) sur la période d'apprentissage seule, séparément pour chaque site et chaque culture.
- Classes déséquilibrées (7 à 13 % de jours favorables dans la période de test) : classes pondérées, et évaluation par le F1, la précision, le rappel, le MCC et la PR-AUC plutôt que par l'exactitude.

## Principaux résultats

Classifieur sur la période de test 2015-2025, au seuil de décision de 0,5. Le score F1 combine la précision et le rappel sur une échelle de 0 à 1.

| Série | Score F1, forêts aléatoires | Score F1, régression logistique à 9 variables | Avance des forêts aléatoires | Précision | Rappel |
|---|---|---|---|---|---|
| Bouaké, maïs | 0,611 | 0,576 | +0,035, significative | 0,616 | 0,607 |
| Bouaké, riz pluvial | 0,535 | 0,467 | +0,068, non significative | 0,551 | 0,519 |
| Korhogo, maïs | 0,658 | 0,611 | +0,047, significative | 0,633 | 0,685 |
| Korhogo, riz pluvial | 0,538 | 0,513 | +0,025, non significative | 0,557 | 0,521 |

- Le score F1 va de 0,53 à 0,66, alors que 7 à 13 % des jours de la période de test sont favorables. La précision va de 0,55 à 0,63 et le rappel de 0,52 à 0,69.
- Le classifieur fait mieux que toutes les références utilisables en pratique dans les quatre cas (2 sites, 2 cultures). Son avance sur la régression logistique à 9 variables est faible (+0,03 à +0,07) et non significative pour le riz. L'hypothèse H2 est donc soutenue pour le maïs, plus faiblement pour le riz.
- L'hypothèse H1 n'est pas soutenue. Sans la pluie du jour, le mois ni le jour de l'année, le modèle garde un score F1 de 0,36 à 0,56 et ne dépasse pas la climatologie de façon significative.
- Un seuil de décision plus élevé, choisi sur 1980-2014 (critère F0,5), porte la précision à 0,70-0,82. Le rappel tombe alors à 0,25-0,44.
- Calendrier : sur les 44 cas de test (11 années, 2 sites, 2 cultures), la date du modèle remplit les conditions de semis 19 fois au seuil F0,5 et 17 fois au seuil de 0,5, contre 7 fois pour la pratique paysanne simulée et 2 fois pour le calendrier fixe. Le modèle ne réduit pas les faux départs : 3 sur 44 cas, comme la pratique paysanne. Série par série, aucun écart n'est significatif.
- Climat observé, 1980-2025 : les pluies annuelles baissent significativement aux deux sites (-5,30 mm par an à Bouaké, -3,71 mm par an à Korhogo). La température moyenne a gagné 1,25 °C à Bouaké et 1,11 °C à Korhogo.

Le détail et les limites figurent dans le mémoire (chapitres 3 et 4, section 2.11). Ces chiffres se retrouvent dans les sorties des notebooks et dans `data/outputs/results/resultats_complementaires.json`.

## Sources des données

- Zippenfenig, P. (2023). Open-Meteo.com Weather API. https://doi.org/10.5281/zenodo.7970649
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. https://doi.org/10.1002/qj.3803
- Muñoz-Sabater, J. et al. (2021). ERA5-Land. https://doi.org/10.5194/essd-13-4349-2021
- Friedl, M., Gray, J., Sulla-Menashe, D. (2022). MODIS/Terra+Aqua Land Cover Dynamics Yearly L3 Global 500m SIN Grid V061 (MCD12Q2). https://doi.org/10.5067/MODIS/MCD12Q2.061
- Friedl, M., Sulla-Menashe, D. (2022). MODIS/Terra+Aqua Land Cover Type Yearly L3 Global 500m SIN Grid V061 (MCD12Q1). https://doi.org/10.5067/MODIS/MCD12Q1.061
- ORNL DAAC (2018). MODIS and VIIRS Land Products Global Subsetting and Visualization Tool. https://doi.org/10.3334/ORNLDAAC/1379
- Iizumi, T. (2019). Global dataset of historical yields v1.2 and v1.3 aligned version. https://doi.org/10.1594/PANGAEA.909132

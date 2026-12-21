# Calendrier cultural dynamique en Côte d'Ivoire

Analyse prédictive du climat pour l'élaboration d'un calendrier cultural dynamique adapté aux cultures vivrières en Côte d'Ivoire. Cas du maïs (*Zea mays*) et du riz pluvial (*Oryza sativa*) à Bouaké (Centre) et Korhogo (Nord).

Mémoire de master de Kouassi Moiyé Othniel Josué, Master Big Data Analytics, Université Virtuelle de Côte d'Ivoire (UVCI), année universitaire 2025-2026. Encadreur : Docteur AROUNA Traoré Gogbé Yves. Ce dépôt et son contenu (code, données traitées, modèles) sont la propriété de l'auteur.

Le dépôt contient le code, les données et les résultats du mémoire. Le texte du mémoire n'y est pas publié.

Les résultats des chapitres 3 et 4 viennent de la version finale de la méthode : cible tirée des critères publiés de Sivakumar (1988) pour le maïs et de Stern et al. (1981) pour le riz, pluie TAMSAT, variables connues le matin du jour J, prévision GFS, et essai final unique (`code/complements/essai_final.py`). Les notebooks 02, 03, 04, 07, 08 et 09 et une partie des scripts complémentaires relèvent de la version précédente de la méthode ; ils restent publiés, mais ne produisent plus les résultats des chapitres 3 et 4. Le notebook 01 fournit toujours les séries ERA5 et ERA5-Land. Les notebooks 05 et 06 contiennent les modèles SARIMA et LSTM de la version précédente, que le mémoire final ne présente plus. Les numéros de section, de tableau et de figure cités ici et dans les notebooks (par exemple 2.2.1, Tableau 11, Figure 6) renvoient au mémoire.

## Organisation du dépôt

```
code/                    notebooks 01 à 09, numérotés dans l'ordre d'exécution
code/complements/        scripts complémentaires : essai final, téléchargement des sources,
                         contrôles de la cible, analyse exploratoire, bilan hydrique, figures du
                         mémoire ; scripts de la version précédente
data/raw/                séries journalières 1980-2025 des deux sites, série de comparaison,
                         réponses enregistrées des API CMIP6 (cmip6_openmeteo/) et MODIS (modis_mcd12q2/) ;
                         les données téléchargées par les scripts (tamsat_v31/, chirps_v2/, esacci_sm/,
                         era5_points_validation/, gfs/, soilgrids/) ne sont pas publiées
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

Chaque notebook commence par un en-tête qui donne son rôle, ses entrées, ses sorties et les sections du mémoire concernées. Les numéros de section et d'annexe de ce tableau et du tableau « Scripts de la version précédente » renvoient à la version précédente du mémoire. Ceux du tableau « Scripts de la version finale » renvoient au mémoire final.

## Scripts de la version finale

Ces scripts produisent les chiffres, tableaux et figures du mémoire final.

| Script | Contenu | Sorties | Mémoire |
|---|---|---|---|
| `outils_cible.py` | Module commun : sites, fenêtres spatiales, chemins des données, cible publiée (Sivakumar, Stern), lecture des séries de pluie jusqu'en 2020 | aucune | 2.5, 2.6 |
| `telecharger_tamsat.py` | Pluie journalière TAMSAT v3.1 aux sites, 1983-2025 | `data/raw/tamsat_v31/` | 2.2.1 |
| `telecharger_chirps.py` | Pluie journalière CHIRPS v2.0 aux sites (API ClimateSERV) | `data/raw/chirps_v2/` | 2.2.1, 2.6 |
| `telecharger_era5_points.py` | Pluie ERA5 par Open-Meteo aux sites et aux points de comparaison (Boundiali, Lamto, Yamoussoukro), 1950-2025 | `data/raw/era5_points_validation/` | 2.6 |
| `telecharger_esacci_sm.py` | Humidité du sol ESA CCI SM aux sites | `data/raw/esacci_sm/` | 2.6 |
| `telecharger_gfs_gdex.py` | Pluie prévue GFS, runs de 00 h UTC, 2015 à avril 2021 (archive NCAR GDEX) | `data/raw/gfs/partiel/` | 2.2.3 |
| `telecharger_gfs_dynamical.py` | Pluie prévue GFS, mai 2021 à 2025 (dynamical.org) | `data/raw/gfs/partiel/` | 2.2.3 |
| `controle_gfs_mai2021.py` | Contrôle croisé des deux archives GFS sur 5 runs de mai 2021 | `controle_gfs_mai2021.csv` | 2.2.3 |
| `assembler_gfs.py` | Assemblage de la pluie prévue GFS, février à septembre, 2015-2025 | `data/raw/gfs/gfs_pluie_prevue_2015_2025.csv` | 2.2.3 |
| `telecharger_soilgrids.py` | Profils de sol SoilGrids 2.0 des deux sites | `data/raw/soilgrids/` | 2.1.3, 4.4 |
| `controle_cible_*.py` | Contrôles de la cible avec des sources indépendantes, jusqu'en 2020 : mois de semis (M'bé, CNRA), débuts de saison publiés, station de Yamoussoukro, Lamto, humidité ESA CCI, arbitrage entre sources, reverdissement MODIS, jours manquants de TAMSAT | `controle_cible_*.csv` | 2.6, Annexe F.2 (Tableaux 4, 35 à 38) |
| `analyse_exploratoire_1983_2020.py` | Analyse exploratoire sur l'historique et les années d'apprentissage : tendances, pluie mensuelle selon la source, jours favorables, risque de période sèche, humidité du sol, corrélations | `exploratoire_*.csv` | 3.1, 3.2, Annexes D et F |
| `essai_final.py` | Essai final : cible, variables, approches conventionnelles et cinq familles de modèles, réglage par validation croisée sur 2015-2020, protocole figé, passage unique sur 2021-2025, bootstrap, décomposition de la cible, hypothèses, stratégies de semis | `essai_final_*.csv`, `essai_final_protocole.txt` | 2.3, 2.7 à 2.9, chapitres 3 et 4, Annexes B, C et F |
| `marge_f1_validation_croisee.py` | Écart de F1 entre les cinq modèles avec prévision, en validation croisée sur 2015-2020 : repère pour la marge de 0,05 | `marge_f1_validation_croisee.csv` | 2.9.4 |
| `verification_second_code.py` | Second code, écrit séparément de `essai_final.py` : recalcule la cible, les variables et les scores des principales approches, puis les compare à l'essai | `verification_second_code.csv` | 3.3 (note du Tableau 15) |
| `delais_semis.py` | Délais de semis en jours du calendrier, à partir des dates de semis de l'essai | `delais_semis.csv` | 4.2.2 (Tableau 23) |
| `formes_aplr.py` | Réentraînement de l'APLR sur 2015-2020 avec les réglages retenus : formes et importances des variables | `formes_aplr.csv`, `importances_aplr.csv` | 4.1.2, Annexe E (Figure 14) |
| `bilan_hydrique.py` | Bilan hydrique du sol sur 1983-2020 : Kc initial de FAO-56, cible avec réserve utile, contrôles, validation croisée sur 2015-2020, jours d'autonomie | `bilan_hydrique_*.csv` | 4.4 (Tableaux 28 et 29) |
| `resultats_complementaires.py` (partie 11) | Fin des pluies et dernière date de semis à Korhogo avec la pluie et l'ETP d'ERA5 sur 1980-2025, d'où les bornes du 9 et du 4 juillet | `resultats_complementaires_fin_saison.csv` | 4.2.1, Annexe F.9 |
| `controle_bornes_korhogo.py` | Même calcul de la dernière date de semis à Korhogo, refait sur 1980-2020 : mêmes dates | `controle_bornes_korhogo.csv` | 4.2.1, Annexe F.9 |
| `figure_projections.py` | Projections 2026-2030 de deux modèles CMIP6 comparées aux données 1983-2020 | `fig15_projections_1983_2020.png` | 2.10, 4.3, Annexe E (Figure 15) |
| `figures_memoire.py` | Figures 1 à 15 du mémoire, tracées à partir des sorties ci-dessus | `fig01_*.png` à `fig15_*.png` | chapitres 3 et 4, Annexe E |

Le script exécuté pour l'essai final, `essai_version_B.py`, a été figé avant le passage sur les années de test : son empreinte SHA-256 (`0584466040b48d8b4da167c71b0811af48eab5575538241c2dc63accc154f558`) est écrite dans `data/outputs/results/essai_final_protocole.txt`. `essai_final.py` reprend son code. Seuls l'en-tête, la mise en forme, les chemins (rendus relatifs), les noms des fichiers de sortie et des variables d'environnement et quelques libellés affichés changent ; une comparaison des arbres syntaxiques des deux fichiers confirme que les calculs sont identiques. Son empreinte n'est donc pas la même.

## Scripts de la version précédente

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

### Version finale

Les scripts se lancent depuis la racine du dépôt. Les téléchargements prennent du temps ; leurs données restent dans `data/raw/` et ne sont pas publiées.

```bash
# 1. Données (le notebook 01 fournit data/raw/data_era5_complet.csv)
python code/complements/telecharger_tamsat.py
python code/complements/telecharger_chirps.py
python code/complements/telecharger_era5_points.py
python code/complements/telecharger_esacci_sm.py
python code/complements/telecharger_gfs_gdex.py
python code/complements/telecharger_gfs_dynamical.py
python code/complements/controle_gfs_mai2021.py
python code/complements/assembler_gfs.py
python code/complements/telecharger_soilgrids.py

# 2. Contrôles de la cible et analyse exploratoire (années jusqu'en 2020)
python code/complements/controle_cible_mois_semis.py
python code/complements/controle_cible_debuts_saison.py
python code/complements/controle_cible_yamoussoukro.py
python code/complements/controle_cible_lamto.py
python code/complements/controle_cible_humidite_satellite.py
python code/complements/controle_cible_arbitrage_sources.py
python code/complements/controle_cible_modis.py
python code/complements/controle_cible_tamsat.py
python code/complements/analyse_exploratoire_1983_2020.py

# 3. Essai final, puis interprétation, bilan hydrique et figures
python code/complements/essai_final.py
python code/complements/marge_f1_validation_croisee.py
python code/complements/verification_second_code.py
python code/complements/delais_semis.py
python code/complements/formes_aplr.py
python code/complements/bilan_hydrique.py
python code/complements/controle_bornes_korhogo.py
python code/complements/figure_projections.py
python code/complements/figures_memoire.py
```

Une nouvelle exécution de `essai_final.py` en mode réel ajoute une ligne à `essai_final_protocole.txt` : le passage sur les années de test a été fait une seule fois, le 16 décembre 2026. Le mode de développement (`ESSAI_FINAL_MODE=dev python code/complements/essai_final.py`) travaille sur des prévisions simulées et sur les seules années d'apprentissage ; ses sorties vont dans `data/outputs/results/essai_final_dev/`, hors dépôt.

### Version précédente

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

### Version finale

| Période | Pluie observée (TAMSAT) | État du sol (ERA5-Land) | Prévision GFS | Rôle |
|---|---|---|---|---|
| 1983-2014 | oui | oui | non | Historique : climatologie, cumuls des jours précédents, exploration |
| 2015-2020 | oui | oui | oui | Apprentissage, réglages et choix des seuils |
| 2021-2025 | oui | oui | oui | Test, utilisé une seule fois |

- La cible (jour favorable au semis) suit les critères publiés : 20 mm en 3 jours pour le maïs (Sivakumar, 1988), 25 mm en 5 jours dont 3 jours de pluie pour le riz (Stern et al., 1981), sans période sèche trop longue dans les 30 jours qui suivent. La pluie vient de TAMSAT v3.1.
- Les modèles ne reçoivent que des variables connues le matin du jour J (pluie et état du sol jusqu'à la veille) et la pluie prévue par le run GFS de 00 h UTC de la veille.
- Les réglages et les seuils sont choisis par validation croisée dans le temps sur 2015-2020 seulement. Le protocole a été figé le 16 décembre 2026 à 14 h 07 UTC, avant un passage unique sur 2021-2025.
- Les contrôles de la cible et l'analyse exploratoire s'arrêtent au 31 décembre 2020.

### Version précédente

- La cible (jour favorable au semis) est une règle agroclimatique : cumul de pluie sur 3 jours, humidité du sol et absence de poche sèche dans les 30 jours suivants, avec des seuils propres au maïs et au riz.
- Le cumul de pluie sur 3 jours et l'humidité du sol entrent dans la cible : ils sont exclus des variables explicatives. Le classifieur utilise 9 variables du jour (pluie, températures de l'air et du sol, évapotranspiration, gradient air-sol, degrés-jours, mois, jour de l'année).
- Découpage chronologique : apprentissage sur 1980-2014, test sur 2015-2025.
- Hyperparamètres réglés par validation croisée temporelle (`TimeSeriesSplit`, 5 partitions) sur la période d'apprentissage seule, séparément pour chaque site et chaque culture.
- Classes déséquilibrées (7 à 13 % de jours favorables dans la période de test) : classes pondérées, et évaluation par le F1, la précision, le rappel, le MCC et la PR-AUC plutôt que par l'exactitude.

## Principaux résultats de la version précédente

Les résultats du mémoire final sont dans les fichiers `essai_final_*.csv` de `data/outputs/results/`. Ceux de cette section viennent de la version précédente (notebooks 04 et 08). Classifieur sur la période de test 2015-2025, au seuil de décision de 0,5. Le score F1 combine la précision et le rappel sur une échelle de 0 à 1.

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
- Maidment, R.I. et al. (2017). A new, long-term daily satellite-based rainfall dataset for operational monitoring in Africa (TAMSAT v3.1). https://doi.org/10.1038/sdata.2017.63. Licence Creative Commons (politique de données TAMSAT). Script : `telecharger_tamsat.py`.
- Funk, C. et al. (2015). The climate hazards infrared precipitation with stations (CHIRPS v2.0). https://doi.org/10.1038/sdata.2015.66. Domaine public. Script : `telecharger_chirps.py`.
- Dorigo, W. et al. (2017) ; Gruber, A. et al. (2019). ESA CCI Soil Moisture. https://doi.org/10.1016/j.rse.2017.07.001. Conditions d'utilisation de l'ESA CCI (usage scientifique, pas de redistribution). Script : `telecharger_esacci_sm.py`.
- NCEP (2015). NCEP GFS 0.25 Degree Global Forecast Grids Historical Archive, NSF NCAR GDEX, jeu d084001. https://doi.org/10.5065/D65D8PWK. Licence CC BY 4.0. Script : `telecharger_gfs_gdex.py`.
- dynamical.org (s.d.). NOAA GFS forecast, jeu « noaa-gfs-forecast ». https://dynamical.org. Licence CC BY 4.0. Script : `telecharger_gfs_dynamical.py`.
- Poggio, L. et al. (2021). SoilGrids 2.0. https://doi.org/10.5194/soil-7-217-2021. Licence CC BY 4.0. Script : `telecharger_soilgrids.py`.
- Les données Open-Meteo (ERA5, ERA5-Land, CMIP6) sont sous licence CC BY 4.0. Scripts : notebook 01 et `telecharger_era5_points.py`.
- Iizumi, T. (2019). Global dataset of historical yields v1.2 and v1.3 aligned version. https://doi.org/10.1594/PANGAEA.909132

"""Analyse exploratoire sur les années d'apprentissage, 1983-2020.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le découpage est fait avant toute analyse : seules les lignes datées au plus tard du 31 décembre
2020 sont lues, les années de test 2021-2025 sont écartées dès la lecture. Années : TAMSAT v3.1
1983-2020, CHIRPS 1981-2020, ERA5 et ERA5-Land 1980-2020 ; les comparaisons entre sources portent
sur 1983-2020. Pluie de la cible : TAMSAT v3.1 sur la maille ERA5 de 0,25 degré, jours manquants
remplis par le champ rfe_filled. La cible d'un jour regarde les 30 jours suivants : elle est
inconnue pour les 30 derniers jours de 2020.

Section du mémoire : 3.1, 3.2, Annexes D et F.
Entrées : data/raw/data_era5_complet.csv, data/raw/tamsat_v31/ et data/raw/chirps_v2/
          (telecharger_tamsat.py, telecharger_chirps.py).
Sorties : data/outputs/results/exploratoire_*.csv ; figures 3 à 7 du mémoire
          (data/outputs/figures/fig03_... à fig07_...), titrées ensuite par figures_memoire.py.
Exécution, depuis la racine du dépôt :
    python code/complements/analyse_exploratoire_1983_2020.py
"""

import warnings

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402
from scipy import stats  # noqa: E402

from outils_cible import (  # noqa: E402
    FICHIER_CHIRPS,
    FICHIER_TAMSAT,
    FIGURES,
    RESULTATS,
    ROOT,
    SEC_MM,
    cible_serie,
    condition_serie,
    holm,
    suite_seche_serie,
)

warnings.filterwarnings('ignore')
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_rows', 300)

DERNIERE_ANNEE = 2020  # dernière année lue (apprentissage)
VILLES = ['Bouaké', 'Korhogo']
CULTURES = ['mais', 'riz']
NOM_CULTURE = {'mais': 'maïs', 'riz': 'riz'}
DEBUT_COMMUN = 1983  # première année de TAMSAT
MOIS_ETUDE = list(range(2, 10))  # février à septembre, jours retenus pour les modèles (chapitre 2)
SOUS_PERIODES = {'1983-2001': (1983, 2001), '2002-2020': (2002, 2020)}  # deux moitiés de 19 ans


def ecrire(*args):
    print(' '.join(str(a) for a in args))


# ------------------------------------------------------------------ mise en forme des figures
# Format du mémoire : 14,8 cm de large, textes d'au moins 9 pt, virgule décimale, 300 dpi.
plt.rcParams.update(
    {
        'font.size': 9,
        'axes.titlesize': 9.5,
        'axes.labelsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'savefig.dpi': 300,
        'figure.dpi': 100,
        'axes.spines.top': False,
        'axes.spines.right': False,
    }
)
LARGEUR_FIG = 14.8 / 2.54  # pouces
COULEURS = {'Bouaké': '#E74C3C', 'Korhogo': '#2980B9'}
C_SOURCE = {'TAMSAT': '#1F618D', 'CHIRPS': '#7FB3D5', 'ERA5': '#B9770E'}
C_CULTURE = {'mais': '#D4AC0D', 'riz': '#229954'}
MOIS_NOMS = [
    'Jan',
    'Fév',
    'Mars',
    'Avr',
    'Mai',
    'Juin',
    'Juil',
    'Août',
    'Sept',
    'Oct',
    'Nov',
    'Déc',
]


def fr(x, fmt='.2f'):
    """Nombre avec la virgule décimale."""
    return format(x, fmt).replace('.', ',')


def fmt_p(p):
    return 'p < 0,001' if p < 0.001 else f'p = {fr(p, ".3f")}'


class FormateurVirgule(ScalarFormatter):
    """Graduations avec la virgule décimale."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace('.', ',')


def virgule_decimale(fig):
    for ax in fig.axes:
        for axe in (ax.xaxis, ax.yaxis):
            if type(axe.get_major_formatter()) is ScalarFormatter:
                axe.set_major_formatter(FormateurVirgule())


def enregistrer(fig, nom):
    virgule_decimale(fig)
    fig.tight_layout()
    fig.savefig(FIGURES / nom, bbox_inches='tight')
    plt.close(fig)
    ecrire(f'  figure : {nom}')


# ------------------------------------------------------------------ lecture (test écarté)
def lire_apprentissage(chemin, filtre=None):
    """Lit un CSV par blocs et ne garde que les lignes datées au plus tard de DERNIERE_ANNEE."""
    morceaux = []
    for bloc in pd.read_csv(chemin, parse_dates=['date'], chunksize=50_000):
        bloc = bloc[bloc['date'].dt.year <= DERNIERE_ANNEE]
        if filtre is not None:
            bloc = bloc[filtre(bloc)]
        morceaux.append(bloc)
    return pd.concat(morceaux, ignore_index=True)


era5 = lire_apprentissage(
    ROOT / 'data/raw/data_era5_complet.csv', lambda b: b['ville'].isin(VILLES)
)
tamsat = lire_apprentissage(
    FICHIER_TAMSAT, lambda b: b['ville'].isin(VILLES) & (b['echelle'] == 'maille')
)
chirps = lire_apprentissage(
    FICHIER_CHIRPS, lambda b: b['ville'].isin(VILLES) & (b['echelle'] == 'maille')
)
for nom, d in (('ERA5', era5), ('TAMSAT', tamsat), ('CHIRPS', chirps)):
    assert d['date'].max() <= pd.Timestamp(f'{DERNIERE_ANNEE}-12-31'), nom
    ecrire(f'{nom} : {d["date"].min().date()} -> {d["date"].max().date()}, {len(d)} lignes')

# Séries journalières par site
PLUIE, ETAT = {}, {}
for v in VILLES:
    t = tamsat[tamsat.ville == v].set_index('date').sort_index()
    manquants = int(t['rfe'].isna().sum())
    PLUIE[('TAMSAT', v)] = t['rfe'].fillna(t['rfe_filled']).asfreq('D')
    PLUIE[('CHIRPS', v)] = (
        chirps[chirps.ville == v].set_index('date')['precipitation'].sort_index().asfreq('D')
    )
    e = era5[era5.ville == v].set_index('date').sort_index().asfreq('D')
    PLUIE[('ERA5', v)] = e['precipitation']
    ETAT[v] = e
    ecrire(
        f'{v} : {manquants} jours TAMSAT manquants remplis par rfe_filled ;',
        f'jours ERA5 manquants : {int(e.isna().any(axis=1).sum())}',
    )


def annees(s, a0, a1=DERNIERE_ANNEE):
    return s[(s.index.year >= a0) & (s.index.year <= a1)]


def tendance(x, y):
    """Pente de la régression linéaire, p de la régression, p de Mann-Kendall, autocorrélation des écarts."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = stats.linregress(x, y)
    p_mk = stats.kendalltau(x, y)[1]  # Mann-Kendall : tau de Kendall entre la série et le temps
    residus = y - (r.intercept + r.slope * x)
    ac1 = np.corrcoef(residus[:-1], residus[1:])[0, 1]
    return {
        'pente': r.slope,
        'p_regression': r.pvalue,
        'p_mann_kendall': p_mk,
        'autocorrelation_ecarts': ac1,
        'variation_sur_periode': r.slope * (x[-1] - x[0]),
    }


# ================================================================== 1. Tendances annuelles
ecrire('\n=== 1. Tendances annuelles ===')
lignes, annuel = [], {}
for v in VILLES:
    for src, a0 in (('TAMSAT', 1983), ('CHIRPS', 1983), ('ERA5', 1983), ('ERA5', 1980)):
        s = annees(PLUIE[(src, v)], a0)
        cumul = s.groupby(s.index.year).sum()
        annuel[(src, v, a0)] = cumul
        jours = (s >= SEC_MM).groupby(s.index.year).sum()
        t = tendance(cumul.index, cumul.values)
        lignes.append(
            {
                'ville': v,
                'indicateur': 'pluie annuelle (mm)',
                'source': src,
                'periode': f'{a0}-{DERNIERE_ANNEE}',
                'moyenne': cumul.mean(),
                'ecart_type': cumul.std(),
                'min': cumul.min(),
                'annee_min': cumul.idxmin(),
                'max': cumul.max(),
                'annee_max': cumul.idxmax(),
                **t,
            }
        )
        tj = tendance(jours.index, jours.values)
        lignes.append(
            {
                'ville': v,
                'indicateur': 'jours de pluie >= 1 mm par an',
                'source': src,
                'periode': f'{a0}-{DERNIERE_ANNEE}',
                'moyenne': jours.mean(),
                'ecart_type': jours.std(),
                'min': jours.min(),
                'annee_min': jours.idxmin(),
                'max': jours.max(),
                'annee_max': jours.idxmax(),
                **tj,
            }
        )
    e = ETAT[v]
    for a0 in (1980, 1983):
        ee = annees(e, a0)
        g = ee.groupby(ee.index.year)
        for col, nom, f in (
            ('temperature_2m', 'température moyenne annuelle (°C)', 'mean'),
            ('temperature_max', 'température maximale moyenne (°C)', 'mean'),
            ('et0_fao_evapotranspiration', 'ETP annuelle (mm)', 'sum'),
            ('soil_moisture_0_to_7cm', 'humidité du sol moyenne (m3/m3)', 'mean'),
        ):
            serie = getattr(g[col], f)()
            t = tendance(serie.index, serie.values)
            lignes.append(
                {
                    'ville': v,
                    'indicateur': nom,
                    'source': 'ERA5-Land',
                    'periode': f'{a0}-{DERNIERE_ANNEE}',
                    'moyenne': serie.mean(),
                    'ecart_type': serie.std(),
                    'min': serie.min(),
                    'annee_min': serie.idxmin(),
                    'max': serie.max(),
                    'annee_max': serie.idxmax(),
                    **t,
                }
            )
tab_tend = pd.DataFrame(lignes)
# Correction de Bonferroni pour les deux tests faits sur la même série (régression et Mann-Kendall)
tab_tend['p_max_bonferroni'] = np.minimum(
    1, 2 * tab_tend[['p_regression', 'p_mann_kendall']].max(axis=1)
)
tab_tend['variation_pct_moyenne'] = 100 * tab_tend['variation_sur_periode'] / tab_tend['moyenne']
tab_tend.to_csv(
    RESULTATS / 'exploratoire_t1_tendances_annuelles.csv', index=False, float_format='%.5g'
)
ecrire(
    tab_tend[
        [
            'ville',
            'indicateur',
            'source',
            'periode',
            'moyenne',
            'min',
            'annee_min',
            'max',
            'annee_max',
            'pente',
            'p_regression',
            'p_mann_kendall',
            'autocorrelation_ecarts',
            'variation_sur_periode',
            'variation_pct_moyenne',
        ]
    ]
    .round(4)
    .to_string()
)

# Accord d'une année à l'autre entre les sources (corrélation des cumuls annuels, 1983-2020)
acc = []
for v in VILLES:
    a, c, b = annuel[('TAMSAT', v, 1983)], annuel[('CHIRPS', v, 1983)], annuel[('ERA5', v, 1983)]
    acc.append(
        {
            'ville': v,
            'r_TAMSAT_ERA5': a.corr(b),
            'r_TAMSAT_CHIRPS': a.corr(c),
            'r_CHIRPS_ERA5': c.corr(b),
        }
    )
acc = pd.DataFrame(acc)
acc.to_csv(
    RESULTATS / 'exploratoire_t1b_accord_annuel_sources.csv', index=False, float_format='%.3f'
)
ecrire(acc.round(3).to_string())

# ================================================================== 2. Répartition mensuelle
ecrire('\n=== 2. Répartition mensuelle de la pluie et jours de pluie (1983-2020) ===')
lignes = []
for v in VILLES:
    for src in ('TAMSAT', 'CHIRPS', 'ERA5'):
        s = annees(PLUIE[(src, v)], DEBUT_COMMUN)
        df = pd.DataFrame({'p': s, 'an': s.index.year, 'mois': s.index.month})
        cumul = df.groupby(['an', 'mois'])['p'].sum().groupby('mois').mean()
        jours = (df['p'] >= SEC_MM).groupby([df['an'], df['mois']]).sum().groupby('mois').mean()
        for m in range(1, 13):
            lignes.append(
                {
                    'ville': v,
                    'source': src,
                    'mois': m,
                    'pluie_mm': cumul[m],
                    'jours_pluie': jours[m],
                    'pluie_par_jour_de_pluie': cumul[m] / jours[m],
                }
            )
tab_mois = pd.DataFrame(lignes)
tab_mois.to_csv(
    RESULTATS / 'exploratoire_t2_pluie_mensuelle_sources.csv', index=False, float_format='%.2f'
)
ecrire(
    tab_mois.pivot_table(
        index=['ville', 'mois'], columns='source', values=['pluie_mm', 'jours_pluie']
    )
    .round(1)
    .to_string()
)
resume_annuel = tab_mois.groupby(['ville', 'source'])[['pluie_mm', 'jours_pluie']].sum()
resume_annuel.to_csv(RESULTATS / 'exploratoire_t2b_total_annuel_sources.csv', float_format='%.1f')
ecrire(resume_annuel.round(1).to_string())

# Pluie par quinzaine (petite saison sèche du Centre) : moyenne 1983-2020
lignes = []
for v in VILLES:
    for src in ('TAMSAT', 'CHIRPS', 'ERA5'):
        s = annees(PLUIE[(src, v)], DEBUT_COMMUN)
        q = (s.index.month - 1) * 2 + (s.index.day > 15)  # 0..23
        df = pd.DataFrame({'p': s.values, 'an': s.index.year, 'q': q})
        moy = df.groupby(['an', 'q'])['p'].sum().groupby('q').mean()
        jours = (df['p'] >= SEC_MM).groupby([df['an'], df['q']]).sum().groupby('q').mean()
        for k in range(24):
            lignes.append(
                {
                    'ville': v,
                    'source': src,
                    'quinzaine': k + 1,
                    'mois': k // 2 + 1,
                    'moitie': 1 + k % 2,
                    'pluie_mm': moy[k],
                    'jours_pluie': jours[k],
                }
            )
tab_q = pd.DataFrame(lignes)
tab_q.to_csv(
    RESULTATS / 'exploratoire_t2c_pluie_quinzaine_sources.csv', index=False, float_format='%.2f'
)
ecrire(
    tab_q[tab_q.ville == 'Bouaké']
    .pivot_table(index='quinzaine', columns='source', values='pluie_mm')
    .round(1)
    .to_string()
)

# Comparaison de deux moitiés de la période d'apprentissage, mois par mois (TAMSAT) :
# Mann-Whitney et correction de Holm (remplace la comparaison 1980-2009 / 2010-2025)
lignes = []
for v in VILLES:
    s = annees(PLUIE[('TAMSAT', v)], DEBUT_COMMUN)
    mens = s.groupby([s.index.year, s.index.month]).sum().unstack()
    a, b = [mens.loc[x0:x1] for x0, x1 in SOUS_PERIODES.values()]
    ps = []
    for m in range(1, 13):
        p = stats.mannwhitneyu(a[m], b[m], alternative='two-sided').pvalue
        ps.append(p)
        lignes.append(
            {
                'ville': v,
                'mois': m,
                'moy_1983_2001': a[m].mean(),
                'moy_2002_2020': b[m].mean(),
                'variation_pct': 100 * (b[m].mean() - a[m].mean()) / a[m].mean()
                if a[m].mean() > 0
                else np.nan,
                'p_mann_whitney': p,
            }
        )
    adj = holm(ps)
    for k in range(12):
        lignes[-12 + k]['p_holm'] = adj[k]
tab_sp = pd.DataFrame(lignes)
tab_sp.to_csv(
    RESULTATS / 'exploratoire_t2d_sous_periodes_mensuelles_tamsat.csv',
    index=False,
    float_format='%.4g',
)
ecrire(tab_sp.round(4).to_string())
for v in VILLES:
    a0 = annuel[('TAMSAT', v, 1983)]
    x1 = a0.loc[1983:2001]
    x2 = a0.loc[2002:2020]
    ecrire(
        f'{v} TAMSAT annuel 1983-2001 {x1.mean():.0f} mm, 2002-2020 {x2.mean():.0f} mm, '
        f'Mann-Whitney p={stats.mannwhitneyu(x1, x2).pvalue:.3f}'
    )

# Figure 3 : pluie mensuelle (haut) et jours de pluie (bas) par source
fig, axes = plt.subplots(2, 2, figsize=(LARGEUR_FIG, 5.0), sharex=True, sharey='row')
x = np.arange(1, 13)
w = 0.27
for j, v in enumerate(VILLES):
    for i, (col, lab) in enumerate(
        (('pluie_mm', 'Pluie (mm/mois)'), ('jours_pluie', 'Jours de pluie\n(≥ 1 mm) par mois'))
    ):
        ax = axes[i, j]
        for k, src in enumerate(('TAMSAT', 'CHIRPS', 'ERA5')):
            y = tab_mois[(tab_mois.ville == v) & (tab_mois.source == src)].set_index('mois')[col]
            ax.bar(x + (k - 1) * w, y.reindex(x).values, width=w, color=C_SOURCE[src], label=src)
        if i == 0:
            ax.set_title(v, fontweight='bold', loc='left')
        if j == 0:
            ax.set_ylabel(lab)
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] if m != 'Mars' else 'M' for m in MOIS_NOMS])
h, lab = axes[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.96))
enregistrer(fig, 'fig03_pluie_mensuelle_sources.png')

# ================================================================== 3. Cible TAMSAT
ecrire('\n=== 3. Jours favorables (cible TAMSAT) et risque de suite sèche ===')
CIBLE, COND, SUITE = {}, {}, {}
for v in VILLES:
    for src in ('TAMSAT', 'ERA5', 'CHIRPS'):
        s = annees(PLUIE[(src, v)], DEBUT_COMMUN)
        SUITE[(src, v)] = suite_seche_serie(s)
        # la suite sèche n'est connue que si les 30 jours suivants sont lus (jusqu'au 1er déc. 2020)
        SUITE[(src, v)][SUITE[(src, v)].index > pd.Timestamp(f'{DERNIERE_ANNEE}-12-01')] = np.nan
        for c in CULTURES:
            CIBLE[(src, v, c)] = cible_serie(s, c)
            COND[(src, v, c)] = condition_serie(s, c)

lignes = []
for (src, v, c), y in CIBLE.items():
    for m in range(1, 13):
        z = y[y.index.month == m].dropna()
        lignes.append(
            {
                'source': src,
                'ville': v,
                'culture': c,
                'mois': m,
                'jours': len(z),
                'part_favorable_pct': 100 * z.mean(),
            }
        )
    z = y.dropna()
    lignes.append(
        {
            'source': src,
            'ville': v,
            'culture': c,
            'mois': 'année',
            'jours': len(z),
            'part_favorable_pct': 100 * z.mean(),
        }
    )
    z = y[y.index.month.isin(MOIS_ETUDE)].dropna()
    lignes.append(
        {
            'source': src,
            'ville': v,
            'culture': c,
            'mois': 'février-septembre',
            'jours': len(z),
            'part_favorable_pct': 100 * z.mean(),
        }
    )
    z = y[(y.index.year >= 2015) & y.index.month.isin(MOIS_ETUDE)].dropna()
    lignes.append(
        {
            'source': src,
            'ville': v,
            'culture': c,
            'mois': 'février-septembre 2015-2020',
            'jours': len(z),
            'part_favorable_pct': 100 * z.mean(),
        }
    )
tab_fav = pd.DataFrame(lignes)
tab_fav.to_csv(
    RESULTATS / 'exploratoire_t3_part_favorable_mois.csv', index=False, float_format='%.2f'
)
ecrire(
    tab_fav[tab_fav.source == 'TAMSAT']
    .pivot_table(
        index='mois', columns=['ville', 'culture'], values='part_favorable_pct', aggfunc='first'
    )
    .round(1)
    .to_string()
)
ecrire(
    tab_fav[tab_fav.mois.isin(['année', 'février-septembre', 'février-septembre 2015-2020'])]
    .pivot_table(
        index=['ville', 'culture', 'mois'],
        columns='source',
        values='part_favorable_pct',
        aggfunc='first',
    )
    .round(1)
    .to_string()
)

# Nombre d'années avec au moins un jour favorable dans chaque mois (TAMSAT)
lignes = []
for v in VILLES:
    for c in CULTURES:
        y = CIBLE[('TAMSAT', v, c)].dropna()
        g = y.groupby([y.index.year, y.index.month]).max().unstack()
        for m in range(1, 13):
            lignes.append(
                {
                    'ville': v,
                    'culture': c,
                    'mois': m,
                    'annees_avec_jour_favorable_pct': 100 * g[m].mean(),
                }
            )
pd.DataFrame(lignes).to_csv(
    RESULTATS / 'exploratoire_t3b_annees_avec_jour_favorable.csv', index=False, float_format='%.1f'
)

# Risque de suite sèche après une pluie de semis, par quinzaine : parmi les jours où la condition
# de pluie de la culture est remplie, part suivie d'une suite sèche trop longue dans les 30 jours
# (maïs : plus de 7 jours secs ; riz : 7 jours secs ou plus) ; part non calculée sous 20 cas
lignes = []
for (src, v, c), cond in COND.items():
    suite = SUITE[(src, v)]
    d = pd.DataFrame({'cond': cond, 'suite': suite}).dropna()
    d = d[d['cond'] == 1]
    trop_long = d['suite'] > 7 if c == 'mais' else d['suite'] >= 7
    q = (d.index.month - 1) * 2 + (d.index.day > 15)
    for k in range(24):
        sel = q == k
        lignes.append(
            {
                'source': src,
                'ville': v,
                'culture': c,
                'quinzaine': k + 1,
                'mois': k // 2 + 1,
                'moitie': 1 + k % 2,
                'jours_pluie_de_semis': int(sel.sum()),
                'risque_suite_seche_pct': 100 * trop_long[sel].mean()
                if sel.sum() >= 20
                else np.nan,
            }
        )
tab_risque = pd.DataFrame(lignes)
tab_risque.to_csv(
    RESULTATS / 'exploratoire_t3c_risque_suite_seche_quinzaine.csv',
    index=False,
    float_format='%.1f',
)
ecrire(
    tab_risque.pivot_table(
        index='quinzaine', columns=['ville', 'culture', 'source'], values='risque_suite_seche_pct'
    )
    .round(0)
    .to_string()
)

# Plus longue suite sèche moyenne dans les 30 jours (tous les jours, sans condition de pluie)
lignes = []
for (src, v), suite in SUITE.items():
    q = (suite.index.month - 1) * 2 + (suite.index.day > 15)
    d = pd.DataFrame({'suite': suite.values, 'q': q}).dropna()
    for k, g in d.groupby('q'):
        lignes.append(
            {
                'source': src,
                'ville': v,
                'quinzaine': k + 1,
                'suite_seche_moyenne_j': g['suite'].mean(),
                'part_plus_de_7j_pct': 100 * (g['suite'] > 7).mean(),
            }
        )
pd.DataFrame(lignes).to_csv(
    RESULTATS / 'exploratoire_t3d_suite_seche_tous_jours.csv', index=False, float_format='%.1f'
)

# Figure 4 : part des jours favorables par mois (TAMSAT), par site et culture
fig, axes = plt.subplots(2, 1, figsize=(LARGEUR_FIG, 4.4), sharex=True, sharey=True)
x = np.arange(1, 13)
for ax, v in zip(axes, VILLES):
    for k, c in enumerate(CULTURES):
        y = tab_fav[
            (tab_fav.source == 'TAMSAT')
            & (tab_fav.ville == v)
            & (tab_fav.culture == c)
            & tab_fav.mois.isin(range(1, 13))
        ].set_index('mois')['part_favorable_pct']
        ax.bar(
            x + (k - 0.5) * 0.38,
            y.reindex(x).values.astype(float),
            width=0.38,
            color=C_CULTURE[c],
            label=f'{NOM_CULTURE[c].capitalize()}',
        )
    ax.set_title(v, fontweight='bold', loc='left')
    ax.set_ylabel('Jours favorables (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(MOIS_NOMS)
axes[0].legend(loc='upper left', frameon=False)
enregistrer(fig, 'fig04_part_favorable_mois.png')

# Figure 5 : risque de suite sèche après une pluie de semis, par quinzaine (TAMSAT et ERA5)
fig, axes = plt.subplots(2, 1, figsize=(LARGEUR_FIG, 4.8), sharex=True, sharey=True)
xq = np.arange(1, 25)
for ax, v in zip(axes, VILLES):
    for src, c, style in (
        ('TAMSAT', 'mais', dict(color=C_CULTURE['mais'], lw=1.6, marker='o', ms=3)),
        ('TAMSAT', 'riz', dict(color=C_CULTURE['riz'], lw=1.6, marker='s', ms=3)),
        ('ERA5', 'mais', dict(color=C_SOURCE['ERA5'], lw=1.1, ls='--', marker='^', ms=3)),
    ):
        y = tab_risque[
            (tab_risque.source == src) & (tab_risque.ville == v) & (tab_risque.culture == c)
        ]
        y = y.set_index('quinzaine')['risque_suite_seche_pct'].reindex(xq)
        ax.plot(xq, y.values, label=f'{src}, {NOM_CULTURE[c]}', **style)
    ax.set_title(v, fontweight='bold', loc='left')
    ax.set_ylabel('Risque (%)')
    ax.set_ylim(0, 100)
    ax.set_xticks(np.arange(1, 25, 2))
    ax.set_xticklabels(MOIS_NOMS)
    ax.grid(axis='y', color='#DDDDDD', lw=0.6)
axes[0].legend(loc='upper center', frameon=False, ncol=3, fontsize=8)
axes[-1].set_xlabel('Quinzaine (première quinzaine de chaque mois sous son nom)')
enregistrer(fig, 'fig05_risque_suite_seche.png')

# Onset : premier jour favorable au maïs de l'année (recherche dès le 1er janvier), TAMSAT
lignes = []
for v in VILLES:
    y = CIBLE[('TAMSAT', v, 'mais')]
    for an in range(DEBUT_COMMUN, DERNIERE_ANNEE + 1):
        z = y[(y.index.year == an) & (y == 1)]
        lignes.append(
            {'ville': v, 'annee': an, 'jour_debut': z.index[0].dayofyear if len(z) else np.nan}
        )
deb = pd.DataFrame(lignes)
deb.to_csv(RESULTATS / 'exploratoire_t3e_debut_saison_tamsat.csv', index=False)
lignes = []
for v in VILLES:
    d = deb[deb.ville == v].dropna()
    a = d[d.annee <= 2001]['jour_debut']
    b = d[d.annee >= 2002]['jour_debut']
    t = tendance(d['annee'], d['jour_debut'])
    lignes.append(
        {
            'ville': v,
            'moy_1983_2001': a.mean(),
            'moy_2002_2020': b.mean(),
            'ecart_j': b.mean() - a.mean(),
            'ecart_type': d['jour_debut'].std(),
            'p_mann_whitney': stats.mannwhitneyu(a, b).pvalue,
            'pente_j_par_an': t['pente'],
            'p_mann_kendall': t['p_mann_kendall'],
            'mediane': d['jour_debut'].median(),
        }
    )
tab_deb = pd.DataFrame(lignes)
tab_deb.to_csv(
    RESULTATS / 'exploratoire_t3f_debut_saison_resume.csv', index=False, float_format='%.4g'
)
ecrire(tab_deb.round(3).to_string())

# ================================================================== 4. Humidité du sol et variables
ecrire('\n=== 4. Humidité du sol et variables connues la veille ===')


def variables_veille(v):
    """Variables du jour J connues le soir de J-1 (pluie TAMSAT, état ERA5-Land), comme dans l'essai final."""
    p = annees(PLUIE[('TAMSAT', v)], DEBUT_COMMUN)
    e = ETAT[v].reindex(p.index)
    pl = p.shift(1)
    f = pd.DataFrame(index=p.index)
    f['pluie_j1'] = pl
    f['pluie_2j'] = pl.rolling(2).sum()
    f['pluie_4j'] = pl.rolling(4).sum()
    f['pluie_7j'] = pl.rolling(7).sum()
    f['pluie_30j'] = pl.rolling(30).sum()
    f['jours_pluie_30j'] = (pl >= SEC_MM).astype(float).where(pl.notna()).rolling(30).sum()
    jours, k = [], 99
    for x_ in pl.to_numpy():
        if np.isnan(x_):
            jours.append(np.nan)
            continue
        k = 0 if x_ >= SEC_MM else min(k + 1, 99)
        jours.append(k)
    f['jours_depuis_pluie'] = jours
    sm = e['soil_moisture_0_to_7cm'].shift(1)
    f['humidite_j1'] = sm
    f['humidite_10j'] = sm.rolling(10).mean()
    f['humidite_var3j'] = sm - sm.shift(3)
    f['t_air_j1'] = e['temperature_2m'].shift(1)
    f['t_max_j1'] = e['temperature_max'].shift(1)
    f['t_min_j1'] = e['temperature_min'].shift(1)
    f['t_sol_j1'] = e['soil_temperature_0_to_7cm'].shift(1)
    f['gradient_j1'] = f['t_air_j1'] - f['t_sol_j1']
    f['etp_j1'] = e['et0_fao_evapotranspiration'].shift(1)
    f['etp_7j'] = f['etp_j1'].rolling(7).sum()
    return f


NOMS_VAR = {
    'pluie_j1': 'Pluie de la veille',
    'pluie_2j': 'Pluie des 2 derniers jours',
    'pluie_4j': 'Pluie des 4 derniers jours',
    'pluie_7j': 'Pluie des 7 derniers jours',
    'pluie_30j': 'Pluie des 30 derniers jours',
    'jours_pluie_30j': 'Jours de pluie sur 30 jours',
    'jours_depuis_pluie': 'Jours depuis la dernière pluie',
    'humidite_j1': 'Humidité du sol la veille',
    'humidite_10j': 'Humidité moyenne sur 10 jours',
    'humidite_var3j': "Variation de l'humidité sur 3 jours",
    't_air_j1': "Température de l'air",
    't_max_j1': 'Température maximale',
    't_min_j1': 'Température minimale',
    't_sol_j1': 'Température du sol',
    'gradient_j1': 'Écart air - sol',
    'etp_j1': 'ETP de la veille',
    'etp_7j': 'ETP des 7 derniers jours',
}

VAR = {v: variables_veille(v) for v in VILLES}
lignes, mat_corr = [], {}
for v in VILLES:
    f = VAR[v]
    for c in CULTURES:
        d = f.assign(cible=CIBLE[('TAMSAT', v, c)])
        d = d[d.index.month.isin(MOIS_ETUDE)].dropna()
        for col in NOMS_VAR:
            rs = stats.spearmanr(d[col], d['cible'])[0]
            rp = stats.pearsonr(d[col], d['cible'])[0]
            lignes.append(
                {
                    'ville': v,
                    'culture': c,
                    'variable': col,
                    'libelle': NOMS_VAR[col],
                    'spearman': rs,
                    'pearson_point_bisériale': rp,
                    'moyenne_si_favorable': d.loc[d.cible == 1, col].mean(),
                    'moyenne_si_non_favorable': d.loc[d.cible == 0, col].mean(),
                    'jours': len(d),
                }
            )
    d = f[f.index.month.isin(MOIS_ETUDE)].dropna()
    mat_corr[v] = d[list(NOMS_VAR)].corr(method='spearman')
    mat_corr[v].to_csv(
        RESULTATS / f'exploratoire_t4b_correlations_entre_variables_{v.replace("é", "e")}.csv',
        float_format='%.3f',
    )
tab_corr = pd.DataFrame(lignes)
tab_corr.to_csv(
    RESULTATS / 'exploratoire_t4_correlations_variables_cible.csv', index=False, float_format='%.4f'
)
ecrire(
    tab_corr.pivot_table(index='variable', columns=['ville', 'culture'], values='spearman')
    .round(3)
    .to_string()
)
ecrire(
    tab_corr.pivot_table(
        index='variable', columns=['ville', 'culture'], values='pearson_point_bisériale'
    )
    .round(3)
    .to_string()
)
ecrire(
    tab_corr[
        tab_corr.variable.isin(['humidite_j1', 'pluie_30j', 't_sol_j1', 'jours_depuis_pluie'])
    ][['ville', 'culture', 'variable', 'moyenne_si_favorable', 'moyenne_si_non_favorable']]
    .round(3)
    .to_string()
)
for v in VILLES:
    ecrire(f'--- corrélations de Spearman entre variables, {v} (février-septembre)')
    ecrire(
        mat_corr[v]
        .loc[
            ['humidite_j1', 't_sol_j1', 'pluie_30j', 'pluie_j1', 'etp_j1'],
            [
                'humidite_j1',
                'humidite_10j',
                't_sol_j1',
                't_air_j1',
                't_max_j1',
                'pluie_7j',
                'pluie_30j',
                'etp_j1',
                'jours_depuis_pluie',
            ],
        ]
        .round(2)
        .to_string()
    )

# Humidité du sol : cycle mensuel (1983-2020) et lien avec la pluie passée
lignes = []
for v in VILLES:
    e = annees(ETAT[v], DEBUT_COMMUN)['soil_moisture_0_to_7cm']
    p = annees(PLUIE[('TAMSAT', v)], DEBUT_COMMUN)
    g = e.groupby(e.index.month)
    for m in range(1, 13):
        lignes.append(
            {
                'ville': v,
                'mois': m,
                'humidite_moyenne': g.mean()[m],
                'humidite_mediane': g.median()[m],
                'humidite_p10': g.quantile(0.1)[m],
                'humidite_p90': g.quantile(0.9)[m],
            }
        )
    sm = e
    for n in (1, 3, 7, 30):
        cum = p.rolling(n).sum()
        dd = pd.concat([cum, sm], axis=1).dropna()
        ecrire(
            f'{v} : Spearman humidité du jour / pluie TAMSAT sur {n} j : '
            f'{stats.spearmanr(dd.iloc[:, 0], dd.iloc[:, 1])[0]:.3f} ; Pearson {dd.corr().iloc[0, 1]:.3f}'
        )
    ecrire(f"{v} : autocorrélation de l'humidité d'un jour au suivant : {sm.autocorr(1):.3f}")
tab_hum = pd.DataFrame(lignes)
tab_hum.to_csv(
    RESULTATS / 'exploratoire_t4c_humidite_mensuelle.csv', index=False, float_format='%.4f'
)
ecrire(tab_hum.round(3).to_string())

# Humidité de la veille selon la cible, par mois de février à septembre (médianes)
lignes = []
for v in VILLES:
    for c in CULTURES:
        d = VAR[v][['humidite_j1']].assign(cible=CIBLE[('TAMSAT', v, c)]).dropna()
        d = d[d.index.month.isin(MOIS_ETUDE)]
        for m, g in d.groupby(d.index.month):
            lignes.append(
                {
                    'ville': v,
                    'culture': c,
                    'mois': m,
                    'mediane_favorable': g.loc[g.cible == 1, 'humidite_j1'].median(),
                    'mediane_non_favorable': g.loc[g.cible == 0, 'humidite_j1'].median(),
                    'jours_favorables': int((g.cible == 1).sum()),
                }
            )
        h1 = d.loc[d.cible == 1, 'humidite_j1']
        h0 = d.loc[d.cible == 0, 'humidite_j1']
        # Aire sous la courbe ROC de l'humidité seule (équivalente au test de Mann-Whitney)
        u = stats.mannwhitneyu(h1, h0)
        ecrire(
            f'{v} {c} : humidité veille médiane favorable {h1.median():.3f}, non favorable {h0.median():.3f}, '
            f'AUC {u.statistic / (len(h1) * len(h0)):.3f}, p={u.pvalue:.2g}, n1={len(h1)}'
        )
pd.DataFrame(lignes).to_csv(
    RESULTATS / 'exploratoire_t4d_humidite_selon_cible_mois.csv', index=False, float_format='%.4f'
)

# AUC de chaque variable seule (février-septembre) : capacité à séparer jours favorables et non favorables
lignes = []
for v in VILLES:
    for c in CULTURES:
        d = VAR[v].assign(cible=CIBLE[('TAMSAT', v, c)])
        d = d[d.index.month.isin(MOIS_ETUDE)].dropna()
        for col in NOMS_VAR:
            u = stats.mannwhitneyu(d.loc[d.cible == 1, col], d.loc[d.cible == 0, col]).statistic
            auc = u / ((d.cible == 1).sum() * (d.cible == 0).sum())
            lignes.append({'ville': v, 'culture': c, 'variable': col, 'auc': auc})
tab_auc = pd.DataFrame(lignes)
tab_auc.to_csv(
    RESULTATS / 'exploratoire_t4e_auc_variable_seule.csv', index=False, float_format='%.3f'
)
ecrire(
    tab_auc.pivot_table(index='variable', columns=['ville', 'culture'], values='auc')
    .round(3)
    .to_string()
)

# Figure 6 : humidité du sol la veille, jours favorables et non favorables, par mois (médianes)
th = pd.read_csv(RESULTATS / 'exploratoire_t4d_humidite_selon_cible_mois.csv')
fig, axes = plt.subplots(2, 1, figsize=(LARGEUR_FIG, 4.6), sharex=True, sharey=True)
xm = np.array(MOIS_ETUDE)
for ax, v in zip(axes, VILLES):
    hm = tab_hum[tab_hum.ville == v].set_index('mois')
    ax.fill_between(
        np.arange(1, 13),
        hm['humidite_p10'],
        hm['humidite_p90'],
        color='#D5D8DC',
        alpha=0.6,
        label='Tous les jours : 10e à 90e centile',
    )
    ax.plot(
        np.arange(1, 13),
        hm['humidite_mediane'],
        color='#566573',
        lw=1.2,
        label='Tous les jours : médiane',
    )
    for c, mk in (('mais', 'o'), ('riz', 's')):
        g = th[(th.ville == v) & (th.culture == c)].set_index('mois').reindex(xm)
        g = g.where(g['jours_favorables'] >= 10)
        ax.plot(
            xm,
            g['mediane_favorable'],
            color=C_CULTURE[c],
            marker=mk,
            ms=3.5,
            lw=1.4,
            label=f"Veille d'un jour favorable au {NOM_CULTURE[c]} (médiane)",
        )
    ax.set_title(v, fontweight='bold', loc='left')
    ax.set_ylabel('Humidité du sol\n0-7 cm (m³/m³)')
    ax.set_xticks(np.arange(1, 13))
    ax.set_xticklabels(MOIS_NOMS)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(
    h, lab, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=8
)
enregistrer(fig, 'fig06_humidite_sol_cible.png')

# Figure 7 : corrélation de Spearman de chaque variable connue la veille avec la cible
ordre = list(NOMS_VAR)
piv = tab_corr.pivot_table(
    index='variable', columns=['ville', 'culture'], values='spearman'
).reindex(ordre)
fig, ax = plt.subplots(figsize=(LARGEUR_FIG, 5.6))
vmax = np.nanmax(np.abs(piv.values))
im = ax.imshow(piv.values, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        val = piv.values[i, j]
        ax.text(
            j,
            i,
            fr(val, '.2f'),
            ha='center',
            va='center',
            fontsize=8.5,
            color='white' if abs(val) > 0.6 * vmax else 'black',
        )
ax.set_xticks(range(piv.shape[1]))
ax.set_xticklabels([f'{v}\n{NOM_CULTURE[c]}' for v, c in piv.columns])
ax.set_yticks(range(piv.shape[0]))
ax.set_yticklabels([NOMS_VAR[k] for k in piv.index])
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label('Corrélation de Spearman')
cb.ax.yaxis.set_major_formatter(FormateurVirgule())
enregistrer(fig, 'fig07_correlations_cible.png')

print('Terminé.')

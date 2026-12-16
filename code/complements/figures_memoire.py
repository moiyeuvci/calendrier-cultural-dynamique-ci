"""Figures 1 à 15 du mémoire.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Le script trace les figures à partir des tableaux déjà produits (essai final, analyse exploratoire,
APLR) ou relit les données d'apprentissage 1983-2020 avec les mêmes fonctions. Aucune donnée
2021-2025 n'est lue en dehors des scores de l'essai final. Les figures 3 à 7
(analyse_exploratoire_1983_2020.py) et 15 (figure_projections.py) sont reprises telles quelles.
Chaque image reçoit en haut un titre court (dictionnaire TITRES). Format : 16 cm de large, 300 dpi,
libellés en français, virgule décimale, mêmes couleurs dans tout le mémoire.

Section du mémoire : chapitres 3 et 4, Annexe E (Figures 1 à 15).
Entrées : data/raw/data_era5_complet.csv, data/raw/tamsat_v31/ (telecharger_tamsat.py) ;
          data/outputs/results/essai_final_*.csv (essai_final.py), exploratoire_*.csv
          (analyse_exploratoire_1983_2020.py), formes_aplr.csv et importances_aplr.csv
          (formes_aplr.py) ; fonctions de la cible lues dans essai_final.py ;
          figures 3 à 7 et 15 déjà tracées dans data/outputs/figures/.
Sorties : data/outputs/figures/fig01_*.png à fig15_*.png.
Exécution, depuis la racine du dépôt, après les scripts cités ci-dessus :
    python code/complements/figures_memoire.py
"""

import ast
import warnings
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import stats  # noqa: E402

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/outputs/figures'
RES = ROOT / 'data/outputs/results'
FICHIER_TAMSAT = ROOT / 'data/raw/tamsat_v31/tamsat_v31_journalier.csv'
ESSAI = ROOT / 'code/complements/essai_final.py'
FIN_APP = pd.Timestamp('2020-12-31')

LARGEUR = 6.3  # pouces, soit 16 cm
plt.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.titlesize': 10,
        'axes.labelsize': 9.5,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'savefig.dpi': 300,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#444444',
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'legend.frameon': False,
    }
)

# Palette commune du mémoire
C_SOURCE = {'TAMSAT': '#1F618D', 'CHIRPS': '#7FB3D5', 'ERA5': '#B9770E'}
C_CULTURE = {'mais': '#D4AC0D', 'riz': '#229954'}
C_CULTURE_TRAIT = {'mais': '#B7950B', 'riz': '#1E8449'}  # un peu plus foncé pour les traits fins
STYLE_VILLE = {
    'Bouaké': dict(color='#222222', marker='o', ls='-'),
    'Korhogo': dict(color='#8C8C8C', marker='s', ls='--'),
}
C_FAMILLE = {'clim': '#BDBDBD', 'regle': '#E67E22', 'foret': '#2E86C1', 'aplr': '#6C3483'}
GRIS = '#555555'
MOIS = [
    'janv.',
    'févr.',
    'mars',
    'avr.',
    'mai',
    'juin',
    'juil.',
    'août',
    'sept.',
    'oct.',
    'nov.',
    'déc.',
]


def fr(x, fmt='.2f'):
    return format(x, fmt).replace('.', ',').replace('-', '−')


VIRG = FuncFormatter(lambda x, pos: (f'{x:g}').replace('.', ',').replace('-', '−'))


def virgules(fig):
    for ax in fig.axes:
        for a in (ax.xaxis, ax.yaxis):
            if type(a.get_major_formatter()) is matplotlib.ticker.ScalarFormatter:
                a.set_major_formatter(VIRG)


TITRES = {
    'fig01': "Pluie annuelle : fortes variations d'une année à l'autre",
    'fig02': 'Température annuelle : environ +0,2 °C par décennie',
    'fig03': 'Pluie par mois selon TAMSAT, CHIRPS et ERA5',
    'fig04': 'Jours favorables au semis, mois par mois',
    'fig05': 'Risque de période sèche après une pluie de semis',
    'fig06': 'Humidité du sol la veille des jours favorables',
    'fig07': 'Variables de la veille liées aux jours favorables',
    'fig08': 'Score F1 des sept approches, test 2021-2025',
    'fig09': 'Seul écart prouvé : face à la climatologie',
    'fig10': 'La prévision GFS exagère les fortes pluies',
    'fig11': "Maïs : effet des quatre variables principales de l'APLR",
    'fig12': "Riz pluvial : effet de quatre variables de l'APLR",
    'fig13': "Maïs à Bouaké, 2018 : réserve d'eau et cibles",
    'fig14': "Variables qui pèsent le plus dans l'APLR",
    'fig15': 'Climat 2026-2030 proche du climat passé',
}


def ajouter_titre(chemin):
    """Ajoute en haut de l'image une bande blanche avec le titre court de la figure (11 pt à 300 dpi)."""
    from PIL import Image, ImageDraw, ImageFont
    from PIL.PngImagePlugin import PngInfo

    titre = TITRES[chemin.name[:5]]
    im = Image.open(chemin)
    if im.info.get('titre_ajoute'):
        return
    im = im.convert('RGB')
    police = ImageFont.truetype(
        str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans-Bold.ttf'), 46
    )
    bande = 90
    neuf = Image.new('RGB', (im.width, im.height + bande), 'white')
    neuf.paste(im, (0, bande))
    ImageDraw.Draw(neuf).text((30, 22), titre, font=police, fill='#111111')
    meta = PngInfo()
    meta.add_text('titre_ajoute', '1')
    neuf.save(chemin, dpi=(300, 300), pnginfo=meta)


def enregistrer(fig, nom, virgule=True):
    if virgule:
        virgules(fig)
    fig.savefig(OUT / nom, bbox_inches='tight', pad_inches=0.12, dpi=300)
    plt.close(fig)
    ajouter_titre(OUT / nom)
    print('  ', nom)


# ------------------------------------------------------------------ données brutes d'apprentissage
def lire_app(chemin, filtre):
    morceaux = []
    for b in pd.read_csv(chemin, parse_dates=['date'], chunksize=50_000):
        b = b[b['date'] <= FIN_APP]
        morceaux.append(b[filtre(b)])
    d = pd.concat(morceaux, ignore_index=True)
    assert d['date'].max() <= FIN_APP
    return d


VILLES = ['Bouaké', 'Korhogo']
era5 = lire_app(ROOT / 'data/raw/data_era5_complet.csv', lambda b: b['ville'].isin(VILLES))
tamsat = lire_app(FICHIER_TAMSAT, lambda b: b['ville'].isin(VILLES) & (b['echelle'] == 'maille'))
PLUIE, ETAT = {}, {}
for v in VILLES:
    t = tamsat[tamsat.ville == v].set_index('date').sort_index()
    PLUIE[('TAMSAT', v)] = t['rfe'].fillna(t['rfe_filled']).asfreq('D')
    e = era5[era5.ville == v].set_index('date').sort_index().asfreq('D')
    PLUIE[('ERA5', v)] = e['precipitation']
    ETAT[v] = e
tend = pd.read_csv(RES / 'exploratoire_t1_tendances_annuelles.csv')

# ================================================================== Figure 1 : pluie annuelle
fig, axes = plt.subplots(2, 1, figsize=(LARGEUR, 5.4), sharex=True)
for ax, v in zip(axes, VILLES):
    for src, mk in (('TAMSAT', 'o'), ('ERA5', 's')):
        s = PLUIE[(src, v)]
        s = s[(s.index.year >= 1983) & (s.index.year <= 2020)]
        y = s.groupby(s.index.year).sum()
        x = y.index.values.astype(float)
        r = stats.linregress(x, y.values)
        lt = tend[
            (tend.ville == v)
            & (tend.source == src)
            & (tend.indicateur == 'pluie annuelle (mm)')
            & (tend.periode == '1983-2020')
        ].iloc[0]
        signif = lt['p_max_bonferroni'] < 0.05  # deux tests, correction de Bonferroni
        ax.plot(x, y.values, color=C_SOURCE[src], marker=mk, ms=3, lw=1.1)
        txt = f'{src}, tendance {fr(lt["pente"], "+.1f")} mm par an ' + (
            '(significative, trait plein)' if signif else '(peut venir du hasard, tirets)'
        )
        ax.plot(
            x,
            r.intercept + r.slope * x,
            color=C_SOURCE[src],
            lw=1.6,
            ls='-' if signif else '--',
            label=txt,
        )
    ax.legend(loc='lower left', fontsize=8.5, handlelength=2.5)
    ax.set_title(v)
    ax.set_ylabel("Pluie de l'année (mm)")
    ax.set_ylim(0, 1800)
    ax.grid(axis='y', color='#E5E5E5', lw=0.6)
axes[-1].set_xlabel('Année')
axes[-1].set_xlim(1982, 2021.5)
fig.tight_layout()
enregistrer(fig, 'fig01_pluie_annuelle.png')

# ================================================================== Figure 2 : température annuelle
fig, ax = plt.subplots(figsize=(LARGEUR, 3.6))
for v in VILLES:
    e = ETAT[v]
    e = e[(e.index.year >= 1980) & (e.index.year <= 2020)]
    y = e['temperature_2m'].groupby(e.index.year).mean()
    x = y.index.values.astype(float)
    r = stats.linregress(x, y.values)
    lt = tend[
        (tend.ville == v)
        & (tend.indicateur == 'température moyenne annuelle (°C)')
        & (tend.periode == '1980-2020')
    ].iloc[0]
    st = STYLE_VILLE[v]
    ax.plot(x, y.values, color=st['color'], marker=st['marker'], ms=3, lw=1.1)
    ax.plot(
        x,
        r.intercept + r.slope * x,
        color=st['color'],
        lw=1.4,
        ls=st['ls'],
        label=f'{v} : {fr(lt["pente"] * 10, "+.2f")} °C par décennie',
    )
ax.legend(loc='upper left', handlelength=2.5)
ax.set_xlabel('Année')
ax.set_ylabel("Température moyenne de l'année (°C)")
ax.set_xlim(1979, 2021)
ax.set_ylim(24.8, 27.6)
ax.grid(axis='y', color='#E5E5E5', lw=0.6)
fig.tight_layout()
enregistrer(fig, 'fig02_temperature.png')

# ================================================================== Figures 3 à 7 : reprises telles quelles
for nom in (
    'fig03_pluie_mensuelle_sources.png',
    'fig04_part_favorable_mois.png',
    'fig05_risque_suite_seche.png',
    'fig06_humidite_sol_cible.png',
    'fig07_correlations_cible.png',
):
    ajouter_titre(OUT / nom)
    print('  ', nom)

# ================================================================== Figure 8 : F1 par approche (deux sites)
APPR = [
    ('(a) Climatologie', '(a) Climatologie de la date', 'clim'),
    ('(b) Règle sur prévision brute', '(b) Règle sur la prévision brute', 'regle'),
    ('(c) Règle sans prévision réglée', '(c) Règle sans prévision', 'regle'),
    ('(d) Règle avec prévision réglée', '(d) Règle (b) réglée', 'regle'),
    ('(e) Forêt aléatoire sans prévision', '(e) Forêt aléatoire sans prévision', 'foret'),
    ('(f) Forêt aléatoire avec prévision', '(f) Forêt aléatoire avec prévision', 'foret'),
    ('(f) APLR avec prévision', 'APLR avec prévision', 'aplr'),
]
d = pd.read_csv(RES / 'essai_final_scores_test.csv')
d = d[(d.Source == 'TAMSAT') & (d['Périmètre'] == 'saison') & (d.Ville == 'Deux sites')]
fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 3.3), sharey=True)
for ax, c, titre in zip(axes, ['mais', 'riz'], ['Maïs', 'Riz pluvial']):
    ys = np.arange(len(APPR))[::-1]
    for y, (k, lab, fam) in zip(ys, APPR):
        val = d[(d.Culture == c) & (d.Approche == k)]['F1'].iloc[0]
        ax.barh(
            y,
            val,
            height=0.7,
            color=C_FAMILLE[fam],
            hatch='///' if fam == 'clim' else None,
            edgecolor='white',
            lw=0.5,
        )
        ax.text(val + 0.012, y, fr(val), va='center', fontsize=8.5)
    ax.set_yticks(ys, [lab for _, lab, _ in APPR])
    ax.set_xlim(0, 0.85)
    ax.set_title(titre)
    ax.set_xlabel('Score F1 (plus haut = mieux)')
    ax.tick_params(axis='y', length=0)
fig.tight_layout()
enregistrer(fig, 'fig08_f1_approches.png')

# ================================================================== Figure 9 : gain de F1 de la forêt avec prévision
b = pd.read_csv(RES / 'essai_final_bootstrap_ecarts.csv')
b = b[(b.Source == 'TAMSAT') & (b.Ville == 'Deux sites') & (b['Périmètre'] == 'saison')]
F = '(f) Forêt aléatoire avec prévision'
COMP = [
    ('(a) Climatologie', '(a) Climatologie de la date', 'clim'),
    ('(b) Règle sur prévision brute', '(b) Règle sur la prévision brute', 'regle'),
    ('(c) Règle sans prévision réglée', '(c) Règle sans prévision', 'regle'),
    (
        "(c') Règle sans prévision réglée 1983-2020",
        "(c') Règle sans prévision,\nréglée sur 1983-2020",
        'regle',
    ),
    ('(d) Règle avec prévision réglée', '(d) Règle (b) réglée', 'regle'),
    ('(e) Forêt aléatoire sans prévision', '(e) Même forêt sans prévision', 'foret'),
    (
        "(e') Forêt aléatoire sans prévision 1983-2020",
        "(e') Forêt sans prévision,\napprise sur 1983-2020",
        'foret',
    ),
]
fig, axes = plt.subplots(2, 1, figsize=(LARGEUR, 6.4), sharex=True)
for ax, c, titre in zip(axes, ['mais', 'riz'], ['Maïs', 'Riz pluvial']):
    ys = np.arange(len(COMP))[::-1]
    for y, (k, lab, fam) in zip(ys, COMP):
        r = b[(b.Culture == c) & (b['Approche 1'] == F) & (b['Approche 2'] == k)].iloc[0]
        val, lo, hi = r['dF1'], r['dF1 IC2.5'], r['dF1 IC97.5']
        ax.barh(
            y,
            val,
            height=0.62,
            color=C_FAMILLE[fam],
            hatch='///' if fam == 'clim' else None,
            edgecolor='white',
            lw=0.5,
        )
        ax.plot([lo, hi], [y, y], color='#9A9A9A', lw=0.8)
        txt = '0,00' if abs(val) < 0.005 else fr(val, '+.2f')
        ax.text(
            max(val, 0) + 0.006 if val >= 0 else val - 0.006,
            y + 0.3,
            txt,
            va='center',
            ha='left' if val >= 0 else 'right',
            fontsize=8.5,
        )
        if lo > 0:
            mention, coul, poids = 'écart distinct de zéro', '#1E8449', 'bold'
        elif hi < 0:
            mention, coul, poids = 'écart distinct de zéro', '#C0392B', 'bold'
        else:
            mention, coul, poids = 'écart non prouvé', GRIS, 'normal'
        ax.text(
            1.01,
            y,
            mention,
            transform=ax.get_yaxis_transform(),
            va='center',
            fontsize=8.5,
            color=coul,
            fontweight=poids,
        )
    ax.axvline(0, color='#333333', lw=0.9)
    ax.set_yticks(ys, [lab for _, lab, _ in COMP], fontsize=8.5)
    ax.tick_params(axis='y', length=0)
    ax.set_title(titre)
axes[-1].set_xlim(-0.12, 0.42)
axes[-1].set_xlabel('Gain de score F1 de la forêt avec prévision face à chaque approche')
fig.tight_layout()
enregistrer(fig, 'fig09_gain_f1_foret.png')

# ================================================================== Figure 10 : pluie annoncée et pluie tombée
f = pd.read_csv(RES / 'essai_final_fiabilite_pp_j_app.csv')
f['borne'] = f['pp_j'].str.extract(r',\s*([0-9.]+)\]')[0].astype(float)
CLASSES = [
    (1.0, '0 à 1'),
    (5.0, '1 à 5'),
    (10.0, '5 à 10'),
    (20.0, '10 à 20'),
    (400.0, 'plus\nde 20'),
]


def classe(x):
    for borne, lab in CLASSES:
        if x <= borne:
            return lab


f['classe'] = f['borne'].map(classe)
fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 3.4), sharey=True)
for ax, v in zip(axes, VILLES):
    g = f[f.Ville == v]
    # moyenne pondérée par le nombre de jours de chaque classe d'origine (= moyenne sur tous les jours de la classe)
    agg = g.groupby('classe', sort=False).apply(
        lambda h: pd.Series(
            {
                'prevu': np.average(h['prevu'], weights=h['n']),
                'observe': np.average(h['observe'], weights=h['n']),
            }
        )
    )
    agg = agg.loc[[lab for _, lab in CLASSES]]
    x = np.arange(len(agg))
    w = 0.38
    b1 = ax.bar(
        x - w / 2,
        agg['prevu'],
        w,
        color='#BDBDBD',
        edgecolor='white',
        hatch='///',
        label='pluie annoncée par le GFS',
    )
    b2 = ax.bar(
        x + w / 2,
        agg['observe'],
        w,
        color=C_SOURCE['TAMSAT'],
        edgecolor='white',
        label='pluie tombée (TAMSAT)',
    )
    for barres in (b1, b2):
        for r in barres:
            ax.text(
                r.get_x() + r.get_width() / 2,
                r.get_height() + 0.4,
                fr(r.get_height(), '.1f'),
                ha='center',
                va='bottom',
                fontsize=7.8,
            )
    ax.set_xticks(x, [lab for _, lab in CLASSES], fontsize=8.5)
    ax.set_xlabel('Pluie annoncée pour le jour J (mm)')
    ax.set_title(v)
axes[0].set_ylabel('Pluie moyenne du jour J (mm)')
axes[0].legend(loc='upper left', fontsize=8.5)
fig.tight_layout()
enregistrer(fig, 'fig10_pluie_annoncee_tombee.png')

# ================================================================== Figures 11 et 12 : effets APLR
fo = pd.read_csv(RES / 'formes_aplr.csv')
LIB = {
    'pluie_2j': 'Pluie des 2 derniers jours (mm)',
    'pluie_4j': 'Pluie des 4 derniers jours (mm)',
    'jours_pluie_4j': 'Jours de pluie sur les 4 derniers jours',
    'cum_obs_prev_mais': 'Pluie des 2 derniers jours\n+ pluie prévue pour le jour J (mm)',
    'cum_obs_prev_riz': 'Pluie des 4 derniers jours\n+ pluie prévue pour le jour J (mm)',
    'clim_cible_mais': 'Part habituelle de jours favorables\nà cette date (%)',
    'clim_cible_riz': 'Part habituelle de jours favorables\nà cette date (%)',
    'pp_jours_secs_9j': 'Jours secs prévus\nsur les 9 prochains jours',
}
VARS = {
    'mais': ['pluie_2j', 'cum_obs_prev_mais', 'pp_jours_secs_9j', 'clim_cible_mais'],
    'riz': ['pluie_4j', 'jours_pluie_4j', 'cum_obs_prev_riz', 'clim_cible_riz'],
}
XMAX = {'pluie_2j': 60, 'pluie_4j': 80, 'cum_obs_prev_mais': 80, 'cum_obs_prev_riz': 100}
for num, c in ((11, 'mais'), (12, 'riz')):
    g = fo[fo.Culture == c]
    lo = min(
        g[g.variable.isin(VARS[c])][['effet_principal_logcote', 'effet_total_moyen_logcote']].min()
    )
    hi = max(
        g[g.variable.isin(VARS[c])][['effet_principal_logcote', 'effet_total_moyen_logcote']].max()
    )
    fig, axes = plt.subplots(2, 2, figsize=(LARGEUR, 5.2), sharey=True)
    for ax, var in zip(axes.flat, VARS[c]):
        h = g[g.variable == var].sort_values('valeur')
        x = h['valeur'].to_numpy()
        if var.startswith('clim_cible'):
            x = 100 * x
        if var in XMAX:
            k = x <= XMAX[var]
        else:
            k = np.ones(len(x), bool)
        ax.axhspan(0, hi + 0.5, color='#F2F2F2', zorder=0)
        ax.axhline(0, color=GRIS, lw=0.8)
        discret = var in ('pp_jours_secs_9j', 'jours_pluie_4j')
        mk = dict(marker='o', ms=4) if discret else {}
        ax.plot(
            x[k],
            h['effet_principal_logcote'].to_numpy()[k],
            color=C_CULTURE_TRAIT[c],
            lw=2.2,
            label='effet de la variable seule',
            **mk,
        )
        if c == 'riz' and not np.allclose(
            h['effet_principal_logcote'], h['effet_total_moyen_logcote']
        ):
            ax.plot(
                x[k],
                h['effet_total_moyen_logcote'].to_numpy()[k],
                color=C_CULTURE_TRAIT[c],
                lw=1.4,
                ls='--',
                label='avec les effets croisés',
                **mk,
            )
        ax.set_xlabel(LIB[var], fontsize=9)
        ax.set_ylim(lo - 0.3, hi + 0.3)
        if discret:
            ax.set_xticks(np.arange(0, x.max() + 1, 1 if x.max() <= 4 else 3))
    for ax in axes[:, 0]:
        ax.set_ylabel('Effet sur la prédiction (log-cote)')
        ax.text(
            0.02,
            0.97,
            '↑ jour plus favorable',
            transform=ax.transAxes,
            fontsize=8,
            color=GRIS,
            va='top',
        )
        ax.text(
            0.02,
            0.03,
            '↓ jour moins favorable',
            transform=ax.transAxes,
            fontsize=8,
            color=GRIS,
            va='bottom',
        )
    if c == 'riz':
        axes[0, 1].legend(loc='lower right', fontsize=8, handlelength=2)
    fig.tight_layout()
    enregistrer(fig, f'fig{num}_aplr_effets_{c}.png')

# ================================================================== Figure 13 : bilan hydrique, Bouaké 2018
src = ESSAI.read_text(encoding='utf-8')
NOMS = {'plus_longue_suite_seche_suivante', 'composantes', 'PARAM', 'SEC_MM', 'HORIZON'}
morceaux = []
for n in ast.parse(src).body:
    nom = (
        n.name
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        else (
            n.targets[0].id
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            else None
        )
    )
    if nom in NOMS:
        morceaux.append(ast.get_source_segment(src, n))
ESPACE = {'np': np, 'pd': pd}
exec('\n\n'.join(morceaux), ESPACE)


def seau(pluie, etp, cap, kc, p, w0=0.0):  # même fonction que bilan_hydrique.py
    pluie, etp = np.asarray(pluie, float), np.asarray(etp, float)
    w, out, seuil = w0, np.empty(len(pluie)), (1 - p) * cap
    for i in range(len(pluie)):
        dispo = w + pluie[i]
        ks = min(1.0, dispo / seuil) if seuil > 0 else 1.0
        w = min(cap, max(0.0, dispo - kc * etp[i] * ks))
        out[i] = w
    return out


def cible_seau(W, cap, p, n_inst):  # même fonction que bilan_hydrique.py
    seuil = (1 - p) * cap
    s = pd.Series(W)
    mini = s[::-1].rolling(n_inst, min_periods=n_inst).min()[::-1].shift(-1)
    y = ((s >= seuil) & (mini >= seuil)).astype(float)
    y[mini.isna()] = np.nan
    return y.to_numpy()


JOURS = pd.date_range('1983-01-01', FIN_APP, freq='D')
# Kc ini de FAO-56 calculé par bilan_hydrique.py (bilan_hydrique_kc_ini_fao56.csv) ; p du tableau 22 ; installation du tableau 11
_kc = pd.read_csv(RES / 'bilan_hydrique_kc_ini_fao56.csv')
v, c, an, CAP, P_EP, N_INST = 'Bouaké', 'mais', 2018, 40.0, 0.55, 20
KC = float(_kc.loc[(_kc['ville'] == v) & (_kc['culture'] == c), 'Kc ini'].iloc[0])
pl = PLUIE[('TAMSAT', v)].reindex(JOURS)
etp = ETAT[v]['et0_fao_evapotranspiration'].reindex(JOURS).to_numpy()
W = seau(pl, etp, CAP, KC, P_EP)
ys = cible_seau(W, CAP, P_EP, N_INST)
yr = ESPACE['composantes'](pl.to_numpy(float), c)[2]
k = (JOURS >= f'{an}-02-01') & (JOURS <= f'{an}-08-31')
jj = JOURS[k]
fig, (a0, a1) = plt.subplots(
    2, 1, figsize=(LARGEUR, 4.6), sharex=True, gridspec_kw={'height_ratios': [1, 2.1]}
)
a0.bar(jj, pl[k], color=C_SOURCE['TAMSAT'], width=1)
a0.set_ylabel('Pluie du jour\n(mm)')
lo_s, hi_s = 60, 151  # saison de semis admissible du maïs à Bouaké (jours de l'année)
deb, fin = (
    pd.Timestamp(an, 1, 1) + pd.Timedelta(days=lo_s - 1),
    pd.Timestamp(an, 1, 1) + pd.Timedelta(days=hi_s - 1),
)
for ax in (a0, a1):
    ax.axvspan(deb, fin, color='#FBEEDB', zorder=0)
a0.text(
    deb + (fin - deb) / 2,
    a0.get_ylim()[1] * 0.92,
    'saison de semis',
    ha='center',
    fontsize=8.5,
    color='#8A6D3B',
)
seuil = (1 - P_EP) * CAP
a1.plot(jj, W[k], color='#222222', lw=1.4, label="réserve d'eau du sol (40 mm au plus)")
a1.axhline(
    seuil,
    color='#C0392B',
    ls='--',
    lw=1.1,
    label=f'seuil de stress ({fr((1 - P_EP) * CAP, ".0f")} mm)',
)
yrk, ysk = yr[k], ys[k]
a1.scatter(
    jj[yrk == 1],
    np.full((yrk == 1).sum(), 44),
    marker='v',
    color=C_SOURCE['ERA5'],
    s=20,
    lw=0,
    label='jour favorable selon la cible pluie',
)
a1.scatter(
    jj[ysk == 1],
    np.full((ysk == 1).sum(), 48),
    marker='|',
    color='#222222',
    s=40,
    lw=1.2,
    label='jour favorable selon la cible réservoir',
)
a1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5, handlelength=2)
a1.set_ylim(0, 50)
a1.set_yticks([0, 10, 20, 30, 40])
a1.set_ylabel("Réserve d'eau (mm)")
a1.xaxis.set_major_locator(mdates.MonthLocator())
a1.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: MOIS[mdates.num2date(x).month - 1]))
fig.tight_layout()
enregistrer(fig, 'fig13_bilan_hydrique_bouake_2018.png', virgule=False)

# ================================================================== Figure 14 : importance des variables APLR
imp = pd.read_csv(RES / 'importances_aplr.csv')
NOMS_T = {
    'pluie_2j': 'Pluie des 2 derniers jours',
    'pluie_4j': 'Pluie des 4 derniers jours',
    'jours_pluie_4j': 'Jours de pluie (4 derniers jours)',
    'jours_pluie_30j': 'Jours de pluie (30 derniers jours)',
    'cum_obs_prev_mais': 'Pluie récente + pluie prévue du jour',
    'cum_obs_prev_riz': 'Pluie récente + pluie prévue du jour',
    'clim_cible_mais': 'Climatologie de la date',
    'clim_cible_riz': 'Climatologie de la date',
    'pp_jours_secs_9j': 'Jours secs prévus (9 jours)',
    'pp_j1': 'Pluie prévue du lendemain',
    'pp_9j': 'Pluie prévue sur 9 jours',
    'pluie_30j': 'Pluie des 30 derniers jours',
    'etp_j1': 'ETP de la veille',
    'jour_sin': 'Date (sinus)',
    'jour_cos': 'Date (cosinus)',
}


def nom_terme(t):
    return '\n× '.join(NOMS_T.get(p.strip(), p.strip()) for p in t.split('&'))


fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 4.6))
for ax, c, titre in zip(axes, ['mais', 'riz'], ['Maïs', 'Riz pluvial']):
    h = imp[imp.Culture == c].sort_values('rang').head(10)
    ys = np.arange(len(h))[::-1]
    for y, (_, r) in zip(ys, h.iterrows()):
        croise = '&' in r['terme']
        ax.barh(
            y,
            r['importance'],
            height=0.7,
            color='#B3B6B7' if croise else C_CULTURE[c],
            hatch='///' if croise else None,
            edgecolor='white',
            lw=0.5,
        )
        ax.text(r['importance'] + 0.015, y, fr(r['importance']), va='center', fontsize=8)
    ax.set_yticks(ys, [nom_terme(t) for t in h['terme']], fontsize=7.8)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 1.15)
    ax.set_title(titre)
    ax.set_xlabel('Importance\n(log-cote)')
fig.tight_layout(w_pad=1.0)
enregistrer(fig, 'fig14_aplr_importance.png')

# ================================================================== Figure 15 : reprise telle quelle
ajouter_titre(OUT / 'fig15_projections_1983_2020.png')
print('   fig15_projections_1983_2020.png')

"""Figures 6 et 7 du mémoire : dates de semis année par année.

Mémoire de master, Kouassi Moiyé Othniel Josué, UVCI.

Une ligne par année de test (2015-2025). Sur chaque ligne, nous plaçons la date proposée par le
modèle au seuil F0,5, la date de la pratique paysanne simulée et le premier jour favorable selon
la règle, connu seulement après coup. Le fond gris marque la saison de semis admissible. Quand le
modèle ne propose aucun jour, que la règle n'en trouve aucun ou qu'il n'y a pas de date
paysanne, une note en marge de droite le dit. La légende des symboles et le seuil F0,5 de chaque
série sont dans l'image, ce qui permet une légende écrite courte.

Les dates viennent telles quelles du fichier écrit par le notebook 08 : aucun calcul n'est
refait. Le seuil F0,5 est lu dans le fichier écrit par seuil_decision.py.

Section du mémoire : 4.2.3 et 4.2.4 (Figures 6 et 7).
Entrées : data/outputs/results/calendrier_derive_2015_2025.csv (notebook 08),
          data/outputs/results/seuil_decision_1980_2014.csv (seuil_decision.py).
Sorties : data/outputs/figures/fig_calendrier_mais.png,
          data/outputs/figures/fig_calendrier_riz.png.
Exécution, depuis la racine du dépôt :
    python code/complements/figures_calendrier.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / 'data/outputs/figures'

# Saison de semis admissible (4.2.2) : (mois, jour) de début et de fin, bornes incluses
SAISON = {
    ('Bouaké', 'mais'): ((3, 1), (5, 31)),
    ('Bouaké', 'riz'): ((6, 1), (7, 5)),
    ('Korhogo', 'mais'): ((5, 21), (7, 9)),
    ('Korhogo', 'riz'): ((6, 1), (7, 4)),
}

# Mise en page du mémoire : 16 cm de large, textes de 9 pt
plt.rcParams.update(
    {
        'font.size': 9,
        'axes.titlesize': 9.5,
        'axes.labelsize': 9,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 8.5,
        'savefig.dpi': 200,
    }
)
LARGEUR_FIG = 16 / 2.54  # pouces

C_MODELE, C_PAYSAN, C_REGLE = '#1f5fbf', '#e07020', '#139a5b'
C_SAISON, C_NOTE = '#e6e6e6', '#555555'
MOIS = {3: 'mars', 4: 'avril', 5: 'mai', 6: 'juin', 7: 'juillet', 8: 'août'}

# Bornes de l'axe des dates, par série : (mois, jour) de début et de fin.
# À droite de la saison, la place libre reçoit les notes « aucun jour... ».
XLIM = {
    ('Bouaké', 'mais'): ((2, 24), (6, 4)),
    ('Korhogo', 'mais'): ((5, 17), (8, 18)),
    ('Bouaké', 'riz'): ((5, 28), (8, 3)),
    ('Korhogo', 'riz'): ((5, 28), (8, 3)),
}


def doy(m, j):
    """Jour de l'année, ramené à une année non bissextile (comme dans le notebook 08)."""
    return pd.Timestamp(2001, m, j).dayofyear


def graduations(ax, debut, fin, dernier):
    """Étiquettes « 1er mars », « 15 mars »... de la date début jusqu'au jour dernier."""
    ticks, etiquettes = [], []
    for m in range(debut[0], fin[0] + 1):
        for j in (1, 15):
            if doy(*debut) <= doy(m, j) <= dernier:
                ticks.append(doy(m, j))
                etiquettes.append(f'{"1er" if j == 1 else j} {MOIS[m]}')
    ax.set_xticks(ticks)
    ax.set_xticklabels(etiquettes)
    ax.set_xlim(doy(*debut), doy(*fin))


def tracer_calendrier(res, seuils, culture, dest):
    """Trace la figure d'une culture : Bouaké en haut, Korhogo en bas."""
    nom_culture = {'mais': 'maïs', 'riz': 'riz pluvial'}[culture]
    fig, axes = plt.subplots(2, 1, figsize=(LARGEUR_FIG, 7.2))
    for ax, ville in zip(axes, ['Bouaké', 'Korhogo']):
        r = res[(res['ville'] == ville) & (res['culture'] == culture)]
        (m0, j0), (m1, j1) = SAISON[(ville, culture)]
        ax.axvspan(doy(m0, j0) - 0.5, doy(m1, j1) + 0.5, color=C_SAISON, zorder=0, lw=0)
        for a in range(2015, 2026):
            ra = r[r['annee'] == a].set_index('strategie')
            # Ligne de l'année, arrêtée au bord de la saison pour laisser la note lisible
            ax.hlines(
                a,
                doy(*XLIM[(ville, culture)][0]),
                doy(m1, j1) + 1.5,
                color='#d0d0d0',
                lw=0.6,
                zorder=0.5,
            )
            notes = []
            # Premier jour favorable selon la règle : anneau vert
            pj = ra.loc['modele_F0.5', 'premier_jour_favorable_regle']
            if pd.notna(pj):
                pj = pd.Timestamp(pj)
                ax.scatter(
                    doy(pj.month, pj.day),
                    a,
                    s=105,
                    facecolors='white',
                    edgecolors=C_REGLE,
                    linewidths=1.8,
                    zorder=2,
                )
            else:
                notes.append('aucun jour favorable')
            # Date proposée par le modèle au seuil F0,5 : point bleu
            mo = ra.loc['modele_F0.5']
            if mo['sans_declenchement']:
                notes.append('aucun jour proposé par le modèle')
            else:
                ax.scatter(mo['jour_annee'], a, s=30, color=C_MODELE, zorder=4)
            # Pratique paysanne simulée : triangle orange, un peu sous la ligne
            pa = ra.loc['paysanne']
            if not pa['sans_declenchement']:
                ax.scatter(
                    pa['jour_annee'],
                    a + 0.24,
                    marker='^',
                    s=30,
                    color=C_PAYSAN,
                    edgecolors='white',
                    linewidths=0.6,
                    zorder=3,
                )
            if len(notes) == 2:
                notes = ['aucun jour favorable ni proposé']
            if pa['sans_declenchement']:
                notes = (
                    ['aucune date (règle, modèle, paysan)']
                    if notes == ['aucun jour favorable ni proposé']
                    else notes + ['pas de date paysanne']
                )
            if notes:
                texte = ', '.join(notes)
                ax.text(
                    doy(m1, j1) + 3,
                    a,
                    texte,
                    va='center',
                    ha='left',
                    fontsize=8,
                    color=C_NOTE,
                    style='italic',
                )
        graduations(ax, *XLIM[(ville, culture)], dernier=doy(m1, j1) + 2)
        ax.set_yticks(range(2015, 2026))
        ax.set_ylim(2025.7, 2014.4)
        ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', length=3, color='#999999')
        for cote in ('top', 'right', 'left'):
            ax.spines[cote].set_visible(False)
        ax.spines['bottom'].set_color('#999999')
        seuil = f'{seuils[(ville, culture)]:.2f}'.replace('.', ',')
        ax.set_title(
            f'{ville}, {nom_culture} (seuil F0,5 du modèle : {seuil})',
            fontweight='bold',
            loc='left',
        )
    point = Line2D([], [], marker='o', ls='', color=C_MODELE, markersize=5.5)
    anneau = Line2D(
        [],
        [],
        marker='o',
        ls='',
        markerfacecolor='white',
        markeredgecolor=C_REGLE,
        markeredgewidth=1.8,
        markersize=9,
    )
    poignees = [
        Patch(color=C_SAISON),
        point,
        Line2D([], [], marker='^', ls='', color=C_PAYSAN, markersize=6),
        anneau,
        (anneau, point),
    ]
    etiquettes = [
        'Saison de semis admissible',
        'Date proposée par le modèle (seuil F0,5)',
        'Pratique paysanne simulée (10 mm en deux jours)',
        'Premier jour favorable selon la règle (connu après coup)',
        "Point dans l'anneau : le modèle a trouvé ce jour",
    ]
    fig.legend(
        poignees,
        etiquettes,
        loc='lower left',
        ncol=1,
        frameon=False,
        bbox_to_anchor=(0.06, 0.0),
        handletextpad=0.6,
        labelspacing=0.45,
        handler_map={tuple: HandlerTuple(ndivide=1)},
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1), h_pad=1.4)
    fig.savefig(dest, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Figure écrite :', dest)


if __name__ == '__main__':
    res = pd.read_csv(ROOT / 'data/outputs/results/calendrier_derive_2015_2025.csv')
    res_test = res[res['periode'] == '2015-2025 (test)']
    s = pd.read_csv(ROOT / 'data/outputs/results/seuil_decision_1980_2014.csv')
    s = s[s['critere'] == 'max F0,5 (1980-2014)']
    seuils = {(v, c): x for v, c, x in zip(s['ville'], s['culture'], s['seuil'])}
    for culture in ('mais', 'riz'):
        tracer_calendrier(res_test, seuils, culture, FIG_DIR / f'fig_calendrier_{culture}.png')

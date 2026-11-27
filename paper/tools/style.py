"""One figure style for every matplotlib figure of "World Model Interpretability: A Practical Guide".

Import it from any script, whatever the working directory:
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), <relative path to paper_v4/tools>))
    from style import *

What it fixes (see FIGURE_SOURCES.md, "Figure system"):
  * Fonts: STIX text and math (a Times design), matching newtxtext/newtxmath in the paper.
  * Sizes: 8 pt labels and titles, 7 pt ticks and legends; figures are drawn at their printed width
    (width(frac) = frac * \\textwidth, \\textwidth = 6.9 in), saved without a tight bounding box,
    so \\includegraphics[width=frac\\linewidth] prints them at 100 % and nothing is below 7 pt.
  * Panels: panel(ax, 'a', 'short title') writes a bold "(a)" and the title at the top left.
  * Colours: one semantic, colour-blind-safe palette (Okabe and Ito 2008), below.
  * Lines: 1.2 pt data lines, 3.5 pt markers, 0.7 pt reference lines, 95 % error bars with 1.5 pt caps
    (EB), despined axes, no grid.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TEXTWIDTH = 6.9          # inches; \textwidth of main.tex = 498.66 pt


def width(frac=1.0):
    """Figure width in inches for \\includegraphics[width=frac\\linewidth]."""
    return round(TEXTWIDTH * frac, 4)


plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'TeX Gyre Termes', 'Times New Roman', 'Times'],
    'mathtext.fontset': 'stix', 'axes.formatter.use_mathtext': True, 'axes.unicode_minus': True,
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'figure.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'legend.title_fontsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2, 'axes.titlepad': 4,
    'axes.titlelocation': 'left',
    'lines.linewidth': 1.2, 'lines.markersize': 3.5, 'lines.markeredgewidth': 0.6, 'patch.linewidth': 0.5,
    'errorbar.capsize': 1.5, 'hatch.linewidth': 0.5,
    'legend.frameon': False, 'legend.handlelength': 1.6, 'legend.handletextpad': 0.4, 'legend.columnspacing': 0.9,
    'legend.borderaxespad': 0.3, 'legend.labelspacing': 0.25, 'legend.borderpad': 0.2,
    'figure.constrained_layout.use': True,
    'figure.constrained_layout.h_pad': 0.02, 'figure.constrained_layout.w_pad': 0.02,
    'figure.constrained_layout.hspace': 0.02, 'figure.constrained_layout.wspace': 0.02,
    'savefig.bbox': None, 'savefig.pad_inches': 0.0, 'pdf.fonttype': 42, 'figure.dpi': 150,
})

# ----------------------------------------------------------------------------------------------
# Semantic palette (Okabe-Ito hues). Every figure uses these names; never a raw colour for a role.
# ----------------------------------------------------------------------------------------------
MODEL = '#0072B2'        # the trained world model (Case A recurrent model unless stated)
MODEL_DARK = '#00446B'   # second quantity / second seed of the trained model
MODEL_LIGHT = '#56B4E9'  # third quantity / third seed of the trained model
SEEDS = [MODEL, MODEL_LIGHT, MODEL_DARK]       # seed 0, 1, 2: shades of the model colour ...
SEED_MK = ['o', 's', '^']                       # ... and markers
WORLD = '#1A1A1A'        # true world / simulator / oracle / exact theory: near-black
WORLD_MID = '#5C5C5C'    # a second world-side reference (e.g. a second oracle or bound)
TWIN = '#8C8C8C'         # untrained twin and other null controls
BAYES = '#009E73'        # ideal (Bayes) observer, Kalman filter, best possible readout
PLANTED = '#E69F00'      # planted positive control
PLANTED_DARK = '#A86F00'
PLANTED_LIGHT = '#F3C665'
RANDOM = '#BDBDBD'       # random / shuffled controls: light grey, always with hatching or a dashed line
RANDOM_HATCH = '////'
ALT = '#CC79A7'          # another trained model: transformer (Case B) or a retrained variant
SHIFT = '#D55E00'        # stress condition: held-out friction, shifted force, attack, failure
GRID = '#E6E6E6'         # occluder bands and other background shading
# Per-variable colours, used only where one model's five state variables are the series.
VAR = {'px': '#000000', 'py': '#8C8C8C', 'qx': '#AA3377', 'qy': '#EE6677', 'mu': '#999933'}
VARS = ['px', 'py', 'qx', 'qy', 'mu']
VARLAB = {'px': '$p_x$', 'py': '$p_y$', 'qx': '$q_x$', 'qy': '$q_y$', 'mu': r'$\mu$'}
# A parameter ramp (e.g. three true frictions of an oracle system): light to dark grey.
RAMP = ['#A6A6A6', '#5C5C5C', '#000000']

LW = 1.2                 # data lines
LW_REF = 0.7             # reference lines (identity, chance, world = 1)
MS = 3.5                 # markers
BAND = 0.18              # alpha of interval bands
EB = dict(elinewidth=0.7, capsize=1.5, capthick=0.7)           # errorbar(): 95 % intervals
EBK = dict(lw=0.7, capsize=1.5, capthick=0.7, ecolor='#333333')  # bar(error_kw=...)

# Legacy names, kept so old snippets do not silently fall back to matplotlib defaults.
ENC = MODEL; IMG = MODEL; TRUE = WORLD; HEAD = ALT; GREY = TWIN; ORANGE = PLANTED
SKY = MODEL_LIGHT; VERM = SHIFT; BLUEGREEN = BAYES; PINK = ALT; NAVY = MODEL_DARK; GREEN = BAYES; BLUE = MODEL


def panel(ax, letter, title=''):
    """Bold '(a)' plus a short title, at the top left of the axes."""
    t = r'$\mathbf{(%s)}$' % letter
    ax.set_title(t + (' ' + title if title else ''), loc='left', fontsize=8)


def refline(ax, y=None, x=None, **kw):
    d = dict(color=WORLD, lw=LW_REF, ls='--', zorder=1); d.update(kw)
    if y is not None:
        ax.axhline(y, **d)
    if x is not None:
        ax.axvline(x, **d)


def boxed_legend(ax, **kw):
    """Legend with a white, borderless frame, for legends that must sit inside the data area."""
    d = dict(frameon=True, framealpha=0.92, edgecolor='none', facecolor='white', borderpad=0.3); d.update(kw)
    leg = ax.legend(**d); leg.get_frame().set_linewidth(0); return leg


def savefig(fig, path):
    """Save at the exact figure size (no tight bbox), so the PDF width equals the printed width."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    w, h = fig.get_size_inches()
    print(f'  wrote: {path}  ({w:.3f} x {h:.3f} in)')

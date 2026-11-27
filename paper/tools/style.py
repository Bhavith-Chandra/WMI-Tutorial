"""Shared matplotlib style for the guide's figures (v5: NeurIPS / Times look).
Text and math use STIX (a Times design) so plots match newtxtext/newtxmath in the paper."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({
  'font.family':'serif','font.serif':['STIXGeneral','TeX Gyre Termes','Times New Roman','Times'],
  'mathtext.fontset':'stix','axes.formatter.use_mathtext':True,
  'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
  'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
  'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.major.size':2.5,'ytick.major.size':2.5,
  'lines.linewidth':1.2,'legend.frameon':False,'axes.unicode_minus':False,'savefig.bbox':'tight','savefig.pad_inches':0.02,
  'axes.titlepad':4,'figure.dpi':150})
# paper palette (matches the TikZ colours in preamble.tex)
ENC='#2C6E9B'; IMG='#C0504D'; TRUE='#4F7F3A'; HEAD='#7A5C99'; GREY='#6E6E6E'; ORANGE='#D08A2E'
# colour-blind-safe extras (Okabe-Ito) for multi-series plots
SKY='#56B4E9'; VERM='#D55E00'; BLUEGREEN='#009E73'; YELLOW='#E69F00'; PINK='#CC79A7'; NAVY='#0072B2'
def panel(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='bottom', ha='right')

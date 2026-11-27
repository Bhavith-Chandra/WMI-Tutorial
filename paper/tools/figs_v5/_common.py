"""Shared helpers for the v5 figure scripts. Every script reads only existing results files and prints them."""
import sys, os, csv, json, ast
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))           # tools/style.py
from style import *                                     # noqa: F401,F403  (plt, palette, panel)
import numpy as np

PAPER = os.path.normpath(os.path.join(HERE, '..', '..'))                 # paper_v4
EXP = os.path.normpath(os.path.join(PAPER, '..', 'experiments', 'out'))  # experiments/out
AUD = os.path.join(PAPER, 'code', 'wmi_audit', 'out')
CODE = os.path.normpath(os.path.join(PAPER, '..', 'experiments', 'code'))
TOOLS = os.path.join(PAPER, 'tools')
FIG = os.path.join(PAPER, 'figures', 'v5')
SOURCES = []

def src(path):
    """Register and print a data source; returns the path."""
    if path not in SOURCES:
        SOURCES.append(path); print('  source:', path)
    return path

def rows(path):
    return list(csv.DictReader(open(src(path))))

def lit(s):
    """Parse a list/dict literal stored in a CSV cell."""
    return ast.literal_eval(s)

def kv(path, key='key', val='mean'):
    """CSV with one quantity per row -> dict key -> row."""
    return {r[key]: r for r in rows(path)}

def save(fig, name):
    savefig(fig, os.path.join(FIG, name))

def tci(x, conf=0.95):
    """Mean and t-interval across seeds (as in the paper's seed intervals)."""
    from scipy import stats
    x = np.asarray(x, float); m = x.mean()
    if len(x) < 2: return m, m, m
    h = stats.t.ppf(0.5 + conf / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h

"""Shared style, paths and loaders for the figures of the Cs2NaYbCl6 defect paper (APS two-column: 3.37 in column, 7.0 in page).

Every figure script does `from paper_style import *`, reads the analysis modules of analysis/ (fe.py, fe_final.py)
and the compact files in paper/data, and ends with save(fig, "figN_topic"), which writes fig/figN_topic.pdf (manuscript)
and fig/figN_topic.png (300 dpi, same bounding box; used to crop panels for the talk).
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DOC = HERE.parent                                   # figures/
PROJECT = HERE.parents[1]
DATA = DOC / "data"
FE = PROJECT / "analysis"
FIG = DOC / "output"
FIG.mkdir(exist_ok=True)

COL, PAGE = 3.37, 7.0                # nominal figure sizes used in figsize=...
# Printed widths (in) of revtex4-2 aps/prmaterials: \columnwidth = 246 pt, \textwidth = 510 pt (TeX pt, 72.27 per inch),
# the same \textwidth in the one-column Supplemental Material. save(fig, name, width=...) rescales the figure until its
# saved (tight) bounding box has this width, so every font size written in the scripts is the size printed in the paper.
COL_W, PAGE_W = 246 / 72.27, 510 / 72.27
# Lettering (co-author revision, 2026-12-18): axis labels and titles 9.5 pt, tick labels 8.5 pt, legends and in-plot notes
# 8 pt or more, panel labels 10 pt bold; nothing below 7.8 pt in print.
# Text is always INK (black): gray text has too little contrast in print (co-author revision, 2026-12-18).
# INK2: near-black for arrows, hatches and guide lines; MUTED: dark gray for thin guide lines and frames (never for text);
# GRID, BAND: light fills only (band regions, pristine DOS, E_F window).
INK, INK2, MUTED, GRID, BAND = "#000000", "#262626", "#5a5a5a", "#d9d9d9", "#e8e6df"

# One color per defect, the same in every figure.
DEF = {"V_Na": "#2a78d6", "V_Cl": "#eb6834", "V_Cs": "#1baf7a", "V_Yb": "#8e3a9d",
       "Cl_Cs": "#d62728", "Cl_Na": "#eda100", "Cl_Yb": "#6250d6",
       "Cs_Na": "#17a3a3", "Cs_Yb": "#e87ba4", "Na_Yb": "#0d366b", "Yb_Na": "#a0522d",
       "Cl_i": "#11a6c4", "Cs_i": "#6b8e23", "Na_i": "#7a7a7a", "Yb_i": "#111111"}
LAB = {"V_Cl": r"V$_\mathrm{Cl}$", "V_Cs": r"V$_\mathrm{Cs}$", "V_Na": r"V$_\mathrm{Na}$", "V_Yb": r"V$_\mathrm{Yb}$",
       "Cl_Cs": r"Cl$_\mathrm{Cs}$", "Cl_Na": r"Cl$_\mathrm{Na}$", "Cl_Yb": r"Cl$_\mathrm{Yb}$", "Cs_Na": r"Cs$_\mathrm{Na}$",
       "Cs_Yb": r"Cs$_\mathrm{Yb}$", "Na_Yb": r"Na$_\mathrm{Yb}$", "Yb_Na": r"Yb$_\mathrm{Na}$",
       "Cl_i": r"Cl$_i$", "Cs_i": r"Cs$_i$", "Na_i": r"Na$_i$", "Yb_i": r"Yb$_i$"}
# One color per element (structures, interstitial species).
ELEM = {"Cs": "#7b5bd6", "Na": "#eda100", "Yb": "#2f6db5", "Cl": "#1baf7a"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8, "legend.frameon": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})


def panel_label(ax, s, x=-0.02, y=1.02, ha="right", va="bottom", **kw):
    """(a), (b), ... in bold, just outside the top-left corner by default."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va=va, ha=ha, **kw)


def save(fig, name, width=None):
    """Write fig/name.pdf and .png. width: printed width (in) of the figure in the paper (COL_W, PAGE_W or a fraction of
    PAGE_W); the figure is rescaled, fonts unchanged, until its saved bounding box has that width."""
    if width:
        pad = 2 * plt.rcParams["savefig.pad_inches"]
        for _ in range(8):
            fig.canvas.draw(); w = fig.get_tightbbox(fig.canvas.get_renderer()).width + pad
            if abs(w - width) < 0.003: break
            fig.set_size_inches(*(fig.get_size_inches() * width / w))
        print(f"  {name}: figure {fig.get_size_inches()[0]:.2f} x {fig.get_size_inches()[1]:.2f} in, saved width {w:.3f} in")
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


def jload(p):
    return json.loads(Path(p).read_text())


def energetics():
    """Import the analysis modules (fe: energies and chemical potentials; F: lowest configurations and levels).
    Returns fe, F, mu0, dmu_at(x) along the CsCl+NaCl line (x = dmu_Cl), and the dmu_Cl of the YbCl2 limit."""
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(FE / "scripts"))
    import fe, fe_final as F
    mu0, delta, dHh, V = fe.region(True, 800.0)
    A = max(V, key=lambda v: v[0]["Cl"])[0]
    B = min(V, key=lambda v: v[0]["Cl"])[0]
    dmu_at = lambda x: {k: A[k] + x / B["Cl"] * (B[k] - A[k]) for k in A}
    return fe, F, mu0, dmu_at, B["Cl"]


def qlabel(q):
    return "0" if q == 0 else (("" if abs(q) == 1 else str(abs(q))) + ("+" if q > 0 else "−"))

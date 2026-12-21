#!/usr/bin/env python3
"""Fig. 1 (figures, workflow as in the talk of 2026-12): (a) conventional cell of Cs2NaYbCl6 (data/structure_render.png from render_structure.py): NaCl6 (amber) and YbCl6
(blue) octahedra, Cs (violet), Cl (green). (b) Workflow of the study; DFT wall times of benchmark A from data/numbers.json."""
import numpy as np
from PIL import Image
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from paper_style import *

N = jload(DATA / "numbers.json")
fig = plt.figure(figsize=(PAGE, 2.65))
axA = fig.add_axes([0.0, 0.08, 0.33, 0.86]); axA.axis("off")
axA.imshow(Image.open(DATA / "structure_render.png")); axA.set_aspect("equal")
h = [Line2D([], [], marker="h", ls="", ms=7, color=ELEM["Na"], label=r"NaCl$_6$"), Line2D([], [], marker="h", ls="", ms=7, color=ELEM["Yb"], label=r"YbCl$_6$"),
     Line2D([], [], marker="o", ls="", ms=6, color=ELEM["Cs"], label="Cs"), Line2D([], [], marker="o", ls="", ms=4, color=ELEM["Cl"], label="Cl")]
axA.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, handletextpad=0.1, columnspacing=0.8)
axA.text(0.0, 1.02, "(a)", transform=axA.transAxes, fontsize=10, fontweight="bold", va="bottom")

ax = fig.add_axes([0.36, 0.0, 0.64, 1.0]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2)
ax.text(0.0, 6.05, "(b)", fontsize=10, fontweight="bold", va="center")
def box(x, y, w, hh, text, fc, ec, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + hh / 2, text, ha="center", va="center", fontsize=8.0, color=tc, linespacing=1.15)
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK2))
DFT, AN, OUT = ("#dbe7f5", "#2f6db5"), ("#ececec", INK2), ("#dcefe0", "#3a8f4f")
ncfg = 23   # 4 vacancies, 7 antisites, 8 interstitials (2 sites x 4 species), 4 Frenkel pairs (calculations/QE_refine)
nchg = 18   # charged states with Kumagai-Oba corrections (analysis/data/corrections.json)
B = {"set": (0.5, 5.05, 9.0, 0.85, "defect set: %d neutral configurations\n(4 vacancies, 7 antisites, 8 interstitials, 4 Frenkel pairs)" % ncfg, AN),
     "search": (0.5, 3.75, 4.3, 0.85, "searches: interstitial voids,\ndistorted hole traps", DFT),
     "charged": (5.2, 3.75, 4.3, 0.85, "%d charged states; spin polarization\nfor unpaired electrons and holes" % nchg, DFT),
     "relax": (0.5, 2.45, 9.0, 0.85, "DFT relaxation (PBE, 320 atoms)", DFT),
     "corr": (0.5, 1.25, 4.3, 0.85, "finite-size corrections\n(Kumagai–Oba)", DFT),
     "phases": (0.5, 0.05, 4.3, 0.85, "competing phases\n→ chemical potentials", DFT),
     "out": (5.2, 0.05, 4.3, 2.05, "formation energies,\ntransition levels,\nself-consistent Fermi level,\nconcentrations", OUT)}
for k, (x, y, w, hh, t, (fc, ec)) in B.items():
    box(x, y, w, hh, t, fc, ec)
def mid_bottom(k): x, y, w, hh = B[k][:4]; return (x + w / 2, y)
def mid_top(k): x, y, w, hh = B[k][:4]; return (x + w / 2, y + hh)
arrow(2.65, B["set"][1], 2.65, B["search"][1] + B["search"][3])
arrow(7.35, B["set"][1], 7.35, B["charged"][1] + B["charged"][3])
arrow(B["search"][0] + B["search"][2], B["search"][1] + 0.42, B["charged"][0], B["charged"][1] + 0.42)
arrow(2.65, B["search"][1], 2.65, B["relax"][1] + B["relax"][3])
arrow(7.35, B["charged"][1], 7.35, B["relax"][1] + B["relax"][3])
arrow(2.65, B["relax"][1], 2.65, B["corr"][1] + B["corr"][3])
arrow(2.65, B["corr"][1], 2.65, B["phases"][1] + B["phases"][3])
arrow(B["phases"][0] + B["phases"][2], B["phases"][1] + 0.42, B["out"][0], B["phases"][1] + 0.42)
save(fig, "fig1_overview", width=PAGE_W)

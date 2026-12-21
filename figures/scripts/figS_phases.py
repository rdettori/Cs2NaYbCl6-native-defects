#!/usr/bin/env python3
"""Fig. S (competing phases): relaxed structures of the host and of the eleven competing chlorides (VMD renders in
figures/data/phase_renders, from render_phases.py), with their formation enthalpies per formula unit computed with the fitted Cl
reference and the Yb reference from experimental YbCl3 (data/numbers.json: phases_dH, dH_host). Framed in red: the three phases of
the lowest-energy decomposition of the host (linear program, data/numbers.json: host_margin_mixture)."""
from PIL import Image
from matplotlib.lines import Line2D
from paper_style import *

N = jload(DATA / "numbers.json"); R = PROJECT / "figures/data/phase_renders"
G = [("HOST", "Cs$_2$NaYbCl$_6$", N["dH_host"]), ("NaCl_B1", "NaCl (B1)", None), ("CsCl_B1", "CsCl (B1)", None), ("CsCl_B2", "CsCl (B2)", None),
     ("YbCl3_C2m", r"YbCl$_3$ ($C2/m$)", None), ("YbCl3_R-3", r"YbCl$_3$ ($R\bar{3}$)", None), ("Na3YbCl6_P21c", r"Na$_3$YbCl$_6$ ($P2_1/c$)", None),
     ("Na3YbCl6_R-3", r"Na$_3$YbCl$_6$ ($R\bar{3}$)", None), ("NaYbCl4_P2c", r"NaYbCl$_4$ ($P2/c$)", None),
     ("Cs3YbCl6_P21c", r"Cs$_3$YbCl$_6$ ($P2_1/c$)", None), ("Cs3YbCl6_R-3", r"Cs$_3$YbCl$_6$ ($R\bar{3}$)", None),
     ("Cs3Yb2Cl9_R-3c", r"Cs$_3$Yb$_2$Cl$_9$ ($R\bar{3}c$)", None)]
MIX = {k: v for k, v in N["host_margin_mixture"].items()}
frac = lambda v: "1" if abs(v - 1) < 1e-6 else "1/3"
fig, axs = plt.subplots(2, 6, figsize=(PAGE, 3.0), gridspec_kw=dict(hspace=0.55, wspace=0.06))
for ax, (n, lab, dh) in zip(axs.ravel(), G):
    dh = N["phases_dH"][n] if dh is None else dh
    im = Image.open(R / f"{n}.png"); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    col = "#2B5C9E" if n == "HOST" else ("#B23A48" if n in MIX else GRID)
    for s in ax.spines.values(): s.set_color(col); s.set_linewidth(1.4 if col != GRID else 0.6)
    w, h = im.size; m = max(w, h) * 1.08; ax.set_xlim(w / 2 - m / 2, w / 2 + m / 2); ax.set_ylim(h / 2 + m / 2, h / 2 - m / 2)
    ax.set_title(lab, fontsize=8.5, pad=2)
    ax.text(0.5, -0.04, f"{dh:.3f}".replace("-", "−") + " eV/f.u." + (f"\n×{frac(MIX[n])} in the mixture" if n in MIX else ""),
            transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#B23A48" if n in MIX else INK)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=c_, markersize=4.5, label=e) for e, c_ in ELEM.items()]
           + [Line2D([], [], marker="s", ls="", color=ELEM["Na"], markersize=5, label=r"NaCl$_6$ octahedra"),
              Line2D([], [], marker="s", ls="", color=ELEM["Yb"], markersize=5, label=r"YbCl$_n$ polyhedra")],
           loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=6, fontsize=8.5, handletextpad=0.2, columnspacing=1.0)
save(fig, "figS_phases", width=PAGE_W)

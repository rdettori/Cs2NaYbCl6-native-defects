#!/usr/bin/env python3
"""Fig. 4: thermodynamic transition levels (lowest configuration of each charge state) in the PBE gap, from
analysis/data/fe_final.json (written by fe_final.py). Shaded: window of the self-consistent Fermi level at 800 K
between Cl2 gas (800 K, 1 atm) and the YbCl2 limit (data/numbers.json). Cl_Cs: negative-U centre, only (0/2-) is shown."""
from paper_style import *

N = jload(DATA / "numbers.json")
lev = jload(FE / "data/fe_final.json")["levels"]
EG = N["Eg"]
order = ["V_Na", "V_Cl", "V_Cs", "V_Yb", "Cl_Cs", "Cl_Na", "Cl_Yb", "Cs_Na", "Na_Yb", "Yb_Na", "Cs_Yb", "Na_i", "Cs_i", "Cl_i", "Yb_i"]
fig, ax = plt.subplots(figsize=(PAGE, 2.35))
ax.axhspan(-0.55, 0, color=GRID, lw=0); ax.axhspan(EG, EG + 0.55, color=GRID, lw=0)
ax.axhspan(N["EF_gas800_T800"], N["EF_YbCl2_T800"], color=BAND, lw=0, zorder=0)
ax.text(len(order) - 0.45, 0.5 * (N["EF_gas800_T800"] + N["EF_YbCl2_T800"]), r"$E_F$" + "\nwindow", fontsize=8.5, color=INK,
        ha="right", va="center")
ax.text(-0.6, -0.28, "valence band", fontsize=8.5, color=INK, va="center")
ax.text(-0.6, EG + 0.28, "conduction band", fontsize=8.5, color=INK, va="center")
for i, t in enumerate(order):
    for a, b, e in lev[t]:
        ax.plot([i - 0.33, i + 0.33], [e, e], color=DEF[t], lw=2.0, solid_capstyle="butt")
        up = e < 4.5
        ax.text(i, e + (0.1 if up else -0.1), f"({qlabel(a)}/{qlabel(b)})", fontsize=8, ha="center",
                va="bottom" if up else "top", color=INK)
    if not lev[t]:
        ax.text(i + 0.12, 2.9, "isovalent,\nno level", fontsize=8, ha="center", va="center", color=INK)
ax.set_xticks(range(len(order))); ax.set_xticklabels([LAB[t] for t in order], fontsize=9.5)
ax.tick_params(axis="x", which="both", length=0)
ax.set_xlim(-0.7, len(order) - 0.3); ax.set_ylim(-0.55, EG + 0.55); ax.set_ylabel(r"$E-E_\mathrm{VBM}$ (eV)")
for x, name in ((3.5, None), (6.5, None), (10.5, None)):
    ax.axvline(x, color=MUTED, lw=0.5)
for x, name in ((1.5, "vacancies"), (5.0, "Cl antisites"), (8.5, "cation antisites"), (12.5, "interstitials")):
    ax.text(x, EG + 0.62, name, ha="center", va="bottom", fontsize=9.5, color=INK)
save(fig, "fig4_levels", width=PAGE_W)

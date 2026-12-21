#!/usr/bin/env python3
"""Fig. 4 of figures (free holes added to panel b): (a) self-consistent Fermi level at 300 and 800 K and (b) total defect concentrations at 800 K (all computed
charge states and configurations of each defect type) along the CsCl+NaCl coexistence line, as a function of dmu_Cl from
the YbCl2 limit to dmu_Cl = 0. Dotted lines: Cl2 gas at 1 atm, 300 and 800 K (data/numbers.json). Writes data/equilibrium_scan.json."""
import json
import numpy as np
from paper_style import *

fe, F, mu0, dmu_at, xB = energetics()
N = jload(DATA / "numbers.json")
xs = np.linspace(xB, 0.0, 90)
show = ["V_Na", "V_Cl", "V_Cs", "Na_i", "Cl_Cs", "Cl_Yb"]


def conc(t, dmu, EF, T):
    c = 0.0
    for b in F.TYPES[t]:
        for q in fe.states.get(b, {}):
            e = fe.Ef0(b, q, mu0, dmu) + q * EF
            c += fe.nsites(b) * np.exp(-max(e, -5) / (fe.KB * T)) / F.VCELL
    return c


EF8 = [fe.scfermi(mu0, dmu_at(x), 800.0) for x in xs]
EF3 = [fe.scfermi(mu0, dmu_at(x), 300.0) for x in xs]
C = {t: [conc(t, dmu_at(x), e, 800.0) for x, e in zip(xs, EF8)] for t in F.TYPES}
PH = [fe.carriers(e, 800.0)[1] / F.VCELL for e in EF8]   # free holes (cm^-3) at the self-consistent E_F
json.dump({"dmu_Cl": list(xs), "EF800": EF8, "EF300": EF3, "conc800": C, "holes800": PH}, open(DATA / "equilibrium_scan.json", "w"), default=float)

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(COL, 4.3), sharex=True, gridspec_kw=dict(hspace=0.08, height_ratios=[1, 1.15]))
ax.plot(xs, EF8, color=INK, lw=1.3, label="800 K")
ax.plot(xs, EF3, color=INK, lw=1.0, ls="--", label="300 K")
ax.axhline(fe.EG, color=MUTED, lw=0.6)
ax.text(-2.17, fe.EG - 0.08, "conduction band", fontsize=8, color=INK, va="top")
ax.text(-1.55, 0.08, "valence band", fontsize=8, color=INK, va="bottom")
ax.set_ylim(0, fe.EG + 0.15); ax.set_ylabel(r"Fermi level $E_F-E_\mathrm{VBM}$ (eV)")
ax.legend(loc="upper left", bbox_to_anchor=(0.17, 0.86), handlelength=2.2)
for t in show:
    ax2.semilogy(xs, C[t], color=DEF[t], lw=1.3, label=LAB[t], ls=(0, (3.5, 1.8)) if t == "V_Cl" else "-")
ax2.semilogy(xs, PH, color=INK, lw=0.9, ls=":", label=r"holes $p$")
ax2.set_ylim(1e11, 1e21); ax2.set_ylabel(r"Concentration at 800 K (cm$^{-3}$)")
ax2.set_xlabel(r"Cl chemical potential $\Delta\mu_\mathrm{Cl}$ (eV)"); ax2.set_xlim(xB, 0)
ax2.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.10, 1.0), handlelength=1.6, columnspacing=1.0, borderaxespad=0.3, fontsize=8, labelspacing=0.25)   # two columns: stays left of the Cl2-gas line
for a in (ax, ax2):
    for T in (300, 800):
        a.axvline(N[f"dmu_Cl_gas{T}"], color=INK2, lw=0.7, ls=":")
for T in (300, 800):
    ax.text(N[f"dmu_Cl_gas{T}"] - 0.04, 3.9, f"Cl$_2$ gas, {T} K", rotation=90, fontsize=8, color=INK, ha="right", va="center")
ax.text(xB + 0.04, 3.2, r"YbCl$_2$" + "\nlimit", fontsize=8, color=INK, va="center")
# direction of the axis, written above panel (a): inside panel (b) the labels crossed the antisite lines
ax.text(0.0, 1.02, r"$\leftarrow$ reducing", transform=ax.transAxes, fontsize=8, color=INK, ha="left", va="bottom")
ax.text(1.0, 1.02, r"oxidizing $\rightarrow$", transform=ax.transAxes, fontsize=8, color=INK, ha="right", va="bottom")
panel_label(ax, "(a)", x=0.02, y=0.97, ha="left", va="top")
panel_label(ax2, "(b)", x=0.02, y=0.97, ha="left", va="top")
save(fig, "fig3_equilibrium", width=COL_W)

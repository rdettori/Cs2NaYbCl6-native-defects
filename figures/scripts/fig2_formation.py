#!/usr/bin/env python3
"""Fig. 2: formation energy vs Fermi level, lowest charge state and configuration of each defect, for Cl2 gas at 800 K and
1 atm along the CsCl+NaCl coexistence line (dmu_Cl from data/numbers.json). Also writes figS2_formation_reducing for the
YbCl2 limit. Dots: thermodynamic transition levels. Dashed line: self-consistent E_F at 800 K. Shaded: E_F window between
the two limits (800 K).
Revision 2026-12-18 (co-author comments): no title line above the panels (the condition goes in the caption), legends above
the panels with the group name as title, black text of at least 8 pt at the printed width."""
import numpy as np
from paper_style import *

fe, F, mu0, dmu_at, xB = energetics()
N = jload(DATA / "numbers.json")
GROUPS = [("Vacancies", ["V_Na", "V_Cl", "V_Cs", "V_Yb"]), ("Cl antisites", ["Cl_Cs", "Cl_Na", "Cl_Yb"]),
          ("Cation antisites", ["Cs_Na", "Na_Yb", "Yb_Na", "Cs_Yb"]), ("Interstitials", ["Na_i", "Cs_i", "Cl_i", "Yb_i"])]
EF = np.linspace(0, fe.EG, 1600)
win = (N["EF_gas800_T800"], N["EF_YbCl2_T800"])


def draw(x, name, tag):
    dmu = dmu_at(x); efsc = fe.scfermi(mu0, dmu, 800.0)
    fig, axs = plt.subplots(1, 4, figsize=(PAGE, 2.75), sharey=True, gridspec_kw=dict(wspace=0.07))
    for ax, (gname, types) in zip(axs, GROUPS):
        ax.axvspan(*win, color=BAND, lw=0, zorder=0)
        for t in types:
            f = F.lowest(t, mu0, dmu)
            env = np.min([f[q][0] + q * EF for q in f], axis=0)
            qa = np.array([min(f, key=lambda q: f[q][0] + q * e) for e in EF])
            ax.plot(EF, env, color=DEF[t], lw=1.3, label=LAB[t], zorder=3)
            for i in np.where(np.diff(qa) != 0)[0]:
                ax.plot(EF[i], env[i], "o", ms=3.4, color=DEF[t], mec="white", mew=0.5, zorder=4)
        ax.axvline(efsc, color=INK2, ls="--", lw=0.8, zorder=2)
        ax.set_xlim(0, fe.EG); ax.set_ylim(-0.5, 6.0); ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_xlabel(r"$E_F-E_\mathrm{VBM}$ (eV)")
        # legend above the panel, with the group name as its title: inside the axes it hid parts of the lines
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.4, columnspacing=1.0, borderaxespad=0.25,
                  fontsize=8.5, title=gname, title_fontsize=9.5, labelspacing=0.3)
    axs[0].set_ylabel("Formation energy (eV)")
    # label of the shaded E_F range: bottom-left corner of the band in the Cl-antisite panel, free of lines at both conditions
    axs[1].text(win[0] + 0.07, -0.43, r"$E_F$" + "\nwindow", fontsize=8, color=INK, ha="left", va="bottom", linespacing=1.0)
    # no title line above the panels: the condition (tag) is stated in the caption (co-author revision, 2026-12-18)
    save(fig, name, width=PAGE_W)


draw(round(N["dmu_Cl_gas800"], 2), "fig2_formation", r"Cl$_2$ gas, 800 K, 1 atm ($\Delta\mu_\mathrm{Cl}=%.2f$ eV)" % N["dmu_Cl_gas800"])
draw(xB, "figS2_formation_reducing", r"YbCl$_2$ limit ($\Delta\mu_\mathrm{Cl}=%.2f$ eV)" % xB)

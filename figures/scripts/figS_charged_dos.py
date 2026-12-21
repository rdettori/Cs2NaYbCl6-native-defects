#!/usr/bin/env python3
"""Fig. S (charged states): DOS of the 16 closed-shell charged defect states used in the formation energies, against the pristine supercell
(grey), per formula unit, 2x2x2 k grid with 1550 bands (analysis/data/dos/<run>.dos, merged NSCF batches; first line holds EFermi).
Energies referred to the valence edge E_v of each run (edge of the Cl 3p band, same rule as Fig. 7); dotted line: Fermi energy of the
charged cell (states below it are occupied, shaded)."""
import re
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter1d
from paper_style import *

DD = FE / "data/dos"; HOST = PROJECT / "calculations/host_supercell_2x2x2/CNYC.dos"; NFU = 32
def readdos(p):
    ef = float(re.search(r"EFermi\s*=\s*([-\d.]+)", open(p).readline())[1]); d = np.loadtxt(p); return d[:, 0], d[:, 1], ef
def vedge(E, g, thr=100.0, merge=0.4, sig=0.05):
    gs = gaussian_filter1d(g, sig / (E[1] - E[0])); sel = (E > -12) & (E < 0); Es = E[sel][np.argmax(g[sel])]
    on = gs > thr; blocks = []; i = 0
    while i < len(E):
        if on[i]:
            j = i
            while j + 1 < len(E) and on[j + 1]: j += 1
            blocks.append([E[i], E[j]]); i = j + 1
        else: i += 1
    blocks = [b for b in blocks if b[0] > Es + 2.0]; cur = blocks[0]
    for b in blocks[1:]:
        if b[0] - cur[1] < merge: cur[1] = b[1]
        else: break
    return cur[1]
En, gh, _ = readdos(HOST); xh = En - vedge(En, gh); gh = gh / NFU
files = [("V_Cl_site0064_qp1", r"V$_\mathrm{Cl}^{+}$", "V_Cl"), ("V_Cs_site0000_qm1", r"V$_\mathrm{Cs}^{-}$", "V_Cs"),
         ("V_Na_site0256_qm1", r"V$_\mathrm{Na}^{-}$", "V_Na"), ("V_Yb_site0288_qm3", r"V$_\mathrm{Yb}^{3-}$", "V_Yb"),
         ("Cl_on_Cs_site0000_qm2", r"Cl$_\mathrm{Cs}^{2-}$", "Cl_Cs"), ("Cl_on_Na_site0256_qm2", r"Cl$_\mathrm{Na}^{2-}$", "Cl_Na"),
         ("Cl_on_Yb_site0288_qm4", r"Cl$_\mathrm{Yb}^{4-}$", "Cl_Yb"), ("Cs_on_Yb_site0288_qm2", r"Cs$_\mathrm{Yb}^{2-}$", "Cs_Yb"),
         ("Na_on_Yb_site0288_qm2", r"Na$_\mathrm{Yb}^{2-}$", "Na_Yb"), ("Yb_on_Na_site0256_qp2", r"Yb$_\mathrm{Na}^{2+}$", "Yb_Na"),
         ("Cl_i_00_qm1", r"Cl$_i^{-}$ (split)", "Cl_i"), ("Cl_i_02_qm1", r"Cl$_i^{-}$ (second site)", "Cl_i"),
         ("Cs_i_02_qp1", r"Cs$_i^{+}$", "Cs_i"), ("Na_i_02_qp1", r"Na$_i^{+}$", "Na_i"),
         ("Yb_i_V2_qp3", r"Yb$_i^{3+}$ (V2 void)", "Yb_i"), ("Yb_i_02_qp3", r"Yb$_i^{3+}$ (second site)", "Yb_i")]
fig = plt.figure(figsize=(PAGE, 5.6)); gs = GridSpec(4, 4, figure=fig, hspace=0.10, wspace=0.07)
for k, (f, lab, t) in enumerate(files):
    ax = fig.add_subplot(gs[k // 4, k % 4]); E, g, ef = readdos(DD / f"{f}.dos"); ev = vedge(E, g); x = E - ev; g = g / NFU
    ax.fill_between(xh, gh, color=GRID, lw=0); ax.plot(x, g, color=DEF[t], lw=0.8)
    occ = (x < ef - ev) & (x > 0.1); ax.fill_between(x[occ], g[occ], color=DEF[t], alpha=0.35, lw=0)
    ax.axvline(ef - ev, color=INK2, lw=0.6, ls=":")   # Fermi energy of the charged cell: states below it are occupied
    ax.set_xlim(-1.0, 6.5); ax.set_ylim(0, 3.0)
    ax.text(0.97, 0.92, lab, transform=ax.transAxes, fontsize=9, color=INK, ha="right", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    if k % 4: ax.set_yticklabels([])
    else: ax.set_ylabel("DOS (states/eV/f.u.)", fontsize=9)
    if k < 12: ax.set_xticklabels([])
    else: ax.set_xlabel(r"$E-E_\mathrm{v}$ (eV)")
save(fig, "figS_charged_dos", width=PAGE_W)

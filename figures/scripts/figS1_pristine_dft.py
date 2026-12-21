#!/usr/bin/env python3
"""Fig. S1: electronic structure of pristine Cs2NaYbCl6 from DFT (PBE) at the DFT-relaxed geometry.
(a) band structure of the primitive cell (281 k points), (b) DOS of the primitive cell (13x13x13 grid), (c) DOS of the
320-atom supercell (2x2x2 grid, 1550 bands) per formula unit. Energies referred to the valence edge of each DOS
(start of the first empty window wider than 1 eV above the valence band). Data: calculations/host_primitive_cell,
calculations/host_supercell_2x2x2."""
import numpy as np
from paper_style import *

D = PROJECT / "calculations"
NK, NFU = 281, 32


def read_dos(p):
    d = np.loadtxt(p); return d[:, 0], d[:, 1]


def valence_edge(E, g, thr=1e-2):
    m = (g < thr) & (E > 0.0); i = 0
    while i < len(E):
        if m[i]:
            j = i
            while j + 1 < len(E) and m[j + 1]: j += 1
            if E[j] - E[i] > 1.0: return E[i]
            i = j + 1
        else: i += 1
    raise ValueError("no gap found")


E, g = read_dos(D / "host_primitive_cell/CNYC.dos"); e0 = valence_edge(E, g)
a = np.loadtxt(D / "host_primitive_cell/CNYC_bands.dat.gnu"); k = a[:, 0].reshape(-1, NK)[0]; bands = a[:, 1].reshape(-1, NK)
Es, gs = read_dos(D / "host_supercell_2x2x2/CNYC.dos"); es0 = valence_edge(Es, gs)
fig = plt.figure(figsize=(PAGE, 3.0))
G = fig.add_gridspec(1, 3, width_ratios=[3.0, 1.0, 1.0], wspace=0.06)
axb = fig.add_subplot(G[0]); axd = fig.add_subplot(G[1], sharey=axb); axs = fig.add_subplot(G[2], sharey=axb)
for b in bands: axb.plot(k, b - e0, color=INK, lw=0.8)
axd.plot(g, E - e0, color=INK, lw=0.8); axs.plot(gs / NFU, Es - es0, color=INK, lw=0.8)
idx = [0, 40, 80, 120, 160, 200, 240, 280]
for i in idx: axb.axvline(k[i], color=MUTED, lw=0.4, zorder=0)
axb.set_xticks(k[idx]); axb.set_xticklabels([r"$\Gamma$", "X", "U", "K", r"$\Gamma$", "L", "W", "X"]); axb.tick_params(axis="x", top=False)
axb.set_xlim(k[0], k[-1]); axb.set_ylim(-7, 9); axb.set_ylabel(r"$E-E_\mathrm{v}$ (eV)")
for ax in (axd, axs):
    ax.set_xlim(0, 160); ax.set_xlabel("DOS (states/eV/f.u.)"); ax.tick_params(labelleft=False)
for ax, t in ((axb, "(a) primitive cell, bands"), (axd, "(b) primitive cell"), (axs, "(c) 320-atom cell")):
    ax.set_title(t, loc="left", fontsize=9.5, pad=3); ax.axhline(0, color=MUTED, lw=0.4, zorder=0)
save(fig, "figS1_pristine_dft", width=PAGE_W)

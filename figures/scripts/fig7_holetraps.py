#!/usr/bin/env python3
"""Fig. 7: (a)-(c) DOS of the neutral hole-carrying defects (ground state, solid; metastable Cl2 structure of Cl_Cs0 and H centre of
Cl_i0, dashed) per formula unit, 2x2x2 k grid, against the pristine supercell (grey); insets zoom on the gap. (d) Formation energy of
Cl_Cs versus E_F (Cl2 gas, 800 K) for q = 0, -1, -2: the (0/-) and (-/2-) levels are inverted (negative U). Data: analysis/data/dos,
calculations/host_supercell_2x2x2, fe.py/fe_final.py. Ported from talk/coautori/fig_scripts (English labels)."""
import sys
import numpy as np
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
from paper_style import *
N = jload(DATA / "numbers.json")
fe, F, mu0, dmu_at, xB = energetics()
GRIDC = GRID
DD = FE / "data/dos"; HOST = PROJECT / "calculations/host_supercell_2x2x2/CNYC.dos"

def readdos(p):
    d = np.loadtxt(p); return d[:, 0], d[:, 1]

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
NFU, XL = 32, (-1.2, 6.8)   # per formula unit and same x window as the defect DOS of part 1 (c_dosdef, y range 0-40)
En, gh = readdos(HOST); xh = En - vedge(En, gh); gh = gh / NFU; gmax = gh[(xh > XL[0]) & (xh < XL[1])].max()
pairs = [("Cl_on_Cs_site0000@neutral", "BENCH_Cl_on_Cs_site0000", r"Cl$_\mathrm{Cs}^0$: Cl$_3$ unit"),
         (None, "Cl_on_Yb_site0288@neutral", r"Cl$_\mathrm{Yb}^0$: Cl$_5$ unit"),
         ("Cl_i_00@neutral", "Cl_i_00_dist", r"Cl$_i^0$: three-center unit")]
ZX, ZY = (0.1, 4.7), (0, 3.0)   # zoom on the gap: same window and y range in every panel
fig = plt.figure(figsize=(PAGE, 2.1)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.08)
axs = [fig.add_subplot(gs[0, 0])]; axs += [fig.add_subplot(gs[0, k], sharey=axs[0]) for k in (1, 2)]; axn = fig.add_subplot(gs[0, 3])
for a in axs[1:]: plt.setp(a.get_yticklabels(), visible=False)
for k, (ax, (old, new, title)) in enumerate(zip(axs, pairs)):
    ins = ax.inset_axes([0.16, 0.30, 0.60, 0.62])
    for a in (ax, ins): a.fill_between(xh, gh, color=GRID, lw=0)
    col = DEF[["Cl_Cs", "Cl_Yb", "Cl_i"][k]]
    if old:
        E, g = readdos(DD / f"{old}.dos"); x = E - vedge(E, g); g = g / NFU
        for a in (ax, ins): a.plot(x, g, color="#e0702b", lw=0.8, ls="--")
        gmax = max(gmax, g[(x > XL[0]) & (x < XL[1])].max())
    E, g = readdos(DD / f"{new}.dos"); x = E - vedge(E, g); g = g / NFU
    for a in (ax, ins): a.plot(x, g, color=col, lw=0.9)
    gmax = max(gmax, g[(x > XL[0]) & (x < XL[1])].max())
    w = (x > 0.15) & (x < 4.4); print(f"  {new}: highest in-gap peak {g[w].max():.2f} states/eV/f.u.")
    ax.set_xlim(*XL); ax.set_ylim(0, 40); ax.set_xlabel(r"$E-E_\mathrm{v}$ (eV)"); ax.set_xticks([0, 2, 4, 6])
    ax.set_title(title, fontsize=9, pad=2.5, loc="right")   # right-aligned: clear of the panel label
    ax.add_patch(plt.Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec=MUTED, lw=0.6, ls=":", zorder=6))
    ins.set_xlim(*ZX); ins.set_ylim(*ZY); ins.set_xticks([1, 2, 3, 4]); ins.set_yticks([0, 1, 2, 3])
    ins.yaxis.tick_right(); ins.tick_params(labelsize=8, length=1.5, pad=1); ins.set_facecolor("white")
    for sp_ in ins.spines.values(): sp_.set_color(MUTED); sp_.set_linewidth(0.5)
    ins.text(0.97, 0.93, "gap zoom", transform=ins.transAxes, ha="right", va="top", fontsize=8, color=INK)
axs[0].set_ylabel("DOS (states/eV/f.u.)")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GRID, lw=0), Line2D([], [], color=INK, lw=1.0),
                    Line2D([], [], color="#e0702b", lw=1.0, ls="--")],
           labels=["pristine", "ground state", r"metastable (Cl$_2$, H center)"],
           loc="upper center", ncol=3, bbox_to_anchor=(0.40, 1.05), fontsize=8.5)
print(f"  highest peak in the window {gmax:.1f} states/eV/f.u. (y range 0-40)")


f = F.lowest("Cl_Cs", mu0, dmu_at(round(N["dmu_Cl_gas800"], 2)))
EF = np.linspace(0.8, 2.0, 400)
ax = axn
sty = {0: ("#d62728", "-", "$q=0$ (Cl$_3$ unit)"), -1: ("#7a7a7a", "--", "$q=-1$"), -2: ("#0d366b", "-", "$q=-2$")}
ENV = "#fbefb8"   # pale yellow, a color used nowhere else in the paper figures
env = np.min([f[q][0] + q * EF for q in (0, -1, -2)], axis=0)
ax.fill_between(EF, f[0][0] - 0.9, env, color=ENV, lw=0, zorder=0, label="lowest $E_f$")
for q in (0, -1, -2):
    c, ls, lab = sty[q]; ax.plot(EF, f[q][0] + q * EF, color=c, ls=ls, lw=1.6, label=lab)
e = {q: f[q][0] for q in f}
l01, l12, l02 = e[-1] - e[0], e[-2] - e[-1], (e[-2] - e[0]) / 2
for x, q in ((l01, 0), (l12, -1)): ax.plot(x, f[q][0] + q * x, "o", ms=4, color="#7a7a7a", mfc="white", zorder=5)
ax.plot(l02, f[0][0], "o", ms=5.5, color="#d62728", zorder=6)
ax.annotate(f"(0/2$-$) {l02:.2f} eV", xy=(l02, f[0][0]), xytext=(0.84, f[0][0] - 0.62), fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", lw=0.6, color=INK))
ax.text(l12 + 0.03, f[-1][0] - l12 + 0.1, f"($-$/2$-$) {l12:.2f}", ha="left", va="bottom", fontsize=8, color=INK)
ax.text(l01 + 0.03, f[0][0] + 0.06, f"(0/$-$) {l01:.2f}", ha="left", va="bottom", fontsize=8, color=INK)
ax.set_xlim(0.8, 2.0); ax.set_ylim(f[0][0] - 0.9, f[0][0] + 1.45)
ax.set_xlabel(r"$E_F-E_\mathrm{VBM}$ (eV)"); ax.set_ylabel(r"$E_f$ of Cl$_\mathrm{Cs}$ (eV)", labelpad=1); ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
ax.legend(fontsize=8, loc="upper right", handlelength=1.6, labelspacing=0.3, borderaxespad=0.3)
print(f"  Cl_Cs levels (0/-) {l01:.3f}, (-/2-) {l12:.3f}, (0/2-) {l02:.3f}, U {l12 - l01:.3f}")


for k, a in enumerate(list(axs) + [axn]):
    a.text(0.0, 1.015, "(%s)" % "abcd"[k], transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
save(fig, "fig7_holetraps", width=PAGE_W)

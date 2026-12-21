#!/usr/bin/env python3
"""Fig. S (orbital character, Cl5): the two empty states of Cl_Yb0 (bands 1279 and 1280 of a Gamma-only NSCF from the relaxed density,
analysis/data/qe_outputs/Cl_on_Yb_site0288_orbital_sigma). psi = sign*sqrt(|.|) of pp.x plot_num = 7 (lsign), cubic interpolation (orbital5.py)
-> analysis/data/orbital_sigma/psi5_plane.npz. The two states are split by 4.6 meV and already aligned with the two Cl-Cl-Cl
axes of the square-planar unit (rotation of 0.6 % applied, fa: axis u = Cl97-Cl289-Cl145, fb: axis v = Cl105-Cl289-Cl193).
(a), (b) psi in the plane of the five Cl atoms, each normalized to its largest value; (c) psi along its own axis, central Cl at 0."""
import numpy as np
from paper_style import *
d = np.load(PROJECT / "analysis/data/orbital_sigma/psi5_plane.npz")
X, Y, sp, px, py, pz = d["X"], d["Y"], d["sp"], d["px"], d["py"], d["pz"]
POS, NEG = "#c0392b", "#2c6fb0"
fig = plt.figure(figsize=(PAGE, 2.35))
axa = fig.add_axes([0.00, 0.03, 0.31, 0.88]); axb = fig.add_axes([0.32, 0.03, 0.31, 0.88]); cax = fig.add_axes([0.635, 0.13, 0.01, 0.66])
axc = fig.add_axes([0.74, 0.17, 0.26, 0.62])   # lower than (a), (b): room for the legend above the panel
cl = [i for i in range(len(sp)) if sp[i] == "Cl" and abs(pz[i]) < 0.1 and np.hypot(px[i], py[i]) < 2.6]
for ax, key, lab, axis in ((axa, "fa", "(a)", "u"), (axb, "fb", "(b)", "v")):
    f = d[key] / np.abs(d[key]).max()
    cf = ax.contourf(X, Y, f, levels=np.linspace(-1, 1, 41), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.contour(X, Y, f, levels=[-0.75, -0.5, -0.25, 0.25, 0.5, 0.75], colors=INK2, linewidths=0.35, alpha=0.6)
    near = np.min([np.hypot(X - px[i], Y - py[i]) for i in cl], axis=0) < 1.9
    ax.contour(X, Y, np.ma.array(f, mask=~near), levels=[0.0], colors=INK, linewidths=0.6, linestyles="--")
    cen = min(cl, key=lambda i: px[i] ** 2 + py[i] ** 2)
    for t in cl:
        if t != cen: ax.plot([px[cen], px[t]], [py[cen], py[t]], color=INK, lw=0.9, zorder=3)
    for i in range(len(sp)):
        if abs(pz[i]) > 0.8 or abs(px[i]) > 4.4 or abs(py[i]) > 4.4: continue
        ax.scatter(px[i], py[i], s=110 if sp[i] == "Cl" else 34, color=ELEM[sp[i]], edgecolor=INK, lw=0.6, zorder=4, alpha=1.0 if abs(pz[i]) < 0.1 else 0.55)
    ax.set_xlim(-4.0, 4.0); ax.set_ylim(-4.0, 4.0); ax.set_aspect("equal"); ax.axis("off")
    ax.text(-3.95, 3.95, lab, ha="left", va="top", fontsize=10, fontweight="bold", color=INK)
    ax.text(3.95, 3.95, r"$\sigma^*$ along " + ("$x$" if axis == "u" else "$y$"), ha="right", va="top", fontsize=8.5, color=INK)
axa.plot([-3.8, -2.8], [-3.7, -3.7], color=INK, lw=1.0); axa.text(-3.3, -3.5, "1 Å", ha="center", va="bottom", fontsize=8.5, color=INK)
cb = fig.colorbar(cf, cax=cax, ticks=[-1, 0, 1]); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=8.5, length=2); cax.set_title(r"$\psi$", fontsize=9.5, pad=3)
s = d["s"]; ok = (np.abs(s) <= 1.45)
RC = 0.25
for key, line, L, col, ls, lab in (("fa", d["a_u"], float(d["du"]), INK, "-", r"(a) along $x$"), ("fb", d["b_v"], float(d["dv"]), MUTED, "--", r"(b) along $y$")):
    x = s[ok] * L; y = line[ok] / np.abs(d[key]).max()
    y = y * np.sign(y[np.argmin(np.abs(x - 0.6))])   # global sign is arbitrary: positive lobe at +0.6 A in both profiles
    core = np.min([np.abs(x - xa) for xa in (-L, 0.0, L)], axis=0) < RC
    axc.plot(x, np.where(core, np.nan, y), color=col, lw=0.9, ls=ls, label=lab)
    for x0, x1 in ((-L, 0.0), (0.0, L)):
        m = (x > x0 + 0.3) & (x < x1 - 0.3); xs, ys = x[m], y[m]; k = np.where(np.diff(np.sign(ys)) != 0)[0]
        if len(k):
            k = k[0]; xz = xs[k] - ys[k] * (xs[k + 1] - xs[k]) / (ys[k + 1] - ys[k]); axc.plot(xz, 0, "o", ms=3, mfc="white", mec=col, mew=0.7, zorder=5)
L0 = float(d["du"])
for xa in (-L0, 0.0, L0):
    axc.axvspan(xa - RC, xa + RC, color="#ececec", lw=0, zorder=0); axc.axvline(xa, color=ELEM["Cl"], lw=0.8, ls=":")
    axc.text(xa, 1.14, "Cl", ha="center", va="bottom", fontsize=8.5, color=INK)
axc.axhline(0, color=MUTED, lw=0.5); axc.set_ylim(-1.1, 1.1); axc.set_yticks([-1, 0, 1]); axc.set_xlim(-1.45 * L0, 1.45 * L0)
axc.set_xlabel("position along the axis (Å)", labelpad=1); axc.set_ylabel(r"$\psi$ (normalized)", labelpad=1)
axc.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=2, handlelength=1.8, columnspacing=1.0, borderaxespad=0.0)   # above the Cl markers: inside it hid the profiles
axc.text(-0.02, 1.03, "(c)", transform=axc.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")
save(fig, "figS_sigma_Cl5", width=PAGE_W)

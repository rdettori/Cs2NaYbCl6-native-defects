#!/usr/bin/env python3
"""Fig. S (orbital character): lowest empty state of Cl_Cs0 (Cl3 unit) at Gamma, band 1280. psi is real at Gamma: psi = sign * sqrt(|sign*|psi|^2|)
on the FFT grid from pp.x (plot_num = 7, lsign), cubic interpolation -> analysis/data/orbital_sigma/psi_plane.npz.
(a) psi in the plane of the three Cl atoms, normalized to its largest value (global sign arbitrary); (b) psi along Cl148 - Cl1 - Cl58.
Within ~0.25 A of a nucleus the pp.x quantity includes the ultrasoft augmentation: covered by the atom markers in (a), greyed in (b)."""
import numpy as np
from paper_style import *
DATA = PROJECT / "analysis/data/orbital_sigma"
POS, NEG = "#c0392b", "#2c6fb0"
d = np.load(DATA / "psi_plane.npz")
X, Y = d["X"], d["Y"]; scale = np.abs(d["psi"]).max(); psi = d["psi"] / scale
sp, px, py, pz = d["sp"], d["px"], d["py"], d["pz"]
cl = [i for i in range(len(sp)) if sp[i] == "Cl" and abs(pz[i]) < 0.1]
cen = min(cl, key=lambda i: px[i] ** 2 + py[i] ** 2); ter = sorted([i for i in cl if i != cen], key=lambda i: px[i])

fig = plt.figure(figsize=(4.75, 1.95))
ax = fig.add_axes([0.0, 0.0, 0.56, 1.0]); bx = fig.add_axes([0.715, 0.17, 0.285, 0.74])

# (a) psi in the Cl3 plane
cf = ax.contourf(X, Y, psi, levels=np.linspace(-1, 1, 41), cmap="RdBu_r", vmin=-1, vmax=1)
try:
    cf.set_rasterized(True)          # matplotlib >= 3.8: ContourSet is a Collection
except AttributeError:
    for c in cf.collections: c.set_rasterized(True)
ax.contour(X, Y, psi, levels=[-0.75, -0.5, -0.25, 0.25, 0.5, 0.75], colors=INK2, linewidths=0.35, alpha=0.6)
near = np.min([np.hypot(X - px[i], Y - py[i]) for i in cl], axis=0) < 1.9     # nodal lines only where the orbital lives
ax.contour(X, Y, np.ma.array(psi, mask=~near), levels=[0.0], colors=INK, linewidths=0.6, linestyles="--")
for t in ter: ax.plot([px[cen], px[t]], [py[cen], py[t]], color=INK, lw=0.9, zorder=3)
for i in range(len(sp)):
    if abs(pz[i]) > 0.8 or abs(px[i]) > 4.4 or abs(py[i]) > 2.9: continue
    inplane = abs(pz[i]) < 0.1
    ax.scatter(px[i], py[i], s=150 if sp[i] == "Cl" else 34, color=ELEM[sp[i]], edgecolor=INK, lw=0.6, zorder=4,
               alpha=1.0 if inplane else 0.55)
    dy = -0.62 if sp[i] == "Cl" else 0.44
    ax.text(px[i], py[i] + dy, sp[i], ha="center", va="center", fontsize=8.5, color=INK, zorder=5)
def s_node(line):   # fractional position of the zero crossing between the central and the terminal Cl
    m = (d["s"] > 0.1) & (d["s"] < 0.9); ss, yy = d["s"][m], line[m]; k = np.where(np.diff(np.sign(yy)) != 0)[0][0]
    return ss[k] - yy[k] * (ss[k + 1] - ss[k]) / (yy[k + 1] - yy[k])
SN = {148: s_node(d["line148"]), 58: s_node(d["line58"])}
for t in ter:   # nodes between the bonded atoms, at the zero crossing of the bond profile
    f = SN[int(d["idx"][t])]; mx, my = px[cen] + f * (px[t] - px[cen]), py[cen] + f * (py[t] - py[cen])
    out = -1 if px[t] < px[cen] else 1   # label on the outer side of the arrow: the nodal line runs on its inner side
    ax.annotate("node", xy=(mx, my + 0.05), xytext=(mx + 0.04 * out, my + 1.05), ha="right" if out < 0 else "left", va="bottom",
                fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=0, shrinkB=1.5, mutation_scale=6,
                                relpos=(1.0, 0.0) if out < 0 else (0.0, 0.0)))
ax.set_xlim(-4.4, 4.4); ax.set_ylim(-2.9, 2.9); ax.set_aspect("equal"); ax.axis("off")
ax.plot([-4.2, -3.2], [-2.7, -2.7], color=INK, lw=1.0); ax.text(-3.7, -2.5, "1 Å", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.text(-4.35, 2.8, "(a)", ha="left", va="top", fontsize=10, fontweight="bold", color=INK)
cax = fig.add_axes([0.575, 0.12, 0.012, 0.70])
cb = fig.colorbar(cf, cax=cax, ticks=[-1, 0, 1]); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=8.5, length=2)
cax.set_title(r"$\psi$", fontsize=9.5, pad=3)

# (b) psi along the path Cl148 - Cl1 - Cl58 (central Cl at 0)
s = d["s"]; ok = (s >= 0) & (s <= 1.45)
dl, dr = float(d["d148"]), float(d["d58"])
x = np.concatenate([-(s[ok] * dl)[::-1], (s[ok] * dr)[1:]])
y = np.concatenate([d["line148"][ok][::-1], d["line58"][ok][1:]]) / scale
bx.axhline(0, color=MUTED, lw=0.5)
RC = 0.25   # within ~0.25 A of a nucleus pp.x output is not a clean orbital amplitude (ultrasoft augmentation)
core = np.min([np.abs(x - xa) for xa in (-dl, 0.0, dr)], axis=0) < RC
bx.plot(x, np.where(core, np.nan, y), color=INK, lw=0.9)
bx.plot(x, np.where(core, y, np.nan), color=MUTED, lw=0.6)
for xa in (-dl, 0.0, dr): bx.axvspan(xa - RC, xa + RC, color="#ececec", lw=0, zorder=0)
bx.fill_between(x, 0, y, where=(y >= 0) & ~core, color=POS, alpha=0.35, lw=0, interpolate=True)
bx.fill_between(x, 0, y, where=(y < 0) & ~core, color=NEG, alpha=0.35, lw=0, interpolate=True)
for xa in (-dl, 0.0, dr):
    bx.axvline(xa, color=ELEM["Cl"], lw=0.8, ls=":")
    bx.text(xa, 1.14, "Cl", ha="center", va="bottom", fontsize=8.5, color=INK)
nodes = []
for x0, x1 in ((-dl, 0.0), (0.0, dr)):    # zero crossings between the atoms
    m = (x > x0 + 0.3) & (x < x1 - 0.3); xs, ys = x[m], y[m]; k = np.where(np.diff(np.sign(ys)) != 0)[0][0]
    xz = xs[k] - ys[k] * (xs[k + 1] - xs[k]) / (ys[k + 1] - ys[k]); nodes.append(xz)
    bx.plot(xz, 0, "o", ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=5)
bx.set_xlim(x.min(), x.max()); bx.set_ylim(-1.1, 1.1); bx.set_yticks([-1, 0, 1])
bx.set_xlabel("position along the unit (Å)", labelpad=1); bx.set_ylabel(r"$\psi$ (normalized)", labelpad=1)
bx.text(-0.02, 1.03, "(b)", transform=bx.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold", color=INK)   # outside the axes: clear of the Cl marker lines
save(fig, "figS_sigma_Cl3", width=0.8 * PAGE_W)   # \includegraphics[width=0.8\textwidth]
print( f"| bonds {dl:.3f} {dr:.3f} A | nodes at {nodes[0]:.2f} and {nodes[1]:.2f} A "
      f"(fractions {-nodes[0]/dl:.2f}, {nodes[1]/dr:.2f} from the central Cl)")

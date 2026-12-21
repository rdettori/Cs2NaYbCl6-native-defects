#!/usr/bin/env python3
"""Fig. 6: local structure of the neutral hole-carrying defects (ground states) against the perfect crystal around the same centre.
Top row: bulk sites, with the future partners of the Cl unit outlined and their pristine distances (dashed). Bottom row: relaxed
defect (analysis/data/final_structures/*.final.json), Cl-Cl bonds shorter than 2.9 A with lengths. Projection on the plane of
the Cl unit; atoms within 7 A drawn, translucent unless part of the unit. Ported from talk/coautori/fig_scripts (English labels).
Revision 2026-12-18 (co-author comments): background atoms with fill opacity 0.42 and a thin dark outline (were 0.13, no outline),
unit atoms with a thicker black outline, larger black labels, bond labels placed on the free side of each bond."""
import sys
import numpy as np
import matplotlib
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
from paper_style import *
N = jload(DATA / "numbers.json")
sys.path.insert(0, str(FE / "scripts"))
from scipy.optimize import linear_sum_assignment
from matplotlib.patches import Circle
sys.path.insert(0, str(FE / "scripts"))
from isearch_lib import bulk, mic, center_of
BP, BS, BC = bulk(str(FE / "data/vtot/BULK_gamma.json")); REF = FE / "data/final_structures"
RAD = {"Cs": 0.95, "Na": 0.55, "Yb": 0.62, "Cl": 0.62}      # drawing radii (A)
R_SHOW, R_VIEW, ALPHA_BG = 7.0, 4.9, 0.42   # atoms drawn within R_SHOW, axes cropped to +-R_VIEW; fill opacity of the background atoms
# (0.13 until 2026-12-18: too faint in print; background atoms now also carry a thin outline in a darker shade of their color)
CASES2 = [("BENCH_Cl_on_Cs_site0000", r"Cl$_\mathrm{Cs}^0$: Cl$_3$ unit", "Cs site"),
          ("Cl_on_Yb_site0288", r"Cl$_\mathrm{Yb}^0$: square-planar Cl$_5$", r"YbCl$_6$ octahedron"),
          ("Cl_i_00_dist", r"Cl$_i^0$: three-center Cl$_3$", "interstitial site")]

def assign(X, sp):
    """Map defect atoms to bulk sites species by species; return {defect index: bulk index} and the unmatched indices."""
    amap, extra_d, free_b = {}, [], []
    for e in set(sp) | set(BS):
        di = np.where(sp == e)[0]; bi = np.where(BS == e)[0]
        if len(di) == 0 or len(bi) == 0:
            extra_d += list(di); free_b += list(bi); continue
        D = np.array([[np.linalg.norm(mic(X[i] - BP[j], BC)) for j in bi] for i in di])
        r, c = linear_sum_assignment(D)
        for a, b in zip(r, c): amap[di[a]] = bi[b]
        extra_d += [di[k] for k in range(len(di)) if k not in r]; free_b += [bi[k] for k in range(len(bi)) if k not in c]
    return amap, extra_d, free_b

def disc(ax, xy, e, alpha, z, hl=False, ls="-"):
    rgb = matplotlib.colors.to_rgb(ELEM[e]); dark = tuple(0.45 * c for c in rgb)   # outline of the background atoms
    if hl:     # atoms of the bonded unit (and the sites they come from): opaque, thick black outline
        ax.add_patch(Circle(xy, RAD[e], fc=rgb, ec=INK, lw=1.4, zorder=z, ls=ls))
    else:      # background atoms: translucent fill, thin dark outline
        ax.add_patch(Circle(xy, RAD[e], fc=rgb + (alpha,), ec=dark + (0.9,), lw=0.45, zorder=z, ls=ls))

LABELS, OBST = {}, {}   # per axes: pending bond labels (midpoint, normal, text) and points the labels must stay away from

def boxlab(ax, xy, text):
    ax.text(xy[0], xy[1], text, fontsize=8.5, ha="center", va="center", zorder=60, color=INK,
            bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.5))

def bondlab(ax, p, q, text, dashed=False, along=0.0):
    """Bond p-q; its length label is placed later (place_labels): beside the midpoint, shifted by along (A) toward q, on the
    side of the bond that is farther from the other atoms, markers, bonds and labels of the panel."""
    ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=1.8 if not dashed else 1.1, ls="-" if not dashed else (0, (3, 2)), zorder=40)
    if text is None: return
    t = (q - p) / np.linalg.norm(q - p)
    LABELS.setdefault(ax, []).append((np.array(p, float), np.array(q, float), (p + q) / 2 + along * t, np.array([-t[1], t[0]]), text))

def place_labels(off=0.98):
    for ax, labs in LABELS.items():
        placed = []
        for p, q, mid, nrm, text in labs:
            obst = [np.asarray(o, float) for o in OBST.get(ax, [])] + [(a + b) / 2 for a, b, _, _, _ in labs] + placed
            obst = [o for o in obst if min(np.linalg.norm(o - p), np.linalg.norm(o - q), np.linalg.norm(o - (p + q) / 2)) > 1e-6]
            score = lambda c: min([np.linalg.norm(c - o) for o in obst] or [0.0])
            best = max((mid + off * nrm, mid - off * nrm), key=score); boxlab(ax, best, text); placed.append(best)

fig, axs = plt.subplots(2, 3, figsize=(PAGE * 0.74, PAGE * 0.74 * 2.55 / 3.6), gridspec_kw=dict(hspace=0.16, wspace=0.05))
for k, (n, title, ptitle) in enumerate(CASES2):
    d = jload(REF / f"{n}.final.json"); X = np.array(d["pos"]); sp = np.array(d["sp"])
    c, _ = center_of(X, sp, BP, BS, BC)
    rD = np.linalg.norm(mic(X - c, BC), axis=1); nearD = np.where(rD < R_SHOW + 1.0)[0]
    RD = {i: c + mic(X[i] - c, BC) for i in nearD}
    cl = [i for i in nearD if sp[i] == "Cl"]
    unit = sorted({i for i in cl for j in cl if i != j and np.linalg.norm(RD[i] - RD[j]) < 2.9})
    bonds = [(i, j) for a_, i in enumerate(unit) for j in unit[a_ + 1:] if np.linalg.norm(RD[i] - RD[j]) < 2.9]
    U = np.array([RD[i] for i in unit]); cen = U.mean(0); u_, s_, vt = np.linalg.svd(U - cen)
    if s_[1] < 0.2 * s_[0]:    # linear unit: plane through its axis and the nearest cation
        ax0 = vt[0]; cat = [i for i in nearD if sp[i] != "Cl"]
        v = RD[min(cat, key=lambda i: np.linalg.norm(RD[i] - cen))] - cen; v -= ax0 * (v @ ax0); v /= np.linalg.norm(v)
        vt = np.array([ax0, v, np.cross(ax0, v)])
    proj = lambda r: (r - cen) @ vt.T
    amap, extra_d, free_b = assign(X, sp)
    # ---- defect panel
    ax = axs[1, k]; QD = {i: proj(RD[i]) for i in nearD}
    for i in sorted(nearD, key=lambda i: QD[i][2]):
        if np.linalg.norm(QD[i]) > R_SHOW: continue
        hl = i in unit; disc(ax, QD[i][:2], sp[i], ALPHA_BG, 50 + QD[i][2] if hl else 10 + QD[i][2], hl=hl)
    Ld = [round(float(np.linalg.norm(RD[i] - RD[j])), 2) for i, j in bonds]; many = len(bonds) > 2 and len(set(Ld)) == 1
    cnt = {}
    for b_ in bonds:
        for a_ in b_: cnt[a_] = cnt.get(a_, 0) + 1
    hub = max(cnt, key=cnt.get)    # central atom of the unit
    QUAD = np.array([-1.62, -1.2])  # four equal bonds: one "4x" label in the lower-left quadrant, clear of bonds and atoms
    OBST[ax] = [QD[i][:2] for i in unit]
    for m_, (i, j) in enumerate(bonds):
        bondlab(ax, QD[i][:2], QD[j][:2], None if many else f"{Ld[m_]:.2f}", along=0.3 if i == hub else -0.3)   # away from the central atom
    if many: boxlab(ax, QD[hub][:2] + QUAD, f"4×{Ld[0]:.2f}")
    ax.set_title(title, fontsize=9.5, pad=2.5)
    # ---- pristine panel: bulk sites around the same centre, same projection
    ax = axs[0, k]; rB = np.linalg.norm(mic(BP - c, BC), axis=1); nearB = np.where(rB < R_SHOW + 1.0)[0]
    RB = {j: c + mic(BP[j] - c, BC) for j in nearB}; QB = {j: proj(RB[j]) for j in nearB}
    # defect unit atom -> pristine site: host Cl to their nearest Cl site; the added Cl (farthest from any Cl site) to the
    # vacated cation site for an antisite, or to no site (empty void) for an interstitial
    clsites = np.where(BS == "Cl")[0]
    dnear = {i: np.linalg.norm(mic(BP[clsites] - X[i], BC), axis=1) for i in unit}
    added = max(unit, key=lambda i: dnear[i].min())
    vac_cat = [j for j in free_b if BS[j] != "Cl"]
    partner = {i: (clsites[np.argmin(dnear[i])] if i != added else (vac_cat[0] if vac_cat else None)) for i in unit}
    print(f"    added Cl {dnear[added].min():.2f} A from the nearest Cl site; partner " + (BS[partner[added]] + " site" if partner[added] is not None else "void"))
    hlB = {j for j in partner.values() if j is not None}
    for j in sorted(nearB, key=lambda j: QB[j][2]):
        if np.linalg.norm(QB[j]) > R_SHOW: continue
        hl = j in hlB; disc(ax, QB[j][:2], BS[j], ALPHA_BG, 50 + QB[j][2] if hl else 10 + QB[j][2], hl=hl)
    PP = {i: (QB[partner[i]][:2] if partner[i] is not None else proj(RD[i])[:2]) for i in unit}
    OBST[ax] = [PP[i] for i in unit]
    if partner[added] is None:   # interstitial: mark where the extra Cl enters and show the host Cl pair it splits
        ax.add_patch(Circle(PP[added], RAD["Cl"], fc="none", ec=INK, lw=0.9, ls=(0, (2, 1.5)), zorder=55))
        h = [i for i in unit if i != added]
        for a_, i in enumerate(h):
            for j in h[a_ + 1:]:
                bondlab(ax, PP[i], PP[j], f"{np.linalg.norm(RB[partner[i]] - RB[partner[j]]):.2f}", dashed=True)
    else:                        # antisite: the cation that the Cl replaces, with its distances to the future partners
        Lp = [round(float(np.linalg.norm(RB[partner[i]] - RB[partner[j]])), 2) for i, j in bonds]; many = len(bonds) > 2 and len(set(Lp)) == 1
        for m_, (i, j) in enumerate(bonds):
            bondlab(ax, PP[i], PP[j], None if many else f"{Lp[m_]:.2f}", dashed=True, along=0.55 if i == hub else -0.55)   # away from the large cation
        if many: boxlab(ax, PP[hub] + QUAD, f"4×{Lp[0]:.2f}")
        jv = partner[added]; qv = proj(RB[jv])   # mark the vacated cation site in the defect panel when the Cl moved away from it
        if np.linalg.norm(RD[added] - RB[jv]) > 0.8:
            axs[1, k].add_patch(Circle(qv[:2], RAD[BS[jv]], fc="none", ec=INK, lw=1.0, ls=(0, (2, 1.5)), zorder=55))
            OBST[axs[1, k]].append(qv[:2])
            axs[1, k].text(qv[0], qv[1] - RAD[BS[jv]] - 0.3, f"{BS[jv]} site", fontsize=8.5, ha="center", va="top", color=INK, zorder=60,
                           bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.5))
    ax.set_title(ptitle, fontsize=9.5, pad=2.5)
    print(f"  {n}: unit {len(unit)} Cl, bonds " + ", ".join(f"{np.linalg.norm(RD[i] - RD[j]):.2f}" for i, j in bonds))
place_labels()
for ax in axs.ravel():
    ax.set_aspect("equal"); ax.set_xlim(-R_VIEW, R_VIEW); ax.set_ylim(-R_VIEW, R_VIEW); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(MUTED); s.set_linewidth(0.6)
axs[0, 0].set_ylabel("perfect crystal", fontsize=10, color=INK); axs[1, 0].set_ylabel("with the defect", fontsize=10, color=INK)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=c_, markersize=5, label=e) for e, c_ in ELEM.items()]
           + [Line2D([], [], color=INK, lw=1.6, label="Cl–Cl bond (Å)")],
           loc="upper center", bbox_to_anchor=(0.5, 0.095), ncol=6, fontsize=8.5, handletextpad=0.3, columnspacing=1.0, handlelength=1.6)
save(fig, "fig6_structures", width=0.74 * PAGE_W)   # \includegraphics[width=0.74\textwidth]

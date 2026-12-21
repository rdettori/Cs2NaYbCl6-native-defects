#!/usr/bin/env python3
"""Whole chemical-potential stability region of Cs2NaYbCl6 on one exact 2D map, and what dominates across it (2026-11-22).

Coordinates. All competing chlorides are charge balanced (Cs+, Na+, Yb3+, Cl-), so with
  u = dmu_Cs + dmu_Cl,  v = dmu_Na + dmu_Cl,  w = dmu_Yb + 3 dmu_Cl,  host: 2u + v + w = dH(host)
every competing-phase condition a dmu_Cs + b dmu_Na + c dmu_Yb + d dmu_Cl <= dH(P) (a + b + 3c = d) becomes
(a - 2c) u + (b - c) v <= dH(P) - c dH(host), with no dmu_Cl. The cation-ratio polygon is therefore the same at every
Cl activity; dmu_Cl enters only through the YbCl2 bound, w - dmu_Cl <= dH(YbCl2), a straight line that sweeps the polygon:
  dmu_Cl >= dmu_Cl,min(u, v) = dH(host) - dH(YbCl2) - 2u - v.
Plotted axes: x = u - dH(CsCl), y = v - dH(NaCl) (distance from CsCl and NaCl saturation, <= 0). The paper's CsCl+NaCl
line is the corner x = y = 0; NaCl Schottky pair cost = 1.343 eV + y, CsCl pair cost = 1.703 eV + x.
(a) polygon coloured by dmu_Cl,min (each point is a vertical segment dmu_Cl,min <= dmu_Cl <= 0 of the 3D region).
(b) at Cl2 gas, 1 atm, 800 K (dmu_Cl = -0.93 eV): largest acceptor (fill) and donor (hatch where Yb_Na) from the self-consistent
    Fermi level (fe.scfermi, same states, site counts and carriers as Fig. 3), with E_F contours.
Output: data/chempot_map.json, fig/extra_chempot_map.{pdf,png} (not used in the paper)."""
import contextlib, importlib.util, io, itertools, json, re, sys
import numpy as np
from matplotlib.path import Path as MPath
import matplotlib
from paper_style import *

fe, F, mu0, dmu_at, CLPOOR = energetics()
spec = importlib.util.spec_from_file_location("cp", str(FE / "scripts/chempot.py")); cp = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(cp)
KJ, KB = 96.4853, 8.617333e-5
dH = lambda c, e: e - sum(c[k] * mu0[k] for k in c)                       # with the fitted Cl and Yb references
H = dH({"Cs": 2, "Na": 1, "Yb": 1, "Cl": 6}, cp.EB)
PH = {n.split("_")[0]: (c, dH(c, cp.per_fu(n)[1])) for n, (c, _) in cp.phases.items()}
hC, hN = PH["CsCl"][1], PH["NaCl"][1]
HYB2 = -800.0 / KJ
# half-planes A [x, y] <= b in the plotted coordinates
cons = []
for name, (c, h) in PH.items():
    a, b, cc = c.get("Cs", 0), c.get("Na", 0), c.get("Yb", 0)
    A = np.array([a - 2 * cc, b - cc], float); cons.append((name, A, h - cc * H - A @ [hC, hN]))
verts = []
for (n1, A1, b1), (n2, A2, b2) in itertools.combinations(cons, 2):
    M = np.vstack([A1, A2])
    if abs(np.linalg.det(M)) < 1e-9: continue
    p = np.linalg.solve(M, [b1, b2])
    if all(A @ p <= b + 1e-6 for _, A, b in cons) and not any(np.allclose(p, q[0], atol=1e-5) for q in verts):
        verts.append((p, sorted({n for n, A, b in cons if abs(A @ p - b) < 1e-6})))
cen = np.mean([v[0] for v in verts], 0)
verts.sort(key=lambda v: np.arctan2(*(v[0] - cen)[::-1]))
POLY = np.array([v[0] for v in verts])
clmin = lambda x, y: H - HYB2 - 2 * (hC + x) - (hN + y)
print("dH(host) %.3f, dH(CsCl) %.3f, dH(NaCl) %.3f" % (H, hC, hN))
for p, ph in verts:
    print(f"  vertex x={p[0]:7.3f} y={p[1]:7.3f}  {'+'.join(ph):24s} dmu_Cl,min = {clmin(*p):6.3f}  "
          f"NaCl pair {1.343 + p[1]:.3f}  CsCl pair {1.703 + p[0]:.3f}")

# ---------------- (b) self-consistent Fermi level and dominant defects at Cl2 gas 800 K
DCL, T = -0.93, 800.0
def dmu_xy(x, y, dcl):
    u, v = hC + x, hN + y; w = H - 2 * u - v
    return {"Cs": u - dcl, "Na": v - dcl, "Yb": w - 3 * dcl, "Cl": dcl}
def family(b):
    m = re.match(r"V_(\w\w?)_site", b)
    if m: return "V_" + m.group(1)
    m = re.match(r"(\w\w?)_on_(\w\w?)_site", b)
    if m: return f"{m.group(1)}_{m.group(2)}"
    m = re.match(r"(\w\w?)_i_", b)
    return m.group(1) + "_i" if m else b
def state_point(x, y, dcl):
    """Self-consistent E_F; largest donor and acceptor family (charged states summed); log ratios for the panel (b) fills."""
    d = dmu_xy(x, y, dcl); EF = fe.scfermi(mu0, d, T); conc = {}
    for b in fe.states:
        for q in fe.states[b]:
            e = fe.Ef0(b, q, mu0, d) + q * EF
            if q != 0 and e / (KB * T) < 700:
                k = (family(b), int(np.sign(q))); conc[k] = conc.get(k, 0.0) + fe.nsites(b) * np.exp(-e / (KB * T))
    don = max((k for k in conc if k[1] > 0), key=conc.get); acc = max((k for k in conc if k[1] < 0), key=conc.get)
    g = lambda f, s: conc.get((f, s), 1e-300)
    return dict(EF=float(EF), don=don[0], acc=acc[0], c_don=conc[don], c_acc=conc[acc],
                lnA=float(np.log(g("V_Na", -1) / g("V_Cs", -1))), lnD=float(np.log(g("V_Cl", 1) / g("Yb_Na", 1))))
CACHE = DATA / "chempot_map.json"
NG = 60
xs = np.linspace(POLY[:, 0].min(), 0, NG); ys = np.linspace(POLY[:, 1].min(), 0, NG)
inside = MPath(POLY).contains_points(np.array([[x, y] for y in ys for x in xs]), radius=1e-6).reshape(NG, NG)
G = json.loads(CACHE.read_text()) if CACHE.exists() else {}
if G.get("v") != 2 or G.get("NG") != NG:
    G = {"v": 2, "NG": NG, "dmu_Cl": DCL, "T": T, "grid": [[state_point(x, y, DCL) for x in xs] for y in ys],
         "corners": {"+".join(ph): state_point(*p, DCL) for p, ph in verts}}
    CACHE.write_text(json.dumps(G))
grid = G["grid"]
from collections import Counter
print("largest donor/acceptor inside the region:", Counter((grid[j][i]["don"], grid[j][i]["acc"])
      for j in range(NG) for i in range(NG) if inside[j, i]))
for k, v in G["corners"].items():
    print(f"  {k:24s} E_F = {v['EF']:.2f} eV  donor {v['don']} ({v['c_don']:.1e}/f.u.)  acceptor {v['acc']} ({v['c_acc']:.1e}/f.u.)")
assert all(grid[j][i]["don"] in ("V_Cl", "Yb_Na") and grid[j][i]["acc"] in ("V_Na", "V_Cs")
           for j in range(NG) for i in range(NG) if inside[j, i])

# ---------------- figure
PHL = {"CsCl": "CsCl", "NaCl": "NaCl", "YbCl3": r"YbCl$_3$", "Na3YbCl6": r"Na$_3$YbCl$_6$", "NaYbCl4": r"NaYbCl$_4$",
       "Cs3YbCl6": r"Cs$_3$YbCl$_6$", "Cs3Yb2Cl9": r"Cs$_3$Yb$_2$Cl$_9$"}
XL = (POLY[:, 0].min() - 0.04, 0.035); YL = (POLY[:, 1].min() - 0.03, 0.15)
XLAB = r"$\Delta\mu_\mathrm{Cs}+\Delta\mu_\mathrm{Cl}-\Delta H_f(\mathrm{CsCl})$ (eV)"
fig, axs = plt.subplots(1, 2, figsize=(PAGE, 2.8), constrained_layout=True)
X, Y = np.meshgrid(np.linspace(POLY[:, 0].min() - 0.01, 0.01, 400), np.linspace(POLY[:, 1].min() - 0.01, 0.01, 400))
mask = ~MPath(POLY).contains_points(np.c_[X.ravel(), Y.ravel()], radius=1e-6).reshape(X.shape)
Z = np.ma.array(clmin(X, Y), mask=mask)
ax = axs[0]
cf = ax.contourf(X, Y, Z, levels=np.arange(-2.5, -1.6, 0.05), cmap="Blues_r", vmin=-2.9, vmax=-1.4)
cs = ax.contour(X, Y, Z, levels=[-2.4, -2.2, -2.0, -1.8], colors=INK2, linewidths=0.5, linestyles="--")
ax.clabel(cs, fmt=lambda v: f"{v:.1f}", fontsize=8, inline_spacing=2, colors=INK,
          manual=[(-0.021, -0.03), (-0.086, -0.10), (-0.176, -0.12), (-0.286, -0.10)])
cb = fig.colorbar(cf, ax=ax, shrink=0.85, pad=0.02, ticks=[-2.4, -2.2, -2.0, -1.8])
cb.set_label(r"lowest $\Delta\mu_\mathrm{Cl}$ before YbCl$_2$ forms (eV)", fontsize=9); cb.ax.tick_params(labelsize=8.5)
def edges(ax):
    """polygon edges, labelled by the phase that coexists with the host along them"""
    for k in range(len(verts)):
        p, q = verts[k], verts[(k + 1) % len(verts)]
        ph = (set(p[1]) & set(q[1])).pop()
        ax.plot(*np.array([p[0], q[0]]).T, color=INK, lw=0.9)
        m = (p[0] + q[0]) / 2; t = q[0] - p[0]; nrm = np.array([t[1], -t[0]]) / np.linalg.norm(t)
        ang = np.degrees(np.arctan2(t[1], t[0])); ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
        ax.text(*(m + 0.024 * nrm), PHL[ph], fontsize=8.3, rotation=ang, ha="center", va="center", rotation_mode="anchor", color=INK)
YLAB = r"$\Delta\mu_\mathrm{Na}+\Delta\mu_\mathrm{Cl}-\Delta H_f(\mathrm{NaCl})$ (eV)"
edges(ax)
for p, ph in verts:
    paper = set(ph) == {"CsCl", "NaCl"}
    ax.plot(*p, marker="*" if paper else "o", ms=9 if paper else 4, color="#d62728" if paper else INK, zorder=5,
            mec="white", mew=0.6)
ax.annotate("CsCl + NaCl line\n(this work), " + r"$\Delta\mu_\mathrm{Cl}$" + "\nfrom 0 to " + r"$-2.47$ eV", xy=(0, 0), xytext=(-0.055, 0.048),
            fontsize=8, color=INK, ha="center", va="bottom", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
ax.set_xlabel(XLAB); ax.set_ylabel(YLAB)
# note in the free band above the hexagon (at the bottom left it ran into the Cs3Yb2Cl9 edge label)
ax.text(0.02, 0.975, "NaCl pair energy = 1.34 eV + $y$\nCsCl pair energy = 1.70 eV + $x$", transform=ax.transAxes, fontsize=8,
        color=INK, va="top")
ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal")
panel_label(ax, "(a)")   # no panel title: the caption describes the panel (co-author revision, 2026-12-18)

# (b) largest acceptor (fill), Yb_Na as largest donor (hatch), self-consistent E_F (lines), Cl2 gas 800 K
ax = axs[1]
clip = plt.Polygon(POLY, closed=True, transform=ax.transData, fc="none", ec="none"); ax.add_patch(clip)
def clipc(c):
    c.set_clip_path(clip); return c
def _old_clipc(c):
    for a in (c.collections if hasattr(c, "collections") else [c]): a.set_clip_path(clip)
    return c
tint = lambda h, f=0.70: tuple(c + (1 - c) * f for c in matplotlib.colors.to_rgb(h))
A = np.array([[r["lnA"] for r in row] for row in grid]); D = np.array([[r["lnD"] for r in row] for row in grid])
EF = np.array([[r["EF"] for r in row] for row in grid])
plt.rcParams["hatch.color"] = INK2; plt.rcParams["hatch.linewidth"] = 0.45
clipc(ax.contourf(xs, ys, A, levels=[-1e9, 0, 1e9], colors=[tint(DEF["V_Cs"]), tint(DEF["V_Na"])]))
clipc(ax.contourf(xs, ys, D, levels=[-1e9, 0], colors="none", hatches=["//////"]))
ce = clipc(ax.contour(xs, ys, EF, levels=np.arange(0.80, 0.91, 0.02), colors=INK, linewidths=0.5))
ax.clabel(ce, fmt=lambda v: f"{v:.2f}", fontsize=8, inline_spacing=2, colors=INK,
          manual=[(-0.15, -0.04), (-0.27, -0.09), (-0.21, -0.15), (-0.09, -0.17), (-0.13, -0.215)])
# the 0.90 eV contour runs along the NaCl edge: label it with a leader instead of an inline label on the edge line
ax.annotate("0.90", xy=(-0.055, -0.0035), xytext=(-0.055, -0.026), fontsize=8, color=INK, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.4, shrinkA=1, shrinkB=0))
for t in list(ce.labelTexts):
    if not MPath(POLY).contains_point(t.get_position(), radius=-0.004): t.remove(); ce.labelTexts.remove(t)
edges(ax)
ax.plot(0, 0, marker="*", ms=9, color="#d62728", mec="white", mew=0.6, zorder=5)
hand = [plt.Rectangle((0, 0), 1, 1, fc=tint(DEF["V_Na"]), ec=MUTED, lw=0.4), plt.Rectangle((0, 0), 1, 1, fc=tint(DEF["V_Cs"]), ec=MUTED, lw=0.4),
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK2, lw=0.4, hatch="//////")]
ax.legend(hand, ["acceptor " + LAB["V_Na"], "acceptor " + LAB["V_Cs"], "donor " + LAB["Yb_Na"] + " (" + LAB["V_Cl"] + " elsewhere)"],
          loc="upper center", ncol=2, fontsize=7.8, title="most abundant charged defects; lines: $E_F$ (eV)", title_fontsize=7.8,
          columnspacing=1.2, handlelength=1.4, handletextpad=0.5, borderaxespad=0.25, labelspacing=0.3)
ax.set_xlabel(XLAB); ax.set_ylabel(YLAB); ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal")
panel_label(ax, "(b)")
save(fig, "fig2_region", width=PAGE_W)

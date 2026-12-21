#!/usr/bin/env python3
"""Derived numbers quoted in the paper and in the Supplemental Material -> figures/data/numbers.json.

Sources (paths from the repository root):
  analysis/scripts/fe.py, fe_final.py              energies, corrections, chemical potentials, levels, self-consistent E_F
  analysis/data/fe_final.json                      final levels, conditions, Frenkel and Schottky energies (written by fe_final.py)
  analysis/data/corrections.json                   Kumagai-Oba corrections (eV)
  analysis/data/final_structures/*.final.json      final 320-atom structures (positions in A)
  calculations/QE_charged/*/final_relax.extxyz     final structures with energies (eV)
  analysis/data/qe_outputs/                        projwfc.x outputs used for the Loewdin weights
  figures/data/janaf_Cl2.txt                       NIST-JANAF table of Cl2 (janaf.nist.gov, Cl-073)
Energies in eV, distances in A, concentrations in cm^-3. Run: python3 text_numbers.py
"""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
import json, re, sys
from pathlib import Path
import numpy as np

P = ROOT
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(P / "analysis/scripts"))
sys.path.insert(0, str(P / "analysis/scripts"))
import fe, fe_final as F                                   # noqa: E402
from isearch_lib import mic                                # noqa: E402

RY = fe.RY
N = {}
mu0, delta, dHh, V = fe.region(True, 800.0)
A = max(V, key=lambda v: v[0]["Cl"])[0]
B = min(V, key=lambda v: v[0]["Cl"])[0]
dmu_at = lambda x: {k: A[k] + x / B["Cl"] * (B[k] - A[k]) for k in A}

# ---------------------------------------------------------------- host, references, conditions
N["Eg"] = fe.EG
N["eps0"] = 9.73                                           # corrections.py (EPS), from DFPT + dynmat
ph = (P / "calculations/dfpt_dielectric/ph.out").read_text()
N["eps_inf"] = float(re.findall(r"Dielectric constant in cartesian axis\s*\n\s*\(\s*([\d.]+)", ph)[-1])
N["delta_Cl"] = delta
N["dmu_Cl_YbCl2"] = B["Cl"]
# Cl2 gas at 1 atm: dmu_Cl = 1/2 [H(T) - H(0) - T S(T)] (ideal gas, JANAF)
jan = {}
for l in (P / "figures/data/janaf_Cl2.txt").read_text().splitlines()[2:]:
    p = l.split()
    try: jan[float(p[0])] = (float(p[2]), float(p[4]))      # S (J/mol/K), H-H(298) (kJ/mol)
    except (ValueError, IndexError): pass
H0 = jan[0.0][1]
for T in (300.0, 800.0):
    S, H = jan[T]
    N[f"dmu_Cl_gas{int(T)}"] = 0.5 * ((H - H0) - T * S / 1000.0) / 96.4853
xg = round(N["dmu_Cl_gas800"], 2)
# stability margin of the host against the best competing mixture (from chempot.py)
import contextlib, io, importlib.util
spec = importlib.util.spec_from_file_location("cp", str(P / "analysis/scripts/chempot.py"))
cp = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(cp)
# decomposition energy: host against the lowest mixture of competing compounds with the same composition (linear program)
from scipy.optimize import linprog
EL = ["Cs", "Na", "Yb", "Cl"]; names = list(cp.phases)
Aq = np.array([[cp.phases[n][0].get(x, 0) for n in names] for x in EL], float); hq = np.array([cp.phases[n][1] for n in names])
lp = linprog(hq, A_eq=Aq, b_eq=np.array([2, 1, 1, 6], float), bounds=[(0, None)] * len(names))
N["host_margin_meV"] = 1000 * (lp.fun - cp.dHhost)
N["host_margin_mixture"] = {n: float(x) for n, x in zip(names, lp.x) if x > 1e-6}
# ---------------------------------------------------------------- corrections
corr = json.load(open(P / "analysis/data/corrections.json"))
q1 = [v["E_corr"] for v in corr.values() if abs(v["q"]) == 1]
N["corr_q1_min"], N["corr_q1_max"] = min(q1), max(q1)
N["corr_max"] = max(v["E_corr"] for v in corr.values())
N["corr_sigma_far_max_meV"] = 1000 * max(v["std_far"] for v in corr.values())
N["E_PC_q1"] = [v["E_PC"] for v in corr.values() if abs(v["q"]) == 1][0]
# ---------------------------------------------------------------- equilibrium
res = json.load(open(P / "analysis/data/fe_final.json"))
N["levels"] = res["levels"]
for tag, x in (("gas800", xg), ("gas300", round(N["dmu_Cl_gas300"], 2)), ("YbCl2", B["Cl"])):
    dmu = dmu_at(x)
    for T in (300.0, 800.0):
        EF = fe.scfermi(mu0, dmu, T)
        N[f"EF_{tag}_T{int(T)}"] = EF
        rows = []
        for t in F.TYPES:
            f = F.lowest(t, mu0, dmu); q = min(f, key=lambda q: f[q][0] + q * EF); Ef = f[q][0] + q * EF
            rows.append((Ef, t, q, fe.nsites(f[q][1]) * np.exp(-Ef / (fe.KB * T)) / F.VCELL))
        rows.sort()
        N[f"top_{tag}_T{int(T)}"] = [(t, q, round(Ef, 3), c) for Ef, t, q, c in rows]
        n, p = fe.carriers(EF, T); N[f"carriers_{tag}_T{int(T)}"] = (n / F.VCELL, p / F.VCELL)
# Fermi-level shift per unit of dmu_Cl in the compensated regime
xs = np.linspace(-0.9, -2.3, 8); efs = [fe.scfermi(mu0, dmu_at(x), 800.0) for x in xs]
N["dEF_ddmu"] = float(np.polyfit(xs, efs, 1)[0])
# Cl_Yb0 formation energy reaches zero; neutral polyhalides overtake V_Na (800 K, total concentrations)
xx = np.linspace(0, -1.0, 1001)
fCl = [F.lowest("Cl_Yb", mu0, dmu_at(x))[0][0] for x in xx]
N["dmu_ClYb_zero"] = float(xx[np.argmin(np.abs(fCl))])
def conc_type(t, x, T, EF):
    f = F.lowest(t, mu0, dmu_at(x)); return sum(fe.nsites(f[q][1]) * np.exp(-(f[q][0] + q * EF) / (fe.KB * T)) for q in f) / F.VCELL
# hydrothermal growth (~180 C): vacancies at 453 K in the compensated range of the line (dmu_Cl = -1.1 to -1.5 eV)
T_hyd = 453.15; c453 = [conc_type("V_Na", x, T_hyd, fe.scfermi(mu0, dmu_at(x), T_hyd)) for x in (-1.1, -1.3, -1.5)]
N["c_VNa_453"] = float(np.mean(c453)); N["c_VNa_453_spread"] = float(max(c453) / min(c453))
cross = None
for x in np.linspace(0, -1.0, 201):
    EF = fe.scfermi(mu0, dmu_at(x), 800.0)
    poly = conc_type("Cl_Cs", x, 800.0, EF) + conc_type("Cl_Yb", x, 800.0, EF)
    if poly < conc_type("V_Na", x, 800.0, EF): cross = float(x); break
N["dmu_poly_dominant"] = cross
# Cl_Cs negative U: levels between all pairs of computed charge states (lowest configuration)
f = F.lowest("Cl_Cs", mu0, dmu_at(xg))
e = {q: f[q][0] for q in f}
# level eps(q/q') = [E_f(q') - E_f(q)]/(q - q') at E_F = 0
N["ClCs_0m"] = e[-1] - e[0]; N["ClCs_m2m"] = e[-2] - e[-1]; N["ClCs_02m"] = (e[-2] - e[0]) / 2
N["ClCs_U"] = N["ClCs_m2m"] - N["ClCs_0m"]
N["frenkel"] = res["frenkel"]; N["frenkel_isolated"] = res["frenkel_isolated"]
N["schottky_isolated_per_vac"] = res["schottky"]["isolated"] / 10
# ---------------------------------------------------------------- structures and energy differences
E = fe.E
d = lambda a, b: 1000 * (E[a] - E[b])
N["ClCs_Cl3_vs_Cl2_meV"] = d("BENCH_Cl_on_Cs_site0000", "Cl_on_Cs_site0000@refine")
N["Cli_3c_vs_Hspinrelax_meV"] = d("Cl_i_00_dist", "Cl_i_00_spinrelax")
N["Cli_3c_vs_Hnonspin_meV"] = d("Cl_i_00_dist", "Cl_i_00@refine")
spin = {"V_Cl": ("V_Cl_site0064_spinrelax", "V_Cl_site0064@refine"), "V_Cs": ("V_Cs_site0000_spin", "V_Cs_site0000@refine"),
        "V_Na": ("V_Na_site0256_spin", "V_Na_site0256@refine"), "V_Yb": ("V_Yb_site0288_spin2", "V_Yb_site0288@refine"),
        "Cl_i_H": ("Cl_i_00_spinrelax", "Cl_i_00@refine"), "Cl_i_02": ("Cl_i_02_spin", "Cl_i_02@refine"),
        "Cs_i": ("Cs_i_02_spin", "Cs_i_02@refine"), "Na_i": ("Na_i_02_spin", "Na_i_02@refine"),
        "Yb_i_00": ("Yb_i_00_spin", "Yb_i_00@refine"), "Yb_i_02": ("Yb_i_02_spin", "Yb_i_02@refine")}
N["spin_meV"] = {k: d(a, b) for k, (a, b) in spin.items()}
# Yb_i 3+: new void site V2 against the two generator sites (00 energy from the exported final structure)
e00 = float(re.search(r"energy=([-\d.]+)", open(P / "calculations/QE_charged/Yb_i_00_qp3/final_relax.extxyz").read().split("\n")[1])[1])
cc = lambda k: corr[k]["E_corr"]
N["Ybi_V2_vs_02"] = E["Yb_i_V2_qp3"] - E["Yb_i_02_qp3"] + cc("Yb_i_V2_qp3") - cc("Yb_i_02_qp3")   # formation-energy differences (corrected)
N["Ybi_V2_vs_00"] = E["Yb_i_V2_qp3"] - e00 + cc("Yb_i_V2_qp3") - cc("Yb_i_00_qp3")
def xyz(path):
    L = open(path).read().splitlines(); n = int(L[0]); cell = np.array(re.search(r'Lattice="([^"]+)"', L[1])[1].split(), float).reshape(3, 3)
    sp = np.array([l.split()[0] for l in L[2:2 + n]]); X = np.array([l.split()[1:4] for l in L[2:2 + n]], float); return sp, X, cell
sp, X, cell = xyz(P / "calculations/QE_charged/Yb_i_V2_qp3/final_relax.extxyz")
# the interstitial Yb is the last atom of the 321-atom cell (appended by the site generator)
assert sp[-1] == "Yb"
r = np.sort(np.linalg.norm(mic(X[sp == "Cl"] - X[-1], cell), axis=1)); nn = r[r < 3.0]
N["Ybi_V2_coord"] = (int(len(nn)), float(nn.min()), float(nn.max()))
# bound Na Frenkel pairs (2026-11-20): separation, number of orientations Z (24d voids at that distance from a Na site),
# concentration Z exp(-E/kT) per Na site at 800 K, against the separated V_Na (Cl2 gas, 800 K)
Bq = json.load(open(P / "analysis/data/vtot/BULK_gamma.json"))
bsp = np.array([s[0] for s in Bq["sites"]]); bpos = np.array([s[1:4] for s in Bq["sites"]]); bcell = np.array(Bq["cell"]); a_conv = bcell[0, 0] / 2
q4 = np.arange(-1.0, 1.01, 0.25)
v24d = np.array([v for v in np.array(np.meshgrid(q4, q4, q4)).reshape(3, -1).T
                 if sum(round(x % 1, 2) in (0.0, 0.5) for x in v) == 1 and sum(round(x % 1, 2) in (0.25, 0.75) for x in v) == 2])
d24d = a_conv * np.linalg.norm(v24d, axis=1)
naP = bpos[bsp == "Na"]; cV = [c for t, q, e, c in N["top_gas800_T800"] if t == "V_Na"][0]
N["frenkel_Na_bound"] = {}
for tag, path, en in (("near", "calculations/QE_refine/Frenkel_Na_near/final_relax.extxyz", N["frenkel"]["Na near"]),
                      ("far", "calculations/QE_refine/Frenkel_Na_far/final_relax.extxyz", N["frenkel"]["Na far"])):
    s_, X_, c_ = xyz(P / path); na = X_[s_ == "Na"]
    vac = [p for p in naP if np.linalg.norm(mic(na - p, c_), axis=1).min() > 1.0]
    inter = [x for x in na if np.linalg.norm(mic(naP - x, c_), axis=1).min() > 1.0]
    assert len(vac) == 1 and len(inter) == 1
    dsep = float(np.linalg.norm(mic(inter[0] - vac[0], c_))); shell = float(d24d[np.argmin(abs(d24d - dsep))])
    Z = int((abs(d24d - shell) < 0.01).sum())
    N["frenkel_Na_bound"][tag] = {"d": dsep, "d_24d": shell, "Z": Z, "E": en, "c800": Z * np.exp(-en / (fe.KB * 800.0)) / F.VCELL}
N["bound_pair_vs_VNa_ratio"] = cV / sum(v["c800"] for v in N["frenkel_Na_bound"].values())
N["schottky_full_isolated"] = res["schottky"]["isolated"]
def poly(name):
    j = json.load(open(P / f"analysis/data/final_structures/{name}.final.json")); X = np.array(j["pos"]); s = np.array(j["sp"])
    cl = np.where(s == "Cl")[0]; out = []
    for a in range(len(cl)):
        dd = np.linalg.norm(mic(X[cl] - X[cl[a]], np.array(j.get("cell", np.eye(3) * 21.595646200567227))), axis=1)
        out += [float(v) for b, v in enumerate(dd) if b > a and v < 2.9]
    return sorted(out)
N["bonds"] = {n: poly(n) for n in ("BENCH_Cl_on_Cs_site0000", "Cl_on_Cs_site0000", "Cl_on_Yb_site0288", "Cl_i_00_dist", "Cl_i_00")}
# ---------------------------------------------------------------- relaxations repeated from the ideal unrelaxed defect (SM)
pairs = {"V_Cl": ("V_Cl_site0064@refine", "BENCH_V_Cl_site0064"), "Na_Yb": ("Na_on_Yb_site0288@refine", "BENCH_Na_on_Yb_site0288"),
         "Na_i": ("Na_i_02@refine", "BENCH_Na_i"), "Frenkel_Na_near": ("Frenkel_Na_near@refine", "BENCH_Frenkel_Na_near"),
         "Cl_Cs": ("Cl_on_Cs_site0000@refine", "BENCH_Cl_on_Cs_site0000")}
N["start_test"] = {k: {"dE_final_meV": 1000 * (fe.E[z] - fe.E[c])} for k, (c, z) in pairs.items()}
N["dft_DOS_bands"] = 1550
# cost of removing one NaCl unit as V_Na- + V_Cl+ (constant along the NaCl coexistence line) at both limits
for tag in ("gas800", "YbCl2"):
    tp = {t: e for t, q, e, c in N[f"top_{tag}_T800"]}
    N[f"NaCl_pair_{tag}"] = tp["V_Na"] + tp["V_Cl"]
    N[f"CsCl_pair_{tag}"] = tp["V_Cs"] + tp["V_Cl"]          # CsCl partial Schottky pair (constant along the CsCl line)
# shortest Cl-Cl distance in the host (edge of the YbCl6 octahedron, sqrt(2) d(Yb-Cl)) from the DFT primitive-cell bond length
N["host_ClCl_min"] = 2 ** 0.5 * 2.588

# ---------------------------------------------------------------- additions of 2026-12-09 (figures)
# formation enthalpies of all computed competing phases with the fitted references (eV per formula unit) and experiment
dHf = lambda c, e: e - sum(c[k] * mu0[k] for k in c)
N["phases_dH"] = {n: dHf(*cp.per_fu(n)) for n in cp.E if n not in ("Cs_bcc", "Na_bcc", "Cl2_molecule")}
N["phases_exp"] = dict(cp.exp)
N["dH_host"] = dHh
# Cl2 gas: dmu_Cl(T, p) = dmu_Cl(T, 1 atm) + kT/2 ln(p / 1 atm); pressures at which selected dmu_Cl are reached
def p_atm(x, T): return float(np.exp(2 * (x - N[f"dmu_Cl_gas{int(T)}"]) / (fe.KB * T)))
N["pCl2_atm"] = {f"{x:+.2f}": {"800": p_atm(x, 800.0), "300": p_atm(x, 300.0)} for x in (-0.17, -0.29, -0.30, -0.60, -0.93, B["Cl"])}
N["dmu_per_decade_800"] = 0.5 * fe.KB * 800.0 * np.log(10.0)
# along the CsCl+NaCl line at 800 K: Fermi level, free holes and the two vacancies (per formula unit and cm^-3)
VFU = F.VCELL   # concentrations per f.u. are divided by VCELL (cm^3 per f.u.) to give cm^-3
line = {}
for x in (0.0, -0.17, -0.30, -0.45, -0.60, -0.75, -0.93, -1.5, -2.0, B["Cl"]):
    EF = fe.scfermi(mu0, dmu_at(x), 800.0); n_, p_ = fe.carriers(EF, 800.0)
    line[f"{x:+.2f}"] = dict(EF=EF, p=p_ / VFU, V_Na=conc_type("V_Na", x, 800.0, EF), V_Cl=conc_type("V_Cl", x, 800.0, EF),
                             Cl_Cs=conc_type("Cl_Cs", x, 800.0, EF), Cl_Yb=conc_type("Cl_Yb", x, 800.0, EF))
N["line800"] = line
# crossover: free holes overtake V_Cl+ as the compensating donor
xc = None
for x in np.linspace(-0.9, 0.0, 181):
    EF = fe.scfermi(mu0, dmu_at(x), 800.0)
    if fe.carriers(EF, 800.0)[1] / VFU > conc_type("V_Cl", x, 800.0, EF): xc = float(x); break
N["dmu_hole_compensation"] = xc
# Fermi level of the defect-free host (n = p) at 800 K
from scipy.optimize import brentq
N["EF_intrinsic_800"] = brentq(lambda ef: fe.carriers(ef, 800.0)[1] - fe.carriers(ef, 800.0)[0], 0.5, fe.EG - 0.5)
# per f.u. -> cm^-3 conversion and the vacancy fraction per f.u. at Cl2 gas 800 K
N["fu_per_cm3"] = 1.0 / VFU
# hydrothermal temperature: V_Na at 453 K relative to 800 K (Cl2 gas line point at 800 K)
N["VNa_800_over_453"] = [c for t, q, e, c in N["top_gas800_T800"] if t == "V_Na"][0] / N["c_VNa_453"]
# corners of the stability hexagon (x, y) and the equilibrium at Cl2 gas 800 K there
KJ = 96.4853; H = dHh
PH = {}
for n, (c, h) in cp.phases.items():
    PH[n.split("_")[0]] = (c, dHf(*cp.per_fu(n)))
hC, hN = PH["CsCl"][1], PH["NaCl"][1]
cons = []
for name, (c, h) in PH.items():
    a_, b_, cc = c.get("Cs", 0), c.get("Na", 0), c.get("Yb", 0)
    Am = np.array([a_ - 2 * cc, b_ - cc], float); cons.append((name, Am, h - cc * H - Am @ [hC, hN]))
import itertools
verts = []
for (n1, A1, b1), (n2, A2, b2) in itertools.combinations(cons, 2):
    M_ = np.vstack([A1, A2])
    if abs(np.linalg.det(M_)) < 1e-9: continue
    pt = np.linalg.solve(M_, [b1, b2])
    if all(Am @ pt <= b + 1e-6 for _, Am, b in cons) and not any(np.allclose(pt, q[0], atol=1e-5) for q in verts):
        verts.append((pt, sorted({n for n, Am, b in cons if abs(Am @ pt - b) < 1e-6})))
HYB2 = -800.0 / KJ
def dmu_xy(x, y, dcl):
    u, v = hC + x, hN + y; w = H - 2 * u - v
    return {"Cs": u - dcl, "Na": v - dcl, "Yb": w - 3 * dcl, "Cl": dcl}
corners = {}
for pt, ph in verts:
    d_ = dmu_xy(pt[0], pt[1], xg); EF = fe.scfermi(mu0, d_, 800.0)
    cv = lambda t: sum(fe.nsites(f_[q][1]) * np.exp(-(f_[q][0] + q * EF) / (fe.KB * 800.0)) for f_ in [F.lowest(t, mu0, d_)] for q in f_) / VFU
    corners["+".join(ph)] = dict(x=float(pt[0]), y=float(pt[1]), dmu_min=float(H - HYB2 - 2 * (hC + pt[0]) - (hN + pt[1])), EF=EF,
                                 V_Na=cv("V_Na"), V_Cl=cv("V_Cl"), V_Cs=cv("V_Cs"), Yb_Na=cv("Yb_Na"),
                                 NaCl_pair=1.343 + pt[1], CsCl_pair=1.703 + pt[0])
N["hexagon"] = corners
# sigma* orbital of the Cl3 unit (Cl_Cs0): Loewdin weights of the lowest empty state and nodes along the bonds
pw = (P / "analysis/data/qe_outputs/BENCH_Cl_on_Cs_site0000/projwfc.out").read_text()
st = {int(m[0]): (int(m[1]), m[2].strip(), int(m[3])) for m in re.findall(r"state #\s*(\d+): atom\s+(\d+) \((\w+)\s*\).*?l=(\d)", pw)}
blk = re.split(r"==== e\(\s*(\d+)\) =\s*(-?[\d.]+) eV ====", pw)
eig = {}; wts = {}
for k in range(1, len(blk) - 1, 3):
    nb = int(blk[k]); eig[nb] = float(blk[k + 1]); w = {}
    for cval, sidx in re.findall(r"([\d.]+)\*\[#\s*(\d+)\]", blk[k + 2]):
        at_ = st[int(sidx)]; w[at_[0]] = w.get(at_[0], 0) + float(cval)
    wts[nb] = w
w1280 = wts[1280]
N["sigma_Cl3"] = dict(band=1280, E_above_HOMO=eig[1280] - eig[1279], loewdin={a: w1280.get(a, 0.0) for a in (1, 148, 58)},
                      loewdin_sum=sum(w1280.get(a, 0.0) for a in (1, 148, 58)))
z = np.load(P / "analysis/data/orbital_sigma/psi_plane.npz")
def node(line):
    m = (z["s"] > 0.1) & (z["s"] < 0.9); ss, yy = z["s"][m], line[m]; k = np.where(np.diff(np.sign(yy)) != 0)[0][0]
    return float(ss[k] - yy[k] * (ss[k + 1] - ss[k]) / (yy[k + 1] - yy[k]))
N["sigma_Cl3"]["node_frac"] = (node(z["line148"]), node(z["line58"]))
N["sigma_Cl3"]["bonds"] = (float(z["d148"]), float(z["d58"]))

# precise crossing of the polyhalide antisites over V_Na (800 K, total concentrations)
def _ratio(x):
    EF = fe.scfermi(mu0, dmu_at(x), 800.0)
    return np.log(conc_type("Cl_Cs", x, 800.0, EF) + conc_type("Cl_Yb", x, 800.0, EF)) - np.log(conc_type("V_Na", x, 800.0, EF))
N["dmu_poly_dominant_exact"] = float(brentq(_ratio, -0.40, -0.20))
# p character of the sigma* weight on the three Cl atoms
pw_p = {}
for cval, sidx in re.findall(r"([\d.]+)\*\[#\s*(\d+)\]", blk[[i for i in range(1, len(blk) - 1, 3) if int(blk[i]) == 1280][0] + 2]):
    at_ = st[int(sidx)]
    if at_[0] in (1, 148, 58) and at_[2] == 1: pw_p[at_[0]] = pw_p.get(at_[0], 0) + float(cval)
N["sigma_Cl3"]["loewdin_p"] = pw_p

# geometry of the polyhalide units (angles) and displacement of the antisite Cl of Cl_Cs0 from the vacated Cs site
Bk = json.load(open(P / "analysis/data/vtot/BULK_gamma.json"))
BS_ = np.array([q[0] for q in Bk["sites"]]); BP_ = np.array([q[1:4] for q in Bk["sites"]]); BC_ = np.array(Bk["cell"])
def _load(n):
    j = json.load(open(P / f"analysis/data/final_structures/{n}.final.json")); return np.array(j["pos"]), np.array(j["sp"])
def _angle(n):
    X_, s_ = _load(n); cl_ = np.where(s_ == "Cl")[0]
    for i in cl_:
        r_ = mic(X_[cl_] - X_[i], BC_); d_ = np.linalg.norm(r_, axis=1); nb_ = np.where((d_ > 0.1) & (d_ < 2.9))[0]
        if len(nb_) == 2:
            a_, b_ = r_[nb_[0]], r_[nb_[1]]; return float(np.degrees(np.arccos(a_ @ b_ / np.linalg.norm(a_) / np.linalg.norm(b_))))
N["angle_Cl3"] = _angle("BENCH_Cl_on_Cs_site0000"); N["angle_3c"] = _angle("Cl_i_00_dist")
X_, s_ = _load("BENCH_Cl_on_Cs_site0000")
vac_ = [j for j in np.where(BS_ == "Cs")[0] if np.linalg.norm(mic(X_[s_ == "Cs"] - BP_[j], BC_), axis=1).min() > 1.0]
cl_ = np.where(s_ == "Cl")[0]; add_ = cl_[int(np.argmax([np.linalg.norm(mic(BP_[BS_ == "Cl"] - X_[i], BC_), axis=1).min() for i in cl_]))]
N["ClCs_displacement"] = float(np.linalg.norm(mic(X_[add_] - BP_[vac_[0]], BC_)))
# H centre (spin-relaxed) bond length, from the exported final structure
s2, X2, c2 = xyz(P / "calculations/QE_charged/Cl_i_00_spinrelax/final_relax.extxyz")
cl2 = X2[s2 == "Cl"]; dd2 = [float(np.linalg.norm(mic(cl2[b] - cl2[a], c2))) for a in range(len(cl2)) for b in range(a + 1, len(cl2))]
N["Hcentre_bond"] = min(dd2)
# from the theory guide (dynmat.x mode analysis and the closed-form two-defect model): IR-active modes and the closed-form compensation
G_ = json.load(open(P / "analysis/data/dielectric_modes_and_compensation.json"))
N["eps_modes"] = G_["eps_modes"]; N["eps_sum"] = G_["eps_sum"]; N["compensation_closed"] = G_["compensation"]
# effective-mass (hydrogenic) binding energy scale 13.6 eV m*/eps_s^2 for m* = 1
N["hydrogenic_scale"] = 13.6057 / N["eps0"] ** 2

# sigma* states of the Cl5 unit (Cl_Yb0): Gamma-only NSCF and projwfc outputs
D5 = P / "analysis/data/qe_outputs/Cl_on_Yb_site0288_orbital_sigma"
t5 = (D5 / "projwfc.out").read_text()
st5 = {int(m[0]): (int(m[1]), m[2].strip(), int(m[3])) for m in re.findall(r"state #\s*(\d+): atom\s+(\d+) \((\w+)\s*\).*?l=(\d)", t5)}
b5 = re.split(r"==== e\(\s*(\d+)\) =\s*(-?[\d.]+) eV ====", t5)
S5 = {}
for k in range(1, len(b5) - 1, 3):
    nb = int(b5[k])
    if nb not in (1278, 1279, 1280, 1281): continue
    w, wp = {}, {}
    for cval, sidx in re.findall(r"([\d.]+)\*\[#\s*(\d+)\]", b5[k + 2]):
        a_ = st5[int(sidx)]; w[a_[0]] = w.get(a_[0], 0) + float(cval)
        if a_[2] == 1: wp[a_[0]] = wp.get(a_[0], 0) + float(cval)
    S5[nb] = dict(E=float(b5[k + 1]), w={a_: w.get(a_, 0.0) for a_ in (289, 97, 145, 105, 193)}, wp={a_: wp.get(a_, 0.0) for a_ in (289, 97, 145, 105, 193)})
z5 = np.load(P / "analysis/data/orbital_sigma/psi5_plane.npz")
def node5(line):
    m = (z5["s"] > 0.1) & (z5["s"] < 0.9); ss, yy = z5["s"][m], line[m]; k = np.where(np.diff(np.sign(yy)) != 0)[0][0]
    return float(ss[k] - yy[k] * (ss[k + 1] - ss[k]) / (yy[k + 1] - yy[k]))
N["sigma_Cl5"] = dict(states=S5, split_meV=1000 * (S5[1280]["E"] - S5[1279]["E"]), gap_HOMO=S5[1279]["E"] - S5[1278]["E"],
                      node_frac=(node5(z5["a_u"]), node5(z5["b_v"])), rotation_mix=float(abs(z5["rot"][0, 1])), bond=float(z5["du"]))

# conduction-band range covered by the 1550 bands of the 2x2x2 DOS (pristine 320-atom cell, 1280 occupied bands)
import xml.etree.ElementTree as ET
_r = ET.parse(P / "calculations/host_supercell_2x2x2/data-file-schema.xml").getroot()
_E = np.array([[float(x) for x in k.find("eigenvalues").text.split()] for k in _r.findall(".//ks_energies")]) * 27.211386
_cbm = _E[:, 1280].min()
N["dos_bands_above_CBM"] = (float(_E[:, -1].min() - _cbm), float(_E[:, -1].max() - _cbm))

json.dump(N, open(P / "figures/data/numbers.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- short report for checking against the text
r2 = lambda v: f"{v:.2f}"
print("Eg", r2(N["Eg"]), "eps0", N["eps0"], "eps_inf", r2(N["eps_inf"]), "delta", f"{delta:.3f}", "dmu_YbCl2", r2(B["Cl"]))
print("host margin (meV/f.u.)", round(N["host_margin_meV"]), N["host_margin_mixture"])
print("Cl2 gas dmu 300/800 K:", r2(N["dmu_Cl_gas300"]), r2(N["dmu_Cl_gas800"]))
print("corr |q|=1:", r2(N["corr_q1_min"]), "-", r2(N["corr_q1_max"]), "max", r2(N["corr_max"]), "sigma_far max (meV)", round(N["corr_sigma_far_max_meV"]))
for tag in ("gas800", "gas300", "YbCl2"):
    for T in (300, 800):
        print(f"E_F {tag} {T} K = {N[f'EF_{tag}_T{T}']:.2f}; top:", ", ".join(f"{t}{q:+d} {e:.2f} ({c:.1e})" for t, q, e, c in N[f"top_{tag}_T{T}"][:5]))
print("dEF/ddmu", r2(N["dEF_ddmu"]), "Cl_Yb0 zero at", r2(N["dmu_ClYb_zero"]), "polyhalides dominate above", N["dmu_poly_dominant"])
print("Cl_Cs (0/-) %.2f (-/2-) %.2f (0/2-) %.2f U %.2f" % (N["ClCs_0m"], N["ClCs_m2m"], N["ClCs_02m"], N["ClCs_U"]))
print("Frenkel", {k: r2(v) for k, v in N["frenkel"].items()}, "isolated", {k: r2(v) for k, v in N["frenkel_isolated"].items()})
print("Schottky per vacancy (isolated) %.2f; full Schottky isolated %.2f eV/f.u." % (N["schottky_isolated_per_vac"], N["schottky_full_isolated"]))
print("bound Na Frenkel:", {k: (round(v["d"], 2), round(v["d_24d"], 2), v["Z"], round(v["E"], 2), "%.1e" % v["c800"]) for k, v in N["frenkel_Na_bound"].items()}, "V_Na / bound pairs = %.0f" % N["bound_pair_vs_VNa_ratio"])
print("Cl3 vs Cl2 %.0f meV; 3-centre vs H spinrelax %.0f, vs H non-spin %.0f" % (N["ClCs_Cl3_vs_Cl2_meV"], N["Cli_3c_vs_Hspinrelax_meV"], N["Cli_3c_vs_Hnonspin_meV"]))
print("spin (meV):", {k: round(v) for k, v in N["spin_meV"].items()})
print("Yb_i V2 vs 02 %.2f, vs 00 %.2f; coordination" % (N["Ybi_V2_vs_02"], N["Ybi_V2_vs_00"]), N["Ybi_V2_coord"])
print("bonds:", {k: [round(b, 2) for b in v] for k, v in N["bonds"].items()})
print("repeated relaxations, dE (meV):", {k: round(v["dE_final_meV"]) for k, v in N["start_test"].items()})
print("NaCl pair", round(N["NaCl_pair_gas800"],3), round(N["NaCl_pair_YbCl2"],3), "host ClCl", round(N["host_ClCl_min"],2))
print("carriers gas800 800K", N["carriers_gas800_T800"], "YbCl2", N["carriers_YbCl2_T800"])
print("phases dH:", {k: round(v, 3) for k, v in N["phases_dH"].items()}, "host", round(N["dH_host"], 3))
print("p(Cl2) atm:", {k: ("%.1e" % v["800"], "%.1e" % v["300"]) for k, v in N["pCl2_atm"].items()}, "decade step 800 K %.3f" % N["dmu_per_decade_800"])
print("line 800 K:", {k: (round(v["EF"], 2), "%.1e" % v["p"], "%.1e" % v["V_Na"], "%.1e" % v["V_Cl"]) for k, v in N["line800"].items()})
print("holes overtake V_Cl above", N["dmu_hole_compensation"], "| EF intrinsic 800 K %.2f" % N["EF_intrinsic_800"], "| V_Na 800/453 = %.0f" % N["VNa_800_over_453"])
for k, v in N["hexagon"].items(): print("  corner %-26s x=%.3f y=%.3f dmu_min=%.2f EF=%.3f VNa=%.1e VCl=%.1e VCs=%.1e YbNa=%.1e" % (k, v["x"], v["y"], v["dmu_min"], v["EF"], v["V_Na"], v["V_Cl"], v["V_Cs"], v["Yb_Na"]))
print("sigma Cl3:", N["sigma_Cl3"])
print("polyhalides overtake V_Na at dmu_Cl = %.3f; sigma p weights" % N["dmu_poly_dominant_exact"], N["sigma_Cl3"]["loewdin_p"])
print("angles Cl3 %.1f 3c %.1f; Cl_Cs displacement %.2f; H centre bond %.2f; eps_sum %.3f; hydrogenic %.3f" % (N["angle_Cl3"], N["angle_3c"], N["ClCs_displacement"], N["Hcentre_bond"], N["eps_sum"], N["hydrogenic_scale"]))
print("sigma Cl5:", {k: (v if k != "states" else {n: (round(x["E"], 3), round(sum(x["w"].values()), 3)) for n, x in v.items()}) for k, v in N["sigma_Cl5"].items()})

"""Loewdin weights per atom of selected Gamma-point states from existing projwfc.out files (terms >= 0.001 are printed by projwfc.x)."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
import re, sys, numpy as np
def parse(path):
    t = open(path).read()
    states = {int(m[1]): (int(m[2]), m[3].strip()) for m in re.finditer(r"state #\s*(\d+): atom\s*(\d+) \((\w+)\s*\), wfc\s*\d+ \(l=(\d)", t) for m in [(m.group(0), m.group(1), m.group(2), m.group(3))]}
    lst = {int(m.group(1)): int(m.group(4)) for m in re.finditer(r"state #\s*(\d+): atom\s*(\d+) \((\w+)\s*\), wfc\s*\d+ \(l=(\d)", t)}
    blocks = re.split(r"\n\s*(?:SPIN (?:UP|DOWN))?\s*\n?\s*k =", t)
    return t, states, lst
def bands(t, spin=None):
    """yield list of (energy, {state: weight}, psi2) in file order; spin sections separated by '==== e(' counter reset."""
    out = []
    for m in re.finditer(r"==== e\(\s*(\d+)\) =\s*([-\d.]+) eV ====\s*\n(.*?)\|psi\|\^2 =\s*([\d.]+)", t, re.S):
        w = {int(s): float(c) for c, s in re.findall(r"([\d.]+)\*\[#\s*(\d+)\]", m.group(3))}
        out.append((int(m.group(1)), float(m.group(2)), w, float(m.group(4))))
    return out
def atomw(w, states):
    a = {}
    for s, c in w.items():
        a[states[s][0]] = a.get(states[s][0], 0.0) + c
    return a
def read_xyz(path):
    L = open(path).read().split("\n"); n = int(L[0]); sp, pos = [], []
    cell = np.array([float(x) for x in re.search(r'Lattice="([^"]+)"', L[1]).group(1).split()]).reshape(3, 3)
    for l in L[2:2 + n]:
        p = l.split(); sp.append(p[0]); pos.append([float(x) for x in p[1:4]])
    return np.array(sp), np.array(pos), cell
def report(name, proj, xyz, iband, spin_index=0, near=None):
    t, states, lst = parse(proj); B = bands(t)
    nb = max(b[0] for b in B); nspin = len(B) // nb
    b = B[spin_index * nb + iband - 1]; assert b[0] == iband
    a = atomw(b[2], states); sp, pos, cell = read_xyz(xyz)
    tot = sum(a.values()); top = sorted(a.items(), key=lambda kv: -kv[1])[:8]
    ipr = 1.0 / sum(v * v for v in a.values()) * tot * tot
    print(f"\n{name}: band {iband} (spin block {spin_index} of {nspin}), e = {b[1]:.3f} eV, |psi|^2 = {b[3]:.3f}, listed weight {tot:.3f}, atoms with weight {len(a)}, participation number {ipr:.1f}")
    print("   top atoms:", ", ".join(f"{sp[i-1]}{i} {v:.3f}" for i, v in top))
    e = [x[1] for x in B[spin_index * nb: (spin_index + 1) * nb]]
    print("   neighbours in energy:", " ".join(f"{iband+k}:{e[iband-1+k]:.3f}" for k in (-2, -1, 0, 1, 2) if 0 <= iband - 1 + k < nb))
    return a, sp, pos, cell
R = str(ROOT / "analysis/data/qe_outputs") + "/"; C = str(ROOT / "calculations") + "/"
import glob
def mic(d, cell):
    L = cell[0, 0]; return d - L * np.round(d / L)
# 1) three-centre unit of Cl_i0 (spin polarized): first empty minority state
a, sp, pos, cell = report("Cl_i0 three-centre (minority spin)", R + "Cl_i_00_dist/projwfc.out", C + "QE_charged/Cl_i_00_dist/final_relax.extxyz", 1284, 1)
cl = np.where(sp == "Cl")[0]; pairs = [(i, j, np.linalg.norm(mic(pos[i] - pos[j], cell))) for k, i in enumerate(cl) for j in cl[k + 1:] if np.linalg.norm(mic(pos[i] - pos[j], cell)) < 2.95]
print("   Cl-Cl bonds < 2.95 A:", [(i + 1, j + 1, round(d, 2)) for i, j, d in pairs])
unit = sorted({i + 1 for p in pairs for i in p[:2]}); print("   weight on the unit atoms", unit, "=", round(sum(a.get(i, 0) for i in unit), 3), [round(a.get(i, 0), 3) for i in unit])
a1, *_ = report("Cl_i0 three-centre (majority spin, same band = occupied)", R + "Cl_i_00_dist/projwfc.out", C + "QE_charged/Cl_i_00_dist/final_relax.extxyz", 1284, 0)
print("   weight on the unit atoms =", round(sum(a1.get(i, 0) for i in unit), 3))
# 2) shallow acceptor V_Na0 (non spin): half-filled band 1276
a, sp, pos, cell = report("V_Na0 hole (non-spin)", R + "V_Na_site0256/projwfc.out", C + "QE_refine/V_Na_site0256/final_relax.extxyz", 1276)
bulk = open(C + "QE_refine/BULK_gamma/scf.in").read().split("ATOMIC_POSITIONS")[1].split("\n")[1:321]
vna = np.array([float(x) for x in bulk[256].split()[1:4]]) * cell[0, 0]
d = np.linalg.norm(mic(pos - vna, cell), axis=1); nn = [i + 1 for i in np.argsort(d)[:6]]
print("   six nearest atoms to the Na vacancy:", [(sp[i - 1], round(d[i - 1], 2)) for i in nn], "weight on them =", round(sum(a.get(i, 0) for i in nn), 3))
print("   max single-atom weight", round(max(a.values()), 4), "| weight on Cl atoms", round(sum(v for i, v in a.items() if sp[i - 1] == "Cl"), 3), "| three largest atoms", round(sum(sorted(a.values())[-3:]), 4))
for rcut in (4, 6, 8, 10): print(f"   weight within {rcut} A of the vacancy: {sum(v for i, v in a.items() if d[i-1] < rcut):.3f} ({int(np.sum(d < rcut))} atoms)")
# 3) reference: Cl3 of Cl_Cs0
import os
p = R + "BENCH_Cl_on_Cs_site0000/projwfc.out"
if os.path.exists(p):
    a, sp, pos, cell = report("Cl_Cs0 Cl3 sigma*", p, C + "QE_charged/BENCH_Cl_on_Cs_site0000/final_relax.extxyz", 1280)
# degenerate triplet at the valence edge of V_Na0: average of bands 1274-1276
t, states, lst = parse(R + "V_Na_site0256/projwfc.out"); B = bands(t)
avg = {}
for ib in (1274, 1275, 1276):
    for i, v in atomw(B[ib - 1][2], states).items(): avg[i] = avg.get(i, 0) + v / 3
tot = sum(avg.values())
print(f"\nV_Na0 valence-edge triplet (1274-1276) averaged: listed weight {tot:.3f}, max atom {max(avg.values()):.3f}, three largest {sum(sorted(avg.values())[-3:]):.3f}, participation number {tot*tot/sum(v*v for v in avg.values()):.1f}, atoms {len(avg)}")
sp, pos, cell = read_xyz(C + "QE_refine/V_Na_site0256/final_relax.extxyz")
d = np.linalg.norm(mic(pos - vna, cell), axis=1); nn = [i + 1 for i in np.argsort(d)[:6]]
print("triplet-averaged weight on the six Cl neighbours:", round(sum(avg.get(i, 0) for i in nn), 3), "| within 8 A:", round(sum(v for i, v in avg.items() if d[i-1] < 8), 3))

#!/usr/bin/env python3
"""Kumagai-Oba correction and structure of the first-neighbour V_Na-V_Cl pair with one added electron (q = -1).

Usage: python3 pair_level.py          (reads the site potentials of the charged run and the final structures of both charge states)
Same scheme as ../scripts/corrections.py (site potentials, Gaussian 0.5 A, sites farther than R_far from the centre of charge).
The net charge -1 sits on the Na vacancy (the Cl vacancy with its electron is neutral), so the point charge is placed on the vacant
Na site; the midpoint of the two vacant sites and the vacant Cl site are printed as a sensitivity test.
"""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
import sys, json, numpy as np
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(ROOT / "analysis/scripts"))
import corrections as C
L, E2, EPS = C.L, C.E2, C.EPS
d = json.load(open(ROOT / "analysis/data/vacancy_pairs/VacPair_NaCl_nn_qm1.vtot.json"))
dsp = np.array([s[0] for s in d["sites"]]); dpos = np.array([s[1:4] for s in d["sites"]]); u = np.array([s[4] for s in d["sites"]])
# vacant bulk sites
vac = {}
for sp, p in zip(C.bsp, C.bpos):
    dist = np.linalg.norm(C.mic(dpos[dsp == sp] - p), axis=1)
    if dist.min() > 1.2:
        vac.setdefault(sp, []).append(p)
assert sorted(vac) == ["Cl", "Na"] and all(len(v) == 1 for v in vac.values()), {k: len(v) for k, v in vac.items()}
rna, rcl = vac["Na"][0], vac["Cl"][0]
print("vacant Na site", np.round(rna, 3), "vacant Cl site", np.round(rcl, 3), "distance %.3f A" % np.linalg.norm(C.mic(rcl - rna)))
q = -1; EPC = C.alpha * q * q * E2 / (2 * EPS * L)
dv = u - np.array([C.ub[s] for s in dsp]); res = {}
for name, c in (("V_Na site", rna), ("midpoint", rna + 0.5 * C.mic(rcl - rna)), ("V_Cl site", rcl)):
    r = np.linalg.norm(C.mic(dpos - c), axis=1)
    upc = np.array([-q * E2 * C.psi(C.mic(p - c)) / EPS for p in dpos])
    for rfar in (8.0, 9.0, 10.0):
        far = r > rfar; DV = np.mean((dv - upc)[far])
        print(f"centre {name:10s} R_far {rfar:4.1f}: n_far {far.sum():3d}  DV {DV:+.4f}  q*DV {q*DV:+.4f}  E_corr {EPC+q*DV:.4f} eV  std {1000*np.std((dv-upc)[far]):.1f} meV")
        if rfar == 9.0:
            res[name] = dict(E_PC=EPC, DV=float(DV), E_corr=float(EPC + q * DV), std_far=float(np.std((dv - upc)[far])), n_far=int(far.sum()))
json.dump(res, open(ROOT / "analysis/data/vacancy_pairs/pair_qm1_correction.json", "w"), indent=1)

# structure: charged pair against the relaxed neutral pair
def final(path):   # extended xyz -> species and fractional coordinates (cubic cell of side L)
    T = open(path).read().split(chr(10)); rows = [l.split() for l in T[2:2 + int(T[0])]]
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows]) / L
s0, p0 = final(ROOT / "calculations/vacancy_pairs/VacPair_NaCl_nn/final_relax.extxyz"); s1, p1 = final(ROOT / "calculations/vacancy_pairs/VacPair_NaCl_nn_qm1/final_relax.extxyz")
assert s0 == s1 and len(s0) == 318
dd = p1 - p0; dd -= np.round(dd); n = np.linalg.norm(dd * L, axis=1)
print("\ncharged minus neutral relaxed pair: max displacement %.3f A, mean %.3f A" % (n.max(), n.mean()))
x1 = (p1 % 1.0) * L
for k in np.argsort(-n)[:8]:
    print("  atom %3d %-2s moved %.3f A; distance to vacant Cl site %.2f -> %.2f A, to vacant Na site %.2f -> %.2f A" % (
        k + 1, s0[k], n[k], np.linalg.norm(C.mic(p0[k] * L - rcl)), np.linalg.norm(C.mic(p1[k] * L - rcl)),
        np.linalg.norm(C.mic(p0[k] * L - rna)), np.linalg.norm(C.mic(p1[k] * L - rna))))
for tag, p in (("neutral", p0), ("charged", p1)):
    x = p * L; rc = np.linalg.norm(C.mic(x - rcl), axis=1); o = np.argsort(rc)[:7]
    print(f"  {tag}: nearest atoms to the vacant Cl site:", ", ".join(f"{s0[i]}{i+1} {rc[i]:.2f}" for i in o))
D = p1[:, None, :] - p1[None, :, :]; D -= np.round(D); R = np.linalg.norm(D * L, axis=2); np.fill_diagonal(R, 99)
cl = [i for i, s in enumerate(s1) if s == "Cl"]
print("  charged: min distance %.3f A, min Cl-Cl %.3f A" % (R.min(), R[np.ix_(cl, cl)].min()))

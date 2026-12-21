#!/usr/bin/env python3
"""Loewdin weights of the state occupied by the added electron: bound V_Na-V_Cl pair (q = -1) and isolated V_Cl0.

Usage: python3 pair_lowdin.py
Reads the projwfc.x outputs of the two spin-polarized runs (terms >= 0.001 are printed by projwfc.x) and prints, for the
highest occupied majority-spin state, its distance from the next state, the weight per atom and per angular momentum.
"""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
import re
from pathlib import Path
P = ROOT
RUNS = (("pair with one added electron", P / "analysis/data/qe_outputs/VacPair_NaCl_nn_qm1/projwfc.out", 1273),
        ("isolated V_Cl0 (spin relaxed)", P / "analysis/data/qe_outputs/V_Cl_site0064_spinrelax/projwfc.out", 1277))


def load(path):
    t = open(path).read()
    st = {int(m.group(1)): (int(m.group(2)), m.group(3), int(m.group(4)))
          for m in re.finditer(r"state #\s*(\d+): atom\s*(\d+) \((\w+)\s*\), wfc\s*\d+ \(l=(\d)", t)}
    B = []
    for m in re.finditer(r"==== e\(\s*(\d+)\) =\s*([-\d.]+) eV ====\s*\n(.*?)\|psi\|\^2 =\s*([\d.]+)", t, re.S):
        B.append((int(m.group(1)), float(m.group(2)), {int(s): float(c) for c, s in re.findall(r"([\d.]+)\*\[#\s*(\d+)\]", m.group(3))}))
    return st, B, max(b[0] for b in B)


for name, path, ib in RUNS:
    st, B, nb = load(path)
    b = B[ib - 1]                                   # majority-spin block comes first
    e = [x[1] for x in B[:nb]]
    atom, orb = {}, {}
    for s, c in b[2].items():
        at, sp, l = st[s]
        atom[(sp, at)] = atom.get((sp, at), 0.0) + c
        orb[(sp, l)] = orb.get((sp, l), 0.0) + c
    tot = sum(atom.values())
    print(f"\n{name}: band {ib}, e = {b[1]:.3f} eV, {b[1]-e[ib-2]:.2f} eV above the highest valence state, "
          f"{e[ib]-b[1]:.2f} eV below the next state; listed weight {tot:.3f}")
    print("   atoms:", ", ".join(f"{sp}{at} {v:.3f}" for (sp, at), v in sorted(atom.items(), key=lambda kv: -kv[1])[:8]))
    print("   by species and l:", ", ".join(f"{sp} l={l} {v:.3f}" for (sp, l), v in sorted(orb.items(), key=lambda kv: -kv[1])[:6]))

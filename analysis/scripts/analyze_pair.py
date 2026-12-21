#!/usr/bin/env python3
"""Binding energy, concentrations and association of the bound V_Na-V_Cl pair (run after the relaxations have converged).

Usage: python3 analyze_pair.py [E_nn_Ry E_2nn_Ry [E_nn_qm1_Ry Ecorr_qm1_eV]]   (default: the final energies of the three runs)
  E_b = E(V_Na-) + E(V_Cl+) + E_corr(V_Na-) + E_corr(V_Cl+) - E(host) - E(pair0)   (all 320-atom Gamma energies, same settings)
  E_f(pair0) = E_pair(separated) - E_b ; c_pair = Z exp(-E_f/kT) per formula unit, Z = 6 (first neighbours) or 24 (second neighbours)
  frozen total content: x = exp(E_b/kT) (c_tot - x)^2  (fraction of the vacancies bound in first-neighbour pairs at temperature T)
  level (0/-) of the pair = E(pair-) + E_corr - E(pair0) - E_VBM
"""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
import sys, json, numpy as np
sys.argv, args = [sys.argv[0]], sys.argv[1:] or ["-17106.5012652009", "-17106.4865678908", "-17106.0255077799", "0.1291"]
sys.path.insert(0, str(ROOT / "analysis/scripts"))
import fe
RY = fe.RY; KB = fe.KB   # same Ry->eV factor as the reference energies
N = json.load(open(str(ROOT / "figures/data/numbers.json")))
corr = json.load(open(str(ROOT / "analysis/data/corrections.json")))
Ena, Ecl = fe.E["V_Na_site0256_qm1"], fe.E["V_Cl_site0064_qp1"]
cna, ccl = corr["V_Na_site0256_qm1"]["E_corr"], corr["V_Cl_site0064_qp1"]["E_corr"]
Epair_sep = N["compensation_closed"]["E_pair"]; nfu = N["fu_per_cm3"]; cfree = N["compensation_closed"]["c_fu"]
out = dict(E_pair_separated=Epair_sep, c_free_cm3=cfree * nfu)
print(f"E(V_Na-) = {Ena:.6f} eV (+corr {cna:.3f}), E(V_Cl+) = {Ecl:.6f} eV (+corr {ccl:.3f}), E(host) = {fe.EBULK:.6f} eV, separated pair {Epair_sep:.3f} eV")
for tag, Z, d, e in (("nn", 6, 2.812, args[0]), ("2nn", 24, 5.987, args[1])):
    E0 = float(e) * RY
    Eb = Ena + Ecl + cna + ccl - fe.EBULK - E0
    Ef = Epair_sep - Eb
    print(f"\n{tag}: d = {d} A, E(pair0) = {float(e):.8f} Ry, binding E_b = {Eb:.3f} eV (screened Coulomb {14.399645/(fe_eps:=9.73)/d:.3f}), E_f(pair) = {Ef:.3f} eV")
    for T in (800.0,):
        c = Z * np.exp(-Ef / (KB * T))
        print(f"   {T:.0f} K: c_pair = {c*nfu:.2e} cm^-3 = {100*c/cfree:.1f}% of the free vacancies ({cfree*nfu:.2e})")
        out[tag] = dict(d=d, Z=Z, E_Ry=float(e), E_b=Eb, E_f=Ef, c800_cm3=c * nfu, ratio_to_free=c / cfree)
# association at frozen total content (free vacancies + first-neighbour pairs of 800 K), first neighbours only
Eb = out["nn"]["E_b"]; ctot = cfree + out["nn"]["c800_cm3"] / nfu
print(f"\nfrozen total vacancy content {ctot*nfu:.2e} cm^-3 of each species (free + nn pairs at 800 K)")
frac = {}
for T in (800, 700, 600, 500, 450, 400, 300):
    K = np.exp(Eb / (KB * T)); a, b, c = K, -(2 * K * ctot + 1), K * ctot ** 2
    x = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a); frac[T] = x / ctot
    print(f"   T = {T} K: fraction of the vacancies bound = {100*x/ctot:.1f}%")
out["fraction_bound_frozen"] = frac
if len(args) >= 4:
    Em, cm = float(args[2]) * RY, float(args[3])
    lvl = Em + cm - out["nn"]["E_Ry"] * RY - fe.EVBM
    print(f"\npair with one added electron: level (0/-) = {lvl:.3f} eV above the VBM ({fe.EG - lvl:.3f} eV below the CBM); isolated V_Cl (+/0) = 4.29 eV")
    out["level_0m"] = lvl; out["Ecorr_qm1"] = cm
json.dump(out, open(ROOT / "analysis/data/vacancy_pairs/pair_results.json", "w"), indent=1)

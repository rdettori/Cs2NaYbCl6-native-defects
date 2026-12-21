"""Fermi level at 300 K with the defect concentrations frozen at their 800 K equilibrium values (quench from the growth temperature).

For each defect type the total concentration (all charge states, lowest configuration per charge) is fixed at the value of the
full equilibrium at T_growth; at T_meas only the charge states and the free carriers re-equilibrate. Charge neutrality then
gives E_F. Prints the comparison with the full equilibrium at T_meas (the dashed curve of Fig. 4a) and stores data/frozen_fermi.json.
"""
from paper_style import *
import numpy as np
from scipy.optimize import brentq
fe, F, mu0, dmu_at, xB = energetics()
N = jload(DATA / "numbers.json")
KB = fe.KB

def frozen(x, Tg=800.0, Tm=300.0):
    """Same defect set and neutrality condition as fe.scfermi (every configuration b, every computed charge state)."""
    dmu = dmu_at(x); EFg = fe.scfermi(mu0, dmu, Tg)
    f0 = {b: {q: fe.Ef0(b, q, mu0, dmu) for q in fe.states[b]} for b in fe.states}
    tot = {b: sum(fe.nsites(b) * np.exp(-(e + q * EFg) / (KB * Tg)) for q, e in f.items()) for b, f in f0.items()}   # per f.u.
    def frac(b, EF):
        qs = list(f0[b]); a = np.array([-(f0[b][q] + q * EF) / (KB * Tm) for q in qs]); w = np.exp(a - a.max()); return dict(zip(qs, w / w.sum()))
    def charge(EF):
        n, p = fe.carriers(EF, Tm)
        return sum(tot[b] * sum(q * w for q, w in frac(b, EF).items()) for b in f0) + p - n
    EF = brentq(charge, 0.0, fe.EG, xtol=1e-12)
    n, p = fe.carriers(EF, Tm); ng, pg = fe.carriers(EFg, Tg)
    ion = sum(tot[b] * sum(q * w for q, w in frac(b, EF).items()) for b in f0)
    hb = {b: tot[b] * frac(b, EF).get(0, 0.0) / F.VCELL for b in ("V_Na_site0256", "V_Cs_site0000")}
    return dict(dmu=x, EF_growth=EFg, EF_frozen=EF, EF_equil_Tm=fe.scfermi(mu0, dmu, Tm), p_growth=pg / F.VCELL, n_growth=ng / F.VCELL,
                p_frozen=p / F.VCELL, n_frozen=n / F.VCELL, VNa0=hb["V_Na_site0256"], VCs0=hb["V_Cs_site0000"],
                VNa=tot["V_Na_site0256"] / F.VCELL, VCl=tot["V_Cl_site0064"] / F.VCELL)

xg = N["dmu_Cl_gas800"]
out = []
print(f"{'dmu_Cl':>7} {'p_Cl2(atm)':>10} {'EF(800)':>8} {'EF frozen 300':>13} {'EF equil 300':>12} {'p-n (800)':>10} {'p frozen':>9} {'V_Na0':>9} {'V_Cs0':>9}")
for x in (xg + 2 * N["dmu_per_decade_800"], xg, xg - 2 * N["dmu_per_decade_800"], xg - 4 * N["dmu_per_decade_800"], xg - 6 * N["dmu_per_decade_800"], -1.6, -2.0, xB):
    r = frozen(x); r["pCl2_atm"] = float(np.exp(2 * (x - xg) / (KB * 800.0))); out.append(r)
    print(f"{x:7.3f} {r['pCl2_atm']:10.1e} {r['EF_growth']:8.3f} {r['EF_frozen']:13.3f} {r['EF_equil_Tm']:12.3f} {r['p_growth']-r['n_growth']:10.2e} {r['p_frozen']:9.2e} {r['VNa0']:9.2e} {r['VCs0']:9.2e}")
import json
json.dump(out, open(DATA / "frozen_fermi.json", "w"), indent=1)

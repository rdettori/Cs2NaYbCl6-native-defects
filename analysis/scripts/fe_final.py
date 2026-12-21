#!/usr/bin/env python3
"""Final tables: transition levels (lowest configuration per charge state), self-consistent E_F, dominant defects, concentrations,
Frenkel/Schottky. Adopted scheme: Cl reference fitted to exp dH(NaCl, CsCl), Yb from exp dH(YbCl3), Cl-poor side bounded by YbCl2 (-800 kJ/mol)."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
import sys, json, numpy as np
sys.argv=[sys.argv[0]]; sys.path.insert(0,str(ROOT / "analysis/scripts")); import fe
TYPES={"V_Cl":["V_Cl_site0064"],"V_Cs":["V_Cs_site0000"],"V_Na":["V_Na_site0256"],"V_Yb":["V_Yb_site0288"],
 "Cl_Cs":["Cl_on_Cs_site0000"],"Cl_Na":["Cl_on_Na_site0256"],"Cl_Yb":["Cl_on_Yb_site0288"],"Cs_Na":["Cs_on_Na_site0256"],
 "Cs_Yb":["Cs_on_Yb_site0288"],"Na_Yb":["Na_on_Yb_site0288"],"Yb_Na":["Yb_on_Na_site0256"],
 "Cl_i":["Cl_i_00","Cl_i_02"],"Cs_i":["Cs_i_02"],"Na_i":["Na_i_02"],"Yb_i":["Yb_i_00","Yb_i_02","Yb_i_V2"]}
VCELL=21.5957**3*1e-24/32   # cm^3 per formula unit
def lowest(t,mu0,dmu):   # {q: (E_f at E_F=0, config)}
    out={}
    for b in TYPES[t]:
        for q in fe.states.get(b,{}):
            e=fe.Ef0(b,q,mu0,dmu)
            if q not in out or e<out[q][0]: out[q]=(e,b)
    return out
def levels(f):  # thermodynamic levels along the lower envelope
    qs=sorted(f); EF=np.linspace(-0.5,fe.EG+0.5,20001)
    best=np.array([min(qs,key=lambda q: f[q][0]+q*x) for x in EF]); lv=[]
    for i in np.where(np.diff(best)!=0)[0]: lv.append((int(best[i]),int(best[i+1]),round(float(EF[i]),2)))
    return lv
mu0,delta,dHh,V=fe.region(True,800.0)
res={"scheme":"Cl ref fitted (delta %.3f eV), YbCl2 bound -800 kJ/mol"%delta,"levels":{},"conditions":{}}
print(res["scheme"]); print("\nThermodynamic transition levels (eV above VBM; E_g(PBE) = %.2f eV):"%fe.EG)
dmu0=V[0][0]
for t in TYPES:
    f=lowest(t,mu0,dmu0); lv=levels(f); res["levels"][t]=lv
    print(f"  {t:6s} states {sorted(f)} :", ", ".join(f"({a:+d}/{b:+d}) {e:.2f}" for a,b,e in lv) or "single charge state in gap")
conds={"Cl-rich":max(V,key=lambda v:v[0]["Cl"]),"Cl-poor":min(V,key=lambda v:v[0]["Cl"])}
for name,(dmu,act) in conds.items():
    out={"dmu":dmu,"phases":act}
    for T in (300.0,800.0):
        EF=fe.scfermi(mu0,dmu,T); n,p=fe.carriers(EF,T)
        rows=[]
        for t in TYPES:
            f=lowest(t,mu0,dmu); q=min(f,key=lambda q: f[q][0]+q*EF); Ef=f[q][0]+q*EF
            ns=fe.nsites(f[q][1]); c=ns*np.exp(-Ef/(fe.KB*T))/VCELL
            rows.append((Ef,t,q,c))
        rows.sort(); out[f"T{int(T)}"]={"EF":EF,"n_cm3":n/VCELL,"p_cm3":p/VCELL,"defects":[(t,q,round(Ef,3),c) for Ef,t,q,c in rows]}
    res["conditions"][name]=out
    print(f"\n[{name}] dmu = "+" ".join(f"{k} {v:+.2f}" for k,v in dmu.items())+f" | coexisting: {', '.join(act)}")
    for T in (300,800):
        o=out[f"T{T}"]; print(f"  T = {T} K: E_F = {o['EF']:.2f} eV, n = {o['n_cm3']:.1e}, p = {o['p_cm3']:.1e} cm^-3")
    print("  lowest formation energies at E_F(800 K):")
    for t,q,Ef,c in out["T800"]["defects"][:7]: print(f"    {t:6s} q={q:+d}  E_f = {Ef:5.2f} eV   c(800 K) = {c:.1e} cm^-3")
# Frenkel and Schottky
f=lambda b,q: fe.Ef0(b,q,mu0,dmu0)
Eb=fe.EBULK; E=lambda k: fe.E[k]
pairs={"Na near":min(E("Frenkel_Na_near@refine"),E("BENCH_Frenkel_Na_near")),"Na far":E("Frenkel_Na_far@refine"),"Cl near":E("Frenkel_Cl_near@refine"),"Cl far (rebuilt)":E("Frenkel_Cl_far_v2")}
iso={"Na":f("V_Na_site0256",-1)+f("Na_i_02",+1),"Cl":f("V_Cl_site0064",+1)+min(f("Cl_i_00",-1),f("Cl_i_02",-1))}
schiso=2*f("V_Cs_site0000",-1)+f("V_Na_site0256",-1)+f("V_Yb_site0288",-3)+6*f("V_Cl_site0064",+1)
print("\nFrenkel pairs (neutral, E_f in eV): "+", ".join(f"{k} {v-Eb:.2f}" for k,v in pairs.items())+f" | isolated: Na {iso['Na']:.2f}, Cl {iso['Cl']:.2f}")
print(f"Full Schottky disorder (separated vacancies): {schiso:.2f} eV/f.u. ({schiso/10:.2f}/vacancy)")
res["frenkel"]={k:v-Eb for k,v in pairs.items()}; res["frenkel_isolated"]=iso; res["schottky"]={"isolated":schiso}
json.dump(res,open(str(ROOT / "analysis/data/fe_final.json"),"w"),indent=1,default=float)

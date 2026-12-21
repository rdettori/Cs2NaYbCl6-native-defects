#!/usr/bin/env python3
"""Chemical-potential stability region of Cs2NaYbCl6 (PBE, 4f-in-core Yb).
References: Cs bcc, Na bcc, Cl2 molecule (PBE); Yb fitted so that dH_f(YbCl3) equals experiment (-959.5 kJ/mol, Stuve 1967).
Variables dmu = mu - mu0 (eV). Host equality, competing-phase and elemental (dmu<=0) inequalities; vertices by enumeration."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
import json, itertools, numpy as np
RY=13.605693123; KJ=96.4853
S=str(ROOT / "analysis/data") + "/"
EB=-17238.45042681*RY/32  # host per f.u. (320-atom Gamma cell, 32 f.u.)
E={}; nat={}
for l in open(S+"chempot_summary.txt"):
    if l.startswith("#"): continue
    p=l.split(); E[p[0]]=float(p[2])*RY; nat[p[0]]=int(p[1])
comp={"CsCl_B1":{"Cs":1,"Cl":1},"CsCl_B2":{"Cs":1,"Cl":1},"NaCl_B1":{"Na":1,"Cl":1},"YbCl3_C2m":{"Yb":2,"Cl":6},"YbCl3_R-3":{"Yb":2,"Cl":6},
 "Na3YbCl6_P21c":{"Na":6,"Yb":2,"Cl":12},"Na3YbCl6_R-3":{"Na":3,"Yb":1,"Cl":6},"NaYbCl4_P2c":{"Na":2,"Yb":2,"Cl":8},
 "Cs3YbCl6_P21c":{"Cs":6,"Yb":2,"Cl":12},"Cs3YbCl6_R-3":{"Cs":3,"Yb":1,"Cl":6},"Cs3Yb2Cl9_R-3c":{"Cs":6,"Yb":4,"Cl":18}}
EL=["Cs","Na","Yb","Cl"]
mu0={"Cs":E["Cs_bcc"],"Na":E["Na_bcc"],"Cl":E["Cl2_molecule"]/2}
def per_fu(n):  # reduce to formula unit
    from math import gcd; from functools import reduce
    g=reduce(gcd,comp[n].values()); return {k:v//g for k,v in comp[n].items()}, E[n]/g
exp={"YbCl3":-959.5/KJ,"NaCl":-411.12/KJ,"CsCl":-443.04/KJ}
cY,eY=per_fu("YbCl3_R-3") if E["YbCl3_R-3"]<E["YbCl3_C2m"] else per_fu("YbCl3_C2m")
mu0["Yb"]=eY-3*mu0["Cl"]-exp["YbCl3"]
host={"Cs":2,"Na":1,"Yb":1,"Cl":6}
dH=lambda c,e: e-sum(c[k]*mu0[k] for k in c)
dHhost=dH(host,EB)
phases={}
for fam in ["CsCl","NaCl","YbCl3","Na3YbCl6","NaYbCl4","Cs3YbCl6","Cs3Yb2Cl9"]:
    best=min([n for n in comp if n.split("_")[0]==fam],key=lambda n: per_fu(n)[1]/sum(per_fu(n)[0].values()))
    c,e=per_fu(best); phases[best]=(c,dH(c,e))
if __name__=="__main__":
    print("mu0 (eV):",{k:round(v,4) for k,v in mu0.items()})
    print("dH_f host = %.3f eV/f.u."%dHhost)
    print("PBE vs exp: NaCl %.3f (exp %.3f), CsCl B2 %.3f / B1 %.3f (exp %.3f) eV/f.u."%(dH({"Na":1,"Cl":1},E["NaCl_B1"]),exp["NaCl"],dH({"Cs":1,"Cl":1},E["CsCl_B2"]),dH({"Cs":1,"Cl":1},E["CsCl_B1"]),exp["CsCl"]))
    for n,(c,h) in phases.items(): print(f"  {n:16s} {c} dH = {h:8.3f} eV/f.u.")
# constraints A x <= b in x=(dCs,dNa,dYb,dCl), with equality host
cons=[(np.array([c.get(e,0) for e in EL],float),h,n) for n,(c,h) in phases.items()]
cons+=[(np.eye(4)[i],0.0,EL[i]+"(elem)") for i in range(4)]
Aeq=np.array([host[e] for e in EL],float)
verts=[]
for trio in itertools.combinations(range(len(cons)),3):
    A=np.vstack([Aeq]+[cons[i][0] for i in trio]); b=np.array([dHhost]+[cons[i][1] for i in trio])
    if abs(np.linalg.det(A))<1e-9: continue
    x=np.linalg.solve(A,b)
    if all(a@x<=h+1e-6 for a,h,_ in cons):
        if not any(np.allclose(x,v[0],atol=1e-5) for v in verts):
            verts.append((x,[cons[i][2] for i in range(len(cons)) if abs(cons[i][0]@x-cons[i][1])<1e-6]))
if __name__=="__main__":
    print(f"{len(verts)} vertices of the stability region (dmu, eV):")
    for i,(x,act) in enumerate(sorted(verts,key=lambda v:-v[0][3])):
        print(f"  V{i:02d} dCs={x[0]:7.3f} dNa={x[1]:7.3f} dYb={x[2]:7.3f} dCl={x[3]:7.3f} | in equilibrium with: {', '.join(act)}")
    json.dump({"mu0":mu0,"dHhost":dHhost,"vertices":[{"dmu":dict(zip(EL,x.tolist())),"phases":act} for x,act in sorted(verts,key=lambda v:-v[0][3])]},
              open(S+"chempot_region.json","w"),indent=1)

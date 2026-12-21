#!/usr/bin/env python3
"""Defect formation energies, averaged transition levels, self-consistent Fermi level, Frenkel/Schottky isolated limits.
E_f(D,q) = E_D,q - E_bulk - sum_i n_i (mu0_i + dmu_i) + q (E_VBM + E_F) + E_corr(q)    [PBE, Gamma, 320-atom cell]
Options: CLCORR (fit Cl reference to exp dH of NaCl and CsCl), YBCL2 (bound dmu_Yb + 2 dmu_Cl <= dH_exp(YbCl2))."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
import json, re, itertools, sys, numpy as np
RY=13.605693123; KJ=96.4853; KB=8.617333e-5
S=str(ROOT / "analysis/data") + "/"
EVBM=1.8741; EG=5.3806; EBULK=-17238.45042681*RY
rows=json.load(open(S+"energies_all.json")); corr=json.load(open(S+"corrections.json"))
# V_Yb high-spin (tot_mag 3) single point: SCF stalled at est. accuracy 1.5e-5 Ry after 500 it, last energies stable to <0.01 meV
rows.append({"dir":"QE_charged/V_Yb_site0288_spin2","E_Ry":-17113.17774802,"done":True})
E={r["dir"].split("/")[1]+("@refine" if r["dir"].startswith("QE_refine") else ""):r["E_Ry"]*RY for r in rows if r["E_Ry"] is not None and r["done"]}
ALIAS={"BENCH_Na_i":"Na_i_02"}   # run started from the ideal unrelaxed defect, named without a site label
def base_of(name):
    # alternative structures of the same defect: relaxations started from the ideal unrelaxed defect (BENCH_), distortion-search winners (_dist), spin relaxations
    n=ALIAS.get(name,name); n=re.sub(r"^BENCH_","",n)
    return re.sub(r"(@refine|_q[pm]\d|_spinrelax|_spin2?|_spin|_dist)$","",n)
def nvec(base):
    m=re.match(r"V_(\w\w?)_site",base)
    if m: return {m.group(1):-1}
    m=re.match(r"(\w\w?)_on_(\w\w?)_site",base)
    if m: return {m.group(1):+1,m.group(2):-1}
    m=re.match(r"(\w\w?)_i_(\d\d|V\d)",base)
    if m: return {m.group(1):+1}
    return {}
# ---- states: neutral (min over non-spin/spin variants), closed-shell charged
states={}   # base -> {q: (E, label)}
for k,e in E.items():
    b=base_of(k); 
    if b in ("BULK_gamma",) or b.startswith(("Frenkel","Schottky","Cs_i_00","Na_i_00")): continue
    m=re.search(r"_q([pm])(\d)$",k); q=(int(m.group(2))*(1 if m.group(1)=="p" else -1)) if m else 0
    if q==0 and not (k.endswith("@refine") or "_spin" in k or k.startswith("BENCH_") or k.endswith("_dist")): continue
    cur=states.setdefault(b,{}).get(q)
    if cur is None or e<cur[0]: states[b][q]=(e,k)
# ---- chemical potentials
def region(clcorr,ybcl2):
    sys.argv=[sys.argv[0]]; import importlib.util
    spec=importlib.util.spec_from_file_location("cp",str(ROOT / "analysis/scripts/chempot.py")); cp=importlib.util.module_from_spec(spec)
    import contextlib,io
    with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(cp)
    mu0=dict(cp.mu0); delta=0.0
    if clcorr:
        errs=[cp.dH({"Na":1,"Cl":1},cp.E["NaCl_B1"])-cp.exp["NaCl"], cp.dH({"Cs":1,"Cl":1},min(cp.E["CsCl_B1"],cp.E["CsCl_B2"]))-cp.exp["CsCl"]]
        delta=float(np.mean(errs)); mu0["Cl"]=cp.mu0["Cl"]-(-delta)*0  # placeholder (set below)
        mu0["Cl"]=cp.mu0["Cl"]+delta*0  # keep explicit below
        mu0["Cl"]=cp.mu0["Cl"]-delta*-1  # raise mu0_Cl by delta (Cl2 overbound in PBE)
        mu0["Yb"]=cp.eY-3*mu0["Cl"]-cp.exp["YbCl3"]
    dH=lambda c,e: e-sum(c[k]*mu0[k] for k in c)
    EL=["Cs","Na","Yb","Cl"]; host={"Cs":2,"Na":1,"Yb":1,"Cl":6}; dHh=dH(host,cp.EB)
    cons=[(np.array([c.get(x,0) for x in EL],float),dH(c,cp.per_fu(n)[1]),n) for n,(c,h) in cp.phases.items()]
    if ybcl2 is not None: cons.append((np.array([0,0,1,2],float),ybcl2/KJ*-1*-1 if False else -abs(ybcl2)/KJ,"YbCl2(exp)"))
    cons+=[(np.eye(4)[i],0.0,EL[i]+"(elem)") for i in range(4)]
    Aeq=np.array([host[x] for x in EL],float); verts=[]
    for trio in itertools.combinations(range(len(cons)),3):
        A=np.vstack([Aeq]+[cons[i][0] for i in trio]); b=np.array([dHh]+[cons[i][1] for i in trio])
        if abs(np.linalg.det(A))<1e-9: continue
        x=np.linalg.solve(A,b)
        if all(a@x<=h+1e-6 for a,h,_ in cons) and not any(np.allclose(x,v[0],atol=1e-5) for v in verts):
            verts.append((x,[c[2] for c in cons if abs(c[0]@x-c[1])<1e-6]))
    verts.sort(key=lambda v:-v[0][3])
    return mu0,delta,dHh,[(dict(zip(EL,x)),act) for x,act in verts]
def Ef0(b,q,mu0,dmu):   # formation energy at E_F = 0 (VBM)
    e,lab=states[b][q]; n=nvec(b)
    ec=corr[lab]["E_corr"] if q!=0 else 0.0
    return e-EBULK-sum(v*(mu0[s]+dmu[s]) for s,v in n.items())+q*EVBM+ec
# host carriers from 2x2x2 bulk eigenvalues (per 320-atom cell)
def host_eigs():
    t=open(str(ROOT / "calculations/host_supercell_2x2x2/scf.out")).read()
    blk=t[t.rfind("End of self-consistent"):]; ev=[]
    for p in re.split(r"\n\s+k =",blk)[1:]:
        rest=p.split("\n",1)[1].split("occupation numbers")[0].split("the Fermi energy")[0]
        ev.append([float(x) for x in re.findall(r"-?\d+\.\d+",rest)][:1550])
    ev=np.array(ev); return ev[:,:1280]-ev[:,:1280].max(), ev[:,1280:]-ev[:,:1280].max()
VB,CB=host_eigs()
def carriers(EF,T):  # per f.u.
    p=2*np.sum(1/(1+np.exp(np.clip((EF-VB)/(KB*T),-700,700))))/VB.shape[0]/32
    n=2*np.sum(1/(1+np.exp(np.clip((CB-EF)/(KB*T),-700,700))))/CB.shape[0]/32
    return n,p
NS={"Cs":2,"Na":1,"Yb":1,"Cl":6}
def nsites(b):
    m=re.match(r"V_(\w\w?)_site",b) or re.match(r"\w\w?_on_(\w\w?)_site",b)
    return NS[m.group(1)] if m else 1.0
def scfermi(mu0,dmu,T):
    f0={(b,q):Ef0(b,q,mu0,dmu) for b in states for q in states[b]}
    def charge(EF):
        n,p=carriers(EF,T); s=p-n
        for (b,q),e in f0.items(): s+=q*nsites(b)*np.exp(-min(e+q*EF,50*KB*T*20)/(KB*T)) if (e+q*EF)/(KB*T)<700 else 0
        return s
    lo,hi=-1.0,EG+1.0
    for _ in range(200):
        mid=(lo+hi)/2
        if charge(mid)>0: lo=mid
        else: hi=mid
    return mid
if __name__=="__main__":
    print("states:"); [print(f"  {b:22s} "+", ".join(f"q={q:+d}:{lab}" for q,(e,lab) in sorted(states[b].items()))) for b in sorted(states)]
    for clcorr,yb in [(False,None),(True,None),(False,800.0),(True,800.0)]:
        mu0,delta,dHh,V=region(clcorr,yb)
        print(f"\n=== Cl ref corrected: {clcorr} (delta={delta:.3f} eV)  YbCl2 bound: {yb} kJ/mol   dH_host={dHh:.3f} eV/f.u., {len(V)} vertices")
        clr=max(V,key=lambda v:v[0]["Cl"]); clp=min(V,key=lambda v:v[0]["Cl"])
        for tag,(dmu,act) in [("Cl-rich",clr),("Cl-poor",clp)]:
            print(f"  [{tag}] dmu="+" ".join(f"{k}{v:+.2f}" for k,v in dmu.items())+f" | {', '.join(act)}")
            efs={T:scfermi(mu0,dmu,T) for T in (300,900)}
            print("    self-consistent E_F: "+", ".join(f"{T} K: {e:.2f} eV" for T,e in efs.items()))
            for b in sorted(states):
                qs=sorted(states[b]); f={q:Ef0(b,q,mu0,dmu) for q in qs}
                lev=[(f[0]-f[q])/q for q in qs if q!=0 and 0 in f]
                at=efs[300]; fmin=min(f[q]+q*at for q in qs)
                print(f"    {b:22s} "+" ".join(f"Ef(q={q:+d})={f[q]+q*at:6.2f}" for q in qs)+(f" | eps(0/{[q for q in qs if q][0]:+d}) = {lev[0]:5.2f} eV" if lev else ""))
    # Frenkel / Schottky isolated limits (chemical-potential independent)
    mu0,delta,dHh,V=region(False,None); dmu=V[0][0]
    f=lambda b,q: Ef0(b,q,mu0,dmu)
    FNa=f("V_Na_site0256",-1)+f("Na_i_02",+1); FCl=f("V_Cl_site0064",+1)+min(f("Cl_i_00",-1),f("Cl_i_02",-1))
    Sch=2*f("V_Cs_site0000",-1)+f("V_Na_site0256",-1)+f("V_Yb_site0288",-3)+6*f("V_Cl_site0064",+1)+sum(n*(mu0[s]+dmu[s]) for s,n in {"Cs":2,"Na":1,"Yb":1,"Cl":6}.items())-EBULK/32 if False else None
    # Schottky: sum of vacancy E_f (mu terms sum to -E_host/f.u.) -> independent of mu
    Sch=2*f("V_Cs_site0000",-1)+f("V_Na_site0256",-1)+f("V_Yb_site0288",-3)+6*f("V_Cl_site0064",+1)
    print(f"\nIsolated limits: Na Frenkel (V_Na- + Na_i+) = {FNa:.2f} eV ; Cl Frenkel (V_Cl+ + Cl_i-) = {FCl:.2f} eV ; Schottky (2V_Cs- + V_Na- + V_Yb3- + 6V_Cl+) = {Sch:.2f} eV/f.u. ({Sch/10:.2f} per vacancy)")

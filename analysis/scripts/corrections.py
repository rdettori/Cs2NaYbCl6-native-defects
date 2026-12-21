#!/usr/bin/env python3
"""Kumagai-Oba (extended FNV) point-charge corrections for the charged 320-atom cells.
Potentials: QE V_bare+V_H (electron potential energy u, eV) at atomic sites, Gaussian(0.5 A) average (pot_extract.py).
E_corr = E_PC + q*DV,  E_PC = alpha_M q^2 e^2/(2 eps L),  DV = < u_def(i) - u_bulk(species_i) - u_PC(i) >_far,
u_PC(r) = -q e^2 psi(r)/eps with psi the Ewald potential of a unit point charge plus neutralizing background (simple cubic L)."""
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
import json, re, sys, numpy as np
from math import erfc, pi
from itertools import product
D=str(ROOT / "analysis/data/vtot") + "/"
E2=14.399645; EPS=9.73; RFAR=float(sys.argv[1]) if len(sys.argv)>1 else 9.0
bulk=json.load(open(D+"BULK_gamma.json")); L=bulk["cell"][0][0]; V=L**3
assert np.allclose(np.array(bulk["cell"]),np.eye(3)*L,atol=1e-4)
ub={sp:np.mean([s[4] for s in bulk["sites"] if s[0]==sp]) for sp in ("Cs","Na","Yb","Cl")}
bpos=np.array([s[1:4] for s in bulk["sites"]]); bsp=np.array([s[0] for s in bulk["sites"]])
ETA=5.6/L; NR=range(-2,3); M=np.array([m for m in product(range(-8,9),repeat=3) if any(m)]); G=2*pi*M/L; G2=(G**2).sum(1)
GW=4*pi/V*np.exp(-G2/(4*ETA**2))/G2
def psi(r):  # periodic potential (1/A) of unit charge at origin with background, r != lattice point
    s=sum(erfc(ETA*np.linalg.norm(r+L*np.array(n)))/np.linalg.norm(r+L*np.array(n)) for n in product(NR,repeat=3))
    return s+np.sum(GW*np.cos(G@r))-pi/(V*ETA**2)
def psi_self():
    s=sum(erfc(ETA*L*np.linalg.norm(n))/(L*np.linalg.norm(n)) for n in product(NR,repeat=3) if any(n))
    return s+np.sum(GW)-pi/(V*ETA**2)-2*ETA/np.sqrt(pi)
alpha=-psi_self()*L
def mic(d): return d-L*np.round(d/L)
def center(dsp,dpos,tol=1.2):
    pts=[]
    for i,(sp,p) in enumerate(zip(bsp,bpos)):   # bulk sites left empty (vacancies, antisite sites)
        d=np.linalg.norm(mic(dpos[dsp==sp]-p),axis=1)
        if d.min()>tol: pts.append(p)
    for sp,p in zip(dsp,dpos):                  # atoms not on a bulk site of their species (interstitials, antisite atoms)
        d=np.linalg.norm(mic(bpos[bsp==sp]-p),axis=1)
        if d.min()>tol: pts.append(p)
    pts=np.array(pts); ref=pts[0]; return (ref+mic(pts-ref).mean(0))%L, len(pts)
if __name__=="__main__":
    print(f"L = {L:.4f} A, eps0 = {EPS}, Madelung alpha(sc) = {alpha:.6f} (ref 2.837297), R_far = {RFAR} A")
    res={}
    for f in sorted(__import__("glob").glob(D+"*_q[pm]*.json")):
        name=f.split("/")[-1][:-5]; q=int(re.search(r"_q([pm])(\d)",name).group(2))*(1 if "_qp" in name else -1)
        d=json.load(open(f)); dsp=np.array([s[0] for s in d["sites"]]); dpos=np.array([s[1:4] for s in d["sites"]]); u=np.array([s[4] for s in d["sites"]])
        c,npts=center(dsp,dpos); r=np.linalg.norm(mic(dpos-c),axis=1)
        upc=np.array([-q*E2*psi(mic(p-c))/EPS for p in dpos]); dv=u-np.array([ub[s] for s in dsp])
        far=r>RFAR; DV=np.mean(dv[far]-upc[far]); EPC=alpha*q*q*E2/(2*EPS*L)
        bins=[(6,8),(8,10),(10,12),(12,14),(14,19)]
        prof=[np.mean((dv-upc)[(r>a)&(r<=b)]) if np.any((r>a)&(r<=b)) else np.nan for a,b in bins]
        res[name]=dict(q=q,E_PC=EPC,DV=DV,E_corr=EPC+q*DV,std_far=float(np.std(dv[far]-upc[far])),n_far=int(far.sum()),center=c.tolist(),n_unmatched=npts,
                       profile=dict(zip([f"{a}-{b}" for a,b in bins],[float(x) for x in prof])))
        print(f"{name:26s} q={q:+d} unmatched={npts:2d} E_PC={EPC:6.3f} DV={DV:+7.4f} qDV={q*DV:+7.3f} E_corr={EPC+q*DV:6.3f} eV | far n={far.sum():3d} std={np.std(dv[far]-upc[far])*1000:5.1f} meV | dv-uPC by r-bin (meV): "+" ".join(f"{1000*x:+6.0f}" for x in prof))
    json.dump(res,open(str(ROOT / "analysis/data/corrections.json"),"w"),indent=1)

#!/usr/bin/env python3
"""Reduce a pp.x cube (plot_num=11, V_bare+V_H, Ry) to planar averages and atomic-site potentials.
Site potential = Gaussian-weighted average (sigma=0.5 A) centred exactly on each atom, evaluated in reciprocal space
(no grid-snapping error). Accepts .cube or .cube.gz. Output JSON in eV and Angstrom."""
import sys, json, gzip, numpy as np
BOHR=0.529177210903; RY=13.605693123; SIG=0.5
f=(gzip.open if sys.argv[1].endswith(".gz") else open)(sys.argv[1],"rt"); f.readline(); f.readline()
nat=abs(int(f.readline().split()[0])); n=[];vec=[]
for _ in range(3):
    p=f.readline().split(); n.append(int(p[0])); vec.append([float(x) for x in p[1:4]])
vec=np.array(vec)*BOHR; cell=vec*np.array(n)[:,None]
Z=[];pos=[]
for _ in range(nat):
    p=f.readline().split(); Z.append(int(p[0])); pos.append([float(x)*BOHR for x in p[2:5]])
V=np.array(f.read().split(),dtype=float).reshape(n)*RY; pos=np.array(pos)
planar=[V.mean(axis=tuple(j for j in range(3) if j!=i)).tolist() for i in range(3)]
Vg=np.fft.fftn(V)/V.size; B=2*np.pi*np.linalg.inv(cell).T
m=np.array(np.meshgrid(*[np.fft.fftfreq(k)*k for k in n],indexing="ij")).reshape(3,-1).T
G=m@B; G2=(G**2).sum(1); keep=G2*SIG**2/2<14.0
G=G[keep]; w=Vg.reshape(-1)[keep]*np.exp(-G2[keep]*SIG**2/2)
site=[float(np.real((w*np.exp(1j*(G@r))).sum())) for r in pos]
sym={55:"Cs",11:"Na",70:"Yb",17:"Cl"}
json.dump({"cell":cell.tolist(),"grid":n,"Vmean":float(V.mean()),"planar":planar,"site_kernel":"gaussian sigma %.2f A"%SIG,"nG":int(keep.sum()),
  "sites":[[sym.get(z,str(z)),*p.tolist(),v] for z,p,v in zip(Z,pos,site)]},open(sys.argv[2],"w"))
print(sys.argv[1],"grid",n,"Vmean %.4f eV"%V.mean(),"nsites",len(site),"nG",int(keep.sum()))

"""Helpers for the interstitial site search (numpy only).
Frame: the 320-atom BULK_gamma cell (cube L = 2a). The 80-atom screening cell has vectors (0,a,a),(a,0,a),(a,a,0) in the same frame."""
import numpy as np, json, re
UPF={"Cl":("35.453","Cl.pbe-n-rrkjus_psl.1.0.0.UPF"),"Cs":("132.905","Cs.pbe-spn-rrkjus_psl.1.0.0.UPF"),
     "Na":("22.98977","Na.pbe-spn-rrkjus_psl.1.0.0.UPF"),"Yb":("173.054","Yb.pbe-spdn-rrkjus_psl.1.0.0.UPF")}
ZVAL={"Cl":7,"Cs":9,"Na":9,"Yb":11}; QSP={"Cl":-1,"Cs":+1,"Na":+1,"Yb":+3}
def mic(d,cell):
    f=d@np.linalg.inv(cell); f-=np.round(f); return f@cell
def wrap(p,cell):
    f=p@np.linalg.inv(cell); return (f%1.0)@cell
def bulk(json_path):
    b=json.load(open(json_path)); L=b["cell"][0][0]
    return np.array([s[1:4] for s in b["sites"]]), np.array([s[0] for s in b["sites"]]), np.eye(3)*L
def host80(P320,S320,L):
    a=L/2; A=np.array([[0,a,a],[a,0,a],[a,a,0]],float)
    pos=[];sp=[]
    for p,s in zip(P320,S320):
        q=wrap(p,A)
        if not any(np.linalg.norm(mic(q-x,A))<0.1 for x in pos): pos.append(q); sp.append(s)
    assert len(pos)==80, len(pos)
    return np.array(pos),np.array(sp),A
def center_of(dpos,dsp,hpos,hsp,cell,tol=1.2):
    pts=[]
    for sp,p in zip(hsp,hpos):
        d=np.linalg.norm(mic(dpos[dsp==sp]-p,cell),axis=1)
        if d.min()>tol: pts.append(p)
    for sp,p in zip(dsp,dpos):
        d=np.linalg.norm(mic(hpos[hsp==sp]-p,cell),axis=1)
        if d.min()>tol: pts.append(p)
    pts=np.array(pts); ref=pts[0]; return ref+mic(pts-ref,cell).mean(0), len(pts)
def transplant(spos,ssp,scell,sc,hpos,hsp,hcell,hc,extra,Rlist=(5.5,5.0,6.0,4.5,6.5)):
    """Copy atoms within R of sc (source defect cell) into host cell around hc; extra = species dict the defect adds (e.g. {'Cl':1})."""
    for R in Rlist:
        rs=mic(spos-sc,scell); ins=np.linalg.norm(rs,axis=1)<R
        rh=mic(hpos-hc,hcell); inh=np.linalg.norm(rh,axis=1)<R
        add={};rem={}
        for s in ssp[ins]: add[s]=add.get(s,0)+1
        for s in hsp[inh]: rem[s]=rem.get(s,0)+1
        want={k:rem.get(k,0)+extra.get(k,0) for k in set(rem)|set(extra)}
        if {k:v for k,v in add.items() if v}=={k:v for k,v in want.items() if v}:
            pos=np.vstack([hpos[~inh],wrap(hc+rs[ins],hcell)]); sp=np.concatenate([hsp[~inh],ssp[ins]])
            return pos,sp,R
    raise RuntimeError("transplant: composition mismatch for all radii")
def pw_input(pos,sp,cell,q,nbnd,pseudo_dir,beta,nspin_block=""):
    order=["Cl","Cs","Na","Yb"]; idx=np.argsort([order.index(s) for s in sp],kind="stable")
    s="&CONTROL\n  calculation = 'relax'\n  restart_mode = 'from_scratch'\n  outdir = './out/'\n  prefix = 'CNYC'\n  pseudo_dir = '%s'\n  tprnfor = .true.\n  forc_conv_thr = 1.0d-3\n  nstep = 150\n  etot_conv_thr = 1.0d-5\n/\n"%pseudo_dir
    s+="&SYSTEM\n  ecutrho = 350.0d0\n  ecutwfc = 70.0d0\n  ibrav = 0\n  nat = %d\n  ntyp = 4\n  nbnd = %d\n  occupations = 'smearing'\n  smearing = 'gaussian'\n  degauss = 0.002d0\n  nosym = .true.\n  tot_charge = %.1f\n%s/\n"%(len(sp),nbnd,q,nspin_block)
    s+="&ELECTRONS\n  conv_thr = 1.0d-8\n  electron_maxstep = 300\n  diago_david_ndim = 4\n  mixing_beta = %.2fd0\n/\n&IONS\n/\nK_POINTS gamma\nATOMIC_SPECIES\n"%beta
    s+="".join("%-4s %s %s\n"%(e,UPF[e][0],UPF[e][1]) for e in order)
    s+="CELL_PARAMETERS angstrom\n"+"".join("  %16.10f %16.10f %16.10f\n"%tuple(v) for v in cell)
    s+="ATOMIC_POSITIONS angstrom\n"+"".join("%-3s %16.10f %16.10f %16.10f\n"%(sp[i],*pos[i]) for i in idx)
    return s
def nel(sp,q): return sum(ZVAL[s] for s in sp)-q
def read_final(relax_outs):
    """final energy (Ry), converged flag, final positions/species/cell from the last relax output"""
    import os
    E=None;conv=False;pos=None;sp=None;cell=None
    for o in relax_outs:
        t=open(o,errors="ignore").read()
        e=re.findall(r"^!\s+total energy\s+=\s+(-?[\d.]+)",t,re.M)
        if e: E=float(e[-1])
        if "bfgs converged" in t and "JOB DONE" in t: conv=True
        blocks=t.split("ATOMIC_POSITIONS")
        if len(blocks)>1:
            lines=blocks[-1].splitlines()[1:]; P=[];S=[]
            for l in lines:
                p=l.split()
                if len(p)<4 or p[0] not in UPF: break
                S.append(p[0]); P.append([float(x) for x in p[1:4]])
            pos=np.array(P); sp=np.array(S)
    return E,conv,pos,sp

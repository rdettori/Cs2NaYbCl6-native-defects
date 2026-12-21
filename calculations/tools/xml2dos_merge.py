#!/usr/bin/env python
"""Merge eigenvalues from one or more QE data-file-schema.xml (k-point batches of the same calculation) and
write a dos.x-like DOS: Gaussian smearing, same grid convention as dos.x (Emin..Emax step DeltaE, Int dos from Emin).
EF is recomputed from all k-points (Gaussian smearing, nelec from XML).  Usage:
  xml2dos_merge.py OUT.dos XML1 [XML2 ...] [--emin -15 --emax 10 --de 0.01 --degauss_ry 0.002]"""
import sys, argparse, numpy as np, xml.etree.ElementTree as ET
from scipy.special import erf, erfc
HA = 27.211386245988; RY = HA / 2
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("xml", nargs="+")
ap.add_argument("--emin", type=float, default=-15.0); ap.add_argument("--emax", type=float, default=10.0)
ap.add_argument("--de", type=float, default=0.01); ap.add_argument("--degauss_ry", type=float, default=0.002)
a = ap.parse_args()
eps, w, nelec = [], [], None
for f in a.xml:
    bs = ET.parse(f).getroot().find("output/band_structure")
    ne = float(bs.find("nelec").text); assert nelec is None or abs(ne - nelec) < 1e-6, "nelec mismatch"; nelec = ne
    lsda = bs.find("lsda") is not None and bs.find("lsda").text.strip().lower() == "true"
    if lsda: nup = int(bs.find("nbnd_up").text)
    for ks in bs.findall("ks_energies"):
        w.append(float(ks.find("k_point").attrib["weight"])); eps.append([float(x) for x in ks.find("eigenvalues").text.split()])
nb = min(len(e) for e in eps); eps = np.array([e[:nb] for e in eps]) * HA
# 2x2x2 grid without symmetry: all k-points have equal weight; spin factor 2 (spin-unpolarized) or 1 per channel (lsda: the
# eigenvalue list of each k-point holds nbnd_up up-spin then nbnd_dw down-spin levels; added 2026-11-08)
w = np.ones(len(w)) * (1.0 if lsda else 2.0) / len(w)
sig = a.degauss_ry * RY
def nel(ef): return float(np.sum(w[:, None] * 0.5 * erfc((eps - ef) / sig)))
def bis(target):   # smallest ef with nel(ef) >= target
    lo, hi = eps.min() - 5, eps.max() + 5
    for _ in range(200):
        mid = 0.5 * (lo + hi); (lo, hi) = (mid, hi) if nel(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)
tol = 1e-6 * nelec   # EF = middle of the interval where N(EF) = nelec (mid-gap for an insulator; unique if partially filled levels)
ef = 0.5 * (bis(nelec - tol) + bis(nelec + tol))
E = a.emin + a.de * np.arange(int(round((a.emax - a.emin) / a.de)) + 1)
dos = np.zeros_like(E); idos = np.zeros_like(E)
for k in range(eps.shape[0]):
    x = (E[None, :] - eps[k][:, None]) / sig
    dos += w[k] * (np.exp(-x ** 2) / np.sqrt(np.pi) / sig).sum(0)
    idos += w[k] * (0.5 * (1 + erf(x))).sum(0)
idos -= idos[0]
if lsda:   # spin-resolved DOS in OUT.spin (E, up, down)
    du = np.zeros_like(E); dd = np.zeros_like(E)
    for k in range(eps.shape[0]):
        xu = (E[None, :] - eps[k][:nup][:, None]) / sig; xd = (E[None, :] - eps[k][nup:][:, None]) / sig
        du += w[k] * (np.exp(-xu ** 2) / np.sqrt(np.pi) / sig).sum(0); dd += w[k] * (np.exp(-xd ** 2) / np.sqrt(np.pi) / sig).sum(0)
    with open(a.out + ".spin", "w") as f:
        f.write(f"#  E (eV)   dos_up(E)  dos_down(E) EFermi = {ef:8.3f} eV\n")
        for e_, u_, d_ in zip(E, du, dd): f.write(f"{e_:8.3f}  {u_:10.4E}  {d_:10.4E}\n")
with open(a.out, "w") as f:
    f.write(f"#  E (eV)   dos(E)     Int dos(E) EFermi = {ef:8.3f} eV\n")
    for e_, d_, i_ in zip(E, dos, idos): f.write(f"{e_:8.3f}  {d_:10.4E}  {i_:10.4E}\n")
print(f"wrote {a.out} (lsda={lsda}): {len(a.xml)} xml, nks={eps.shape[0]}, nbnd={nb}, nelec={nelec}, EF={ef:.4f} eV, highest band min={eps[:, -1].min():.2f} eV")

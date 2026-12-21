"""Replicate QE dos.x (Gaussian smearing, no spin) from data-file-schema.xml."""
import sys, numpy as np, xml.etree.ElementTree as ET
from math import erf
xml, out = sys.argv[1], sys.argv[2]
Emin, Emax, dE = -15.0, 10.0, 0.01
HA = 27.211386245988
r = ET.parse(xml).getroot()
bs = r.find("output/band_structure")
ngauss = r.find("input/spin") is not None  # placeholder
dg = float(bs.find("smearing").attrib.get("degauss", "0")) if bs.find("smearing") is not None else None
sm = r.find("output/band_structure/smearing")
degauss = float(sm.attrib["degauss"]) * HA if sm is not None else None   # Ha -> eV
if degauss is None:
    degauss = float(r.find("input/bands/smearing").attrib["degauss"]) * 2 * HA / 2
eps, wk = [], []
for ks in bs.findall("ks_energies"):
    wk.append(float(ks.find("k_point").attrib["weight"]))
    eps.append([float(x) for x in ks.find("eigenvalues").text.split()])
eps = np.array(eps) * HA; wk = np.array(wk); wk = wk / wk.sum() * 2.0   # spin factor 2
print("nk,nbnd:", eps.shape, "degauss(eV)=", degauss, "sum w=", wk.sum())
E = Emin + dE * np.arange(int(round((Emax - Emin) / dE)) + 1)
dos = np.zeros_like(E); idos = np.zeros_like(E)
for k in range(eps.shape[0]):
    e = eps[k][:, None]
    x = (E[None, :] - e) / degauss
    dos += wk[k] * (np.exp(-x ** 2) / np.sqrt(np.pi) / degauss).sum(0)
    idos += wk[k] * (0.5 * (1 + np.vectorize(erf)(x))).sum(0) if False else wk[k] * (0.5 * (1 + __import__("scipy.special", fromlist=["erf"]).erf(x))).sum(0)
idos -= idos[0]   # dos.x integrates from Emin (semicore states below Emin not counted)
ef = float(bs.find("fermi_energy").text) * HA if bs.find("fermi_energy") is not None else float("nan")
with open(out, "w") as f:
    f.write(f"#  E (eV)   dos(E)     Int dos(E) EFermi = {ef:8.3f} eV\n")
    for a, b, c in zip(E, dos, idos): f.write(f"{a:8.3f}  {b:10.4E}  {c:10.4E}\n")
print("EF", ef)

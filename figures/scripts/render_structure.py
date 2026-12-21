#!/usr/bin/env python3
"""Ray-traced picture of the conventional cell of Cs2NaYbCl6 (Fm-3m, a = 10.798 A, DFT; Na-Cl 2.811 A, Yb-Cl 2.588 A) with NaCl6
and YbCl6 octahedra, rendered with VMD 1.9.3 / TachyonInternal -> data/structure_render.png (used by fig1_overview.py).
VMD is fed the script on stdin (it exits early when stdin is at EOF, see memory notes)."""
import subprocess
import numpy as np
from PIL import Image
from paper_style import DATA, ELEM

a = 10.798; x = 2.811 / a
fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
na = fcc; yb = fcc + [.5, .5, .5]
cs = np.vstack([fcc + [.25, .25, .25], fcc + [.75, .75, .75]])
cl = np.vstack([fcc + d for d in ([x, 0, 0], [-x, 0, 0], [0, x, 0], [0, -x, 0], [0, 0, x], [0, 0, -x])])
def images(F, tol=1e-6):   # all periodic images inside the closed unit cube
    out = []
    for f in F % 1.0:
        for s in np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).T.reshape(-1, 3):
            g = f + s
            if np.all(g <= 1 + tol) and not any(np.allclose(g, o) for o in out): out.append(g)
    return np.array(out)
atoms = [("Na", images(na)), ("Yb", images(yb)), ("Cs", images(cs)), ("Cl", images(cl))]
# octahedra: centres inside the cube with all six Cl in a slightly enlarged box
oct_ = []
for el, F in (("Na", images(na)), ("Yb", images(yb))):
    for c in F:
        ligs = [c + d for d in np.array([[x, 0, 0], [-x, 0, 0], [0, x, 0], [0, -x, 0], [0, 0, x], [0, 0, -x]])]
        oct_.append((el, c * a, [l * a for l in ligs]))
xyz = DATA / "cnyc_conv.xyz"
lines = [f"{sum(len(F) for _, F in atoms)}", "Cs2NaYbCl6 conventional cell"]
for el, F in atoms:
    for f in F: lines.append(f"{el} {f[0]*a:.4f} {f[1]*a:.4f} {f[2]*a:.4f}")
xyz.write_text("\n".join(lines) + "\n")
hexc = lambda h: tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
faces = [(0, 2, 4), (0, 4, 3), (0, 3, 5), (0, 5, 2), (1, 2, 4), (1, 4, 3), (1, 3, 5), (1, 5, 2)]
tcl = [f"mol new {xyz} type xyz waitfor all", "display resize 1800 1800", "display projection orthographic",
       "display depthcue off", "axes location off", "color Display Background white", "display ambientocclusion on",
       "display shadows on", "display aoambient 0.85", "display aodirect 0.45", "mol delrep 0 top"]
for i, el in enumerate(("Cs", "Na", "Yb", "Cl")):
    r, g, b = hexc(ELEM[el]); cid = 20 + i
    tcl += [f"color change rgb {cid} {r:.3f} {g:.3f} {b:.3f}",
            f"mol representation VDW {dict(Cs=0.85, Na=0.45, Yb=0.55, Cl=0.36)[el]} 30", f"mol color ColorID {cid}",
            f"mol selection {{name {el}}}", "mol material AOChalky", "mol addrep top"]
for el, c, ligs in oct_:
    cid = 21 if el == "Na" else 22
    tcl += [f"graphics top color {cid}", "graphics top material AOChalky"]
    for f in faces:
        p = [ligs[k] for k in f]
        tcl.append("graphics top triangle " + " ".join("{%.3f %.3f %.3f}" % tuple(v) for v in p))
# cell edges
corners = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).T.reshape(-1, 3) * a
tcl += ["graphics top color gray", "graphics top material Opaque"]
for i in range(8):
    for j in range(i + 1, 8):
        if np.isclose(np.linalg.norm(corners[i] - corners[j]), a):
            tcl.append("graphics top cylinder {%.3f %.3f %.3f} {%.3f %.3f %.3f} radius 0.04" % (*corners[i], *corners[j]))
tcl += ["display resetview", "rotate y by 24", "rotate x by -18",
        "scale by 0.92", f"render TachyonInternal {DATA / 'structure_render.tga'}", "quit"]
(DATA / "render_structure.tcl").write_text("\n".join(tcl) + "\n")
subprocess.run(["vmd", "-dispdev", "text"], stdin=open(DATA / "render_structure.tcl"), check=True,
               stdout=subprocess.DEVNULL)
im = Image.open(DATA / "structure_render.tga").convert("RGB")
bg = Image.new("RGB", im.size, (255, 255, 255)); diff = np.array(im).astype(int).sum(-1) < 760
ys, xs = np.where(diff); W, H = im.size
im = im.crop((max(xs.min() - 10, 0), max(ys.min() - 10, 0), min(xs.max() + 10, W), min(ys.max() + 10, H)))
im.save(DATA / "structure_render.png"); (DATA / "structure_render.tga").unlink()
print("wrote", DATA / "structure_render.png", im.size)

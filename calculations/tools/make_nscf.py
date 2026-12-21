#!/usr/bin/env python
"""make_nscf.py RELAX_IN NBATCH NDIM [DIAG] : nscf_b{1..N}.in for the 2x2x2 (Gamma-centred, no symmetry) DOS with 1550 bands.
Positions and cell are read by pw.x from the XML in each out_nscf_bX/CNYC.save (copied from the relaxed ./out)."""
import sys, re
s = open(sys.argv[1]).read(); nb = int(sys.argv[2]); nd = int(sys.argv[3]); diag = sys.argv[4] if len(sys.argv) > 4 else "david"
# NSCF eigensolver threshold is ethr = 0.1*min(1e-2, conv_thr/nelec): conv_thr 1e-8 gives ~4e-13 and Davidson fails with
# "problems computing cholesky" (seen twice). 1e-6 gives ~4e-11 Ry, ample for a DOS on a 0.01 eV grid.
s = re.sub(r"(?<![a-z_])conv_thr\s*=\s*[\d.dDeE+-]+", "conv_thr = 1.0d-6", s)
if diag != "david":
    s = s.replace("diago_david_ndim", "diagonalization = '%s'\n  diago_david_ndim" % diag, 1)
s = re.sub(r"calculation\s*=\s*'\w+'", "calculation = 'nscf'", s)
s = re.sub(r"\n\s*startingpot\s*=\s*'\w+'", "", s)
s = re.sub(r"\n\s*nstep\s*=\s*\d+", "", s)
s = re.sub(r"nbnd\s*=\s*\d+", "nbnd = 1550", s)
s = re.sub(r"diago_david_ndim\s*=\s*\d+", f"diago_david_ndim = {nd}", s)
s = re.sub(r"&IONS\s*\n\s*/\s*\n", "", s)
s = re.sub(r"K_POINTS gamma\s*\n", "", s)
kpts = [(a, b, c) for a in (0, .5) for b in (0, .5) for c in (0, .5)]
per = len(kpts) // nb
for i in range(nb):
    t = re.sub(r"outdir\s*=\s*'[^']*'", f"outdir = './out_nscf_b{i+1}/'", s)
    t = re.sub(r"disk_io\s*=\s*'\w+'\n", "", t)
    t = t.replace(f"outdir = './out_nscf_b{i+1}/'", f"outdir = './out_nscf_b{i+1}/'\n  disk_io = 'nowf'")
    sub = kpts[i * per:(i + 1) * per]
    t = t.replace("ATOMIC_SPECIES", "K_POINTS crystal\n%d\n%s\nATOMIC_SPECIES" % (len(sub), "\n".join("%.4f %.4f %.4f 1.0" % k for k in sub)), 1)
    open(f"nscf_b{i+1}.in", "w").write(t)
print(f"{nb} nscf batches x {per} k-points, diago_david_ndim={nd}, diagonalization={diag}, conv_thr=1e-6")

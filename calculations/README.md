# Calculations

Each folder holds the `pw.x` input of a run (`relax.in`, `scf.in`, or `pw.in`), the `projwfc.x` input where projections
were computed, and the final structure as extended xyz (`final_relax.extxyz`, `final_scf.extxyz`, or `final_pw.extxyz`,
with total energy in eV and forces in eV/angstrom). `CNYC_refined.dos` is the density of states from a
non-self-consistent run on a 2 x 2 x 2 grid with 1550 bands, in the format of `dos.x` (energy in eV, Gaussian
broadening 0.002 Ry). Files named `relax_r1.in`, `final_relax_r1.extxyz`, and so on belong to restarts of the same
relaxation; the last one is the final structure. `index.csv` lists the runs of `QE_refine` and `QE_charged` with atoms, charge, spin, and
final energy in Ry.

## Folders

| Folder | Content |
|---|---|
| `QE_refine/` | Neutral defects in the 320-atom supercell, without spin polarization, and the pristine supercell (`BULK_gamma`). |
| `QE_charged/` | Charged states, spin-polarized runs, and repeated relaxations of the same defects (see the suffixes below). |
| `vacancy_pairs/` | Bound Na-Cl vacancy pair at first (`nn`) and second (`2nn`) neighbors, and the first-neighbor pair with one added electron (`nn_qm1`). |
| `interstitial_search/` | Search for interstitial sites in 81-atom cells: three void sites (`V0`, `V1`, `V2`) and the adopted configurations (`cur`) for each species. |
| `distortion_search/` | Search for distorted hole traps in 80- and 81-atom cells: the bonds between the defect and its Cl neighbors are compressed or stretched by the fraction in the name (`d-0.25` is a compression of 25%), with explicit Cl2 dimers (`dimer`) and the reference configurations (`cur`). |
| `competing_phases/` | Elemental references (Cs, Na, Cl2) and the eleven competing chlorides, fully relaxed; `energies.txt` lists the final energies and the source of each structure. |
| `dfpt_dielectric/` | Dielectric constants of the primitive cell from `ph.x` and `dynmat.x`. |
| `host_primitive_cell/` | Relaxation, band structure, and DOS of the 10-atom primitive cell. |
| `host_supercell_2x2x2/` | Pristine 320-atom supercell on a 2 x 2 x 2 grid with 1550 bands (band edges and carrier statistics). |
| `tools/` | Helper scripts: `make_nscf.py` writes the non-self-consistent inputs for the DOS from a relaxation input, `pot_extract.py` reduces a `pp.x` cube of the electrostatic potential to the atomic-site potentials, `xml2dos_merge.py` builds the DOS from the eigenvalues. |

## Names

- `V_X_siteNNNN`: vacancy of species X; `NNNN` is the index of the removed atom in the pristine supercell.
- `A_on_B_siteNNNN`: antisite, atom A on the site of B.
- `X_i_00`, `X_i_02`: interstitial of species X started from one of the two initial sites; `Yb_i_V2`: the Yb
  interstitial in the void site found by the search.
- `Frenkel_X_near`, `Frenkel_X_far`: neutral Frenkel pairs at two separations.
- `_qm1`, `_qm2`, ...: total charge -1, -2, ...; `_qp1`, `_qp2`, ...: total charge +1, +2, ...
- `_spin`: spin-polarized single point at the relaxed non-spin geometry; `_spinrelax`: spin-polarized relaxation;
  `_spin2`: high-spin state of the Yb vacancy.
- `_dist`: lowest structure found by the distortion search (three-center unit of the Cl interstitial).
- `BENCH_`: relaxation of the same defect repeated from the ideal unrelaxed geometry, with atoms near the defect
  displaced at random by 0.05 angstrom.
- `Frenkel_Cl_far_v2`: the far Cl Frenkel pair used in the paper (second build of this cell).

Two of the eight interstitial starts have no entry of their own in the energy table. The Na interstitial at site 00 has
the same starting geometry as `Na_i_02` and was not run separately. The Cs interstitial at site 00 (`QE_refine/Cs_i_00`)
relaxes to the same structure as `Cs_i_02`, within 3 meV.

The names `QE_refine` and `QE_charged` are the labels of the two series of runs; they are kept because the analysis
scripts identify the runs by them.

# Native defects in Cs2NaYbCl6: data and scripts

This repository holds the data behind the paper

> R. Dettori, A. Cappai, C. Melis, and L. Colombo,
> *Native defects in Cs2NaYbCl6: from vacancy compensation to molecular hole trapping*.

It contains the Quantum ESPRESSO inputs and the relaxed structures of every calculation used in the paper,
the total energies and the analysis that turns them into formation energies, transition levels, and defect
concentrations, and the scripts that draw the figures. The journal reference will be added on publication.

## Contents

| Folder | Content |
|---|---|
| `calculations/` | One folder per run: `pw.x` inputs, relaxed structure (extended xyz, with energy and forces), density of states where computed. See `calculations/README.md` for the naming rules and `calculations/index.csv` for the list of runs with their final energies. |
| `analysis/scripts/` | Formation energies, finite-size corrections, stability region, self-consistent Fermi level, vacancy association, Loewdin weights. |
| `analysis/data/` | Total energies (`energies_all.json`), corrections, site potentials, densities of states, orbital maps, selected `projwfc.x` outputs. |
| `figures/scripts/` | One script per figure, plus `text_numbers.py`, which computes the derived numbers quoted in the text. |
| `figures/data/` | Inputs of the figure scripts (`numbers.json`, JANAF table of Cl2, structure renders). |
| `figures/reference/` | The figures of the paper as PDF files, for comparison. |

## Method in brief

All calculations use Quantum ESPRESSO 7.1 with the PBE functional and ultrasoft pseudopotentials from pslibrary 1.0.0
(`Cs.pbe-spn-rrkjus_psl.1.0.0.UPF`, `Na.pbe-spn-rrkjus_psl.1.0.0.UPF`, `Cl.pbe-n-rrkjus_psl.1.0.0.UPF`, and
`Yb.pbe-spdn-rrkjus_psl.1.0.0.UPF`, with the 4f shell of Yb in the core). The cutoffs are 70 Ry for the wavefunctions
and 350 Ry for the density. Defects are relaxed at the Gamma point in a 320-atom supercell, a 2 x 2 x 2 repetition
of the conventional cell, with a force threshold of 0.001 Ry/bohr. Densities of states come from a non-self-consistent
run on a 2 x 2 x 2 k-point grid with 1550 bands. The pseudopotential files are not included; the inputs expect them
in a folder `Pseudo/` two levels above each run.

Charged defects are corrected with the scheme of Kumagai and Oba, with a static dielectric constant of 9.73 from
density functional perturbation theory (`calculations/dfpt_dielectric/`).

## How to reproduce the results

The scripts need Python 3.10 or later with `numpy`, `scipy`, `matplotlib`, and `pillow`. They locate the data from
their own position, so they can be run from any directory.

```
cd analysis/scripts
python3 chempot.py          # stability region of the host against the competing phases
python3 corrections.py      # finite-size corrections of the charged cells -> analysis/data/corrections.json
python3 fe_final.py         # transition levels, Fermi level, concentrations -> analysis/data/fe_final.json
python3 analyze_pair.py     # binding energy and concentration of the bound Na-Cl vacancy pair
python3 pair_level.py       # correction and structure of the pair with one added electron
python3 pair_lowdin.py      # localization of the electron trapped by the pair and by the isolated Cl vacancy
python3 lowdin_compare.py   # Loewdin weights of the hole states of Cl_i, V_Na, and Cl_Cs

cd ../../figures/scripts
python3 text_numbers.py     # derived numbers quoted in the paper -> figures/data/numbers.json
python3 frozen_fermi.py     # Fermi level of a quenched crystal -> figures/data/frozen_fermi.json
python3 fig2_region.py      # and the other figure scripts; output in figures/output/
```

| Figure | Script |
|---|---|
| Fig. 1 (structure and workflow) | `fig1_overview.py` (the structure render comes from `render_structure.py`, which needs VMD; the image is provided) |
| Fig. 2 (stability region) | `fig2_region.py` |
| Fig. 3 (formation energies) | `fig2_formation.py` |
| Fig. 4 (Fermi level and concentrations) | `fig3_equilibrium.py` |
| Fig. 5 (transition levels) | `fig4_levels.py` |
| Fig. 6 (structures of the hole traps) | `fig6_structures.py` |
| Fig. 7 (hole-trap states, negative U) | `fig7_holetraps.py` |
| Fig. S1 (pristine crystal) | `figS1_pristine_dft.py` |
| Fig. S2 (competing phases) | `figS_phases.py` (the renders of the phases are provided in `figures/data/phase_renders/`) |
| Fig. S3 (formation energies, reducing limit) | `fig2_formation.py` |
| Fig. S4 (charged-state DOS) | `figS_charged_dos.py` |
| Figs. S5 and S6 (antibonding states of Cl3 and Cl5) | `figS_sigma_Cl3.py`, `figS_sigma_Cl5.py` |

The figures written to `figures/output/` are identical to those in `figures/reference/`.

## Units and conventions

Total energies in `calculations/index.csv` and in `analysis/data/energies_all.json` are in Ry; the extended xyz files
follow the ASE convention (eV and angstrom). Formation energies, levels, and corrections are in eV, concentrations in
cm^-3. Transition levels and Fermi levels are measured from the valence band maximum of the pristine supercell.

## Not included

Wavefunctions, charge densities, and potential cube files are not stored here because of their size. The site
potentials used for the finite-size corrections (`analysis/data/vtot/`) and the orbital maps
(`analysis/data/orbital_sigma/`) are the compact quantities extracted from them.

## License

Copyright (c) 2026 Riccardo Dettori, Antonio Cappai, Claudio Melis, and Luciano Colombo.

The scripts (the Python files in `analysis/scripts/`, `figures/scripts/`, and `calculations/tools/`) are released under
the MIT License, see `LICENSE`. The data, the Quantum ESPRESSO inputs, the structures, and the figures are released
under the Creative Commons Attribution 4.0 International license, see `LICENSE-DATA`. If you use them, please cite the
paper.

Two items come from other sources and keep their own terms. The table `figures/data/janaf_Cl2.txt` is taken from the
NIST-JANAF Thermochemical Tables. The starting structures of the competing phases come from the Open Quantum Materials
Database, as listed in `calculations/competing_phases/energies.txt`.

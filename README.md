# Enhanced sampling of alanine dipeptide with OpenMM

A hands-on computational biophysics benchmark comparing conventional molecular dynamics (MD), native well-tempered metadynamics (WTMetaD), and umbrella sampling (US). The project focuses on conformational exploration, periodic free-energy reconstruction and statistical diagnostics. It uses OpenMM and MDAnalysis, without requiring PLUMED or GROMACS.

## Main results

| Metric | Result |
|---|---:|
| Unbiased MD coverage, 2 ns | 19.14% |
| WTMetaD coverage, 2 ns | 58.02% |
| Unbiased MD coverage, 10 ns | 26.62% |
| WTMetaD coverage, 10 ns | 91.82% |
| Coverage ratio at 10 ns | 3.45× |
| Minimum / mean neighboring US overlap | 0.182 / 0.363 |
| WHAM–WTMetaD PMF RMSE | 1.376 kJ/mol |
| WHAM first vs last 500 ps RMSE | 0.932 kJ/mol |
| WHAM mean bootstrap standard error | 0.518 kJ/mol |

Coverage is the fraction of 10° × 10° angular bins visited at least once, not equilibrium population or effective sample size.

![Conformational sampling](figures/ramachandran_10ns.png)

![Cross-method PMF comparison](figures/pmf_comparison.png)

## Simulation protocol

All simulations used solvated ACE–ALA–NME, AMBER ff14SB, TIP3P water, PME (1 nm cutoff), hydrogen-bond constraints, a 2 fs timestep, a Langevin Middle integrator (1 ps⁻¹), 300 K and 1 bar. Production coordinates were saved every 1 ps. OpenMM 8.1.0 with CUDA was used for simulation.

| Method | Protocol |
|---|---|
| Conventional MD | Minimization, 100 ps equilibration, 2 ns production followed by 8 ns extension |
| WTMetaD | Separate 2 ns and 10 ns runs; periodic φ and ψ CVs, initial hill height 1.2 kJ/mol, width 0.35 rad, bias factor 10, deposition every 1 ps; 181 × 181 bias grid |
| US | 36 periodic φ windows (−180° to 170°, 10° spacing), harmonic restraint 300 kJ/mol/rad², 100 ps equilibration and 1 ns production per window |

The longer WTMetaD run saves state and accumulated bias in 500 ps blocks. US starting coordinates were selected from the 10 ns WTMetaD trajectory; only coordinates and box vectors were transferred, not its bias.

## Analysis

- MDAnalysis extracts backbone φ and ψ angles.
- Identical 10° bins quantify geometric exploration.
- Successive 500 ps WTMetaD FES snapshots are compared after alignment of their arbitrary energy offsets.
- Neighboring US histogram overlap is calculated from normalized 5° histograms, including the periodic boundary pair.
- A NumPy-based periodic WHAM solver reconstructs the φ PMF using 2° bins. The metadynamics 2D FES is marginalized over ψ by Boltzmann integration, not arithmetic averaging.
- WHAM stability is assessed using cumulative intervals and separate trajectory halves. Pointwise 95% bootstrap intervals use 200 replicates of 100 ps blocks.

![Metadynamics free energy surface](figures/metadynamics_fes_10ns.png)

![FES stability](figures/metadynamics_fes_rmse.png)

![Umbrella overlap](figures/umbrella_overlap.png)

![WHAM uncertainty](figures/wham_bootstrap.png)

## Reproduce the workflow

Create an environment (the YAML is a proposed minimal environment, not an exact tested lockfile):

```bash
conda env create -f environment.yml
conda activate openmm-enhanced-sampling
python -m openmm.testInstallation
```

The simulation scripts select CUDA; use an allocated GPU on an HPC cluster. Run the following from the repository root, using a fresh working copy if preserving existing outputs:

```bash
(cd 01_unbiased_MD && python run_md.py && python analysis.py)
(cd 02_metadynamics && python run_metad.py && python analysis_metad.py)
(cd 01_unbiased_MD_10ns && python continue_md.py && python analysis.py)
(cd 02_metadynamics_10ns && python run_metad.py && python analysis_metad.py && python sampling_coverage_fes_convergence.py)
(cd 03_umbrella_sampling && python prepare_windows.py)
(cd 03_umbrella_sampling && for i in $(seq 0 35); do python -u run_umbrella.py "$i" || exit 1; done)
(cd 03_umbrella_sampling && python umbrella_window_sampling_analysis.py && python wham_pmf_reconstruction.py && python compare_umbrella_metadynamics_pmf.py && python wham_convergence_bootstrap.py)
```

Raw trajectories are excluded from version control; regenerate them using the simulation scripts. Small derived numerical outputs and selected figures can be retained. The starting PDB is `00_system/alanine-dipeptide-explicit.pdb`, from the [OpenMM 8.1.0 test systems](https://github.com/openmm/openmm/blob/8.1.0/wrappers/python/tests/systems/alanine-dipeptide-explicit.pdb). Preserve its upstream attribution and applicable license when redistributing it.

## Limitations

This is a learning benchmark, not a claim of definitive equilibrium convergence or a new research finding. Successive cumulative free-energy estimates share simulation history. US φ overlap does not guarantee equilibration of ψ, and several windows show limited ψ transitions. The two biased methods use the same force field and US was initialized from WTMetaD configurations; their agreement is a methodological cross-check, not independent replication. Bootstrap intervals are conditional on observed sampling, use a fixed 100 ps block size, and do not account for entirely unvisited states. Block-size sensitivity and independent simulation replicas were not investigated. The 1D PMF comparison does not validate every feature of the 2D FES.

## References and learning resources

- [OpenMM 8.1 documentation](https://docs.openmm.org/8.1.0/)
- [OpenMM Cookbook: Umbrella sampling](https://openmm.github.io/openmm-cookbook/dev/notebooks/tutorials/umbrella_sampling.html)
- [PLUMED Masterclass: Metadynamics](https://www.plumed.org/doc-v2.9/user-doc/html/masterclass-21-4.html)
- Barducci, Bussi and Parrinello, *Well-Tempered Metadynamics*, Phys. Rev. Lett. 100, 020603 (2008). [DOI](https://doi.org/10.1103/PhysRevLett.100.020603)
- Kumar et al., *The weighted histogram analysis method for free-energy calculations on biomolecules. I. The method*, J. Comput. Chem. 13, 1011–1021 (1992). [DOI](https://doi.org/10.1002/jcc.540130812)

## Author

Sk Hasibo Hassan — computational chemistry / biophysics.

# Alanine MetaD + Girsanov Reweighting How-To

This repository bundles everything that is required to run CUDA metadynamics of alanine dipeptide and to extract Markov-state kinetics with the Girsanov reweighting approach described in https://pubs.acs.org/doi/full/10.1021/acs.jpcb.4c01702.  The workflow now lives entirely inside the `rt-msm` conda environment, which contains OpenMM, OpenMM-Plumed, the authors' OpenMMTools fork, and the analysis stack (deeptime, numpy, pandas, matplotlib, reweightingtools).

Amber topologies and coordinates are the only supported inputs (`.prmtop`, `.inpcrd`).  All examples below assume that `inputMD/ala2_tip3p.*` and `plumedMD/plumed.dat` are untouched copies of the provided alanine test case.

---

## Repository Layout

```
metaD/
├── inputMD/               # Amber input files
├── plumedMD/              # PLUMED control file and restart data
├── outputMD_cuda_accel/   # Latest CUDA run (created below). trajectory.dcd not included for size reasons
├── COLVAR / HILLS         # Written by PLUMED into the repo root
├── run_metad_girsanov_openmm.py
├── analysis.py
└── reweightingtools/      # Fork that ships with the project
```

---

## Step 1 - Run the biased simulation (rt-msm, CUDA only)

1. Activate the environment and confirm that CUDA is visible.  If `nvidia-smi` fails, fix the GPU session before continuing.

   ```bash
   conda activate rt-msm
   cd /home/mestevez/Projects/Girsanov/metaD
   nvidia-smi
   ```

2. Inspect `plumedMD/plumed.dat`.  Hills are dropped every 250 steps with a 0.4 kcal/mol height, which accelerates barrier crossings relative to the original example.  Leave the `PRINT` statements untouched; PLUMED writes `COLVAR` and `BIAS` in the repo root so the same files can be analysed repeatedly.

3. Launch the CUDA run (about 1.5 million biased steps).  The command below matches the production run used for the latest analysis.

   ```bash
   python run_metad_girsanov_openmm.py \
       --platform CUDA \
       --prmtop inputMD/ala2_tip3p.prmtop \
       --inpcrd inputMD/ala2_tip3p.inpcrd \
       --plumed plumed.dat \
       --output-dir outputMD_cuda_accel \
       --equil-steps 75000 \
       --production-steps 1500000 \
       --nstxout 100
   ```

   The wrapper validates the inputs, prints the full configuration, and aborts if CUDA cannot be initialised.  Do **not** accept a CPU fallback: stop, fix the GPU session, and rerun the same command so that timings remain comparable.

4. Artifacts to keep:
   - `outputMD_cuda_accel/` - DCD trajectory, OpenMM log, and `ReweightingFactors.txt`
   - `COLVAR`, `HILLS`, `BIAS` in the repo root - fresh copies from the accelerated run
   - `plumedMD/chckpt` - PLUMED restart (only relevant if you plan to extend the trajectory)

---

## Step 2 - Analyse the COLVAR and weights (rt-msm)

1. Stay inside the `rt-msm` environment.  The analysis script only needs the `COLVAR` produced above and the matching `ReweightingFactors.txt`.

2. Run the MSM workflow.  The new defaults stabilise the Girsanov factors, automatically trim disconnected states, and rely entirely on Deeptime estimators (`TransitionCountEstimator`, `GirsanovReweightingEstimator`, `MarkovStateModel`, `pcca`, `ck_test`).  A slightly coarser grid (`--gridsize 60`) was sufficient for the accelerated dataset.  Use `--ck-multiples` to control the Chapman-Kolmogorov test (multiples of `--kinetics-lag`) and `--network-threshold` to hide tiny transition probabilities in the FEL network plot.

   ```bash
   python analysis.py \
       --colvar COLVAR \
       --weights outputMD_cuda_accel/ReweightingFactors.txt \
       --analysis-dir analysis_MD_cuda_accel \
       --gridsize 60 \
       --lagtimes 1 2 4 6 8 10 12 \
       --kinetics-lag 6
   ```

   The script will emit a single `[done]` line when every stage (COLVAR parsing, weight stabilisation, ITS scans, MSM construction, coarse graining) finishes successfully.  If you see warnings about short trajectories or disconnected MSMs, reduce the grid size and lag times or rerun the simulation with a tighter `nstxout`.

3. Key outputs in `analysis_MD_cuda_accel/`:
   - `grid_metadata.json` - phi/psi bounds and bin edges
   - `traj.npy`, `discretized_60.npy` - raw and binned dihedrals
   - `M_factors.npy`, `g_factors.npy` - stabilised Girsanov factors (kept in the original units so they remain compatible with reweightingtools)
   - `its_unwght_60.npy`, `its_rwght_60.npy`, `its_mode1.png` - Deeptime implied-timescale scan (unweighted vs. Girsanov)
   - `fel.png`, `state_map.png`, `fel_states.png`, `fel_pcca.png` - free-energy surfaces (raw, box overlay, PCCA clustering)
   - `network.png` - macro-state transition network drawn on top of the FEL
   - `ck_test.png` - Deeptime Chapman-Kolmogorov grid based on the models specified via `--ck-multiples`
   - `state_populations.csv`, `kinetics.csv`, `analysis_summary.json` - coarse-grained stationary distribution, MFPTs/ rates, machine-readable metadata snapshot

   All derived files are small NumPy arrays, CSVs, or PNGs, so it is easy to script additional validations if needed.

---

## Step 3 - Latest CUDA run summary

COLVAR stride: 100 MD steps (0.1 ps), 1.5 million biased steps on CUDA, PLUMED hills every 250 steps.

| State | Population |
| --- | --- |
| C7eq | 0.177 |
| C7ax | 0.111 |
| alphaR | 0.172 |
| alphaL | 0.124 |

Representative MFPTs (from `analysis_MD_cuda_accel/kinetics.csv`):

| Transition | MFPT (ps) | Rate (ns⁻¹) |
| --- | --- | --- |
| C7eq → C7ax | 3.15 | 317 |
| C7eq → alphaR | 2.03 | 492 |
| C7ax → alphaL | 2.83 | 353 |
| alphaL → C7ax | 3.15 | 317 |

The Deeptime workflow rescales the raw metadynamics sampling via the supplied Girsanov weights, so the quoted MFPTs reflect the reweighted kinetics rather than the underlying biased dynamics.  Adjust the state boxes in `analysis.py` if you want to merge alphaL with other torsional basins or replace them with a smaller macro-state set.

---

## Troubleshooting

- **CUDA not detected** - always validate `nvidia-smi` *inside* the shell that launches `run_metad_girsanov_openmm.py`.  Fix driver/runtime mismatches before rerunning; do not accept a CPU fallback.
- **COLVAR is shorter than ReweightingFactors.txt** - make sure PLUMED `PRINT` stride is consistent with `--nstxout`.  The analysis script truncates the longer array, but heavily mismatched files usually indicate a configuration error.
- **ITS warnings** - large grids at high lag times require long trajectories.  Use `--gridsize 30 --lagtimes 1 2 4` to sanity check short runs, then increase the resolution once you have enough frames.
- **MSM fit fails with zeros** - the new pipeline trims disconnected micro states automatically, but extremely aggressive reweighting can still lead to empty rows.  Increase the amount of sampling or relax the clipping with `--clip-quantile 0.99`.
- **Different Amber systems** - copy your `.prmtop`/`.inpcrd`, update the torsion definitions in `plumedMD/plumed.dat`, and rerun both steps.  No GROMACS files are ever required.

This tutorial is designed to double as documentation: every command above is exactly what was used to produce `outputMD_cuda_accel` and `analysis_MD_cuda_accel`.  You can therefore clone the repository elsewhere, rerun the same steps, and expect identical behaviour as long as CUDA and the `rt-msm` environment are available.

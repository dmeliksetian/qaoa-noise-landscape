# QAOA Noise Landscape

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25733208.svg)](https://doi.org/10.5281/zenodo.25733208)

Code and results for:

> D. S. Meliksetian, *Landscape Compression in Constrained QAOA Tracks
> Feasibility Loss on IBM Heron Hardware*, arXiv:2604.19426.

> **Correction to version 2 of the paper.** The hardware and simulated grids of
> version 2 were run with a cost layer that does not match the Hamiltonian stated
> in the paper: `RZ(γ·Q_ii)` and `RZZ(γ·Q_ij/2)` (qaoa-common 0.1.x). The error was
> fixed in qaoa-common 0.2.0. All 14 `ibm_fez` grids were repeated on 2026-12-28 with
> the corrected circuit, for version 3 of the paper. Use the files named `*_v3_*`.
> The version 2 results are kept here for the record.

---

## Repository contents

```
.
├── src/                    # IBM executor, settings and the grid analysis
├── run_experiment.py       # QAOA grid experiment runner (sim / noisy sim / hardware)
├── run_zne.py              # Zero-noise extrapolation (Estimator) at the grid reference point
├── run_figures.py          # Figures of paper version 1
├── scripts/                # Rebuilds the tables and figures of version 3
├── tests/                  # Tests of the grid analysis
├── figures/                # Figures of the paper (version 3: fig_v3_*)
├── circuits/               # Logical and transpiled circuit diagrams
├── results/                # Summaries and calibration snapshots
└── paper/                  # LaTeX source and PDF of the preprint (version 3)
```

Shared code (QUBO builder, circuit factory, plotting) and the problem
instances live in the companion repository
[`qaoa-common`](https://github.com/dmeliksetian/qaoa-common).

---

## Setup

Python 3.12 or later.

```bash
# Shared package and instances (0.6.3 or later), then the Runtime client
git clone https://github.com/dmeliksetian/qaoa-common
pip install -e "qaoa-common[aer]"
pip install "qiskit-ibm-runtime>=0.52.1"

# Only needed to rebuild instances from market data
pip install yfinance scikit-learn
```

`qiskit-aer` GPU simulation needs cuQuantum and the CUDA runtime on
`LD_LIBRARY_PATH`; CPU simulation works without them.

### IBM Quantum credentials

Needed for calibration-based noisy simulation and hardware runs. Save your own
credentials once; nothing is read from this repository.

```bash
python -c "
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(
    channel='ibm_quantum_platform',
    token='YOUR_IBM_CLOUD_API_KEY',
    instance='YOUR_IBM_CLOUD_CRN',
    name='ibm_cloud_account',
)
"
```

The scripts use the saved account named `ibm_cloud_account` unless `--account`
is given; set the environment variable `QNL_IBM_ACCOUNT` to change the default
(`src/config.py`). The account decides which IBM Quantum instance runs, and pays
for, the jobs.

---

## Instances

Seven cardinality-constrained mean–variance portfolio instances (k = n/2), built
from daily prices between January 2019 and December 2023. They are in the instance store of
`qaoa-common` (`qaoa_common.get_instance(name)`). Each stored
instance keeps the exact matrix these runs used (`legacy_Q`).

| Paper name  | n  | Instance name                    | E*        |
|-------------|----|----------------------------------|-----------|
| 6 low-vol   | 6  | `6asset_lowvol_hires_unnorm`     | −16.885   |
| 8 low-vol   | 8  | `8asset_lowvol_hires`            | −46.265   |
| 8 TSLA      | 8  | `8asset_tsla_hires`              | −56.563   |
| 12 low-vol  | 12 | `12asset_lowvol_hires`           | −156.361  |
| 12 high-vol | 12 | `12asset_highvol_hires`          | −264.648  |
| 16 low-vol  | 16 | `16asset_lowvol_hires`           | −434.338  |
| 16 high-vol | 16 | `16asset_highvol_hires`          | −1134.467 |

E* is the feasible minimum of `xᵀQx` on the stored matrix. The high-vol price
series start on 2021-04-15 (12 assets) and 2021-11-11 (16 assets), the first days
on which every ticker trades. The pre-0.3 instance files listed asset names in
input order, while the matrices use alphabetical order; the store has the correct
names. Results files written before this change carry the old names.

`6asset_lowvol_hires`, `8asset_lowvol` and `8asset_tsla` are normalized variants
(max |Q| = 1) and are not used in versions 2 and 3
of the paper.

---

## Reproducing the scaling study (version 3 grids)

Each instance was run on a 7×7 grid at 4,096 and 8,192 shots per point, in three
conditions: noiseless simulation, calibration-based noisy simulation, and hardware.
The grid is centred on the exact p = 1 optimum, which the runner computes. The
half-width is 0.4 rad in β and 1.6/max|Q| in γ (`--gamma_halfwidth`).

```bash
# Noiseless simulation only (local, no account)
python run_experiment.py --instance 12asset_lowvol_hires \
    --mode ideal --n_points 7 --shots 4096 --label 12lv_ideal

# Noiseless + noisy simulation with the ibm_fez calibration
python run_experiment.py --instance 12asset_lowvol_hires \
    --mode sim --backend ibm_fez --n_points 7 --shots 4096 --label 12lv_sim

# Hardware (uses QPU time). --preflight compiles for the device and prints the QPU
# estimate; the run itself needs --approve_qpu_s at least the printed upper bound.
python run_experiment.py --instance 12asset_lowvol_hires \
    --mode full --backend ibm_fez --n_points 7 --shots 8192 --label 12lv_hw --preflight
```

The settings of each archived grid, including the reference point, the physical qubits
(`--layout`) and the job ID, are in the `run` entry of `results/summary_<label>.json`.

The circuits of version 2 cannot be reproduced with this code, because the cost layer
was corrected. They need qaoa-common 0.1.0 and release 2.0.0 of this repository.

Execution (since qaoa-common 0.6.2): the template is compiled once per condition and
every grid point is bound to it, so all points of a condition share one layout and
gate sequence. The simulations use `qaoa_common.LocalExecutor`, seeded with
`--sim_seed` (0) and on the GPU when qiskit-aer has one (`--sim_device`). The hardware
grid uses `IBMExecutor`: the layout is `--layout`, or the transpiler's choice with
`--seed_transpiler` (0), pinned for every point; each job is one parameterized PUB.
The job IDs go to `results/pending_<label>.json` as they are submitted. If the script
stops, run the same command again: it collects those jobs instead of submitting new
ones, and reruns the seeded simulations. `--discard_pending` forgets them. Runs before
this change compiled each point separately, without a pinned layout.

Each run writes `results/grids_<label>.npz` (per-point energies, counts and
feasibility for each condition) and `results/summary_<label>.json`, whose `run`
entry records the settings, backend, hardware job IDs and git commit, and whose
`solution_quality` entry gives q, feasibility and P(x*) at the grid centre, the ideal
argmin and each condition's own argmin (the npz also holds a q grid per condition). The label
defaults to the instance name; a run stops before starting if either file
already exists, unless `--overwrite` is given. `--mode sim` and `--mode full`
also save the device calibration as `results/backend_props_<label>_<date>.json`.

### Results in this repository

| Files | Contents |
|-------|----------|
| `results/summary_<instance>_v3_<shots>.json` | **Version 3 grids** (2026-12-28): settings, job ID, reference point, per-condition summaries. `6lv`, `8lv`, `8tsla`, `12lv`, `12hv`, `16lv`, `16hv` are the instances in the table above |
| `results/backend_props_<instance>_v3_*.json` | Device calibration snapshot for each version 3 grid |
| `results/paper_v3.json`, `figures/paper_v3_tables.tex` | Every number and the results-table rows of paper version 3, written by `scripts/paper_v3.py` |
| `results/zne_v3.json`, `figures/fig_zne_v3.png` | ZNE at the centres of the version 3 grids (2026-12-28) |
| `results/summary_<instance>[_4096shots\|_8192shots].json`, other `backend_props_*.json` | Version 2 grids (old cost layer) and their calibration snapshots |
| `results/wp0_convergence.json`, `results/wp0_ops_violation_cost.json` | Follow-up analyses of the version 2 grids |
| `results/*_pittsburgh.json`, `*_nighthawk.json` | Pilot runs on `ibm_pittsburgh` (Heron r3) and `ibm_miami` (Nighthawk), old cost layer |
| `results/zne_results.json`, `results/sa_baseline.json` | Version 1 pilot: ZNE (invalid, see below) and classical baseline (the baseline code is now `qaoa_common.baselines`) |

Do not use `zne_results.json`. The version 1 ZNE script measured the wrong
observable: its Ising mapping gave the pair terms Q_ij/4 instead of Q_ij/2 and left
out their single-qubit and constant parts (up to 41.6 away from x^T Q x on 6 low-vol).
It also ran on a normalized Q with the reference point of the unnormalized grids, so
the circuit was not the grid's reference point. `e_raw`, `e_zne` and the +7% / +9% / -4%
ZNE row of version 2 come from that run. `run_zne.py` now uses the store's matrix, the
archived reference point and `qaoa_common.qubo_to_ising` (checked against x^T Q x
before submitting); its results go to `results/zne_<backend>_<date>.json`.
The ZNE value is a weighted linear fit of the total energy at each noise factor (the
energies and their shot-noise errors are stored per factor); the Runtime's own
per-term extrapolation reports no finite error without twirling and is kept as
`e_zne_runtime`. The output also compares the ZNE job's 1x point with the raw job, a
check for device drift between the two jobs.

```
G="results/summary_6lv_v3_8192.json results/summary_8lv_v3_8192.json results/summary_8tsla_v3_8192.json"   # grids to match
python run_zne.py --from_grid $G --dry_run                               # fake backend, no account
python run_zne.py --from_grid $G --backend ibm_fez --preflight           # real backend, QPU estimate only
python run_zne.py --from_grid $G --backend ibm_fez --approve_qpu_s 80    # submit (about 40 s of QPU time)
python run_zne.py --collect results/zne_ibm_fez_<date>.json   # if the script stopped
python run_zne.py --refetch results/zne_ibm_fez_<date>.json   # redo the analysis of finished jobs (no QPU time)
```

### Data availability

The per-point grid files (`results/grids_*.npz`, including raw shot counts)
are too large for this repository. They are archived on Zenodo: version 3 at
[doi:10.5281/zenodo.25733208](https://doi.org/10.5281/zenodo.25733208), version 2 (old
cost layer) at [doi:10.5281/zenodo.23040298](https://doi.org/10.5281/zenodo.23040298).

### Rebuilding the tables and figures of version 3

Download `qaoa-noise-landscape-grids-v3.zip` from the version 3 record, then:

```
unzip qaoa-noise-landscape-grids-v3.zip -d zenodo_v3
python scripts/paper_v3.py --results zenodo_v3      # a few minutes, no QPU or simulator jobs
python -m pytest tests                              # GRIDS_V3=zenodo_v3 also checks the paper's LSC table
```

It writes `results/paper_v3.json` (every number, including the bootstrap intervals),
`figures/paper_v3_tables.tex` (rows of the results tables) and the four
`figures/fig_v3_*.pdf` (same data as in the submitted paper, slightly different fonts; use
`--out` to keep the submitted files). The calculations are in `src/grid_analysis.py`. The intervals
cover shot noise only, not device drift. The grid files store the counts as pickled
Python objects, so only open files from a source you trust. This code was added after release
3.0.0, the release cited in the paper.

---

## How to cite

```bibtex
@misc{meliksetian2026noise,
  author        = {Meliksetian, Dikran S.},
  title         = {Landscape Compression in Constrained {QAOA} Tracks
                   Feasibility Loss on {IBM} Heron Hardware},
  year          = {2026},
  eprint        = {2604.19426},
  archivePrefix = {arXiv},
}
```

---

## Acknowledgment

Pilot hardware access was provided by IBM Quantum through a promotion to the
IBM Quantum Open Plan. The scaling study used resources of the National Energy
Research Scientific Computing Center (NERSC) IBM Quantum Innovation Center
program, a U.S. Department of Energy Office of Science User Facility, under
NERSC Proposal QPN26-016.

## License

Code is released under the MIT License (see `LICENSE`).

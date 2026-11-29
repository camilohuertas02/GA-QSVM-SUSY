# Multi-Objective Evolutionary GA-QSVM with Realistic NISQ Noise for High-Energy Physics (SUSY)

> **Upstream Attribution & Academic Notice:**  
> This private repository is an independent scientific extension derived from [**vutuanhai237/GA-QSVM**](https://github.com/vutuanhai237/GA-QSVM), originally introduced in *"Flexible Genetic Algorithm for Quantum Support Vector Machines"* by **Nguyen Minh Duc, Vu Tuan Hai, Le Bin Ho, and Tran Nguyen Lan** (*Machine Learning: Science and Technology*, Vol. 7, 045030, 2026; [arXiv:2511.19160](https://arxiv.org/abs/2511.19160)). It also builds directly upon the local **QOOP** (*Quantum Object Optimizer*) engine developed by **Vu Tuan Hai, Nguyen Tan Viet, and Le Bin Ho**. All original MIT license terms and authorship credits are preserved in full (see [Citation & Attribution](#citation--attribution)).

This research project extends the GA-QSVM framework to **High-Energy Physics (HEP)** event classification on the **SUSY** dataset (Baldi *et al.*, 2014), introducing:

1. **Direct 8-to-8 Qubit Mapping without PCA:** Exclusively using the 8 raw low-level kinematic detector observables mapped natively to 8 qubits.
2. **Multi-Objective Evolutionary Optimization (Pareto Front):** Simultaneously maximizing classification accuracy and minimizing quantum circuit depth (`--opt-mode 1`) as an algorithmic resilience mechanism.
3. **Realistic NISQ Noise Modeling:** Progressive evaluation under depolarizing gate noise, thermal relaxation ($T_1/T_2$), and coherent rotation errors.
4. **End-to-End Reproducibility:** Versioned, SHA-256-verified dataset splits, publication-ready LaTeX tables and vector PDF/PNG figures, modular manuscript drafting (`paper/`), and centralized artifact tracking via Weights & Biases (W&B).

**Research Authors (Extension):**  
Camilo A. Huertas-Archila, Laura Isabel Nieto, and Carlos Andrés Gomez Vasco — *Physics Program, Universidad Distrital Francisco José de Caldas, Bogotá, Colombia.*

---

## Table of Contents

- [Experimental Roadmap & W&B Organization](#experimental-roadmap--wb-organization)
- [Installation & Environment Setup](#installation--environment-setup)
- [For Collaborators: Downloading W&B Artifacts (Figures, Tables & Splits)](#for-collaborators-downloading-wb-artifacts-figures-tables--splits)
- [Running Experiments & Generating Figures](#running-experiments--generating-figures)
  - [Experiment 1: SUSY Exploratory Data Analysis (EDA)](#experiment-1-susy-exploratory-data-analysis-eda)
  - [GA-QSVM Training (Single-Objective vs. Pareto Multi-Objective)](#ga-qsvm-training-single-objective-vs-pareto-multi-objective)
  - [Generating Pareto Front Figures](#generating-pareto-front-figures)
  - [Frozen, Transfer, and Evaluation Benchmarks](#frozen-transfer-and-evaluation-benchmarks)
- [Building the Manuscript (LaTeX)](#building-the-manuscript-latex)
- [Two-Machine Compute Workflow](#two-machine-compute-workflow)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Citation & Attribution](#citation--attribution)
- [License](#license)

---

## Experimental Roadmap & W&B Organization

All official runs, metrics, tables, figures, and versioned datasets are tracked under a single Weights & Biases workspace:

- **W&B Entity (Team):** `isabeln-universidaddistrital`
- **W&B Project:** `GA-QSVM-SUSY`
- **Hierarchy:** `group` = Experiment | `job_type` = Sub-experiment / Analysis | `name` = `<exp>__<subgroup>__<detail>__seed<S>`

| Experiment (`group`) | Scope | Key W&B Artifacts | Status |
| :--- | :--- | :--- | :---: |
| **`exp01-eda-susy`** | Full 5M-event SUSY population audit, univariate discriminability, PCA/linear separability, angular scaling diagnostics, and KS/Wasserstein-validated disjoint splits | `susy-eda-report`, `susy-benchmark-datasets` | Completed |
| **`exp02-classical-svm`** | Exhaustive classical SVM benchmark (6 scalers, Linear/Poly/RBF/Sigmoid grid search, 8 vs. 18 features, quantum & asymptotic learning curves) | `exp02-svm-results` | Next |
| **`exp03-standard-qsvm`** | Fixed-ansatz QSVM baselines (FQK & PQK: `Z`, `ZZ`, `Pauli`, `EfficientSU2`, `TwoLocal`) | `exp03-qsvm-results` | Planned |
| **`exp04-ga-qsvm-pareto`** | Single-objective (`opt_mode=0`) vs. Multi-objective Pareto (`opt_mode=1`) GA-QSVM | `ga-qsvm-run` | Planned |
| **`exp05-nisq-noise`** | Depolarizing, thermal relaxation ($T_1/T_2$), and coherent rotation noise stress tests | `exp05-noise-curves` | Planned |
| **`exp06-hardware-validation`** | Frozen evolved circuit inference on calibrated IBM FakeBackend / IBM QPU | `exp06-hardware-results` | Planned |

---

## Installation & Environment Setup

This repository uses **[`uv`](https://docs.astral.sh/uv/)** with Python `3.11` (`pyproject.toml` + `uv.lock`). Do not install dependencies into a global Python or Conda environment.

1. **Clone the private repository (requires collaborator access) and ensure you are on `main`:**
```bash
# Via SSH (recommended)
git clone git@github.com:camilohuertas02/GA-QSVM-SUSY.git
# Or via HTTPS:
# git clone https://github.com/camilohuertas02/GA-QSVM-SUSY.git

cd GA-QSVM-SUSY
git checkout main
```

2. **Sync the exact environment (runtime + dev/test dependencies):**
```bash
uv sync --dev
```

3. **Authenticate with Weights & Biases (required once per machine to pull or push artifacts):**
```bash
uv run wandb login
```
*(Ask a team maintainer to be added to the `isabeln-universidaddistrital` W&B team if you need access to private artifacts.)*

Core pinned dependencies include `qiskit==1.3.1`, `qiskit-machine-learning==0.8.2`, `squlearn==0.8.4`, `pennylane==0.34.0`, `scikit-learn==1.6.0`, `numpy==1.26.4`, `pandas>=2.2,<3`, `seaborn>=0.13,<1`, `matplotlib`, and `wandb==0.19.8`.

---

## For Collaborators: Downloading W&B Artifacts (Figures, Tables & Splits)

Large raw datasets (`SUSY.csv.gz`, 880 MB) and generated outputs (`results/`) are intentionally excluded from Git. Collaborators and remote compute machines can download all official figures (`.pdf`, `.png`), LaTeX/CSV tables, trained quantum circuits (`.qpy`), and verified dataset splits directly from W&B using the built-in CLI `ga_qsvm.cli.fetch_run`.

### 1. Download Experiment 1 Figures, Tables, and Summary (`susy-eda-report`)

To inspect all 5 publication-ready PDF/PNG figures, all 5 CSV/LaTeX tables, and `eda_summary.json` locally:

```bash
uv run python -m ga_qsvm.cli.fetch_run \
  --artifact isabeln-universidaddistrital/GA-QSVM-SUSY/susy-eda-report:latest \
  --output-dir results/downloaded/exp01_eda_report
```

After running this command, browse `results/downloaded/exp01_eda_report/`:
- `figures/`: `fig01_kinematic_distributions.{pdf,png}` through `fig05_scaling_angular_diagnostics.{pdf,png}`
- `tables/`: `table_01_population_stats.{csv,tex}` through `table_05_subsample_validation.{csv,tex}`
- `eda_summary.json`: machine-readable summary of all population and separability metrics

### 2. Download the Official Versioned SUSY Splits (`susy-benchmark-datasets`)

To obtain the exact SHA-256-verified disjoint splits (`holdout_10k`, `dev_50k`, `quantum_5k`, `quantum_2k`) without downloading the 880 MB raw archive:

```bash
uv run python -m ga_qsvm.cli.fetch_run \
  --artifact isabeln-universidaddistrital/GA-QSVM-SUSY/susy-benchmark-datasets:latest \
  --output-dir results/downloaded/susy_datasets
```

### 3. Download Any Specific W&B Run (Circuits, Pareto History, or Benchmarks)

Use the `<entity>/<project>/<run_id>` path (note: omit `/runs/` from the browser URL):

```bash
uv run python -m ga_qsvm.cli.fetch_run \
  --run-path isabeln-universidaddistrital/GA-QSVM-SUSY/<RUN_ID> \
  --output-dir results/downloaded
```

Alternatively, specify flags explicitly:

```bash
uv run python -m ga_qsvm.cli.fetch_run \
  --entity isabeln-universidaddistrital \
  --project GA-QSVM-SUSY \
  --run-id <RUN_ID> \
  --output-dir results/downloaded
```

The CLI prints the exact downloaded folder path containing `best_circuit.qpy`, `metadata.json`, `funcs.json`, and `pareto_history.json` (for training runs) or `per_seed_results.csv` and `summary.csv` (for benchmarks).

---

## Running Experiments & Generating Figures

### Experiment 1: SUSY Exploratory Data Analysis (EDA)

Requires the full raw UCI SUSY dataset (`SUSY.csv.gz`, 5,000,000 rows, available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/279/susy)) placed at `data/susy/SUSY.csv.gz`.

- **Quick dry run (~20,000 rows, validates pipeline & plots locally):**
```bash
DRY_RUN=1 ./scripts/exp01_susy_eda.sh
```

- **Full 5,000,000-event run (generates all tables, figures, disjoint splits, and uploads both W&B artifacts):**
```bash
./scripts/exp01_susy_eda.sh
```

- **Offline / local-only run (without W&B upload):**
```bash
uv run python -m ga_qsvm.cli.susy_eda \
  --input data/susy/SUSY.csv.gz \
  --output-dir results/exp01_eda_susy \
  --seed 42 \
  --no-wandb
```

All generated figures follow the unified publication style guide in `docs/PLOTTING_STYLE.md` and are saved in both vector `.pdf` and 300 DPI `.png`.

### GA-QSVM Training (Single-Objective vs. Pareto Multi-Objective)

Run evolutionary circuit search with automatic W&B logging and artifact upload:

```bash
WANDB_ENTITY="isabeln-universidaddistrital" \
WANDB_PROJECT="GA-QSVM-SUSY" \
WANDB_RUN_GROUP="exp04-ga-qsvm-pareto" \
uv run python -m ga_qsvm.cli.train \
  --data wine \
  --qubits 3 4 5 \
  --num-circuit 20 \
  --num-generation 200 \
  --prob-mutate 0.1 \
  --kernel pqk \
  --opt-mode 1 \
  --output-dir results/runs \
  --num-machines 1 \
  --id 0
```

Key flags for `ga_qsvm.cli.train`:
- `--opt-mode`: `0` = maximize validation accuracy only; `1` = **Pareto multi-objective** (maximize accuracy, minimize circuit depth).
- `--kernel`: `pqk` (Projected Quantum Kernel via `squlearn`) or `fqk` (Fidelity Quantum Kernel via `qiskit-machine-learning`).
- `--output-dir`: base directory for self-contained run outputs (default: `results/runs`).
- `--depth`: optional circuit depth override (default: `5 * num_qubits`).
- `--data`: currently supports `wine`, `digits`, `cancer` (SUSY GA integration is scheduled for Experiment 4).
- Set `WANDB_MODE=disabled` or `WANDB_MODE=offline` to run without cloud syncing.

### Generating Pareto Front Figures

Given any local or W&B-downloaded GA-QSVM run directory containing `pareto_history.json`, regenerate publication-ready Pareto evolution and accuracy-vs-depth tradeoff plots:

```bash
uv run python -m ga_qsvm.experiments.pareto_analysis \
  --dir results/downloaded/<RUN_ARTIFACT_DIR>
```

Outputs saved directly inside the target directory:
- `pareto_evolution.pdf`: Pareto front progression across generations
- `pareto_tradeoff.pdf`: Accuracy vs. circuit depth tradeoff distribution

### Frozen, Transfer, and Evaluation Benchmarks

Additional CLI entrypoints available under `ga_qsvm.cli`:
- `ga_qsvm.cli.eval`: legacy evaluation runner (`--rx`, `--ry`, `--rz`, `--num-qubits`, `--prob-mutate`, `--data`)
- `ga_qsvm.cli.frozen_benchmark`: repeated-holdout evaluation of frozen `.qpy` circuits against classical/quantum baselines (logs W&B tables and artifacts)
- `ga_qsvm.cli.transfer_benchmark`: cross-dataset transferability evaluation (supports `--wandb-project`, `--wandb-group`, `--wandb-name`)
- `ga_qsvm.cli.kfold_benchmark`, `ga_qsvm.cli.predefined_benchmark`, `ga_qsvm.cli.random_search_benchmark`, `ga_qsvm.cli.circuit_export`, `ga_qsvm.cli.pca_analysis`, `ga_qsvm.cli.early_stop_analysis`

---

## Building the Manuscript (LaTeX)

The working manuscript (in Spanish) is modularized inside `paper/`, with pre-copied vector figures in `paper/figures/` and `booktabs` tables in `paper/tables/`. Collaborators can compile the latest PDF directly from the repository:

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

This produces `paper/main.pdf` (ignored by Git to keep commit history clean). Individual sections live in `paper/sections/00_abstract.tex` through `07_conclusiones.tex`.

---

## Two-Machine Compute Workflow

To keep development, heavy simulations, and plotting completely reproducible without manual file transfers:

1. **Development workstation (local):** write code, run `uv run pytest -q`, validate with `DRY_RUN=1`, and push validated updates to `origin/main`.
2. **High-performance compute node:** never edit code locally on this machine; run inside `tmux`:
```bash
git pull origin main && uv sync
tmux new -s exp_run
./scripts/<experiment_script>.sh
```
3. **Analysis & plotting (local):** once the run completes in W&B, pull its artifacts locally with `ga_qsvm.cli.fetch_run`, inspect tables/figures, and update `paper/`.

---

## Testing

Run the automated test suite (currently 69 passing unit tests covering CLI parsing, runners, Pareto selection modes, W&B tracking/artifact helpers, `fetch_run`, and the SUSY EDA pipeline):

```bash
uv run pytest -q
```

*(2 tests in `tests/test_reviewer_tooling.py` are intentionally skipped because upstream machine-specific absolute-path JSON manifests were excluded for portability.)*

---

## Project Structure

```text
GA-QSVM-SUSY/
├── ga_qsvm/
│   ├── cli/             # Command-line entrypoints (train, eval, susy_eda, fetch_run, benchmarks)
│   ├── datasets/        # Dataset loaders, splits, and canonical SUSY schema (susy.py)
│   ├── experiments/     # Scientific experiment pipelines (susy_eda, pareto_analysis, benchmarks)
│   ├── runners/         # Training and evaluation runtime orchestration
│   ├── search/          # Hyperparameter search-space helpers
│   ├── tracking/        # W&B config and artifact upload helpers
│   └── utils/           # Combinatorics and helper utilities
├── qoop/                # Local Quantum Object Optimizer (QOOP) evolutionary engine
├── paper/
│   ├── main.tex         # Modular LaTeX manuscript entrypoint
│   ├── sections/        # Per-section .tex files (00_abstract .. 07_conclusiones)
│   ├── tables/          # Publication-ready booktabs LaTeX tables
│   └── figures/         # Vector PDF figures included in the manuscript
├── scripts/             # Experiment orchestrators (exp01_susy_eda.sh) and utilities
├── docs/                # Plotting style guide (PLOTTING_STYLE.md) and reference papers
├── tests/               # Pytest automated verification suite
├── data/susy/           # Local-only raw SUSY archives (ignored in Git)
├── pyproject.toml       # Project metadata and uv dependencies
└── AGENTS.md            # Engineering and reproducibility rules for AI coding agents
```

---

## Citation & Attribution

If you use this codebase, please cite the **original GA-QSVM paper**, the **QOOP library**, and the **SUSY dataset** upon which this work is built:

### 1. Original GA-QSVM Framework (Upstream Base)
```bibtex
@article{nguyen2026flexible,
  title={Flexible genetic algorithm for quantum support vector machines},
  author={Nguyen, Minh Duc and Vu, Tuan Hai and Le, Bin Ho and Tran, Nguyen Lan},
  journal={Machine Learning: Science and Technology},
  volume={7},
  pages={045030},
  year={2026},
  eprint={2511.19160},
  archivePrefix={arXiv},
  primaryClass={quant-ph},
  url={https://arxiv.org/abs/2511.19160}
}
```

### 2. QOOP (Quantum Object Optimizer)
```bibtex
@article{vu2024qoop,
  title={QOOP: A quantum object optimizer},
  author={Vu, Tuan Hai and Nguyen, Tan Viet and Le, Bin Ho},
  journal={SoftwareX},
  volume={26},
  pages={101726},
  year={2024},
  doi={10.1016/j.softx.2024.101726}
}
```

### 3. SUSY High-Energy Physics Dataset
```bibtex
@article{baldi2014searching,
  title={Searching for exotic particles in high-energy physics with deep learning},
  author={Baldi, Pierre and Sadowski, Peter and Whiteson, Daniel},
  journal={Nature Communications},
  volume={5},
  pages={4308},
  year={2014},
  doi={10.1038/ncomms5308}
}
```

---

## License

This project retains the **MIT License** from the upstream `GA-QSVM` and `QOOP` repositories. See the `LICENSE` file for details.

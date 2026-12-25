# Cloud-Computing Workload Forecasting & Risk-Budgeted Autoscaling

Research code artifact for the manuscript *“Predictive Dynamic Provisioning of Server Resources
via Risk Budgeting and Volatility-Adaptive Calibration”*.

A **WGAN-GP Transformer** forecasts service demand one hour ahead with calibrated uncertainty
(μ + k·σ), and a **risk-budgeted allocation rule** `R = ceil((μ + k·σ) / (c_rep · ρ_SLO))` decides
replica counts in a closed-loop, 5-minute-slotted simulation. The artifact covers: the forecasting
pipeline (WGAN-GP vs. LSTM / BiLSTM / LSTM-Quantile / NLL-only ablation), the out-of-test
conformal calibration suite, the closed-loop budget-rule ablation, classical and DLinear/DeepAR
closed-loop baselines, a three-state energy-aware controller, a latency/memory budget report,
and a Google Borg 2019 stress suite.

## Repository layout

```
0_setup.py               environment check + output skeleton (run first)
preprocess.py            data cleaning, 5-min aggregation, scaling, sliding windows (demo/bitbrains/google)
wgan_transformer.py      generator & critic architectures (d=128, μ/σ heads)
train_wgangp.py          WGAN-GP training loop; --adv-weight 0 gives the NLL-only ablation
benchmarks.py            LSTM / BiLSTM / LSTM-Quantile / ablation / ours → benchmark tables
autoscale.py             closed-loop proactive controller vs. reactive HPA (k sweep)
make_figures.py          paper figures (forecast, training, Pareto, benchmark)
revision_experiments.py  conformal calibration suite + closed-loop budget ablation (seed-42 replication)
closedloop_baselines.py  DLinear / DeepAR in the same closed loop (equal budget, same constants)
picp_conformal.py        split-conformal PICP suite (P50/P80/P90/P95) on archived test predictions
energy_autoscale.py      three-state energy-aware server management (stage 9)
energy_controller.py     shared three-state controller skeleton
energy_sweep.py          server-count sweep → energy_sweep.json
revision_latency.py      full latency/memory budget of the pipeline
run_all.py               one-command end-to-end pipeline (9 stages)
run_seeds.py             multi-seed protocol (equal training budget) → per-seed bundles
aggregate_seeds.py       per-seed bundles → mean±std tables (agg_numbers.json, REPORT.md)
download_data.py         GWA-T-12 Bitbrains + Google Borg 2019 trace download (public HTTPS)
results/                 archived JSON/CSV/PNG artifacts from our runs (verify numbers without training)
```

## Requirements

Python ≥ 3.9; `pip install -r requirements.txt` (PyTorch runs fine on CPU — the full protocol was
timed at ≈16–21 min per seed on CPU). `pyarrow` is only needed for the Borg 2019 parquet shards.

## Quick sanity check (no dataset needed, ~10–15 min on CPU)

```bash
python 0_setup.py
python run_all.py --quick          # synthetic demo trace, 3 epochs, all 9 stages
```

This writes `outputs/` end to end: benchmark table, autoscale report, Pareto sweep, figures, and
`outputs/summary.json`. Indicative demo-mode benchmark RMSE (from the archived run in
`results/outputs/summary.json`): ours 53.2 vs. LSTM 45.8, but **P90 coverage 92.3% vs. 56.1%** —
the point of the pipeline is calibrated uncertainty, not raw RMSE. Your demo numbers will differ
slightly; the qualitative conclusion (coverage) should not.

## Full reproduction of the paper numbers

### 1) Data

```bash
python download_data.py --source bitbrains                       # GWA-T-12 fastStorage → data/
python download_data.py --source google --n-shards 8             # Borg 2019 shards → data/borg_parquet/
```

### 2) Main run — three seeds, equal training budget (Bitbrains)

```bash
python run_seeds.py --seeds 42 7 2026 --source bitbrains --data-dir data/Bitbrains-fastStorage
python aggregate_seeds.py --base . --seeds seed42,seed7,seed2026 --out agg
```

`run_seeds.py` runs the full 9-stage pipeline per seed (300-epoch bound, unified patience 10,
identical budget for every model) and flattens every scalar into `seeds_summary.csv`;
`aggregate_seeds.py` produces the mean±std tables used in the manuscript.

Archived headline results (three seeds 42/7/2026): test MAE 124.50 / 148.06 / 132.27 →
**134.94 ± 12.01**; base-scenario budget violations **6.72% ± 0.57%** (per-seed 6.06 / 7.11 / 6.99).

### 3) Revision suite on a seed-42 replication (equal-budget check)

```bash
python run_all.py --source bitbrains --data-dir data/Bitbrains-fastStorage --seed 42 --epochs 300
```

Stages 8–9 write `outputs/revision/`: `calibration.json` (out-of-test conformal calibration),
`closedloop.json` (budget-rule ablation), `latency_full.json`. Archived replication numbers:
full-rule base violations **2.51%**, no-σ arm **11.07%** (vs. main-run 6.72% ± 0.57%), three-state
energy 73.82 vs. 76.45 kWh. `picp_conformal.py` adds the P50–P95 PICP suite on the archived npz.

### 4) Closed-loop baselines and energy

```bash
python closedloop_baselines.py --root outputs_seed42             # DLinear / DeepAR, same equation & constants
python energy_autoscale.py --help                                # three-state controller options
python energy_sweep.py --servers 20,12,8,6,4,3,2,1 --out outputs/energy_sweep.json
```

### 5) Borg 2019 stress suite (different seed pool)

```bash
python run_seeds.py --seeds 42 123 777 --source google --data-dir data/borg_parquet
python aggregate_seeds.py --base . --seeds seed42,seed123,seed777 --out agg_borg
```

All Borg statistics are internal to that suite. Archived result: the allocator–DLinear pairing
that matches the budget on Bitbrains **fails it at 35.5%** under the Borg shift (trace-specific
equivalence, Section VIII-B of the manuscript).

## Script → paper artifact map

| Script(s) | Paper artifact |
|---|---|
| `preprocess.py`, `download_data.py` | data pipeline + trace description (Section V, Table I) |
| `wgan_transformer.py`, `train_wgangp.py` | model architecture, training, ablation (Sections III–IV) |
| `benchmarks.py`, `make_figures.py` | point-accuracy table (Table II), Figures 3–6 |
| `run_seeds.py` + `aggregate_seeds.py` | mean±std of the three-seed tables (Tables II, IV, VII) |
| `revision_experiments.py` | calibration suite + closed-loop ablation (Tables III, V; Fig. 6) |
| `closedloop_baselines.py` | DLinear/DeepAR closed-loop equivalence rows (Table II classical rows, §VI-C) |
| `energy_autoscale.py`, `energy_controller.py`, `energy_sweep.py` | three-state energy results |
| `revision_latency.py` | latency/memory budget table |
| `autoscale.py` | proactive vs. HPA + Pareto k-sweep (Table IV; Fig. 4) |

## Notes on reproducibility

* Seeds are fixed: main suite {42, 7, 2026}, Borg suite {42, 123, 777}. Seeds are arbitrary draws;
  all statistics are internal to the stated seed pool, as stated in the manuscript.
* Numbers labeled *replication* in the paper come from a separate seed-42 execution of the same
  configuration and are never averaged with the main run.
* `results/` mirrors our own `outputs/` and `outputs_borg/` trees (JSON/tables/figures only —
  checkpoints and raw traces are excluded for size/licensing). Use it to check the numbers
  before investing in a full rerun.

## Data licenses

GWA-T-12 Bitbrains (ATLarge Research, TU Eindhoven) and Google Borg clusterdata-2019 (public
GCS bucket) are governed by their respective licenses; download them with `download_data.py`
and cite the original trace papers when using this artifact.

## License

MIT — see [LICENSE](LICENSE). Contact: k.khamforoosh@iau.ac.ir (corresponding author).

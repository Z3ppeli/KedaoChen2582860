# MFE411TC Case 4: Controlled PCA and DPCA Monitoring of the TE Process

This repository contains the reproducible code, audit tables, figures, and result
summaries for an individual MFE411TC coursework project. It uses the five-fault
Tennessee Eastman (TE) subset supplied with the Case 4 scenario pack.

## Research question

Under normal-only fitting, a fixed normal-data threshold rule, and a comparable
false-alarm budget, can a validation-selected DPCA configuration improve fault
detection over the supplied static PCA baseline?

The study is deliberately narrow. It does not claim that temporal modelling is
generally superior. Instead, it separates two changes in a 2x2 ablation:

1. retaining more of the normal-training variance (95% versus the selected value);
2. adding one lagged copy of each process variable (static PCA versus DPCA-1).

## Scope

- Faults: IDV(1), IDV(4), IDV(5), IDV(6), and IDV(7).
- Variables: 41 process measurements and 11 manipulated variables (52 columns).
- Baseline: PCA with Hotelling T-squared and Q/SPE statistics at 95% variance.
- Fitted model: a validation-selected PCA/DPCA configuration.
- Metrics: pre-onset false-alarm rate (FAR), fault detection rate (FDR), and
  first-alarm delay for every fault.
- Out of scope: deep temporal models, online deployment, and
  the full 21-fault TE benchmark.

## Data and split

Raw data are not distributed in this repository. The expected folder is the
course-provided `subset_5faults` directory:

```text
subset_5faults/
  features/
    d00_train.csv
    d00_test.csv
    d01_train.csv ... d07_test.csv
  labels.csv
```

The protocol uses four non-overlapping roles:

| Data | Role | Samples per file |
|---|---|---:|
| `d00_train.csv` | Standardiser and PCA fitting | 500 normal |
| `d00_test.csv` | T-squared/Q threshold calibration | 960 normal |
| `d*_train.csv` | Candidate selection on independent faults | 480 fault each |
| `d*_test.csv` | Final evaluation only | 160 normal + 800 fault each |

The audit finds 8,660 feature rows in 12 files, 52 variables per row, 2,260
normal-region labels, and 6,400 fault-region labels. There are no missing cells,
no exact duplicate rows, and no identical row hashes shared by any train/test
pair. Four variables have an absolute standardised mean difference above 0.2
between the normal training and normal calibration files; this is retained as a
limitation rather than hidden.

## Method

1. Fit a standardiser on `d00_train.csv` only.
2. For static PCA, use the current 52 variables. For DPCA, stack the current
   observation and its one-step lag, then drop rows without a complete history.
3. Fit PCA using the candidate retained-variance target.
4. Score T-squared from the retained principal components and Q from the squared
   residual in the standardised variable space.
5. Set both thresholds independently at the 99th percentile of `d00_test.csv`.
6. Select the lag and variance target using only the fault-training files. The
   ranking rule is: highest mean validation FDR, then fewest components, then
   the shortest lag, subject to calibration FAR <= 0.03.
7. Evaluate the selected configuration once on the fault-test files. Samples
   1-160 are normal; samples 161-960 are the fault region.

The validation-selected configuration is **DPCA-1 with 99.9% retained variance**
(86 principal components). The 95% PCA baseline uses 36 components.

## Baseline reproduction

The supplied baseline is reproduced before any change:

- 36 principal components;
- T-squared threshold = 70.8250;
- Q threshold = 12.2581;
- IDV(4) pre-onset FAR = 0.0250;
- IDV(4) FDR = 0.9988 and detection delay = 1 sample.

All reference checks in `results/tables/protocol_summary.json` pass.

## Final-test results

| Fault | PCA-95% FDR | DPCA-1-99.9% FDR | PCA-95% FAR | DPCA-1-99.9% FAR | Delay (PCA to DPCA) |
|---|---:|---:|---:|---:|---:|
| IDV(1) | 0.9975 | 0.9975 | 0.0063 | 0.0189 | 3 to 3 |
| IDV(4) | 0.9988 | 1.0000 | 0.0250 | 0.0000 | 1 to 1 |
| IDV(5) | 0.2762 | 0.9988 | 0.0250 | 0.0000 | 1 to 2 |
| IDV(6) | 1.0000 | 1.0000 | 0.0000 | 0.0126 | 1 to 1 |
| IDV(7) | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1 to 1 |
| Mean | 0.8545 | 0.9992 | 0.0113 | 0.0063 | 1.4 to 1.6 |

The selected configuration raises mean FDR by 0.1447 and lowers mean pre-onset
FAR from 0.0113 to 0.0063. The improvement is concentrated in IDV(5), whose FDR
rises from 0.2762 to 0.9988. IDV(5) is strongly compensated by the condenser
cooling-water control loop: the selected model alarms at sample 162, but the
fact that it stays above the Q threshold after the transient is what produces
the high FDR. First-alarm delay alone would therefore be misleading.

## Ablation: what actually drives the result?

| Configuration | Components | Mean FDR | Mean FAR | Mean delay |
|---|---:|---:|---:|---:|
| PCA-95% (supplied baseline) | 36 | 0.8545 | 0.0113 | 1.4 |
| PCA-99.9% (variance-only) | 44 | 0.9995 | 0.0087 | 1.4 |
| DPCA-1-95% (lag-only) | 60 | 0.8560 | 0.0151 | 1.4 |
| DPCA-1-99.9% (selected) | 86 | 0.9992 | 0.0063 | 1.6 |

The ablation is the main scientific finding. Adding one lag at 95% variance
changes mean FDR by only 0.0015 and slightly increases mean FAR. The large gain
comes from retaining more normal variance, which reduces the residual-space
threshold and keeps the Q statistic sensitive to sustained, small changes after
control compensation. At the same 99.9% variance, DPCA-1 has a slightly lower
mean FDR and a slightly longer mean delay than PCA-99.9%, but a lower mean FAR.

The report therefore describes a **configuration-level improvement over the
supplied baseline**, not evidence that DPCA is generally superior to PCA.

## Robustness checks

- Lag sensitivity at 99.9% variance: lags 0-3 all give mean FDR >= 0.9992.
  Longer lags reduce mean FAR further but add many components and do not improve
  the already high detection rate.
- Variance sensitivity at DPCA-1: mean FDR remains near 0.86 up to 99% and jumps
  to 0.999 at 99.9%, confirming that residual-space size is the dominant factor.
- Threshold sensitivity: moving from the 95th to the 99.5th percentile reduces
  mean FAR from 0.0541 to 0.0013 while mean FDR remains at 0.9992.

These are post-selection robustness checks. The operating configuration was fixed
before the final fault-test results were inspected.

## Repository structure

```text
config/experiment.json          Experiment constants and candidate grid
scripts/run_all.py              End-to-end audit, selection, experiments, figures
src/te_monitoring/data.py       Loading, schema checks, and expanded data audit
src/te_monitoring/features.py   Lag construction and contribution aggregation
src/te_monitoring/monitoring.py PCA/DPCA fitting, scoring, and fault metrics
src/te_monitoring/experiments.py Selection, comparison, ablation, sensitivity
src/te_monitoring/plotting.py   Report-ready figures
tests/test_core.py              Unit tests independent of the course data
results/tables/                 Audit, selection, result, and sensitivity tables
results/figures/                Report-ready figures
results/analysis_summary.md     Numerical summary written by the pipeline
```

## Installation

Python 3.11 or later is required; the reported results were tested with Python
3.12. `requirements.txt` gives compatible version ranges. For an exact
environment, install the versions in `requirements-lock.txt` instead.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Pass the local `subset_5faults` path if it is not in the default course-pack
location:

```bash
python scripts/run_all.py --data-dir /path/to/subset_5faults
```

The script writes all tables and figures to `results/`. It does not modify the
source data. The final console line reports whether the supplied PCA baseline was
reproduced.

## Expected outputs

After a successful run, `results/tables/protocol_summary.json` should contain
`"all_passed": true`. The key reference values are 36 principal components,
T-squared threshold 70.8250, Q threshold 12.2581, IDV(4) FDR 0.9988, IDV(4)
pre-onset FAR 0.0250, and a one-sample delay. The console also prints the
per-fault comparison and the four-row ablation summary.

## Code documentation

All Python modules, classes, and functions include English docstrings. Inline
comments explain the less obvious implementation details: lag alignment,
residual aggregation, threshold calibration, train/test leakage controls,
candidate ranking, detection-delay conventions, and figure generation. The unit
tests also describe the expected behaviour of each check:

```bash
python -m unittest discover -s tests -v
```

## Publish to GitHub

Create an empty public repository, then run the following from this project
folder. Replace the remote URL with the repository you created:

```bash
git init
git add .
git commit -m "Add reproducible PCA/DPCA coursework project"
git branch -M main
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

After pushing, open the repository in a private browser window to confirm that it
is publicly accessible. Replace the repository placeholder in the report
appendix, rebuild or edit the Word file outside the repository, and export the
final PDF manually. Do not commit the filled Word or PDF if it contains personal
information.

## Troubleshooting

- `FileNotFoundError` for the data: pass the exact directory that contains
  `features/` and `labels.csv` with `--data-dir`.
- `ModuleNotFoundError`: activate the virtual environment and reinstall
  `requirements.txt`.
- Baseline check is false: use the supplied five-fault folder without mixing in
  full-benchmark files, and keep the 99th-percentile threshold rule unchanged.
- Headless plotting fails: set `MPLCONFIGDIR` to a writable temporary directory.
- Windows console shows garbled characters: run the script from PowerShell with
  UTF-8 support, or redirect the full output to a file.

## Reproducibility

- The split is fixed by the supplied file names.
- PCA is deterministic; the configured seed is recorded for auditability.
- Candidate selection, selected parameters, thresholds, and software inputs are
  written to `results/tables/protocol_summary.json`.
- `results/tables/candidate_selection.csv` shows every candidate and the
  selected row.
- Raw data, model binaries, local dependency folders, and absolute private paths
  are excluded from the repository.

## Limitations

- Only five step faults are used, each with one training and one test simulation;
  the estimates are descriptive rather than a population-level benchmark.
- The normal training and calibration files show a modest distribution shift for
  four variables (maximum absolute SMD = 0.4584). Thresholds calibrated on
  `d00_test.csv` may therefore be slightly optimistic or conservative for
  pre-onset data in the fault files.
- Validation and final tests are independent simulations, but the candidate grid
  is small and the selection rule favours validation FDR. The selected model is
  not guaranteed to be the best on every future run.
- Static PCA and DPCA monitor correlations, not causal mechanisms. Contribution
  plots indicate variables with large residuals; they are not a root-cause proof.
- The 99.9% variance setting leaves only a small residual space. It improves
  sensitivity to compensated faults but may be less robust under unseen operating
  modes, sensor noise, or normal drift.
- No online deployment, closed-loop controller interaction, or cyber-security
  assessment is performed.

## Data governance

The TE subset is used only for this module assessment. Raw observations are not
uploaded to GitHub. Reported outputs are aggregate metrics, monitoring curves,
and variable-contribution summaries that do not redistribute the source files.
No credentials, personal data, or absolute local paths are included.

## Main references

- J. J. Downs and E. F. Vogel, "A plant-wide industrial process control
  problem," Computers & Chemical Engineering, vol. 17, no. 3, pp. 245-255, 1993.
- A. Bathelt, N. L. Ricker, and M. Jelali, "Revision of the Tennessee Eastman
  process model," IFAC-PapersOnLine, vol. 48, no. 8, pp. 309-314, 2015.
- L. H. Chiang, E. L. Russell, and R. D. Braatz, Fault Detection and Diagnosis in
  Industrial Systems, Springer, 2001.

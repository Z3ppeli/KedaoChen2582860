# PCA versus DPCA experiment summary

## Research question
Under normal-only fitting, a fixed normal-data threshold rule, and a comparable
false-alarm budget, can a validation-selected DPCA configuration improve fault
detection stability over the provided static PCA baseline?

## Protocol
- Faults: [1, 4, 5, 6, 7]
- Fault onset: sample 161
- Training data: only `d00_train.csv` (500 samples)
- Threshold calibration: only `d00_test.csv` at the 99.0% quantile
- Validation data: fault-training files; final test data: fault-test files
- Candidate lags: [0, 1]
- Candidate variance targets: [0.95, 0.97, 0.99, 0.999]
- Variables per sample: 52
- Feature rows audited: 8660
- Normal-region labels: 2260
- Fault-region labels: 6400
- Exact duplicate rows: 0
- Identical train/test rows: 0
- Max absolute SMD across the normal train/test split: 0.4584
- Variables with |SMD| > 0.2: 4

## Candidate selection
- Selected configuration: **DPCA-1-99.9%**
- Selected lag: 1
- Selected variance target: 99.9%
- Selected PCA components: 86
- Validation mean FDR: 0.9996
- Validation minimum fault FDR: 0.9979
- Calibration FAR: 0.0198
- Rule: max validation FDR; then min components; then min lag; calibration FAR <= 0.03

The selection table uses only the independent fault-training simulations. The final
fault-test files were not used to choose the lag, variance target, or threshold.

## Baseline reproduction
- All reference checks passed: **True**
- PCA components: 36
- T2 threshold: 70.8250
- Q threshold: 12.2581
- Calibration FAR on 960 normal test samples: 0.0198
- IDV(4) pre-onset FAR: 0.0250
- IDV(4) FDR: 0.9988
- IDV(4) delay: 1 sample(s)

## Final-test comparison
- PCA-95% mean FDR: 0.8545
- DPCA-1-99.9% mean FDR: 0.9992
- PCA-95% mean FAR: 0.0112
- DPCA-1-99.9% mean FAR: 0.0063
- IDV(5) FDR: 0.2762 -> 0.9988
- Faults with a higher FDR under the selected model: [4, 5]
- Faults with a lower FDR under the selected model: []

### Per-fault comparison
```text
 fault_id                                               fault_name  fdr_baseline  fdr_improved  fdr_delta  far_baseline  far_improved  delay_baseline  delay_improved  delay_delta
        1        A/C feed ratio, B composition constant (stream 4)        0.9975        0.9975     0.0000        0.0063        0.0189               3               3            0
        4                  Reactor cooling-water inlet temperature        0.9988        1.0000     0.0012        0.0250        0.0000               1               1            0
        5                Condenser cooling-water inlet temperature        0.2762        0.9988     0.7225        0.0250        0.0000               1               2            1
        6                                   A feed loss (stream 1)        1.0000        1.0000     0.0000        0.0000        0.0126               1               1            0
        7 C header pressure loss - reduced availability (stream 4)        1.0000        1.0000     0.0000        0.0000        0.0000               1               1            0
```

## Ablation
The four rows isolate the variance target and the one-step lag. The first row is
the supplied PCA baseline; the last row is the validation-selected configuration.
```text
configuration  model  lag  variance_threshold  n_components  calibration_far  mean_fdr  min_fdr  mean_fdr_t2  mean_fdr_q  mean_far  max_far  detected_faults  mean_delay_samples_detected  max_delay_samples_detected
      PCA-95%    PCA    0              0.9500            36           0.0198    0.8545   0.2762       0.7463      0.8405    0.0112   0.0250                5                       1.4000                      3.0000
    PCA-99.9%    PCA    0              0.9990            44           0.0208    0.9995   0.9975       0.8495      0.6643    0.0087   0.0250                5                       1.4000                      3.0000
   DPCA-1-95% DPCA-1    1              0.9500            60           0.0209    0.8560   0.2825       0.8503      0.7147    0.0151   0.0189                5                       1.4000                      3.0000
 DPCA-1-99.9% DPCA-1    1              0.9990            86           0.0198    0.9992   0.9975       0.8453      0.7897    0.0063   0.0189                5                       1.6000                      3.0000
```

### What drives the change?
- Variance-only (PCA-99.9%) mean FDR: 0.9995
- Lag-only (DPCA-1-95%) mean FDR: 0.8560
- Combined (DPCA-1-99.9%) mean FDR: 0.9992
- Combined minus variance-only mean FDR: -0.0003
- Combined minus variance-only mean FAR: -0.0025
- Combined minus variance-only mean delay: +0.2000 samples

The ablation therefore does not support attributing the large FDR gain to the
one-step lag alone. The dominant effect is the less aggressive residual space;
the lag changes the false-alarm/detection trade-off only marginally. This must be
stated explicitly rather than describing the selected model as a general DPCA
superiority result.

## Robustness checks
### Lag sensitivity at the selected variance target
```text
 lag  n_components  training_samples_used  calibration_far  mean_fdr  min_fdr  mean_fdr_t2  mean_fdr_q  mean_far  max_far  detected_faults  mean_delay_samples_detected  max_delay_samples_detected
   0            44                    500           0.0208    0.9995   0.9975       0.8495      0.6643    0.0087   0.0250                5                       1.4000                      3.0000
   1            86                    499           0.0198    0.9992   0.9975       0.8453      0.7897    0.0063   0.0189                5                       1.6000                      3.0000
   2           125                    498           0.0209    0.9995   0.9988       0.8473      0.8675    0.0038   0.0063                5                       1.4000                      2.0000
   3           162                    497           0.0209    0.9998   0.9988       0.8505      0.9110    0.0051   0.0064                5                       1.2000                      2.0000
```

### Variance sensitivity at the selected lag
```text
 variance_threshold  n_components  calibration_far  mean_fdr  min_fdr  mean_fdr_t2  mean_fdr_q  mean_far  max_far  detected_faults  mean_delay_samples_detected  max_delay_samples_detected
             0.9000            50           0.0209    0.8535   0.2700       0.6548      0.8343    0.0113   0.0189                5                       1.4000                      3.0000
             0.9500            60           0.0209    0.8560   0.2825       0.8503      0.7147    0.0151   0.0189                5                       1.4000                      3.0000
             0.9700            66           0.0198    0.8545   0.2750       0.8483      0.5840    0.0126   0.0252                5                       1.4000                      3.0000
             0.9900            76           0.0209    0.8625   0.3150       0.8460      0.5172    0.0063   0.0126                5                       1.2000                      2.0000
             0.9990            86           0.0198    0.9992   0.9975       0.8453      0.7897    0.0063   0.0189                5                       1.6000                      3.0000
```

### Threshold sensitivity at the selected model
```text
 threshold_quantile  calibration_far  mean_fdr  min_fdr  mean_fdr_t2  mean_fdr_q  mean_far  max_far  detected_faults  mean_delay_samples_detected  max_delay_samples_detected
             0.9500           0.0970    0.9998   0.9988       0.8567      0.8703    0.0541   0.1006                5                       1.2000                      2.0000
             0.9900           0.0198    0.9992   0.9975       0.8453      0.7897    0.0063   0.0189                5                       1.6000                      3.0000
             0.9950           0.0104    0.9992   0.9975       0.8448      0.7612    0.0013   0.0063                5                       1.6000                      3.0000
```

These sensitivity runs are diagnostic robustness checks on the final test files;
the operating configuration was fixed before opening those test results.

## Notes for interpretation
- FAR is evaluated on the 160 normal samples preceding the fault in each test file.
- FDR is the proportion of alarming samples from sample 161 to the end of the file.
- Delay is measured in samples and converted to seconds with the 180 s interval.
- IDV(5) is strongly compensated by the control loop, so a first alarm alone is
  not evidence of sustained detection; its FDR must be reported with its delay.

Full tables are in `results/tables/`; figures are in `results/figures/`.

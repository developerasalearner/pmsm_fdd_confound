# Experiment design

`pmsm_experiment.py` runs 19 stages in one pass. This document says what each does and why it is there. Sheet names refer to `results.xlsx`.

## The rig and the data

See [`rig.svg`](rig.svg). A 15 V DC supply feeds six MOSFETs arranged as three half-bridges (HB1 = S1/S2, HB2 = S3/S4, HB3 = S5/S6), each driving one phase of a PMSM. Eight channels are logged at a nominal 10 Hz:

| channel | measures | verdict |
|---|---|---|
| Ia, Ib | phase currents in two of three wires | informative |
| T1, T2, T3 | half-bridge temperatures (NTC thermistors) | informative |
| VDC, IDC, VD | DC-bus voltage, DC-bus current, driver voltage | **no usable signal** |

VDC, IDC and VD span under 100 ADC counts, their class means differ by under one count and their lag-1 autocorrelation is about zero. They stay in the candidate pool deliberately, as a control: a working selector should discard them. Sheet `03_Sensor_Diagnostics`.

Nine conditions, 10,892 raw samples: F0 healthy; F1, F2 open-circuit; F3, F4, F5 short-circuit; F6, F7, F8 overheating. Sheet `02_Dataset_Summary`.

## Two facts that shape everything

**Sampling is below Nyquist.** The motor's electrical frequency is about 9.55 Hz and the measured sampling rate is 9.795 Hz, so the recorded phase current is an aliased beat. Its measured dominant component lies between 0.201 and 0.218 Hz, and any single reading catches it at an arbitrary phase. Window statistics, not individual samples, recover what distinguishes the faults. Sheet `03c_Aliasing_Autocorrelation`.

**Neighbouring readings are near-duplicates.** The lag-1 autocorrelation of the currents is 0.92–0.98 in eight of the nine recordings (0.70–0.77 in the healthy one). A shuffled split would put a reading in training and its near-twin in test.

## Stage by stage

**1. Setup and provenance.** Locates the dataset and parses the nine per-condition recordings individually, never the concatenated master file, so no window can straddle two conditions. Verifies they reproduce the published master table byte for byte, and refits the thermistor calibration from the dataset's own calibration logs. Records seeds, package versions and input file hashes. Sheet `01_Environment`.

**2. Dataset description.** Per-condition counts, durations, effective sampling rate, temperatures in degrees Celsius, phase-current amplitudes, and the wall-clock acquisition order. Sheets `02_*`, `03_*`.

**3. Confound diagnostics.** Screens every feature for recording-fingerprint behaviour and measures the temperature drift across the session. See [CONFOUND.md](CONFOUND.md). Sheets `04c`, `04d`.

**4. Window viability and feature catalogue.** Probes window lengths from 1 to 10 seconds. Beyond about 6 s the protocol breaks down: the 34.8-second F4 recording cannot supply training data, an embargo gap and a test block at that length. The study uses 1, 2, 3 and 5 s, with 5 s primary. Sheets `04_Window_Viability`, `05_Feature_Catalog`.

Features are computed per window, one decision per second, giving 1,050 windows at 5 s. Eighty-one candidates in five blocks:

- per-sensor statistics (mean, std, min, max, range, slope, iqr, mad);
- a **relative-temperature** block (each bridge minus the three-bridge mean, spread, which bridge is hottest, de-meaned slopes);
- a **current-pair** block (differences, ratios, correlation, DC offsets);
- the three dead channels.

**5. Classifier baselines.** Twelve classical models on every window length, no feature selection, so any later gain is attributable. No deep learning: about a thousand windows cannot support it. Sheet `06_Baselines`.

**6. Sensor modality arms: the physics check.** Current should win on the electrical conditions and temperature on the thermal ones. If that ordering inverts, the model is not reading the fault. Sheets `08b`, `08c`.

**7. Leakage ablation.** Six protocols on identical data:

- shuffled k-fold;
- blocked without purge;
- blocked with purge (this study);
- blocked plus a row-index column, which reproduces the published processed file's timestamp column;
- the first two again on the raw per-reading representation, where the optimism is largest.

Sheet `08_Leakage_Ablation`.

**8. Temperature representation ablation.** Absolute against relative temperature, under ambient shifts of −5 to +10 °C injected into the raw thermistor stream. Sheets `09`, `09b`.

**9. Surrogate fidelity.** A small XGBoost costs about 1.7 s per subset evaluation here, roughly twenty hours at a matched budget, so the search scores subsets with a 40-tree ExtraTrees. This stage reports how well each evaluator's fitness tracks subset informativeness. Sheets `10`, `10b`.

**10. Metaheuristic feature selection.** Five selectors (EVO, GA, PSO, FOA, GWO) plus two hybrids, a fixed-phase hybrid and a runtime-ranking Feature Set Hybridization. All search binary masks under **identical unique-evaluation budgets** (620).

The search is properly nested: it runs on each outer fold's training rows only, split blocked again into inner train and validation, so no subset is ever scored on data that helped choose it. Eight seeds × five outer folds give 40 runs per method, 280 in all. Consensus subsets are formed by stability selection at 50% selection frequency. Sheets `11`–`13b`.

The objective is

```
Phi(s) = w1·macroF1 + w2·worstClassF1 + w3·robustness
         − lambda·|s|/n − mu·sensors(s)/8
```

Clean accuracy saturates on this dataset, so an accuracy-only objective cannot discriminate. The worst-class term stops a candidate buying the macro average at the expense of the one hard condition. The robustness term is the mean macro F1 when the same fitted model predicts from perturbed sensor streams. The sensor term counts **distinct physical sensors**, so the search is also selecting hardware. Four perturbations enter the objective; everything else is **held out** and used only for reporting.

**11. Objective sensitivity.** The same selectors re-run under three weightings, from accuracy-only to robustness-heavy. Sheets `14`, `14b`.

**12. Hyperparameter search.** GA and PSO against random search at a **matched** budget. A gain that random search matches is not a gain. Sheets `15`–`15c`.

**13. Imbalance treatments.** Seven treatments, each fitted inside the training rows of every fold. Sheet `16`.

**14. Robustness battery and confound screen.** 22 perturbations are injected into the **raw ADC stream** and the features recomputed, so a gain error or a failed sensor propagates as it physically would. Each subset is fitted once per fold on clean data and then asked to predict from perturbed streams. Sheets `17`–`17b`. The same stage runs the confound screen:

- **Calibration** (sheets `17c1`, `17c2`). Genuine signals are scored on the faults where they are physically informative: relative temperature on the thermal faults, phase currents on the electrical ones. Each is scored under per-recording offset jitter of 2 to 24 ADC counts, 20 independent draws per size. The screen's jitter is the largest size, capped at 16, at which relative temperature still passes, counting up and stopping at the first failure. No candidate subset plays any part.
- **Screen** (sheet `17d`). Every candidate subset is scored under 20 independent draws at that jitter; it passes when its mean loss is at most 0.15. The single-draw loss and the multi-draw loss at 16 counts are reported beside every verdict.

See [CONFOUND.md](CONFOUND.md).

**15. Recording-centring control.** A second, independent confound control, reported as a lower bound. Sheet `17e_Recording_Centring_Control`.

**16. Final model.** Candidates are ordered by **inner** fitness, never by test score, which would be selection on the evaluation data. They are then filtered through the confound screen. The stage reports:

- pooled out-of-fold predictions, per-class metrics and the confusion matrix;
- bootstrap intervals;
- ROC and precision-recall curves, and calibration;
- permutation importance, the learning curve and inference cost.

Sheets `18`–`24`.

**17. Statistical inference.**

- the Friedman omnibus with Nemenyi post-hoc and a critical-difference diagram;
- pairwise Wilcoxon signed-rank with Holm correction;
- the **Nadeau–Bengio corrected resampled t-test**, which accounts for the overlapping training sets of repeated cross-validation;
- exact McNemar on pooled predictions;
- percentile bootstrap intervals;
- rank-biserial and Cliff's delta effect sizes beside every p-value.

Sheets `25`–`31`.

**18. Planted-confound control.** The screen is checked where the answer is known. An independent constant offset is planted on VD, a channel with no fault information, for each recording. The screen, pointed at VD with the calibrated jitter and 20 draws, is scored at planted sizes from 0 to 128 ADC counts with 10 repeats each. Then HybridFixed and GA search for features with the fingerprint in place, and each chosen subset is compared with the identical search on unplanted data. Sheets `17e_Planted_Dose`, `17f`–`17h`.

**19. Figures and workbook.** 32 diagnostic figures as 300-dpi PNG and vector PDF, the 63-sheet workbook, and the manuscript figures in `paper_figures/`: Arial, 174 mm wide, EPS, PDF, 1200-dpi TIFF and PNG. The manuscript figures are drawn from the workbook, so `python pmsm_experiment.py figures` rebuilds them from any finished run.

## Evaluation protocol

Five contiguous time blocks per recording × four phase-shifted repeats = 20 paired folds. Phase offsets rather than reshuffling keep every test block contiguous in time while fold composition genuinely varies, and all folds stay the same size. A one-window **purged embargo** sits either side of each test block; the self-test verifies zero overlap. Every retained fold contains all nine conditions in both parts, so macro F1 is comparable across folds. All methods under comparison receive the identical fold list, which is what the paired tests require.

## Reported metrics

- macro F1 (primary);
- balanced accuracy, weighted F1 and worst-class F1;
- Matthews correlation and Cohen's kappa;
- per-class precision, recall and F1;
- **missed-fault rate** (a real fault called healthy);
- false-alarm rate;
- inference cost per decision.

## Determinism

One global seed. Every stochastic component, every jitter draw included, derives its own seed from its stage, method, fold and seed via SHA-256, so a re-run reproduces every number and no two components share a stream. Seeds, package versions and input hashes are written to `run_manifest.json` and sheet `01_Environment`.

## Tiers

| tier | purpose | folds / seeds | screen draws | planted repeats |
|---|---|---|---|---|
| `--smoke` | proves every stage, figure and sheet is produced; numbers **not** meaningful | 4 folds, 1 seed, tiny budgets | 4 | 2 |
| `--quick` | rehearsal; numbers indicative | 8 folds, 2 seeds, full budgets | 10 | 4 |
| `--full` | the paper configuration | 20 folds, 8 seeds, full budgets | 20 | 10 |

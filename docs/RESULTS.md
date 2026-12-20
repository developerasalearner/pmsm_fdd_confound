# Results

Every number below is read directly out of [`results/pmsm_results_20261219_201337/results.xlsx`](../results/pmsm_results_20261219_201337/results.xlsx), with the sheet named so you can check it. The run completed all 19 stages in 218.2 minutes on an 8-core machine and wrote 63 sheets.

## Headline configuration

The final configuration is chosen by inner fitness and must pass the confound screen. The outer test folds play no part in choosing it.

| | |
|---|---|
| Classifier | ExtraTrees |
| Feature subset | NoDeadSensors |
| Features | 57 |
| Physical sensors | 5 (Ia+Ib+T1+T2+T3) |
| Macro F1 (mean over 20 blocked folds) | 0.9936 |
| Macro F1 (sd) | 0.0127 |
| Balanced accuracy | 0.9952 |
| Worst-class F1 | 0.9652 |
| Matthews correlation | 0.9919 |
| Missed-fault rate | 0 |
| False-alarm rate | 0 |
| 95% bootstrap CI (macro F1) | [0.9906, 0.9955] over 4200 pooled windows |
| Inference cost | 51.9 µs per decision |

Features: `Ia_mean`, `Ia_std`, `Ia_min`, `Ia_max`, `Ia_range`, `Ia_slope`, `Ia_iqr`, `Ia_mad`, `Ib_mean`, `Ib_std`, `Ib_min`, `Ib_max`, `Ib_range`, `Ib_slope`, `Ib_iqr`, `Ib_mad`, `T1_mean`, `T1_std`, `T1_min`, `T1_max`, `T1_range`, `T1_slope`, `T1_iqr`, `T1_mad`, `T2_mean`, `T2_std`, `T2_min`, `T2_max`, `T2_range`, `T2_slope`, `T2_iqr`, `T2_mad`, `T3_mean`, `T3_std`, `T3_min`, `T3_max`, `T3_range`, `T3_slope`, `T3_iqr`, `T3_mad`, `dT1`, `dT2`, `dT3`, `T_spread`, `T_std`, `T_hottest`, `T_coolest`, `sT1`, `sT2`, `sT3`, `IaIb_meandiff`, `IaIb_stdratio`, `IaIb_corr`, `Ia_offset`, `Ib_offset`, `IaIb_rmsratio`, `IaIb_rmsdiff`

These are every feature of the five working sensors. The three channels that carry no signal (VDC, IDC, VD) are left out. Sheets: `19_FinalModel_Headline`, `18_FinalModel_PerFold`, `20_PerClass_Metrics`, `24_Inference_Cost`.

## The confound screen

Each of the nine conditions was recorded once, in sequence, in one session, so a feature can separate the classes by recognising the recording rather than the fault. See [CONFOUND.md](CONFOUND.md).

The screen adds an independent constant offset to each thermistor of each recording and measures how much macro F1 a subset loses. The model is trained once per fold on clean data. A subset passes when its **mean loss over 20 independent draws** is at most 0.15.

### Calibrating the jitter

The jitter size is set before any candidate is scored, from genuine signals scored on the faults where each is physically informative. It is the largest size, capped at 16 ADC counts, at which the genuine relative-temperature signal still passes (sheet `17c2_Screen_Calibration`):

| jitter SD (counts) | relative temperature, thermal faults: mean loss | draws failing | phase currents, electrical faults: mean loss | draws failing  |
|---|---|---|---|---|
| 2 | 0.0005 | 0% | -0.0001 | 0% |
| 4 | 0.0026 | 0% | -0.0003 | 0% |
| 6 | 0.0075 | 0% | -0.0005 | 0% |
| 8 | 0.0269 | 5% | -0.0005 | 0% |
| 12 | 0.0436 | 10% | 0.0032 | 0% |
| 16 | 0.1094 | 25% | 0.0569 | 10% |
| 24 | 0.1740 | 45% | 0.0762 | 25% |

The calibration chose **16 counts**. Relative temperature on the thermal faults passes there (mean loss 0.1094) and fails at 24 (mean loss 0.1740). Even where it passes on average, it fails 25% of single draws, which is why every verdict averages 20 draws.

### Verdicts

Sheet `17d_Confound_Screen`. "One draw only" is the loss under the single draw that an un-averaged screen would use.

| subset | features | clean macro F1 | offset scrambled (mean) | lost (mean) | sd over draws | draws failing | verdict | one draw only |
|---|---|---|---|---|---|---|---|---|
| AbsoluteTemp | 47 | 0.9962 | 0.9748 | 0.0214 | 0.0220 | 0% | pass | 0.0000 |
| RelativeTemp | 33 | 0.9941 | 0.8873 | 0.1068 | 0.0910 | 30% | pass | 0.0909 |
| AllFeatures(81) | 81 | 0.9968 | 0.8840 | 0.1128 | 0.1023 | 35% | pass | 0.0536 |
| NoDeadSensors | 57 | 0.9961 | 0.8777 | 0.1184 | 0.1026 | 35% | pass | 0.0801 |
| searched: PSO | 20 | 0.9927 | 0.8253 | 0.1674 | 0.0897 | 60% | **FAIL** | 0.2314 |
| searched: HybridFixed | 19 | 0.9926 | 0.8135 | 0.1791 | 0.0939 | 55% | **FAIL** | 0.1478 |
| searched: FeatureSetHybrid | 30 | 0.9934 | 0.8078 | 0.1856 | 0.1010 | 65% | **FAIL** | 0.1203 |
| searched: EVO | 34 | 0.9975 | 0.7956 | 0.2019 | 0.1170 | 60% | **FAIL** | 0.2379 |
| searched: GA | 11 | 0.9966 | 0.7672 | 0.2293 | 0.1106 | 70% | **FAIL** | 0.2536 |
| searched: FOA | 9 | 0.9943 | 0.6089 | 0.3854 | 0.1123 | 95% | **FAIL** | 0.5928 |
| searched: GWO | 3 | 0.9699 | 0.4333 | 0.5366 | 0.1202 | 100% | **FAIL** | 0.6366 |

**All 7 subsets chosen by metaheuristic search fail; all 4 broad reference subsets pass.** Two verdicts would differ under a single draw: HybridFixed, FeatureSetHybrid pass one draw but fail on average.

### Selection concentrates the confound

Across the 11 candidate subsets, subset size and mean confound loss correlate at Spearman **ρ = -0.791** (p = 0.0037). Among the 7 searched subsets alone, ρ = -0.679 (p = 0.094).

The fewer features a subset keeps, the more of its accuracy disappears when the per-recording offset is scrambled.

## Validating the screen: a planted fingerprint

VD carries no fault information (sheet `03_Sensor_Diagnostics`). Each repeat adds an independent constant offset to VD for each recording, a pure recording fingerprint, and scores VD's features with the screen pointed at VD: 20 draws at 16 counts, 10 repeats per size. Sheet `17f_Planted_Summary`:

| planted offset SD (counts) | macro F1, VD features only | after jitter | lost | detected |
|---|---|---|---|---|
| 0 | 0.1705 | 0.1021 | 0.0684 | 0% |
| 1 | 0.4246 | 0.0812 | 0.3434 | 100% |
| 2 | 0.6163 | 0.0747 | 0.5415 | 100% |
| 4 | 0.6723 | 0.1054 | 0.5669 | 100% |
| 8 | 0.7796 | 0.1209 | 0.6587 | 100% |
| 16 | 0.8964 | 0.1740 | 0.7224 | 100% |
| 32 | 0.9193 | 0.2837 | 0.6356 | 100% |
| 64 | 0.9561 | 0.4400 | 0.5161 | 100% |
| 128 | 0.9754 | 0.6271 | 0.3483 | 100% |

The fingerprint is caught in every repeat at every planted size from 1 to 128 counts. With nothing planted, nothing is flagged.

**Selection under a planted fingerprint** (sheet `17g_Planted_Selection`). With a 16-count fingerprint planted on VD, 20 searches were run: HybridFixed and GA, 5 folds × 2 seeds, full budget. Each is compared with the identical search from the main run on unplanted data.

- The chosen subsets took slightly more VD features: share 0.1258 against 0.0877.
- They leaned on the plant only a little: mean loss under VD jitter 0.0575 against 0.0002, largest 0.1447.
- The screen pointed at VD refused 0 of 20 planted and 0 of 20 unplanted subsets.
- The thermistor-only screen caught 1 of 20.

Here the search absorbed the planted fingerprint only partially and never came to depend on it beyond the screen's threshold.

## Physics check

Open- and short-circuit faults change the phase currents; overheating changes the half-bridge temperatures. A model that reads the real fault must show that ordering (sheet `08c_Modality_Pivot`):

| feature arm | all nine conditions | electrical only (F0-F5) | thermal only (F0, F6-F8) |
|---|---|---|---|
| current only (Ia, Ib) | 0.7637 | 0.9945 | 0.6995 |
| relative temperature only | 0.9652 | 0.9601 | 0.9887 |
| absolute temperature only | 0.9658 | 0.9623 | 0.9937 |
| temperature (abs + rel) | 0.9801 | 0.9854 | 0.9923 |
| current + temperature | 0.9952 | 1.0000 | 0.9933 |
| all 81 features | 0.9968 | 1.0000 | 0.9933 |

On the electrical conditions current wins; on the thermal conditions temperature wins. The ordering holds.

## Per-condition performance of the final model

| class | group | location | support | precision | recall | f1 |
|---|---|---|---|---|---|---|
| F0 | healthy | no fault | 1700 | 1.0000 | 1.0000 | 1.0000 |
| F1 | open-circuit | S3 / HB2 high | 260 | 1.0000 | 1.0000 | 1.0000 |
| F2 | open-circuit | S6 / HB3 low | 432 | 1.0000 | 1.0000 | 1.0000 |
| F3 | short-circuit | S2 / HB1 low | 144 | 1.0000 | 1.0000 | 1.0000 |
| F4 | short-circuit | S3 / HB2 high | 120 | 1.0000 | 1.0000 | 1.0000 |
| F5 | short-circuit | S5 / HB3 high | 148 | 1.0000 | 1.0000 | 1.0000 |
| F6 | overheating | HB1 | 324 | 0.9229 | 0.9969 | 0.9585 |
| F7 | overheating | HB1 & HB2 | 676 | 0.9985 | 0.9601 | 0.9789 |
| F8 | overheating | HB3 | 396 | 1.0000 | 1.0000 | 1.0000 |

The six electrical conditions are perfect. The 28 errors in 4200 pooled windows all fall within the overheating pair: 27 F7 windows called F6, 1 F6 window called F7 (sheet `21_Confusion_Counts`). The two overlap physically, because F7 (HB1 and HB2 hot) contains F6 (HB1 hot).

## Classifier baselines, no feature selection

| model | macro F1 | sd | worst-class F1 |
|---|---|---|---|
| ExtraTrees | 0.9966 | 0.0091 | 0.9810 |
| RandomForest | 0.9931 | 0.0134 | 0.9597 |
| Stacking | 0.9929 | 0.0153 | 0.9531 |
| BalancedRandomForest | 0.9909 | 0.0181 | 0.9564 |
| XGBoost | 0.9758 | 0.0499 | 0.8696 |
| SVM-RBF | 0.9697 | 0.0283 | 0.8392 |

Sheet `06_Baselines` (all 12 classifiers, all four window lengths).

## Detection latency

| window (s) | macro F1 | sd | worst-class F1 | missed faults |
|---|---|---|---|---|
| 1 | 0.9925 | 0.0150 | 0.9613 | 0 |
| 2 | 0.9941 | 0.0140 | 0.9686 | 0 |
| 3 | 0.9936 | 0.0122 | 0.9647 | 0 |
| 5 | 0.9966 | 0.0091 | 0.9810 | 0 |

A one-second window already reaches 0.9925. Windows beyond about 6 s are not viable: the 34.8 s F4 recording cannot supply training data, an embargo gap and a test block at that length (sheet `04_Window_Viability`).

## Significance testing

| comparison | difference | p | significant |
|---|---|---|---|
| evaluation protocol (leakage) (shuffled random CV vs blocked purged CV) | +0.0034 | 0.53 | no |
| temperature representation under clean (relative temperature vs absolute temperature) | -0.0016 | 0.751 | no |
| temperature representation under ambient_+5 (relative temperature vs absolute temperature) | +0.3963 | 6.72e-09 | yes |
| temperature representation under ambient_+10 (relative temperature vs absolute temperature) | +0.4606 | 1.06e-09 | yes |
| hyperparameter search at matched budget (GA vs RandomSearch) | +0.0027 | 0.756 | no |
| hyperparameter search at matched budget (PSO vs RandomSearch) | +0.0013 | 0.901 | no |

| comparison | blocks | methods | chi2 | p | significant |
|---|---|---|---|---|---|
| classifiers, no selection, 5.0s window | 20 | 12 | 121.97 | 7.28e-21 | yes |
| feature-selection methods (paired on fold x seed) | 40 | 7 | 7.82 | 0.251 | no |

Three results are negative, and reported as such:

- **Evaluation-protocol leakage is not significant** here (p = 0.53). Window statistics already average away most of the duplication that a shuffled split would exploit.
- **Hyperparameter tuning does not beat random search** at a matched evaluation budget.
- **The seven selectors are statistically indistinguishable** (Friedman p = 0.251; Nemenyi critical difference 1.4245).

**Tuned against default hyperparameters on the final features** (sheet `29_McNemar_Final_vs_AllFeatures`, exact McNemar on pooled predictions). The run labels this sheet "final vs all features", but here the final model *is* the all-working-sensor set, so both sides use the same 57 features and differ only in hyperparameters. The tuned model alone was right on 4 windows and the default model alone on 18 (p = 0.0043). This is consistent with tuning bringing no gain. Code from v3.0.1 on labels the sheet correctly.

The ambient-temperature result is strong. Substituting relative for absolute temperature raises macro F1 by 0.4606 under a +10 °C ambient shift (p = 1.1e-09).

## Class imbalance

Spread across all seven treatments: **0.0121** macro F1 (sheet `16_Imbalance_Treatments`). Resampling helps when the rare classes are hard, and here they are the easy ones.

## A second, independent control

Removing each recording's own mean from every feature, then re-evaluating, gives a lower bound on what survives. Centring removes the per-recording offset, but also any genuine signal that is constant within a recording. Sheet `17e_Recording_Centring_Control`:

| subset | features | as is | each recording centred | lost |
|---|---|---|---|---|
| AllFeatures(81) | 81 | 0.9958 | 0.9350 | 0.0609 |
| searched: PSO | 20 | 0.9929 | 0.8724 | 0.1205 |
| searched: FeatureSetHybrid | 30 | 0.9939 | 0.8714 | 0.1225 |
| NoDeadSensors | 57 | 0.9953 | 0.8121 | 0.1831 |
| searched: EVO | 34 | 0.9986 | 0.8128 | 0.1858 |
| AbsoluteTemp | 47 | 0.9950 | 0.7868 | 0.2082 |
| RelativeTemp | 33 | 0.9939 | 0.7278 | 0.2661 |
| searched: HybridFixed | 19 | 0.9927 | 0.6546 | 0.3381 |
| searched: FOA | 9 | 0.9941 | 0.5275 | 0.4665 |
| searched: GA | 11 | 0.9971 | 0.4951 | 0.5020 |
| searched: GWO | 3 | 0.9719 | 0.2736 | 0.6982 |

## Known limitations

These are stated in the workbook and must travel with any use of these results.

1. **Each condition was recorded exactly once.** Cross-event generalisation cannot be tested on this dataset. The screen bounds the problem; it does not remove it.
2. **The screen tests level-carried fingerprints only.** Fifteen of the twenty-four absolute-temperature features (std, range, slope, iqr, mad) are invariant to a constant offset, so a fingerprint carried by within-recording *dynamics* would pass unseen. This is part of why `AbsoluteTemp` loses only 0.0214.
3. **The jitter also costs genuine signal.** At 16 counts, genuine relative temperature loses 0.1094 on average and genuine phase currents 0.0569. The passing subsets pass on average: the final configuration fails 35% of single draws.
4. **The centring control puts the final configuration's loss at 0.1831.** That is a lower bound, for the reason given above.
5. **Three of the eight published sensor channels carry no usable signal** (VDC, IDC, VD). Sheet `03_Sensor_Diagnostics`.
6. **The published thermistor calibration is offset** by roughly 20 °C relative to the stated ambient; the calibration is refitted from the dataset's own calibration logs. Classification never depends on this, because every conversion is monotone in the ADC count and the models train on raw counts.
7. **Sampling is below Nyquist.** The electrical frequency is about 9.55 Hz against a 9.795 Hz sampler, so the recorded phase current is an aliased beat. Its measured dominant component lies between 0.201 and 0.218 Hz (sheet `03c_Aliasing_Autocorrelation`), and sub-second detection of a short circuit is physically out of reach.

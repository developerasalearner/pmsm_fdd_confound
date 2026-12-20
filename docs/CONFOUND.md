# The per-recording confound, and the screen that detects it

Worth reading before any accuracy number obtained on this dataset, ours included.

## The situation in one paragraph

The dataset contains nine operating conditions: healthy, two open-circuit switch faults, three short-circuit switch faults and three half-bridge overheating conditions. Each was recorded **once**, and the nine recordings were made one after another in a single session while the rig's thermal state drifted. "Which fault is this?" and "which recording is this?" therefore have the same answer. A feature that encodes the rig's state at the moment of recording can separate all nine classes while carrying no diagnostic information.

## An analogy

Train a model to recognise nine people from photographs, but photograph person 1 at 9 am, person 2 at 10 am, and so on through the day. The model reaches 99% accuracy. It may be reading the shadow angle in the background: it learned the time of day, not the faces.

## The evidence

**1. Acquisition order is not class order.** Wall-clock timestamps in the raw files give the order F0 → F1 → F2 → F6 → F7 → F8 → F3 → F4 → F5. Sheet `02b_Acquisition_Order`.

**2. Three different faults trace one cooling curve.** F3, F4 and F5 are short circuits on three *different* switches, recorded back to back after the overheating experiments. Their mean `dT1` (half-bridge 1 temperature relative to the three-bridge mean) falls with the clock, not with which switch failed (sheet `04d_Acquisition_Time_Drift`):

| condition | recorded at (min into session) | mean dT1 |
|---|---|---|
| F3 | 60.6 | 11.29 |
| F4 | 63.2 | 5.62 |
| F5 | 67.1 | 2.84 |

**3. The sensor that cannot see a fault can still separate it.** Open- and short-circuit faults are electrical: they change the phase currents. On those faults alone, current beats temperature (0.9945 against 0.9601 for relative temperature), as physics says it should. Across all nine conditions, temperature alone reaches 0.9652, while current alone reaches 0.7637, because currents cannot see overheating. Temperature can only tell the electrical conditions apart through the level each recording happened to sit at. Sheet `08c_Modality_Pivot`.

## Why robustness-aware selection does not protect against it

A per-recording offset is a constant. It survives additive noise, sensor gain error and an ambient temperature shift essentially untouched, often better than a genuine fault signature does. An objective that rewards stability under those perturbations therefore gives a fingerprint no penalty, and may favour it. Robustness to sensor trouble and independence from the recording are different properties, and the second needs its own test.

## The screen

A fingerprint cannot survive its own offset being scrambled; a genuine fault signature can. The screen adds an **independent** constant offset to each thermistor of each recording. Applying one shared offset to all three thermistors would cancel in the relative-temperature features and test nothing, which is why the draws are per channel. It then measures how much macro F1 a subset loses, with the model trained once per fold on clean data.

Two rules, both fixed before any candidate is scored:

- **The jitter size is calibrated on a genuine signal.** Too gentle a jitter leaves fingerprints intact; too strong a jitter also breaks real fault signatures. The size is the largest value, capped at 16 ADC counts, that relative temperature still passes when scored on the overheating faults, where it is physically informative. On the committed run this is **16 counts** (sheet `17c2_Screen_Calibration`).
- **Each verdict is the mean over 20 independent draws.** One draw adds only one number per thermistor per recording, so a single draw can be lucky or unlucky. At 16 counts even the genuine thermal signal fails 25% of single draws while passing on average.

A subset passes when its mean loss is at most 0.15. The screen gates the reported configuration: a subset that fails it can never become the headline, however high its fitness.

## What it finds

All 7 subsets chosen by metaheuristic search fail; all 4 broad reference subsets pass (sheet `17d_Confound_Screen`). Three features lose 0.5366 macro F1 under the jitter; eighty-one lose 0.1128. Across the 11 subsets, size and loss correlate at Spearman ρ = -0.791 (p = 0.0037).

Redundancy dilutes a fingerprint; selection strips the redundancy away and concentrates the model onto whatever separates the classes most cleanly, which on this dataset is often the recording. The practical consequence inverts the usual motivation for feature selection: here the broad feature sets are the trustworthy ones.

## Checking the screen itself

A detector should be tested where the answer is known. VD carries no fault information, so an independent constant offset added to VD for each recording is a fingerprint and nothing else. With the screen pointed at VD, the planted fingerprint is caught in every repeat at every planted size from 1 to 128 ADC counts, and nothing is flagged when nothing is planted (sheet `17f_Planted_Summary`).

When the same fingerprint is planted during feature selection, the search takes slightly more VD features than on unplanted data but does not come to depend on them beyond the screen's threshold (sheet `17g_Planted_Selection`).

## A second, independent control

Removing each recording's own mean from every feature and re-evaluating gives a lower bound on what survives. It removes the per-recording offset, which is what is being hunted, but also any genuine signal that is constant within a recording, which for a sustained fault is much of it. It belongs alongside the screen, not instead of it. Sheet `17e_Recording_Centring_Control`.

## What the screen does not catch

The jitter tests fingerprints carried in the signal **level**. Fifteen of the twenty-four absolute-temperature features (std, range, slope, iqr, mad) are invariant to a constant offset, so a fingerprint carried by within-recording **dynamics** would pass unseen. This is a limitation of the method, and it is stated in the paper.

## How to test your own work for this

The pattern applies to any dataset in which each class was recorded once, in one session, or on one device. Three cheap checks:

1. **Correlate per-class feature means with acquisition time**, among classes that the sensor has no physical reason to separate. `stage_confound_diagnostics`.
2. **Check the modality ordering.** If the sensor that physically cannot see a fault outperforms the one that can, stop and investigate. `stage_modality_arms`.
3. **Scramble per-recording offsets and re-evaluate**, over many draws, at a jitter calibrated on a signal you know to be genuine. If accuracy collapses, the model was reading the recording. `calibrate_screen` and `stage_robustness`.

None of these needs extra data, and all three run in minutes.

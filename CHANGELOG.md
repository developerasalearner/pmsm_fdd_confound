# Changelog

## v3.0.1 (2026-12-20)

Presentation only. Every computed number is unchanged: a smoke run of v3.0.1 matches v3.0 cell for cell in every sheet except sheet 29, whose labels this release corrects.

- **Sheet 29 labels what its McNemar test compares.** The test sets the final model against the reference classifier with default hyperparameters on all working-sensor features. When the final model is itself that feature set, as in the committed run, both sides share the same features and the test compares tuned against default hyperparameters. A `note` column now says so. The committed workbook was written by v3.0 and keeps the old label; [`docs/RESULTS.md`](docs/RESULTS.md) explains it.
- **Paper figure 7(b) leaves out the exploitation arm** when the final model reads no feature of the planted channel, because its loss is then zero by construction and the line carries no information.

## v3.0 (committed run `pmsm_results_20261219_201337`)

- **Calibrated, averaged confound screen.** The jitter is chosen from a genuine signal before any candidate is scored: the largest size, capped at 16 ADC counts, at which relative temperature on the thermal faults still passes. Each verdict is the mean loss over 20 independent draws instead of one. New sheets `17c1`, `17c2`; sheet `17d` gains the multi-draw statistics, with the single-draw loss kept beside them.
- **Planted-confound control** (new stage 18): the screen is checked against a fingerprint planted on a channel with no fault information. New sheets `17e_Planted_Dose`, `17f`, `17g`, `17h`.
- **Manuscript figures inside the run**, drawn from the run's own workbook, plus a `figures` command that rebuilds them from any finished run.
- `requirements.txt` pins the exact versions of the committed run.

Every stage before the screen runs unchanged, with the same seeds: 41 sheets of the committed run match the v2 run cell for cell. Results downstream of the screen differ.

## v2 (run `pmsm_results_20261031_013448`, superseded)

The screen used a single draw at 16 counts. Under that draw HybridFixed lost 0.1478 and passed, and became the reported 19-feature configuration. Averaged over 20 draws it loses 0.1791 and fails 55% of draws, so v3 rejects it. The v2 run remains in the repository's git history.

# A perturbation-based confound screen for feature selection in PMSM inverter fault diagnosis

Reproducible code and results for a study of machine-learning fault diagnosis in inverter-driven permanent magnet synchronous motor (PMSM) drives.

**The short version.** In the public dataset used here, each of nine operating conditions was recorded once, in sequence, during a single session, so which recording a sample came from and which fault it shows coincide. This repository provides a **confound screen** that tells a feature subset reading the fault from one reading the recording. The screen applies a per-recording offset jitter whose size is calibrated on a genuine fault signal and averages each verdict over 20 independent draws. It is validated against a fingerprint planted where the answer is known, and it gates the reported model.

On the committed run:

- every one of the 7 feature subsets chosen by metaheuristic search **fails** the screen;
- every one of the 4 broad reference subsets **passes**;
- the screened model reaches macro F1 **0.9936**, with no missed faults and no false alarms.

Every number in [`docs/RESULTS.md`](docs/RESULTS.md) comes out of the committed workbook, with the source sheet named.

---

## Reproduce it

```bash
bash reproduce.sh            # sets up, fetches the dataset, verifies, runs everything
```

Or drive it yourself:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python pmsm_experiment.py selftest        # about a minute
python pmsm_experiment.py run --full      # the paper configuration
```

**Runtime.** 218 minutes on 8 cores for the committed run. `python pmsm_experiment.py estimate` prints a figure for your machine. `python pmsm_experiment.py run --smoke` checks every stage end to end in about ten minutes; its numbers are not meaningful.

**Running in the background** (macOS shown; drop `caffeinate -i` on Linux):

```bash
nohup caffeinate -i nice -n 10 python pmsm_experiment.py run --full > run.log 2>&1 &
python pmsm_experiment.py status          # progress, any time
python pmsm_experiment.py figures         # rebuild the paper figures from a finished run
```

**The dataset is not redistributed here.** `reproduce.sh` downloads it from Zenodo. To place it by hand, put `PMSM-inverter-fault-diagnosis-3.0.zip` beside `pmsm_experiment.py`; the script finds it on its own.

> Bacha A., El Idrissi R., Janati Idrissi K., Lmai F. *Comprehensive dataset for fault detection and diagnosis in inverter-driven permanent magnet synchronous motor systems.* Data in Brief 58 (2025) 111286. <https://doi.org/10.1016/j.dib.2025.111286> · Data: <https://doi.org/10.5281/zenodo.14482932>

**Dependencies.** `requirements.txt` pins the exact versions behind the committed run (Python 3.12), so a re-run reproduces every number. XGBoost and LightGBM are optional: without them the script drops those two models and carries on. On macOS they need `brew install libomp`.

---

## What is in here

```
pmsm_experiment.py      the entire experiment, one file, 19 stages
reproduce.sh            setup + dataset + verification + full run
requirements.txt        exact versions of the committed run
CHANGELOG.md            what changed between versions
docs/
  RESULTS.md            every headline number, each traced to a sheet
  CONFOUND.md           the per-recording confound and the screen that detects it
  EXPERIMENT_DESIGN.md  what each of the 19 stages does and why
  rig.svg               the test rig, and where each sensor sits
results/
  pmsm_results_20261219_201337/
    results.xlsx        63 sheets, one per result table
    figures/            diagnostic figures as 300-dpi PNG and vector PDF
    paper_figures/      manuscript figures as EPS, PDF and PNG
    experiment.log      the full run log
    run_manifest.json   seeds, package versions, input file hashes
    status.json
```

A fresh run writes a new timestamped folder under the repository root and does not touch the committed one, so you can compare your result against it.

---

## Headline result

| | |
|---|---|
| Classifier | ExtraTrees |
| Features / physical sensors | 57 / 5 (Ia, Ib, T1, T2, T3) |
| Macro F1, 20 purged blocked folds | **0.9936 ± 0.0127** |
| 95% bootstrap CI | [0.9906, 0.9955] |
| Missed-fault rate | **0** |
| False-alarm rate | **0** |

**The screen.** The jitter calibrated to 16 ADC counts, the largest size the genuine thermal signal survives. All 7 searched subsets fail it and all 4 broad reference subsets pass. Subset size and confound loss correlate at Spearman **ρ = -0.791** (p = 0.0037): the more aggressively a selector prunes, the more the model leans on the recording.

**The check on the screen.** A fingerprint planted on a channel that carries no fault information is caught in every repeat at every planted size from 1 to 128 ADC counts, and nothing is flagged when nothing is planted.

Full tables, significance tests, negative results and limitations are in [`docs/RESULTS.md`](docs/RESULTS.md).

---

## Reproducibility

- **One seed.** Every stochastic component, every jitter draw included, derives its own seed deterministically from its stage, method, fold and seed via SHA-256. A re-run reproduces every number.
- **Provenance.** `run_manifest.json` records seeds, package versions and SHA-256 prefixes of all nine input recordings.
- **Integrity check.** The self-test verifies that the nine per-condition recordings reproduce the dataset's published master table byte for byte, and that no training window shares a raw sample with any test window.
- **Leakage control.** Five contiguous time blocks × four phase-shifted repeats give 20 paired folds with a one-window purged embargo. Every fold contains all nine conditions in both parts.
- **Rules fixed in advance.** The screen's jitter is chosen from a genuine signal before any candidate is scored, and the final configuration is chosen by inner fitness, never by test score.

See [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md) for the protocol in full.

---

## Citation

If you use this code or these results, please cite the manuscript (details to follow on acceptance) and the dataset above. `CITATION.cff` is provided and is rendered by GitHub's *Cite this repository* button.

## Licence

Code and documentation: MIT, see [`LICENSE`](LICENSE). The dataset is **not** included here and remains under its own licence at the Zenodo record.

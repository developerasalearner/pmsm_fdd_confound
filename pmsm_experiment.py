#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 PMSM / INVERTER FAULT DIAGNOSIS - SINGLE-FILE REPRODUCIBLE EXPERIMENT
================================================================================

 Robustness-aware metaheuristic feature selection for inverter fault diagnosis
 under a leakage-controlled, confound-screened evaluation protocol.

 v2 - adds three confound controls. Each condition in this dataset was recorded
 exactly once, sequentially, while the rig's thermal state drifted, so "which
 fault" and "which recording" are the same question and a feature that reads the
 rig's state separates all nine classes while meaning nothing. Worse, such a
 feature is maximally stable under noise, gain error and ambient shift, so a
 naive robustness objective actively rewards it. This version detects that,
 measures it, steers the search away from it, and refuses to let a confounded
 subset become the headline configuration.

 v3 - three changes.
   (0) The confound screen is calibrated and averaged. v2 judged each subset
       on ONE random draw of recording offsets, and its jitter (sigma 16) was
       fixed by hand. v3 sets the jitter to the largest value the genuine
       thermal fault signature demonstrably survives (sheet 17c2), and judges
       every subset on its mean drop over 20 independent draws (sheet 17d).
       The v2 single-draw value is kept beside every verdict.
   (1) A planted-confound control (stage 18). A fingerprint is planted on a
       channel that carries no signal, where the right answer is known, and
       the screen is scored against it: sensitivity across a sweep of planted
       magnitudes, whether a trained model exploits the plant, and whether the
       robustness-aware search chooses it and the screen then refuses it.
       Sheets 17e-17h.
   (2) The manuscript figures are built inside the run, from the run's own
       workbook, to Springer Nature artwork rules (Arial/Helvetica 8-12 pt,
       174 mm wide, EPS + PDF + 1200-dpi TIFF). Folder paper_figures/.
       `python pmsm_experiment.py figures` rebuilds them from any finished run.
   Every other stage from v2 runs unchanged, with the same seeds. Only the
   screen verdict - and so possibly the final configuration and everything
   downstream of it - can differ from v2.

 v3.0.1 - presentation only; every computed number is unchanged.
   Sheet 29 now labels what its McNemar test compares (when the final model
   is NoDeadSensors, both sides use the same features and the test compares
   tuned against default hyperparameters). Paper figure 7(b) leaves out the
   exploitation arm when the final model reads no planted-channel feature,
   because its drop is then zero by construction.

 Dataset : Bacha et al., Data in Brief 58 (2025) 111286
           "Comprehensive dataset for fault detection and diagnosis in
            inverter-driven permanent magnet synchronous motor systems"
           Zenodo 10.5281/zenodo.14482932   (use version 3.0)

--------------------------------------------------------------------------------
 QUICK START (macOS)
--------------------------------------------------------------------------------
   cd ~/Desktop
   python3 -m venv pmsm_env
   source pmsm_env/bin/activate
   pip install --upgrade pip
   pip install numpy pandas scipy scikit-learn imbalanced-learn matplotlib \
               openpyxl xlsxwriter joblib
   # optional but recommended (on macOS xgboost/lightgbm need OpenMP):
   #   brew install libomp
   #   pip install xgboost lightgbm

   python pmsm_experiment.py selftest          # ~1 min, checks everything
   python pmsm_experiment.py estimate          # runtime estimate for this machine
   python pmsm_experiment.py run --smoke       # ~5 min, proves every stage
   nohup caffeinate -i nice -n 10 python pmsm_experiment.py run --full > run.log 2>&1 &

   python pmsm_experiment.py status            # progress, any time
   tail -f run.log                             # live log

 Three sizes of the same experiment:
   --smoke   a few minutes; proves every stage, figure and sheet is produced.
             The numbers are NOT meaningful.
   --quick   a rehearsal on reduced folds and seeds.
   --full    the configuration whose numbers go in the paper.

--------------------------------------------------------------------------------
 OUTPUTS  (written to ./pmsm_results_<timestamp>/)
--------------------------------------------------------------------------------
   results.xlsx            multi-sheet workbook, one sheet per result table
                           start at 00_Key_Findings, then 04c/04d (confound
                           diagnostics), 08b/08c (physics check) and 17d
                           (confound screen)
   figures.zip             every figure as 300-dpi PNG and vector PDF
   paper_figures/          the manuscript figures: EPS, PDF, 1200-dpi TIFF, PNG,
                           plus paper_figure_manifest.csv
   status.json             machine-readable progress
   run_manifest.json       seeds, versions, file hashes - full provenance
   artifacts/              cached features, selected subsets, raw predictions
================================================================================
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import threading
import time
import traceback
import warnings
import zipfile
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

# ==============================================================================
# SECTION 0 - CONFIGURATION
# ==============================================================================

GLOBAL_SEED = 42

# ---- canonical class order and human-readable meanings -----------------------
CLASSES = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]

CLASS_INFO = {
    "F0": ("healthy",        "no fault",          "Normal operating condition"),
    "F1": ("open-circuit",   "S3 / HB2 high",     "High-side switch stuck OFF"),
    "F2": ("open-circuit",   "S6 / HB3 low",      "Low-side switch stuck OFF"),
    "F3": ("short-circuit",  "S2 / HB1 low",      "Low-side switch stuck ON"),
    "F4": ("short-circuit",  "S3 / HB2 high",     "High-side switch stuck ON"),
    "F5": ("short-circuit",  "S5 / HB3 high",     "High-side switch stuck ON"),
    "F6": ("overheating",    "HB1",               "Half-bridge 1 overheating"),
    "F7": ("overheating",    "HB1 & HB2",         "Half-bridges 1+2 overheating"),
    "F8": ("overheating",    "HB3",               "Half-bridge 3 overheating"),
}

# ---- raw-file -> class label mapping (verified against metadata/fault_definitions.csv)
RAW_FILE_TO_CLASS = [
    ("normal_operation/NORMAL_OP",        "F0"),
    ("fault_scenarios/HB2_HIGH_SIDE_OC",  "F1"),
    ("fault_scenarios/HB3_LOW_SIDE_OC",   "F2"),
    ("fault_scenarios/HB1_LOW_SIDE_SC",   "F3"),
    ("fault_scenarios/HB2_HIGH_SIDE_SC",  "F4"),
    ("fault_scenarios/HB3_HIGH_SIDE_SC",  "F5"),
    ("fault_scenarios/HB1_OVER_TEMP",     "F6"),
    ("fault_scenarios/HB1&2_OVER_TEMP",   "F7"),
    ("fault_scenarios/HB3_OVER_TEMP",     "F8"),
]

SENSORS      = ["Ia", "Ib", "VDC", "IDC", "T1", "T2", "T3", "VD"]
CUR_SENSORS  = ["Ia", "Ib"]
TEMP_SENSORS = ["T1", "T2", "T3"]
DEAD_SENSORS = ["VDC", "IDC", "VD"]      # shown to be uninformative; kept as a control

NOMINAL_FS   = 10.0                      # Hz, as claimed by the data paper
ADC_MAX      = 1023.0
ACS712_A_PER_COUNT = 5.0 / 1023.0 / 0.100

# ---- windowing ---------------------------------------------------------------
WINDOW_SECONDS = [1.0, 2.0, 3.0, 5.0]    # latency curve; 7-10 s probed and rejected (Stage 1b)
WINDOW_PROBE   = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]
PRIMARY_WINDOW_S = 5.0
STRIDE_SECONDS = 1.0                     # one decision per second, at every window length

# ---- evaluation protocol -----------------------------------------------------
N_SPLITS   = 5                           # contiguous time blocks per run
N_REPEATS  = 4                           # phase-shifted repeats -> 20 measurements
EMBARGO_FRACTION_OF_WINDOW = 1.0         # purge >= 1 window width either side

# ---- metaheuristic search ----------------------------------------------------
POP_SIZE        = 20
N_ITERATIONS    = 30
FS_BUDGET       = POP_SIZE * N_ITERATIONS + POP_SIZE   # 620 unique evaluations, matched
FS_SEEDS_FULL   = 8      # 8 seeds x 5 folds = 40 paired runs per method
FS_SEEDS_QUICK  = 3

FITNESS_W_MACRO   = 0.40     # w1 - overall macro F1
FITNESS_W_MINCLS  = 0.30     # w2 - worst per-class F1
FITNESS_W_ROBUST  = 0.30     # w3 - mean macro F1 under perturbation
FITNESS_LAMBDA    = 0.02     # feature-count penalty  (as in both prior papers)
FITNESS_MU        = 0.01     # physical-sensor-count penalty
FSH_DELTA         = 0.02     # Feature Set Hybridization near-optimal band

# A candidate subset may lose at most this much macro F1 when each recording's
# DC offset is scrambled. More than this and it is reading which recording the
# window came from rather than which fault is present, and it is barred from
# becoming the final configuration however high its fitness.
CONFOUND_DROP_LIMIT = 0.15

# Weight settings for the objective-sensitivity analysis. Showing that the
# selected subset moves when w3 moves is the evidence that the robustness term
# is doing the work, rather than being decoration.
FITNESS_WEIGHT_VARIANTS = {
    "accuracy_only":    dict(w_macro=0.70, w_mincls=0.30, w_robust=0.00),
    "balanced":         dict(w_macro=0.40, w_mincls=0.30, w_robust=0.30),
    "robustness_heavy": dict(w_macro=0.25, w_mincls=0.15, w_robust=0.60),
}

# ---- perturbations: STRICTLY PARTITIONED ------------------------------------
# The search optimises against SEARCH_PERTURBATIONS. Reported robustness uses
# HELDOUT_PERTURBATIONS, which the search never sees. Reporting robustness on
# the same perturbations the search optimised would be circular, and is the
# first thing a referee would look for.
#
# These four were chosen by a severity probe because they pull in genuinely
# competing directions, so the objective has a real gradient instead of a flat
# saturated plateau:
#   ambient_+10  rewards RELATIVE temperature, punishes absolute temperature
#   noise_0.40   rewards window-averaged features over instantaneous ones
#   drop_Ib      punishes subsets that lean on a single current sensor
#   recording_offset_T  punishes subsets that encode the rig's thermal state at
#                       the moment of recording rather than the fault itself
#
# That last one is the decisive term. Each condition in this dataset was
# recorded exactly once, so "which fault" and "which recording" are the same
# question, and a feature that reads the rig's thermal offset separates all
# nine classes perfectly while meaning nothing. Worse, such a feature is
# MAXIMALLY stable under noise, gain error and ambient shift, so a naive
# robustness term actively rewards it. Scrambling the per-recording offset is
# what tells the two apart.
FITNESS_ROBUST_SET = ["noise_0.40", "ambient_+10", "drop_Ib", "recording_offset_T"]

# ---- hyperparameter search ---------------------------------------------------
HP_BUDGET_FULL  = 240
HP_BUDGET_QUICK = 40
HP_BUDGET_SMOKE = 24

# ---- statistics --------------------------------------------------------------
ALPHA = 0.05
N_BOOTSTRAP_FULL  = 5000
N_BOOTSTRAP_QUICK = 400

# ---- figures -----------------------------------------------------------------
FIG_DPI = 300
FIG_FORMATS = ["png", "pdf"]

PALETTE = ["#3B6FB6", "#D9822B", "#2E8B57", "#B5485D", "#7E5BB0",
           "#8C6D4F", "#C94F7C", "#6E7B8B", "#B8A033"]
GROUP_COLORS = {"healthy": "#2E8B57", "open-circuit": "#D9822B",
                "short-circuit": "#B5485D", "overheating": "#7E5BB0"}


# ==============================================================================
# SECTION 1 - RUNTIME UTILITIES: logging, status, seeding, provenance
# ==============================================================================

class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


class Journal:
    """Console + file logger with a machine-readable status side-channel."""

    def __init__(self, outdir: Path, total_stages: int):
        self.outdir = outdir
        self.logfile = outdir / "experiment.log"
        self.statusfile = outdir / "status.json"
        self.total_stages = total_stages
        self.t0 = time.time()
        self.stage_times: Dict[str, float] = {}
        self.current_stage = "init"
        self.stage_index = 0
        self.notes: List[str] = []
        self._stage_t0 = time.time()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._write_status("starting")
        # A heartbeat keeps status.json live during long stages, so
        # `pmsm_experiment.py status` always shows real elapsed time rather
        # than freezing at the last stage boundary.
        self._beat = threading.Thread(target=self._heartbeat, daemon=True)
        self._beat.start()

    def _heartbeat(self, period: float = 15.0) -> None:
        while not self._stop.wait(period):
            try:
                self._write_status("running")
            except Exception:                                  # noqa: BLE001
                pass

    # -- logging ---------------------------------------------------------------
    def log(self, msg: str, level: str = "INFO") -> None:
        el = time.time() - self.t0
        line = f"[{el/60:7.2f}m] [{level:5s}] {msg}"
        with self._lock if hasattr(self, "_lock") else _NullCtx():
            print(line, flush=True)
            with open(self.logfile, "a") as fh:
                fh.write(line + "\n")

    def warn(self, msg: str) -> None:
        self.log(msg, "WARN")
        self.notes.append(msg)

    def error(self, msg: str) -> None:
        self.log(msg, "ERROR")
        self.notes.append("ERROR: " + msg)

    def rule(self, title: str) -> None:
        self.log("=" * 78)
        self.log(title)
        self.log("=" * 78)

    # -- stage bookkeeping -----------------------------------------------------
    def stage(self, index: int, name: str) -> None:
        if self.current_stage != "init":
            self.stage_times[self.current_stage] = time.time() - self._stage_t0
        self.stage_index = index
        self.current_stage = name
        self._stage_t0 = time.time()
        self.rule(f"STAGE {index}/{self.total_stages} - {name}")
        self._write_status("running")

    def progress(self, done: int, total: int, label: str = "") -> None:
        pct = 100.0 * done / max(1, total)
        self.log(f"  .. {label} {done}/{total} ({pct:.0f}%)")
        self._write_status("running", extra={"substep": label,
                                             "substep_done": done,
                                             "substep_total": total})

    def finish(self, state: str = "completed") -> None:
        self.stage_times[self.current_stage] = time.time() - self._stage_t0
        self._stop.set()
        self._write_status(state)

    def _write_status(self, state: str, extra: Optional[dict] = None) -> None:
        payload = {
            "state": state,
            "stage_index": self.stage_index,
            "total_stages": self.total_stages,
            "current_stage": self.current_stage,
            "elapsed_minutes": round((time.time() - self.t0) / 60.0, 2),
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pid": os.getpid(),
            "completed_stages": {k: round(v, 1) for k, v in self.stage_times.items()},
            "warnings": self.notes[-20:],
        }
        if extra:
            payload.update(extra)
        tmp = self.statusfile.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2)
        tmp.replace(self.statusfile)


def derive_seed(*parts: Any) -> int:
    """Deterministic 32-bit seed from any components. Reproducible across runs."""
    h = hashlib.sha256(("|".join(str(p) for p in parts)).encode()).hexdigest()
    return int(h[:8], 16)


def set_global_determinism(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def sha256_file(path: Path, limit_mb: int = 64) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        read = 0
        while True:
            chunk = fh.read(1 << 20)
            if not chunk or read > limit_mb * (1 << 20):
                break
            h.update(chunk)
            read += len(chunk)
    return h.hexdigest()[:32]


def capability_report() -> Dict[str, Any]:
    """Which optional libraries are present. The experiment adapts to this."""
    caps: Dict[str, Any] = {}
    for mod in ["numpy", "pandas", "scipy", "sklearn", "imblearn",
                "xgboost", "lightgbm", "matplotlib", "openpyxl",
                "xlsxwriter", "joblib"]:
        try:
            m = __import__(mod)
            caps[mod] = getattr(m, "__version__", "present")
        except Exception as exc:                                  # noqa: BLE001
            caps[mod] = f"MISSING ({type(exc).__name__})"
    caps["python"] = sys.version.split()[0]
    caps["platform"] = f"{platform.system()} {platform.release()} {platform.machine()}"
    caps["cpu_count"] = os.cpu_count()
    return caps


HAS_XGB = False
HAS_LGBM = False
HAS_IMB = False
try:
    import xgboost as _xgb      # noqa: F401
    HAS_XGB = True
except Exception:               # noqa: BLE001
    pass
try:
    import lightgbm as _lgbm    # noqa: F401
    HAS_LGBM = True
except Exception:               # noqa: BLE001
    pass
try:
    import imblearn as _imb     # noqa: F401
    HAS_IMB = True
except Exception:               # noqa: BLE001
    pass


# ==============================================================================
# SECTION 2 - DATA ACQUISITION: locate, extract, parse, verify
# ==============================================================================

SERIAL_LINE = re.compile(r"^\s*(\d{1,2}:\d{2}:\d{2}\.\d+)\s*->\s*(.*)$")


@dataclass
class RawRun:
    """One continuous acquisition for one operating condition."""
    label: str
    source_file: str
    data: np.ndarray          # (n, 8) int ADC counts, column order == SENSORS
    clock: List[str]          # serial-monitor wall-clock stamps
    n: int = 0
    wall_seconds: float = 0.0
    effective_fs: float = 0.0

    def __post_init__(self) -> None:
        self.n = int(self.data.shape[0])
        if len(self.clock) >= 2:
            self.wall_seconds = _clock_seconds(self.clock[-1]) - _clock_seconds(self.clock[0])
            if self.wall_seconds > 0:
                self.effective_fs = self.n / self.wall_seconds


def _clock_seconds(stamp: str) -> float:
    hh, mm, rest = stamp.split(":")
    return int(hh) * 3600 + int(mm) * 60 + float(rest)


def locate_dataset(explicit: Optional[str], journal: Journal) -> Path:
    """
    Find the dataset. Priority:
      1. --data argument (zip or directory)
      2. any *.zip beside this script that looks like the PMSM dataset
      3. any directory beside this script containing raw_data/
    Returns a directory containing the dataset root.
    """
    here = Path(__file__).resolve().parent
    workdir = here / "pmsm_dataset_extracted"

    candidates: List[Path] = []
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"--data path does not exist: {p}")
        candidates = [p]
    else:
        zips = sorted(here.glob("*.zip"))
        pref = [z for z in zips if "pmsm" in z.name.lower() or "inverter" in z.name.lower()]
        candidates = (pref or zips)
        for d in sorted(here.iterdir()):
            if d.is_dir() and (d / "raw_data").exists():
                candidates.append(d)

    if not candidates:
        raise FileNotFoundError(
            "No dataset found. Put the Zenodo zip (PMSM-inverter-fault-diagnosis-3.0.zip) "
            f"in the same folder as this script ({here}), or pass --data /path/to/zip"
        )

    # Prefer a v3.x archive when several are present: it is the version the
    # Data in Brief paper documents, and it ships metadata/ that v1 lacks.
    def version_key(p: Path) -> tuple:
        m = re.search(r"(\d+)\.(\d+)", p.name)
        major, minor = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        return (major, minor)

    candidates.sort(key=version_key, reverse=True)

    for cand in candidates:
        try:
            root = _materialise(cand, workdir, journal)
            if root is not None:
                journal.log(f"dataset root: {root}")
                return root
        except Exception as exc:                                   # noqa: BLE001
            journal.warn(f"could not use {cand.name}: {exc}")

    raise FileNotFoundError(
        "Found archive(s)/folder(s) but none contained the expected "
        "raw_data/{normal_operation,fault_scenarios} layout."
    )


def _materialise(cand: Path, workdir: Path, journal: Journal) -> Optional[Path]:
    if cand.is_dir():
        base = cand
    else:
        if workdir.exists():
            shutil.rmtree(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        journal.log(f"extracting {cand.name} ...")
        with zipfile.ZipFile(cand) as zf:
            for member in zf.namelist():
                # defensive: reject absolute paths and traversal
                tgt = (workdir / member).resolve()
                if not str(tgt).startswith(str(workdir.resolve())):
                    raise ValueError(f"unsafe archive member: {member}")
            zf.extractall(workdir)
        base = workdir

    for probe in [base] + [p for p in sorted(base.rglob("raw_data")) if p.is_dir()]:
        root = probe.parent if probe.name == "raw_data" else probe
        if (root / "raw_data" / "fault_scenarios").is_dir() and \
           (root / "raw_data" / "normal_operation").is_dir():
            if "__MACOSX" in str(root):
                continue
            return root
    return None


def parse_runs(root: Path, journal: Journal) -> List[RawRun]:
    """Parse the nine per-condition recordings individually.

    Reading the per-scenario files (rather than the concatenated master file)
    guarantees that no feature window can ever straddle two operating
    conditions, which would otherwise produce rows that are two classes at once.
    """
    runs: List[RawRun] = []
    rawdir = root / "raw_data"

    for stem, label in RAW_FILE_TO_CLASS:
        found: Optional[Path] = None
        for ext in (".csv", ".txt", ".CSV", ".TXT"):
            p = rawdir / (stem + ext)
            if p.exists():
                found = p
                break
        if found is None:
            # tolerate whitespace/underscore variants in the published filenames
            folder, name = stem.split("/")
            pat = name.replace("_", "[ _]").replace("&", "[&]")
            matches = [m for m in (rawdir / folder).glob("*")
                       if re.fullmatch(pat + r"\.(csv|txt)", m.name, re.IGNORECASE)]
            if matches:
                found = matches[0]
        if found is None:
            raise FileNotFoundError(f"missing recording for {label}: {stem}.(csv|txt)")

        vals: List[List[int]] = []
        clk: List[str] = []
        with open(found, "r", errors="replace") as fh:
            for line in fh:
                m = SERIAL_LINE.match(line)
                if not m:
                    continue
                toks = m.group(2).split()
                if len(toks) != len(SENSORS):
                    continue
                try:
                    row = [int(float(t)) for t in toks]
                except ValueError:
                    continue
                vals.append(row)
                clk.append(m.group(1))

        if len(vals) < 50:
            raise ValueError(f"{found.name}: only {len(vals)} usable rows parsed")

        runs.append(RawRun(label=label, source_file=found.name,
                           data=np.asarray(vals, dtype=np.int32), clock=clk))
        journal.log(f"  {label}  {found.name:26s} n={len(vals):5d}  "
                    f"wall={runs[-1].wall_seconds:6.1f}s  "
                    f"fs={runs[-1].effective_fs:5.2f} Hz")

    return runs


def verify_against_master(runs: List[RawRun], root: Path, journal: Journal) -> Dict[str, Any]:
    """Integrity check: concatenating our parsed runs must reproduce the
    published master table exactly. Guards against a silent parsing error."""
    master: Optional[Path] = None
    for name in ["dataset_CSV.csv", "dataset CSV.csv", "dataset_csv.csv"]:
        p = root / "raw_data" / name
        if p.exists():
            master = p
            break
    out: Dict[str, Any] = {"master_file": master.name if master else "not found"}
    if master is None:
        journal.warn("master raw CSV not found - skipping reconstruction check")
        out["reconstruction_exact"] = "skipped"
        return out

    ref = pd.read_csv(master)
    ours = pd.DataFrame(np.vstack([r.data for r in runs]), columns=SENSORS)
    ours["FDD"] = np.concatenate([[r.label] * r.n for r in runs])

    same_shape = (len(ref) == len(ours))
    exact = False
    if same_shape:
        exact = bool(
            (ours[SENSORS].to_numpy() == ref[SENSORS].to_numpy()).all()
            and (ours["FDD"].to_numpy() == ref["FDD"].to_numpy()).all()
        )
    out.update({"master_rows": int(len(ref)), "parsed_rows": int(len(ours)),
                "reconstruction_exact": bool(exact)})
    if exact:
        journal.log(f"  integrity OK: parsed runs reproduce {master.name} exactly "
                    f"({len(ours)} rows)")
    else:
        journal.warn(f"reconstruction mismatch vs {master.name} "
                     f"(ref={len(ref)} rows, parsed={len(ours)} rows) - "
                     "continuing with the per-scenario files, which are authoritative")
    return out


# ------------------------------------------------------------------------------
# Thermistor calibration
# ------------------------------------------------------------------------------

def fit_thermistor_calibration(root: Path, journal: Journal) -> Dict[str, Any]:
    """
    Refit Steinhart-Hart coefficients from the dataset's own calibration logs.

    The coefficients hard-coded in the published conversion script place the
    idle half-bridges near 11 C, which is below the 25 C ambient the data paper
    itself states. We refit from thermistor_calib_data/ and report both, so the
    reported temperatures are physically coherent. Note that classification
    never depends on this: every conversion is strictly monotone in the ADC
    count, and we train on ADC counts throughout. The calibration is used for
    reporting in degrees Celsius and for expressing the ambient-shift
    perturbation in physical units.
    """
    paper = dict(A=1.2666e-3, B=2.3661e-4, C=9.6094e-8)
    out: Dict[str, Any] = {"paper_coefficients": paper}

    cdir = root / "raw_data" / "thermistor_calib_data"
    pts: List[Tuple[float, float]] = []     # (adc, reference_celsius)
    if cdir.is_dir():
        for f in sorted(cdir.glob("SETP*")):
            with open(f, "r", errors="replace") as fh:
                for line in fh:
                    m = SERIAL_LINE.match(line)
                    if not m:
                        continue
                    t = m.group(2).split()
                    if len(t) < 4:
                        continue
                    try:
                        ref_c, adc = float(t[2]), float(t[3])
                    except ValueError:
                        continue
                    if 50 < adc < 1000 and 0 < ref_c < 120:
                        pts.append((adc, ref_c))

    out["n_calibration_points"] = len(pts)
    if len(pts) < 100:
        journal.warn("insufficient calibration points - using published coefficients")
        out.update(fitted_coefficients=paper, source="paper", mae_celsius=None)
        return out

    arr = np.asarray(pts)
    adc, ref_c = arr[:, 0], arr[:, 1]
    res = 10000.0 / ((ADC_MAX / adc) - 1.0)
    x = np.log(res)
    design = np.column_stack([np.ones_like(x), x, x ** 3])
    coef, *_ = np.linalg.lstsq(design, 1.0 / (ref_c + 273.15), rcond=None)
    pred = 1.0 / (design @ coef) - 273.15
    mae = float(np.abs(pred - ref_c).mean())

    fitted = dict(A=float(coef[0]), B=float(coef[1]), C=float(coef[2]))
    out.update(fitted_coefficients=fitted, source="refitted",
               mae_celsius=round(mae, 2),
               adc_range=[float(adc.min()), float(adc.max())],
               ref_c_range=[float(ref_c.min()), float(ref_c.max())])
    journal.log(f"  thermistor refit on {len(pts)} points: "
                f"A={coef[0]:.4e} B={coef[1]:.4e} C={coef[2]:.4e} (MAE {mae:.2f} C)")
    return out


def adc_to_celsius(adc: np.ndarray, coef: Dict[str, float]) -> np.ndarray:
    adc = np.clip(np.asarray(adc, dtype=float), 1.0, ADC_MAX - 1.0)
    res = 10000.0 / ((ADC_MAX / adc) - 1.0)
    x = np.log(res)
    denom = coef["A"] + coef["B"] * x + coef["C"] * x ** 3
    with np.errstate(divide="ignore", invalid="ignore"):
        kelvin = 1.0 / denom
    return kelvin - 273.15


def celsius_shift_to_adc_delta(delta_c: float, coef: Dict[str, float],
                               reference_adc: float = 480.0) -> float:
    """Convert a desired ambient temperature shift into an ADC-count offset,
    linearised about a typical operating point. NTC counts fall as temperature
    rises, so a positive delta_c yields a negative count offset."""
    base_c = float(adc_to_celsius(np.array([reference_adc]), coef)[0])
    lo, hi = 20.0, ADC_MAX - 20.0
    target = base_c + delta_c
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        c = float(adc_to_celsius(np.array([mid]), coef)[0])
        if c > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) - reference_adc


# ==============================================================================
# SECTION 3 - FEATURE CONSTRUCTION
# ==============================================================================

@dataclass(frozen=True)
class FeatureSpec:
    name: str
    block: str                    # cur_stat | abs_temp | dead | rel_temp | cur_pair
    sensors: Tuple[str, ...]      # physical sensors this feature requires
    description: str = ""


STAT_NAMES = ["mean", "std", "min", "max", "range", "slope", "iqr", "mad"]

BLOCK_OF_SENSOR = {
    "Ia": "cur_stat", "Ib": "cur_stat",
    "T1": "abs_temp", "T2": "abs_temp", "T3": "abs_temp",
    "VDC": "dead", "IDC": "dead", "VD": "dead",
}

REL_TEMP_FEATURES = [
    ("dT1", "HB1 window-mean temperature minus the 3-bridge mean"),
    ("dT2", "HB2 window-mean temperature minus the 3-bridge mean"),
    ("dT3", "HB3 window-mean temperature minus the 3-bridge mean"),
    ("T_spread", "max minus min of the three bridge means"),
    ("T_std", "standard deviation across the three bridge means"),
    ("T_hottest", "index of the hottest bridge (NTC: lowest ADC)"),
    ("T_coolest", "index of the coolest bridge"),
    ("sT1", "slope of HB1 after removing the instantaneous 3-bridge mean"),
    ("sT2", "slope of HB2 after removing the instantaneous 3-bridge mean"),
    ("sT3", "slope of HB3 after removing the instantaneous 3-bridge mean"),
]

CUR_PAIR_FEATURES = [
    ("IaIb_meandiff", "absolute difference of the two phase-current means"),
    ("IaIb_stdratio", "ratio of phase-current standard deviations"),
    ("IaIb_corr", "within-window correlation of the two phase currents"),
    ("Ia_offset", "Ia mean minus ADC mid-scale (DC offset)"),
    ("Ib_offset", "Ib mean minus ADC mid-scale (DC offset)"),
    ("IaIb_rmsratio", "ratio of phase-current RMS about mid-scale"),
    ("IaIb_rmsdiff", "absolute difference of phase-current RMS about mid-scale"),
]


def build_feature_specs() -> List[FeatureSpec]:
    specs: List[FeatureSpec] = []
    for s in SENSORS:
        for st in STAT_NAMES:
            specs.append(FeatureSpec(f"{s}_{st}", BLOCK_OF_SENSOR[s], (s,),
                                     f"{st} of {s} over the window"))
    for nm, desc in REL_TEMP_FEATURES:
        specs.append(FeatureSpec(nm, "rel_temp", tuple(TEMP_SENSORS), desc))
    for nm, desc in CUR_PAIR_FEATURES:
        specs.append(FeatureSpec(nm, "cur_pair", tuple(CUR_SENSORS), desc))
    return specs


FEATURE_SPECS = build_feature_specs()
FEATURE_NAMES = [f.name for f in FEATURE_SPECS]
N_FEATURES_TOTAL = len(FEATURE_SPECS)

# Named feature pools used by the ablations.
BLOCK_POOLS = {
    "all_blocks":   ["cur_stat", "abs_temp", "dead", "rel_temp", "cur_pair"],
    "no_dead":      ["cur_stat", "abs_temp", "rel_temp", "cur_pair"],
    "absolute_T":   ["cur_stat", "abs_temp", "cur_pair"],
    "relative_T":   ["cur_stat", "rel_temp", "cur_pair"],
    "both_T":       ["cur_stat", "abs_temp", "rel_temp", "cur_pair"],
}


def pool_indices(blocks: Sequence[str]) -> np.ndarray:
    keep = set(blocks)
    return np.array([i for i, f in enumerate(FEATURE_SPECS) if f.block in keep], dtype=int)


def sensors_required(mask_idx: Sequence[int]) -> List[str]:
    need: set = set()
    for i in mask_idx:
        need.update(FEATURE_SPECS[i].sensors)
    return sorted(need, key=SENSORS.index)


@dataclass
class WindowedData:
    X: np.ndarray             # (n_windows, N_FEATURES_TOTAL)
    y: np.ndarray             # (n_windows,) class labels as strings
    run_id: np.ndarray        # (n_windows,) which recording
    pos: np.ndarray           # (n_windows,) fractional position within its recording [0,1]
    start: np.ndarray         # (n_windows,) first raw sample index within its recording
    window_samples: int
    window_seconds: float
    stride_samples: int


def _sliding(a: np.ndarray, w: int, stride: int) -> np.ndarray:
    """(n,) -> (n_windows, w) non-copying view, then strided selection."""
    if a.shape[0] < w:
        return np.empty((0, w), dtype=a.dtype)
    sw = np.lib.stride_tricks.sliding_window_view(a, w)
    return sw[::stride]


def featurise(runs: List[RawRun], window_seconds: float, fs: float,
              stride_seconds: float = STRIDE_SECONDS) -> WindowedData:
    """
    Turn continuous recordings into one row per time window.

    A single reading is a near-useless snapshot: the motor's electrical
    frequency (~9.55 Hz) sits above the Nyquist limit of the ~9.79 Hz sampler,
    so the recorded phase current is an aliased slow beat and any individual
    sample catches it at an arbitrary phase. Window statistics recover the
    quantity that actually distinguishes the faults - the size of the current
    swing - and the same windowing gives temperature trends somewhere to live.
    """
    W = max(4, int(round(window_seconds * fs)))
    stride = max(1, int(round(stride_seconds * fs)))

    Xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    rid: List[np.ndarray] = []
    pos: List[np.ndarray] = []
    sta: List[np.ndarray] = []

    t = np.arange(W, dtype=float)
    t_centred = t - t.mean()
    t_ss = float((t_centred ** 2).sum())

    for r_index, run in enumerate(runs):
        if run.n < W:
            continue
        cols = {s: run.data[:, i].astype(float) for i, s in enumerate(SENSORS)}
        win = {s: _sliding(cols[s], W, stride) for s in SENSORS}
        n_win = win[SENSORS[0]].shape[0]
        if n_win == 0:
            continue

        feats: List[np.ndarray] = []

        # ---- per-sensor window statistics (order must match FEATURE_SPECS) ---
        stat_cache: Dict[str, Dict[str, np.ndarray]] = {}
        for s in SENSORS:
            v = win[s]
            m = v.mean(axis=1)
            sd = v.std(axis=1)
            vmin = v.min(axis=1)
            vmax = v.max(axis=1)
            slope = ((v - m[:, None]) * t_centred[None, :]).sum(axis=1) / t_ss
            q75, q25 = np.percentile(v, [75, 25], axis=1)
            med = np.median(v, axis=1)
            mad = np.median(np.abs(v - med[:, None]), axis=1)
            stat_cache[s] = dict(mean=m, std=sd, min=vmin, max=vmax,
                                 range=vmax - vmin, slope=slope,
                                 iqr=q75 - q25, mad=mad)
            for st in STAT_NAMES:
                feats.append(stat_cache[s][st])

        # ---- relative-temperature block -------------------------------------
        # Deliberately ambient-invariant: it encodes *which* bridge is hotter
        # than its neighbours, not how hot the room is. Subtracting the
        # three-bridge mean cancels any common-mode thermal offset.
        tm = np.column_stack([stat_cache[s]["mean"] for s in TEMP_SENSORS])   # (n,3)
        tbar = tm.mean(axis=1)
        for j in range(3):
            feats.append(tm[:, j] - tbar)
        feats.append(tm.max(axis=1) - tm.min(axis=1))
        feats.append(tm.std(axis=1))
        feats.append(np.argmin(tm, axis=1).astype(float))   # NTC: hottest == lowest ADC
        feats.append(np.argmax(tm, axis=1).astype(float))
        tstack = np.stack([win[s] for s in TEMP_SENSORS], axis=0)            # (3,n,W)
        common = tstack.mean(axis=0)                                          # (n,W)
        for j in range(3):
            d = tstack[j] - common
            dm = d.mean(axis=1)
            feats.append(((d - dm[:, None]) * t_centred[None, :]).sum(axis=1) / t_ss)

        # ---- current-pair block ---------------------------------------------
        ia, ib = win["Ia"], win["Ib"]
        ia_m, ib_m = stat_cache["Ia"]["mean"], stat_cache["Ib"]["mean"]
        ia_s, ib_s = stat_cache["Ia"]["std"], stat_cache["Ib"]["std"]
        mid = (ADC_MAX + 1.0) / 2.0
        ia_rms = np.sqrt(((ia - mid) ** 2).mean(axis=1))
        ib_rms = np.sqrt(((ib - mid) ** 2).mean(axis=1))
        cov = ((ia - ia_m[:, None]) * (ib - ib_m[:, None])).mean(axis=1)
        corr = cov / np.maximum(ia_s * ib_s, 1e-9)
        feats.append(np.abs(ia_m - ib_m))
        feats.append(ia_s / np.maximum(ib_s, 1e-9))
        feats.append(np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0))
        feats.append(ia_m - mid)
        feats.append(ib_m - mid)
        feats.append(ia_rms / np.maximum(ib_rms, 1e-9))
        feats.append(np.abs(ia_rms - ib_rms))

        Xr = np.column_stack(feats)
        starts = np.arange(n_win) * stride
        denom = max(1, run.n - W)
        Xs.append(Xr)
        ys.append(np.full(n_win, run.label, dtype=object))
        rid.append(np.full(n_win, r_index, dtype=int))
        pos.append(starts / denom)
        sta.append(starts)

    X = np.vstack(Xs).astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return WindowedData(
        X=X,
        y=np.concatenate(ys).astype(str),
        run_id=np.concatenate(rid),
        pos=np.concatenate(pos),
        start=np.concatenate(sta),
        window_samples=W, window_seconds=window_seconds, stride_samples=stride,
    )


# ==============================================================================
# SECTION 4 - PERTURBATION ENGINE  (applied to the RAW signal, not to features)
# ==============================================================================
#
# Perturbations are injected into the raw ADC stream and the features are then
# recomputed from scratch. Perturbing the feature matrix directly would be
# cheaper but physically meaningless: a gain error on a current sensor does not
# translate into independent noise on 'Ia_mean' and 'Ia_std'.

PERTURBATIONS = [
    "clean",
    "recording_offset_T", "recording_offset_T_strong", "recording_offset_I",
    "ambient_+3", "ambient_+5", "ambient_+10", "ambient_-5",
    "gain_+2", "gain_+5", "gain_-5",
    "noise_0.05", "noise_0.10", "noise_0.20", "noise_0.40",
    "drop_Ia", "drop_Ib", "drop_T1", "drop_T2", "drop_T3",
    "quant_8bit",
    "downsample_2", "downsample_5",
]

HELDOUT_PERTURBATIONS = [p for p in PERTURBATIONS
                         if p == "clean" or p not in FITNESS_ROBUST_SET]

# Independent, recording-specific DC offsets per channel, in ADC counts.
# These exist to break a per-recording fingerprint: because each condition in
# this dataset was recorded exactly once, any feature that encodes the rig's
# thermal state at that moment separates the classes perfectly while carrying
# no fault information at all. A genuine fault signature survives an offset
# jitter; a fingerprint does not.
RECORDING_OFFSET_SIGMA = {
    "recording_offset_T":        (TEMP_SENSORS, 8.0),
    "recording_offset_T_strong": (TEMP_SENSORS, 16.0),
    "recording_offset_I":        (CUR_SENSORS, 6.0),
}

PERTURBATION_DESCRIPTION = {
    "clean":        "unmodified test data",
    "recording_offset_T":        "independent per-recording DC offset on each thermistor (sigma 8 counts)",
    "recording_offset_T_strong": "the same, at twice the magnitude (sigma 16 counts)",
    "recording_offset_I":        "independent per-recording DC offset on each current channel (sigma 6 counts)",
    "ambient_+3":   "ambient temperature 3 C higher at test time",
    "ambient_+5":   "ambient temperature 5 C higher at test time",
    "ambient_+10":  "ambient temperature 10 C higher at test time",
    "ambient_-5":   "ambient temperature 5 C lower at test time",
    "gain_+2":      "both current sensors read 2% high (calibration drift)",
    "gain_+5":      "both current sensors read 5% high",
    "gain_-5":      "both current sensors read 5% low",
    "noise_0.05":   "additive noise at 5% of each sensor's in-run variability",
    "noise_0.10":   "additive noise at 10%",
    "noise_0.20":   "additive noise at 20%",
    "noise_0.40":   "additive noise at 40%",
    "drop_Ia":      "Ia sensor fails to a constant (loose wire)",
    "drop_Ib":      "Ib sensor fails to a constant",
    "drop_T1":      "T1 thermistor fails to a constant",
    "drop_T2":      "T2 thermistor fails to a constant",
    "drop_T3":      "T3 thermistor fails to a constant",
    "quant_8bit":   "cheaper 8-bit ADC instead of 10-bit",
    "downsample_2": "half the sampling rate (~4.9 Hz)",
    "downsample_5": "one fifth of the sampling rate (~2.0 Hz)",
}


def sensor_noise_scale(runs: List[RawRun]) -> Dict[str, float]:
    """Per-sensor within-recording variability, in ADC counts.
    Used as the unit for the additive-noise perturbation so that '10% noise'
    means the same relative thing for a busy current channel and a quiet one."""
    out: Dict[str, float] = {}
    for i, s in enumerate(SENSORS):
        stds = [float(r.data[:, i].std()) for r in runs if r.n > 10]
        out[s] = float(np.median(stds)) if stds else 1.0
        out[s] = max(out[s], 0.5)
    return out


def apply_perturbation(runs: List[RawRun], name: str, calib: Dict[str, float],
                       noise_scale: Dict[str, float], seed: int) -> Tuple[List[RawRun], int]:
    """Return (perturbed_runs, fs_divisor). Never mutates the input."""
    if name == "clean":
        return runs, 1

    rng = np.random.default_rng(seed)
    idx = {s: i for i, s in enumerate(SENSORS)}
    out: List[RawRun] = []
    fs_div = 1

    for run in runs:
        d = run.data.astype(float).copy()
        clk = run.clock

        if name.startswith("ambient_"):
            delta_c = float(name.split("_")[1])
            d_adc = celsius_shift_to_adc_delta(delta_c, calib)
            for s in TEMP_SENSORS:
                d[:, idx[s]] += d_adc

        elif name.startswith("gain_"):
            pct = float(name.split("_")[1])
            mid = (ADC_MAX + 1.0) / 2.0
            for s in CUR_SENSORS:
                d[:, idx[s]] = mid + (d[:, idx[s]] - mid) * (1.0 + pct / 100.0)

        elif name.startswith("noise_"):
            frac = float(name.split("_")[1])
            for s in SENSORS:
                d[:, idx[s]] += rng.normal(0.0, frac * noise_scale[s], size=d.shape[0])

        elif name.startswith("drop_"):
            s = name.split("_", 1)[1]
            d[:, idx[s]] = float(np.median(d[:, idx[s]]))

        elif name.startswith("recording_offset"):
            chans, sigma = RECORDING_OFFSET_SIGMA[name]
            # one independent draw per channel PER RECORDING; applying the same
            # offset to all three thermistors would cancel in the relative
            # temperature features and test nothing.
            for s_ in chans:
                d[:, idx[s_]] += rng.normal(0.0, sigma)

        elif name == "quant_8bit":
            d = np.floor(d / 4.0) * 4.0

        elif name.startswith("downsample_"):
            k = int(name.split("_")[1])
            fs_div = k
            d = d[::k]
            clk = run.clock[::k]

        else:
            raise ValueError(f"unknown perturbation: {name}")

        d = np.clip(np.rint(d), 0.0, ADC_MAX).astype(np.int32)
        out.append(RawRun(label=run.label, source_file=run.source_file,
                          data=d, clock=list(clk)))

    return out, fs_div


def per_sample_data(runs: List[RawRun]) -> WindowedData:
    """The eight raw channels, one row per reading - i.e. the dataset exactly as
    most users consume it.

    This representation is included so the leakage ablation can speak to the
    published numbers. Papers using this dataset almost always classify
    individual readings, and that is where the optimism is largest: consecutive
    readings 0.1 s apart have lag-1 autocorrelation of 0.92-0.98, so a shuffled
    split puts a row in training and its near-twin in test. Window features
    already remove much of that duplication before the protocol does anything.
    """
    Xs, ys, rid, pos, sta = [], [], [], [], []
    for i, r in enumerate(runs):
        Xs.append(r.data.astype(float))
        ys.append(np.full(r.n, r.label, dtype=object))
        rid.append(np.full(r.n, i, dtype=int))
        pos.append(np.arange(r.n) / max(1, r.n - 1))
        sta.append(np.arange(r.n))
    return WindowedData(X=np.vstack(Xs), y=np.concatenate(ys).astype(str),
                        run_id=np.concatenate(rid), pos=np.concatenate(pos),
                        start=np.concatenate(sta), window_samples=1,
                        window_seconds=1.0 / NOMINAL_FS, stride_samples=1)


class FeatureBank:
    """Builds and caches (window_seconds, perturbation) -> WindowedData.

    Window length is held constant in *seconds* across perturbations, so a
    downsampled variant uses proportionally fewer samples per window and the
    detection latency being compared stays the same.
    """

    def __init__(self, runs: List[RawRun], fs: float, calib: Dict[str, float],
                 journal: Journal):
        self.runs = runs
        self.fs = fs
        self.calib = calib
        self.journal = journal
        self.noise_scale = sensor_noise_scale(runs)
        self._cache: Dict[Tuple[float, str], WindowedData] = {}

    def get(self, window_seconds: float, perturbation: str = "clean") -> WindowedData:
        key = (float(window_seconds), perturbation)
        if key in self._cache:
            return self._cache[key]
        pruns, fs_div = apply_perturbation(
            self.runs, perturbation, self.calib, self.noise_scale,
            seed=derive_seed("perturb", perturbation, window_seconds, GLOBAL_SEED))
        wd = featurise(pruns, window_seconds, self.fs / fs_div)
        self._cache[key] = wd
        return wd

    def aligned(self, window_seconds: float, perturbation: str) -> WindowedData:
        """Perturbed data guaranteed row-aligned with the clean version, so a
        model trained on clean folds can be tested on perturbed rows by index."""
        clean = self.get(window_seconds, "clean")
        pert = self.get(window_seconds, perturbation)
        if pert.X.shape == clean.X.shape and np.array_equal(pert.y, clean.y):
            return pert
        return pert     # downsampled variants legitimately differ in length

    def clear(self) -> None:
        self._cache.clear()


# ==============================================================================
# SECTION 5 - EVALUATION PROTOCOL
# ==============================================================================

from sklearn.base import clone
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


@dataclass
class Fold:
    """One train/test division, carrying the time boundaries that defined it so
    the same division can be reproduced on a perturbed (and possibly
    differently-sized) feature matrix."""
    train: np.ndarray
    test: np.ndarray
    rep: int
    k: int
    lo: float
    hi: float

    def __iter__(self):                     # lets callers write `for tr, te in folds`
        return iter((self.train, self.test))


def _test_flags_for(pos: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi <= 1.0:
        return (pos >= lo) & (pos < hi)
    return (pos >= lo) | (pos < hi - 1.0)


def test_indices_on(wd: WindowedData, fold: Fold) -> np.ndarray:
    """Recompute a fold's test rows in another WindowedData's index space.

    Needed for the downsampling perturbations, where the perturbed matrix has a
    different number of rows than the clean one but the same 81 columns and the
    same fractional time axis.
    """
    out: List[int] = []
    for ri in np.unique(wd.run_id):
        sel = np.where(wd.run_id == ri)[0]
        flags = _test_flags_for(wd.pos[sel], fold.lo, fold.hi)
        out.extend(sel[flags].tolist())
    return np.asarray(sorted(out), dtype=int)


def _contiguous_segments(flags: np.ndarray) -> List[Tuple[int, int]]:
    """Index ranges of consecutive True values in a boolean array."""
    segs: List[Tuple[int, int]] = []
    i = 0
    n = len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j + 1 < n and flags[j + 1]:
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs


def blocked_purged_splits(wd: WindowedData, n_splits: int = N_SPLITS,
                          n_repeats: int = N_REPEATS,
                          embargo_windows: float = EMBARGO_FRACTION_OF_WINDOW,
                          purge: bool = True,
                          min_test_classes: Optional[int] = None,
                          classes: Optional[Sequence[str]] = None) -> List[Fold]:
    """
    Leakage-controlled cross-validation.

    Each recording is cut into `n_splits` CONTIGUOUS time blocks. Fold k tests
    block k of every recording and trains on the rest. Because consecutive
    readings 0.1 s apart are near-duplicates (lag-1 autocorrelation 0.92-0.98
    within a fault recording), a conventional shuffled split would place a row
    in training and its near-twin in test. Blocks prevent that.

    Every retained fold must contain all nine conditions in both parts. Macro F1
    is averaged over the full label set, so a fold missing a class would be
    capped below 1.0 and would not be comparable with a complete fold.

    `purge` additionally drops any training window whose raw sample span comes
    within `embargo_windows` window-widths of a test segment, so overlapping
    windows cannot straddle a fold boundary.

    Repeats use a circular phase offset of r/(n_splits*n_repeats) rather than
    reshuffling. This yields genuinely different fold compositions while keeping
    every test block contiguous in time, and keeps all folds the same size
    (a wrapped block simply tests both ends of a recording). Every method under
    comparison receives the identical list of splits, which is what the paired
    statistical tests require.
    """
    # `classes` is passed explicitly rather than read from the module global so
    # that subset evaluations can run concurrently without racing each other.
    class_list = list(classes) if classes is not None else list(CLASSES)
    need = len(class_list) if min_test_classes is None else int(min_test_classes)

    W = wd.window_samples
    emb = int(round(embargo_windows * W)) if purge else 0
    n = len(wd.y)
    runs = np.unique(wd.run_id)
    splits: List[Fold] = []

    for rep in range(n_repeats):
        off = rep / float(n_splits * n_repeats)
        for k in range(n_splits):
            lo = (off + k / float(n_splits)) % 1.0
            hi = lo + 1.0 / float(n_splits)
            test_mask = np.zeros(n, dtype=bool)
            train_mask = np.zeros(n, dtype=bool)

            for ri in runs:
                sel = np.where(wd.run_id == ri)[0]
                order = sel[np.argsort(wd.start[sel])]
                p = wd.pos[order]
                st = wd.start[order]

                tm = _test_flags_for(p, lo, hi)

                if not tm.any():
                    train_mask[order] = True
                    continue

                excluded = np.zeros(len(order), dtype=bool)
                for a, b in _contiguous_segments(tm):
                    t_lo = st[a] - emb
                    t_hi = st[b] + W + emb
                    excluded |= (st + W > t_lo) & (st < t_hi)

                test_mask[order[tm]] = True
                train_mask[order[~excluded]] = True

            tr = np.where(train_mask)[0]
            te = np.where(test_mask)[0]
            if (len(tr) > 30 and len(te) > 10
                    and len(np.unique(wd.y[tr])) == len(class_list)
                    and len(np.unique(wd.y[te])) >= need):
                splits.append(Fold(train=tr, test=te, rep=rep, k=k, lo=lo, hi=hi))

    if not splits:
        raise RuntimeError("blocked_purged_splits produced no usable folds")
    return splits


def verify_no_overlap(wd: WindowedData, folds: Sequence[Fold]) -> Dict[str, Any]:
    """Assert that no training window shares a single raw sample with any test
    window of the same recording. This is the mechanical guarantee behind the
    protocol and is checked rather than assumed."""
    W = wd.window_samples
    violations = 0
    checked = 0
    for f in folds:
        for ri in np.unique(wd.run_id):
            a = f.train[wd.run_id[f.train] == ri]
            b = f.test[wd.run_id[f.test] == ri]
            if len(a) == 0 or len(b) == 0:
                continue
            sa = wd.start[a]
            sb = wd.start[b]
            checked += len(sb)
            for s0 in sb:
                if bool(((sa + W > s0) & (sa < s0 + W)).any()):
                    violations += 1
    return {"folds_checked": len(folds), "test_windows_checked": int(checked),
            "overlap_violations": int(violations),
            "clean": violations == 0}


def tier(args: argparse.Namespace) -> str:
    """Three sizes of the same experiment.

    smoke  - a few minutes; proves every stage, figure and sheet is produced
    quick  - a rehearsal on reduced folds and seeds
    full   - the configuration whose numbers go in the paper
    """
    if getattr(args, "smoke", False):
        return "smoke"
    return "full" if getattr(args, "full", False) else "quick"


def tiered(args: argparse.Namespace, smoke, quick, full):
    return {"smoke": smoke, "quick": quick, "full": full}[tier(args)]


def evaluation_folds(wd: WindowedData, args: argparse.Namespace,
                     purge: bool = True) -> List[Fold]:
    """The fold list every stage evaluates on. QUICK mode uses the first 8 of
    the 20 folds so the pipeline can be rehearsed end to end in minutes; FULL
    mode uses all of them."""
    folds = blocked_purged_splits(wd, purge=purge)
    return folds[:tiered(args, 4, 8, len(folds))]


def random_shuffled_splits(wd: WindowedData, n_splits: int = N_SPLITS,
                           n_repeats: int = N_REPEATS,
                           seed: int = GLOBAL_SEED) -> List[Fold]:
    """The conventional (and leaky) protocol, retained only as the comparison
    baseline that quantifies how much optimism it introduces."""
    splits: List[Fold] = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                              random_state=derive_seed("randomcv", seed, rep))
        for k, (tr, te) in enumerate(skf.split(wd.X, wd.y)):
            splits.append(Fold(train=tr, test=te, rep=rep, k=k, lo=-1.0, hi=-1.0))
    return splits


def inner_split(wd: WindowedData, train_idx: np.ndarray,
                frac: float = 0.75) -> Tuple[np.ndarray, np.ndarray]:
    """Blocked train/validation split *inside* a training set, for use by the
    search. The outer test fold is never touched during optimisation."""
    sub_tr: List[int] = []
    sub_va: List[int] = []
    for ri in np.unique(wd.run_id[train_idx]):
        sel = train_idx[wd.run_id[train_idx] == ri]
        order = sel[np.argsort(wd.pos[sel])]
        cut = max(1, int(len(order) * frac))
        sub_tr.extend(order[:cut].tolist())
        sub_va.extend(order[cut:].tolist())
    if len(sub_va) < 10:                       # degenerate: fall back to a tail slice
        order = train_idx[np.argsort(wd.pos[train_idx])]
        cut = max(1, int(len(order) * frac))
        return order[:cut], order[cut:]
    return np.asarray(sub_tr, dtype=int), np.asarray(sub_va, dtype=int)


# ------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    labels = CLASSES
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    present = sup > 0
    missed = float(np.mean(y_pred[y_true != "F0"] == "F0")) if (y_true != "F0").any() else 0.0
    false_alarm = float(np.mean(y_pred[y_true == "F0"] != "F0")) if (y_true == "F0").any() else 0.0
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels,
                                      average="weighted", zero_division=0)),
        "macro_precision": float(p[present].mean()) if present.any() else 0.0,
        "macro_recall": float(r[present].mean()) if present.any() else 0.0,
        "min_class_f1": float(f1[present].min()) if present.any() else 0.0,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "missed_fault_rate": missed,
        "false_alarm_rate": false_alarm,
    }
    for c, v in zip(labels, f1):
        out[f"f1_{c}"] = float(v)
    return out


PRIMARY_METRIC = "macro_f1"


# ------------------------------------------------------------------------------
# Model zoo
# ------------------------------------------------------------------------------

def _scaled(est) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("clf", est)])


def model_zoo(seed: int) -> Dict[str, Any]:
    """Classical models only - no deep learning. With ~1000 windows a network
    would memorise rather than generalise, and the dataset cannot support it."""
    z: Dict[str, Any] = {
        "DecisionTree": DecisionTreeClassifier(
            random_state=seed, class_weight="balanced"),
        "kNN": _scaled(KNeighborsClassifier(n_neighbors=5, weights="distance")),
        "SVM-RBF": _scaled(SVC(kernel="rbf", C=10.0, gamma="scale",
                               class_weight="balanced", random_state=seed,
                               probability=False)),
        "LogisticRegression": _scaled(LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=seed)),
        "GaussianNB": _scaled(GaussianNB()),
        "RandomForest": RandomForestClassifier(
            n_estimators=400, random_state=seed, n_jobs=1,
            class_weight="balanced"),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=400, random_state=seed, n_jobs=1,
            class_weight="balanced"),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, random_state=seed),
    }
    if HAS_XGB:
        import xgboost as xgb
        z["XGBoost"] = xgb.XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            random_state=seed, n_jobs=1, verbosity=0,
            eval_metric="mlogloss")
    if HAS_LGBM:
        import lightgbm as lgbm
        z["LightGBM"] = lgbm.LGBMClassifier(
            n_estimators=300, max_depth=-1, learning_rate=0.1,
            num_leaves=31, class_weight="balanced", random_state=seed,
            n_jobs=1, verbose=-1)
    if HAS_IMB:
        from imblearn.ensemble import BalancedRandomForestClassifier
        try:
            z["BalancedRandomForest"] = BalancedRandomForestClassifier(
                n_estimators=400, random_state=seed, n_jobs=1,
                sampling_strategy="all", replacement=True, bootstrap=False)
        except TypeError:                     # older imbalanced-learn signature
            z["BalancedRandomForest"] = BalancedRandomForestClassifier(
                n_estimators=400, random_state=seed, n_jobs=1)

    base = [("rf", RandomForestClassifier(n_estimators=200, random_state=seed,
                                          n_jobs=1, class_weight="balanced")),
            ("et", ExtraTreesClassifier(n_estimators=200, random_state=seed,
                                        n_jobs=1, class_weight="balanced")),
            ("hgb", HistGradientBoostingClassifier(max_iter=150, random_state=seed))]
    z["Stacking"] = StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(max_iter=2000,
                                           class_weight="balanced",
                                           random_state=seed),
        cv=3, n_jobs=1, passthrough=False)
    return z


def needs_label_encoding(name: str) -> bool:
    return name == "XGBoost"


def fit_predict(model_name: str, estimator, Xtr: np.ndarray, ytr: np.ndarray,
                Xte: np.ndarray) -> np.ndarray:
    """Fit and predict, handling XGBoost's requirement for integer labels."""
    est = clone(estimator)
    if needs_label_encoding(model_name):
        lut = {c: i for i, c in enumerate(CLASSES)}
        inv = np.array(CLASSES)
        est.fit(Xtr, np.array([lut[v] for v in ytr]))
        return inv[np.asarray(est.predict(Xte), dtype=int)]
    est.fit(Xtr, ytr)
    return np.asarray(est.predict(Xte)).astype(str)


def surrogate_factory(seed: int):
    """Cheap, deterministic evaluator used inside the metaheuristic search.

    Both prior papers used a small XGBoost surrogate. That is not tractable
    here: with nine classes XGBoost fits one booster per class, measured at
    ~1.7 s per call on this feature matrix, which would put the budget-matched
    search at roughly twenty hours. A 40-tree ExtraTrees ensemble evaluates the
    same candidate in ~52 ms - about thirty times faster - and the surrogate-comparison
    stage reports how well each evaluator's fitness tracks subset
    informativeness, so the substitution is evidenced rather than asserted.

    The surrogate only ever RANKS candidate subsets. Every number reported in
    the paper comes from the full model zoo (XGBoost included) evaluated under
    the outer blocked protocol.
    """
    return ExtraTreesClassifier(n_estimators=40, random_state=seed, n_jobs=1,
                                class_weight="balanced")


def reference_surrogate_factory(seed: int):
    """The XGBoost surrogate used by the prior papers, retained only for the
    surrogate-comparison stage."""
    if HAS_XGB:
        import xgboost as xgb
        # Configured to actually converge on nine classes. A 50-round booster
        # at learning rate 0.1 is badly undertrained here, and its rankings then
        # reflect its own underfitting rather than subset quality - which would
        # make the fidelity check meaningless in the wrong direction.
        return xgb.XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.3,
            tree_method="hist", random_state=seed, n_jobs=1, verbosity=0,
            eval_metric="mlogloss")
    return HistGradientBoostingClassifier(max_iter=200, random_state=seed)


SURROGATE_IS_XGB = False


def _is_xgb(est) -> bool:
    return est.__class__.__name__.startswith("XGB")


def tagged_fit(model_name: str, est, Xtr: np.ndarray, ytr: np.ndarray):
    """Fit an estimator and tag it with whether its labels are integer-encoded.

    XGBoost requires integer targets, so a model fitted for it predicts 0..8
    rather than 'F0'..'F8'. Tagging at fit time means `tagged_predict` always
    returns class strings and no downstream stage can forget to decode.
    """
    e = clone(est)
    if needs_label_encoding(model_name):
        lut = {c: i for i, c in enumerate(CLASSES)}
        e.fit(Xtr, np.array([lut[v] for v in ytr]))
        e._pmsm_encoded = True            # noqa: SLF001
    else:
        e.fit(Xtr, ytr)
        e._pmsm_encoded = False           # noqa: SLF001
    return e


def tagged_predict(fitted, Xte: np.ndarray) -> np.ndarray:
    if getattr(fitted, "_pmsm_encoded", False):
        return np.array(CLASSES)[np.asarray(fitted.predict(Xte), dtype=int)]
    return np.asarray(fitted.predict(Xte)).astype(str)


def surrogate_fit(est, Xtr: np.ndarray, ytr: np.ndarray):
    """Fit a surrogate once; the caller then predicts on several (clean and
    perturbed) validation matrices. Training on clean data and testing under
    perturbation is both four times cheaper and the correct deployment model."""
    e = clone(est)
    if _is_xgb(e):
        lut = {c: i for i, c in enumerate(CLASSES)}
        e.fit(Xtr, np.array([lut[v] for v in ytr]))
        e._pmsm_encoded = True            # noqa: SLF001
    else:
        e.fit(Xtr, ytr)
        e._pmsm_encoded = False           # noqa: SLF001
    return e


def surrogate_predict(fitted, Xte: np.ndarray) -> np.ndarray:
    if getattr(fitted, "_pmsm_encoded", False):
        return np.array(CLASSES)[np.asarray(fitted.predict(Xte), dtype=int)]
    return np.asarray(fitted.predict(Xte)).astype(str)


# ==============================================================================
# SECTION 6 - FITNESS AND METAHEURISTIC FEATURE SELECTION
# ==============================================================================

class BudgetExhausted(Exception):
    """Raised when an optimiser requests more unique evaluations than its
    matched budget allows. Caught by the driver, which returns the best
    candidate found so far."""


@dataclass
class FitnessParts:
    phi: float
    macro_f1: float
    min_class_f1: float
    robust: float
    n_features: int
    n_sensors: int


class FitnessEvaluator:
    """
    Shared scoring function for every optimiser.

    Phi(s) = w1*macroF1 + w2*worstClassF1 + w3*robustness
             - lambda*|s|/n - mu*sensors(s)/8

    Rationale. On this dataset accuracy saturates: three features already reach
    ~0.999 macro F1 under the blocked protocol, so an accuracy-only objective
    cannot discriminate between candidate subsets and the search degenerates.
    Three terms are therefore added:

      * worstClassF1 stops a candidate buying macro average at the expense of
        the one genuinely hard class (F2, whose currents and temperatures both
        look healthy).
      * robustness is the mean macro F1 when the *same fitted model* is asked
        to predict from perturbed sensor streams. This is what makes the search
        non-trivial: lean subsets are more accurate on clean data but degrade
        far faster under noise, so the optimum trades the two.
      * the sensor term counts DISTINCT PHYSICAL SENSORS required. Dropping
        every feature belonging to a sensor removes it from the bill of
        materials, so the search is also selecting hardware.

    The model is fitted ONCE per candidate on clean training data and then
    predicts on the clean and perturbed validation matrices. That is four times
    cheaper than refitting and it is also the correct deployment model: you
    calibrate in the lab and run in the field.

    Everything happens inside the outer fold's TRAINING rows, split blocked into
    an inner train/validation pair. The outer test fold is never touched during
    search.
    """

    def __init__(self, bank: "FeatureBank", window_seconds: float, fold: Fold,
                 pool_idx: np.ndarray, seed: int, budget: int,
                 robust_set: Sequence[str] = FITNESS_ROBUST_SET,
                 w_macro: float = FITNESS_W_MACRO,
                 w_mincls: float = FITNESS_W_MINCLS,
                 w_robust: float = FITNESS_W_ROBUST,
                 lam: float = FITNESS_LAMBDA, mu: float = FITNESS_MU,
                 surrogate: Optional[Callable[[int], Any]] = None):
        clean = bank.get(window_seconds, "clean")
        sub_tr, sub_va = inner_split(clean, fold.train)

        self.pool_idx = np.asarray(pool_idx, dtype=int)
        self.n_pool = len(self.pool_idx)
        self.Xtr = clean.X[np.ix_(sub_tr, self.pool_idx)]
        self.ytr = clean.y[sub_tr]
        self.Xva = {"clean": clean.X[np.ix_(sub_va, self.pool_idx)]}
        self.yva = clean.y[sub_va]

        for pert in robust_set:
            wp = bank.get(window_seconds, pert)
            if wp.X.shape[0] == clean.X.shape[0]:
                self.Xva[pert] = wp.X[np.ix_(sub_va, self.pool_idx)]
            else:
                # A length-changing perturbation (the downsampling variants) has
                # no row correspondence with the clean matrix, so the inner
                # validation rows cannot be located in it. Falling back to the
                # fold's TEST rows would show the search the outer test fold,
                # which is exactly what this protocol exists to prevent. Such a
                # perturbation is therefore dropped from the search objective
                # and stays in the held-out battery, where it belongs.
                continue

        self.robust_keys = [k for k in robust_set if k in self.Xva]
        self.weights = (w_macro, w_mincls, w_robust)
        self.lam, self.mu = lam, mu
        self.seed = seed
        self.budget = int(budget)
        self.surrogate = surrogate or surrogate_factory
        self._cache: Dict[bytes, FitnessParts] = {}
        self.unique_evaluations = 0
        self.total_calls = 0
        self.exhausted = False
        self.best_phi = -np.inf
        self.best_mask: Optional[np.ndarray] = None
        self._sensor_cache: Dict[bytes, int] = {}

    # -- helpers ---------------------------------------------------------------
    def _n_sensors(self, key: bytes, mask: np.ndarray) -> int:
        if key not in self._sensor_cache:
            chosen = self.pool_idx[mask.astype(bool)]
            self._sensor_cache[key] = len(sensors_required(chosen))
        return self._sensor_cache[key]

    def parts(self, mask: np.ndarray) -> FitnessParts:
        self.total_calls += 1
        m = np.asarray(mask, dtype=np.uint8).ravel()
        if m.sum() == 0:                       # an empty subset is inadmissible
            m = m.copy()
            m[self.seed % self.n_pool] = 1
        key = m.tobytes()
        if key in self._cache:
            return self._cache[key]

        if self.unique_evaluations >= self.budget:
            self.exhausted = True
            raise BudgetExhausted(f"budget {self.budget} reached")

        sel = m.astype(bool)
        est = self.surrogate(derive_seed("surrogate", self.seed, int(m.sum())))
        fitted = surrogate_fit(est, self.Xtr[:, sel], self.ytr)

        pred = surrogate_predict(fitted, self.Xva["clean"][:, sel])
        base = evaluate_predictions(self.yva, pred)

        rob: List[float] = []
        for pk in self.robust_keys:
            Xp = self.Xva[pk]
            yp = self.yva if Xp.shape[0] == len(self.yva) else None
            if yp is None:
                continue
            pr = surrogate_predict(fitted, Xp[:, sel])
            rob.append(float(f1_score(yp, pr, labels=CLASSES,
                                      average="macro", zero_division=0)))
        robust = float(np.mean(rob)) if rob else base["macro_f1"]

        nfeat = int(m.sum())
        nsens = self._n_sensors(key, m)
        w1, w2, w3 = self.weights
        phi = (w1 * base["macro_f1"] + w2 * base["min_class_f1"] + w3 * robust
               - self.lam * nfeat / self.n_pool
               - self.mu * nsens / len(SENSORS))

        res = FitnessParts(phi=float(phi), macro_f1=base["macro_f1"],
                           min_class_f1=base["min_class_f1"], robust=robust,
                           n_features=nfeat, n_sensors=nsens)
        self._cache[key] = res
        self.unique_evaluations += 1
        if phi > self.best_phi:
            self.best_phi = float(phi)
            self.best_mask = m.copy()
        return res

    def __call__(self, mask: np.ndarray) -> float:
        return self.parts(mask).phi


# ------------------------------------------------------------------------------
# Binary-mask search operators
# ------------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _random_population(rng: np.random.Generator, pop: int, n: int,
                       density: float = 0.35) -> np.ndarray:
    P = (rng.random((pop, n)) < density).astype(np.uint8)
    for i in range(pop):
        if P[i].sum() == 0:
            P[i, rng.integers(n)] = 1
    return P


def _repair(P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    for i in range(P.shape[0]):
        if P[i].sum() == 0:
            P[i, rng.integers(P.shape[1])] = 1
    return P


@dataclass
class SearchOutcome:
    name: str
    seed: int
    mask: np.ndarray
    phi: float
    parts: Optional[FitnessParts]
    history: List[float]
    unique_evaluations: int
    total_calls: int
    seconds: float


def _score_pop(P: np.ndarray, fit: FitnessEvaluator) -> np.ndarray:
    return np.array([fit(P[i]) for i in range(P.shape[0])], dtype=float)


def run_ga(fit: FitnessEvaluator, rng: np.random.Generator,
           pop: int = POP_SIZE, iters: int = N_ITERATIONS,
           p_mut: float = 0.02) -> Tuple[np.ndarray, List[float]]:
    """Elitist generational loop: binary tournament, one-point crossover,
    per-gene bit-flip mutation. Elite carry-over makes best-so-far monotone."""
    n = fit.n_pool
    P = _random_population(rng, pop, n)
    f = _score_pop(P, fit)
    hist = [float(f.max())]
    for _ in range(iters):
        elite = P[int(np.argmax(f))].copy()
        newP = [elite]
        while len(newP) < pop:
            i1, i2 = rng.integers(pop), rng.integers(pop)
            a = P[i1] if f[i1] >= f[i2] else P[i2]
            i3, i4 = rng.integers(pop), rng.integers(pop)
            b = P[i3] if f[i3] >= f[i4] else P[i4]
            cut = int(rng.integers(1, n)) if n > 1 else 1
            child = np.concatenate([a[:cut], b[cut:]]).astype(np.uint8)
            flip = rng.random(n) < p_mut
            child[flip] ^= 1
            newP.append(child)
        P = _repair(np.array(newP[:pop], dtype=np.uint8), rng)
        f = _score_pop(P, fit)
        hist.append(float(max(hist[-1], f.max())))
    return P[int(np.argmax(f))], hist


def run_bpso(fit: FitnessEvaluator, rng: np.random.Generator,
             pop: int = POP_SIZE, iters: int = N_ITERATIONS,
             w: float = 0.7, c1: float = 1.5, c2: float = 1.5
             ) -> Tuple[np.ndarray, List[float]]:
    """Binary PSO: a real velocity is maintained and each bit is resampled from
    the logistic transfer of that velocity."""
    n = fit.n_pool
    X = _random_population(rng, pop, n)
    V = rng.normal(0.0, 1.0, (pop, n))
    f = _score_pop(X, fit)
    pbest, pbest_f = X.copy(), f.copy()
    g = int(np.argmax(f))
    gbest, gbest_f = X[g].copy(), float(f[g])
    hist = [gbest_f]
    for _ in range(iters):
        r1, r2 = rng.random((pop, n)), rng.random((pop, n))
        V = (w * V
             + c1 * r1 * (pbest.astype(float) - X.astype(float))
             + c2 * r2 * (gbest.astype(float)[None, :] - X.astype(float)))
        X = (rng.random((pop, n)) < _sigmoid(V)).astype(np.uint8)
        X = _repair(X, rng)
        f = _score_pop(X, fit)
        imp = f > pbest_f
        pbest[imp], pbest_f[imp] = X[imp], f[imp]
        if f.max() > gbest_f:
            gbest, gbest_f = X[int(np.argmax(f))].copy(), float(f.max())
        hist.append(gbest_f)
    return gbest, hist


def run_gwo(fit: FitnessEvaluator, rng: np.random.Generator,
            pop: int = POP_SIZE, iters: int = N_ITERATIONS
            ) -> Tuple[np.ndarray, List[float]]:
    """Binary Grey Wolf Optimizer. Each wolf moves toward the alpha, beta and
    delta positions; the encircling coefficient decays from 2 to 0, so the pack
    explores early and exploits late."""
    n = fit.n_pool
    X = _random_population(rng, pop, n)
    f = _score_pop(X, fit)
    order = np.argsort(-f)
    alpha, beta, delta = X[order[0]].copy(), X[order[1]].copy(), X[order[2]].copy()
    best, best_f = alpha.copy(), float(f[order[0]])
    hist = [best_f]
    for it in range(iters):
        a = 2.0 - 2.0 * it / max(1, iters - 1)
        newX = np.empty_like(X)
        for i in range(pop):
            bits = np.zeros((3, n))
            for j, L in enumerate((alpha, beta, delta)):
                A = 2.0 * a * rng.random(n) - a
                D = np.abs(2.0 * rng.random(n) * L.astype(float) - X[i].astype(float))
                Y = L.astype(float) - A * D
                bits[j] = (_sigmoid(10.0 * (Y - 0.5)) > rng.random(n)).astype(float)
            newX[i] = (bits.mean(axis=0) >= 0.5).astype(np.uint8)
        X = _repair(newX, rng)
        f = _score_pop(X, fit)
        order = np.argsort(-f)
        alpha, beta, delta = X[order[0]].copy(), X[order[1]].copy(), X[order[2]].copy()
        if f[order[0]] > best_f:
            best, best_f = alpha.copy(), float(f[order[0]])
        hist.append(best_f)
    return best, hist


def run_foa(fit: FitnessEvaluator, rng: np.random.Generator,
            pop: int = POP_SIZE, iters: int = N_ITERATIONS
            ) -> Tuple[np.ndarray, List[float]]:
    """Forest Optimization Algorithm. Every tree produces one locally seeded
    offspring (a single bit flip); parents and seeds compete together and the
    fittest survive, which makes FOA a strong local refiner."""
    n = fit.n_pool
    P = _random_population(rng, pop, n)
    f = _score_pop(P, fit)
    best, best_f = P[int(np.argmax(f))].copy(), float(f.max())
    hist = [best_f]
    for _ in range(iters):
        seeds = P.copy()
        for i in range(pop):
            seeds[i, rng.integers(n)] ^= 1
        seeds = _repair(seeds, rng)
        fs = _score_pop(seeds, fit)
        allP = np.vstack([P, seeds])
        allf = np.concatenate([f, fs])
        keep = np.argsort(-allf)[:pop]
        P, f = allP[keep], allf[keep]
        if f[0] > best_f:
            best, best_f = P[0].copy(), float(f[0])
        hist.append(best_f)
    return best, hist


def run_evo(fit: FitnessEvaluator, rng: np.random.Generator,
            pop: int = POP_SIZE, iters: int = N_ITERATIONS
            ) -> Tuple[np.ndarray, List[float]]:
    """Energy Valley Optimizer. Each particle is displaced toward the incumbent
    best and away from the population centroid and a random neighbour, the
    result is thresholded through a logistic transfer, and a move is kept only
    if it improves that particle's own fitness."""
    n = fit.n_pool
    X = _random_population(rng, pop, n)
    f = _score_pop(X, fit)
    gi = int(np.argmax(f))
    best, best_f = X[gi].copy(), float(f[gi])
    hist = [best_f]
    for it in range(iters):
        centroid = X.mean(axis=0)
        alpha = 1.0 - it / max(1, iters)
        for i in range(pop):
            nb = X[int(rng.integers(pop))]
            drive = (2.0 * (best.astype(float) - X[i].astype(float))
                     - 1.0 * (centroid - X[i].astype(float)) * alpha
                     - 0.5 * (nb.astype(float) - X[i].astype(float)) * rng.random())
            cand = (_sigmoid(4.0 * drive) > rng.random(n)).astype(np.uint8)
            if cand.sum() == 0:
                cand[rng.integers(n)] = 1
            fc = fit(cand)
            if fc > f[i]:
                X[i], f[i] = cand, fc
                if fc > best_f:
                    best, best_f = cand.copy(), float(fc)
        hist.append(best_f)
    return best, hist


def run_hybrid_fixed(fit: FitnessEvaluator, rng: np.random.Generator,
                     pop: int = POP_SIZE, iters: int = N_ITERATIONS
                     ) -> Tuple[np.ndarray, List[float]]:
    """Hand-coded fixed-phase hybrid: BPSO explores globally for the first half
    of the budget, then its global best seeds an FOA forest that refines
    locally. The phase order is hard-wired - that is the property being tested
    against the automated scheme below."""
    half = max(2, iters // 2)
    # PSO consumes pop*(half+1); the seeding population consumes pop; the FOA
    # phase then gets (iters-half-1) generations so the total is pop*(iters+1),
    # identical to every standalone optimiser.
    g, h1 = run_bpso(fit, rng, pop=pop, iters=half)
    n = fit.n_pool
    P = np.tile(g, (pop, 1)).astype(np.uint8)
    for i in range(1, pop):
        for _ in range(max(1, n // 20)):
            P[i, rng.integers(n)] ^= 1
    P = _repair(P, rng)
    f = _score_pop(P, fit)
    best, best_f = P[int(np.argmax(f))].copy(), float(f.max())
    if h1:
        best_f = max(best_f, h1[-1])
        if h1[-1] >= f.max():
            best = g.copy()
    hist = list(h1) + [best_f]
    for _ in range(max(0, iters - half - 1)):
        seeds = P.copy()
        for i in range(pop):
            seeds[i, rng.integers(n)] ^= 1
        seeds = _repair(seeds, rng)
        fs = _score_pop(seeds, fit)
        allP, allf = np.vstack([P, seeds]), np.concatenate([f, fs])
        keep = np.argsort(-allf)[:pop]
        P, f = allP[keep], allf[keep]
        if f[0] > best_f:
            best, best_f = P[0].copy(), float(f[0])
        hist.append(best_f)
    return best, hist


STANDALONE_OPTIMIZERS: Dict[str, Callable] = {
    "EVO": run_evo,
    "GA": run_ga,
    "PSO": run_bpso,
    "FOA": run_foa,
    "GWO": run_gwo,
}


def run_feature_set_hybridization(bank: "FeatureBank", window_seconds: float,
                                  fold: Fold, pool_idx: np.ndarray, seed: int,
                                  budget: int, delta: float = FSH_DELTA,
                                  top_k: int = 2) -> Tuple[np.ndarray, List[float], int, int]:
    """
    Feature Set Hybridization (Algorithm 1).

    Every participating selector is run and re-ranked at run time. Candidates
    within `delta` of the top fitness are retained; ties break toward fewer
    features, then toward lower wall time. The surviving subsets are unioned and
    the result is returned SORTED - not in Python set order - so that the subset,
    and therefore every downstream number, does not depend on the interpreter's
    hash seed.

    Nothing about the optimiser identities is fixed in code, so a shift that
    promotes a different pair is absorbed without a rewrite.

    Budget is split evenly across the participants, so the total matches every
    standalone optimiser exactly. The earlier paper's hybrids consumed more
    evaluations than the methods they were compared against; here they do not.
    """
    # Each participant receives budget/5 unique evaluations, so the hybrid's
    # TOTAL matches every standalone optimiser. The earlier paper's hybrids
    # consumed up to three times the budget of the methods they beat; matching
    # the budget removes that confound, at the cost of each participant
    # exploring less - which is the real trade-off the scheme makes.
    #
    # The population is scaled down with the share rather than held at
    # POP_SIZE, because a fixed population of 20 cannot spend a share smaller
    # than 40 and the match would silently break at small budgets.
    share = max(4, budget // len(STANDALONE_OPTIMIZERS))
    pop_share = max(4, min(POP_SIZE, share // 2))
    iters_share = max(1, share // pop_share - 1)
    records = []
    hist_all: List[List[float]] = []
    unique_total = 0
    calls_total = 0

    for name, fn in STANDALONE_OPTIMIZERS.items():
        ev = FitnessEvaluator(bank, window_seconds, fold, pool_idx,
                              seed=derive_seed("fsh", seed, name), budget=share)
        # share is a hard cap, so a participant that would overrun is truncated
        rng = np.random.default_rng(derive_seed("fsh_rng", seed, name))
        t0 = time.time()
        try:
            mask, hist = fn(ev, rng, pop=pop_share, iters=iters_share)
        except BudgetExhausted:
            mask = ev.best_mask if ev.best_mask is not None else \
                _random_population(rng, 1, ev.n_pool)[0]
            hist = [ev.best_phi]
        secs = time.time() - t0
        try:
            parts = ev.parts(mask)
        except BudgetExhausted:
            parts = ev._cache.get(np.asarray(mask, dtype=np.uint8).tobytes())  # noqa: SLF001
        phi = float(parts.phi) if parts else float(ev.best_phi)
        records.append(dict(name=name, mask=np.asarray(mask, dtype=np.uint8),
                            phi=phi, n=int(np.sum(mask)), t=secs))
        hist_all.append(hist)
        unique_total += ev.unique_evaluations
        calls_total += ev.total_calls

    f_star = max(r["phi"] for r in records)
    band = [r for r in records if r["phi"] >= f_star - delta]
    band.sort(key=lambda r: (r["n"], r["t"]))
    chosen = band[:max(1, top_k)]

    union = np.zeros(len(pool_idx), dtype=np.uint8)
    for r in chosen:
        union |= r["mask"]
    if union.sum() == 0:
        union[0] = 1

    L = max(len(h) for h in hist_all)
    merged = [float(max(h[min(i, len(h) - 1)] for h in hist_all)) for i in range(L)]
    return union, merged, unique_total + 1, calls_total + 1


def search_once(bank: "FeatureBank", window_seconds: float, fold: Fold,
                pool_idx: np.ndarray, method: str, seed: int,
                budget: int = FS_BUDGET) -> SearchOutcome:
    """Run one optimiser once, under a matched unique-evaluation budget."""
    t0 = time.time()
    if method == "FeatureSetHybrid":
        mask, hist, uniq, calls = run_feature_set_hybridization(
            bank, window_seconds, fold, pool_idx, seed, budget)
        ev = FitnessEvaluator(bank, window_seconds, fold, pool_idx,
                              seed=derive_seed("score", seed, method), budget=8)
        parts = ev.parts(mask)
        return SearchOutcome(method, seed, mask, parts.phi, parts, hist,
                             uniq, calls, time.time() - t0)

    fn = run_hybrid_fixed if method == "HybridFixed" else STANDALONE_OPTIMIZERS[method]
    ev = FitnessEvaluator(bank, window_seconds, fold, pool_idx,
                          seed=derive_seed("fit", seed, method), budget=budget)
    rng = np.random.default_rng(derive_seed("rng", seed, method))
    try:
        mask, hist = fn(ev, rng)
    except BudgetExhausted:
        mask = ev.best_mask if ev.best_mask is not None else \
            _random_population(rng, 1, ev.n_pool)[0]
        hist = [ev.best_phi]
    mask = np.asarray(mask, dtype=np.uint8)
    try:
        parts = ev.parts(mask)
    except BudgetExhausted:
        parts = ev._cache.get(mask.tobytes())            # noqa: SLF001
    phi = float(parts.phi) if parts else float(ev.best_phi)
    return SearchOutcome(method, seed, mask, phi, parts, hist,
                         ev.unique_evaluations, ev.total_calls, time.time() - t0)


ALL_FS_METHODS = list(STANDALONE_OPTIMIZERS) + ["HybridFixed", "FeatureSetHybrid"]


# ==============================================================================
# SECTION 7 - PARALLEL HELPER
# ==============================================================================

try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except Exception:                                              # noqa: BLE001
    HAS_JOBLIB = False

    def delayed(fn):                                           # type: ignore
        def wrap(*a, **k):
            return (fn, a, k)
        return wrap

    class Parallel:                                            # type: ignore
        def __init__(self, *a, **k):
            pass

        def __call__(self, jobs):
            return [fn(*a, **k) for fn, a, k in jobs]


def parallel_map(jobs, n_jobs: int, journal: Journal, label: str = ""):
    """Threads, not processes. The heavy inner loops are scikit-learn tree
    fits, which release the GIL in their Cython core, so threads give most of
    the speed-up without pickling a multi-megabyte feature bank per task."""
    if n_jobs == 1 or not HAS_JOBLIB:
        return [fn(*a, **k) for fn, a, k in
                [(j[0], j[1], j[2]) if isinstance(j, tuple) else (j, (), {}) for j in jobs]] \
            if not HAS_JOBLIB else Parallel(n_jobs=1)(jobs)
    return Parallel(n_jobs=n_jobs, backend="threading", batch_size=1)(jobs)


# ==============================================================================
# SECTION 8 - EXPERIMENT STAGES (PART A: description, baselines, ablations)
# ==============================================================================

@dataclass
class Results:
    """Everything the report needs. Keys are Excel sheet names."""
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    scalars: Dict[str, Any] = field(default_factory=dict)
    arrays: Dict[str, Any] = field(default_factory=dict)

    def put(self, name: str, df: pd.DataFrame) -> None:
        self.tables[name] = df


def stage_provenance(res: Results, root: Path, runs: List[RawRun],
                     verify: Dict[str, Any], calib: Dict[str, Any],
                     args: argparse.Namespace, journal: Journal) -> None:
    caps = capability_report()
    rows = [{"item": k, "value": str(v)} for k, v in caps.items()]
    rows += [
        {"item": "global_seed", "value": GLOBAL_SEED},
        {"item": "dataset_root", "value": str(root)},
        {"item": "master_reconstruction_exact", "value": verify.get("reconstruction_exact")},
        {"item": "thermistor_source", "value": calib.get("source")},
        {"item": "thermistor_fit_MAE_C", "value": calib.get("mae_celsius")},
        {"item": "thermistor_A", "value": calib["fitted_coefficients"]["A"]},
        {"item": "thermistor_B", "value": calib["fitted_coefficients"]["B"]},
        {"item": "thermistor_C", "value": calib["fitted_coefficients"]["C"]},
        {"item": "paper_thermistor_A", "value": calib["paper_coefficients"]["A"]},
        {"item": "paper_thermistor_B", "value": calib["paper_coefficients"]["B"]},
        {"item": "paper_thermistor_C", "value": calib["paper_coefficients"]["C"]},
        {"item": "mode", "value": tier(args)},
        {"item": "n_jobs", "value": args.jobs},
        {"item": "cv_n_splits", "value": N_SPLITS},
        {"item": "cv_n_repeats", "value": N_REPEATS},
        {"item": "embargo_windows", "value": EMBARGO_FRACTION_OF_WINDOW},
        {"item": "search_budget_unique_evals", "value": FS_BUDGET},
        {"item": "population_size", "value": POP_SIZE},
        {"item": "iterations", "value": N_ITERATIONS},
        {"item": "fitness_w_macro", "value": FITNESS_W_MACRO},
        {"item": "fitness_w_minclass", "value": FITNESS_W_MINCLS},
        {"item": "fitness_w_robust", "value": FITNESS_W_ROBUST},
        {"item": "fitness_lambda", "value": FITNESS_LAMBDA},
        {"item": "fitness_mu", "value": FITNESS_MU},
        {"item": "surrogate", "value": surrogate_factory(0).__class__.__name__},
        {"item": "started_utc", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    ]
    for r in runs:
        p = root / "raw_data" / ("fault_scenarios" if r.label != "F0" else "normal_operation") / r.source_file
        if p.exists():
            rows.append({"item": f"sha256[:32] {r.source_file}", "value": sha256_file(p)})
    res.put("01_Environment", pd.DataFrame(rows))
    res.scalars["capabilities"] = caps


def stage_dataset_description(res: Results, runs: List[RawRun], fs: float,
                              calib: Dict[str, Any], journal: Journal) -> None:
    coef = calib["fitted_coefficients"]
    paper = calib["paper_coefficients"]

    # ---- per-class summary ---------------------------------------------------
    rows = []
    for r in runs:
        grp, loc, desc = CLASS_INFO[r.label]
        d = r.data.astype(float)
        T = d[:, [SENSORS.index(s) for s in TEMP_SENSORS]]
        rows.append({
            "class": r.label, "group": grp, "location": loc, "description": desc,
            "source_file": r.source_file, "samples": r.n,
            "wall_clock_start": r.clock[0], "wall_clock_end": r.clock[-1],
            "duration_s": round(r.wall_seconds, 1),
            "effective_fs_Hz": round(r.effective_fs, 3),
            "T1_mean_C": round(float(adc_to_celsius(d[:, 4], coef).mean()), 1),
            "T2_mean_C": round(float(adc_to_celsius(d[:, 5], coef).mean()), 1),
            "T3_mean_C": round(float(adc_to_celsius(d[:, 6], coef).mean()), 1),
            "T_max_C": round(float(adc_to_celsius(T.min(), coef)), 1),
            "T1_mean_C_paper_coef": round(float(adc_to_celsius(d[:, 4], paper).mean()), 1),
            "Ia_swing_A": round(float(d[:, 0].std() * ACS712_A_PER_COUNT * math.sqrt(2)), 2),
            "Ib_swing_A": round(float(d[:, 1].std() * ACS712_A_PER_COUNT * math.sqrt(2)), 2),
            "Ia_pp_A": round(float((d[:, 0].max() - d[:, 0].min()) * ACS712_A_PER_COUNT), 2),
            "Ia_offset_A": round(float((d[:, 0].mean() - 512) * ACS712_A_PER_COUNT), 2),
            "Ib_offset_A": round(float((d[:, 1].mean() - 512) * ACS712_A_PER_COUNT), 2),
        })
    df = pd.DataFrame(rows)
    f0 = df.loc[df["class"] == "F0"].iloc[0]
    df["Ia_swing_vs_healthy"] = (df["Ia_swing_A"] / f0["Ia_swing_A"]).round(2)
    df["Ib_swing_vs_healthy"] = (df["Ib_swing_A"] / f0["Ib_swing_A"]).round(2)
    df["share_%"] = (100.0 * df["samples"] / df["samples"].sum()).round(2)
    df["imbalance_vs_largest"] = (df["samples"].max() / df["samples"]).round(1)
    res.put("02_Dataset_Summary", df)

    # ---- acquisition order (the ambient confound) ---------------------------
    order = df.sort_values("wall_clock_start")[
        ["class", "group", "wall_clock_start", "duration_s", "T1_mean_C", "T2_mean_C", "T3_mean_C"]]
    order.insert(0, "acquisition_position", range(1, len(order) + 1))
    res.put("02b_Acquisition_Order", order)
    journal.log("  acquisition order was " + " -> ".join(order["class"].tolist())
                + "  (NOT F0..F8; the rig heated and cooled across the session)")

    # ---- sensor diagnostics: which channels carry information ---------------
    alld = np.vstack([r.data for r in runs]).astype(float)
    lab = np.concatenate([[r.label] * r.n for r in runs])
    srows = []
    for i, s in enumerate(SENSORS):
        col = alld[:, i]
        per_class_mean = np.array([col[lab == c].mean() for c in CLASSES])
        ac = []
        drift = []
        for r in runs:
            v = r.data[:, i].astype(float)
            if v.std() > 0 and len(v) > 3:
                ac.append(float(np.corrcoef(v[:-1], v[1:])[0, 1]))
                drift.append(float(np.corrcoef(np.arange(len(v)), v)[0, 1]))
        srows.append({
            "sensor": s,
            "role": ("phase current" if s in CUR_SENSORS else
                     "half-bridge temperature" if s in TEMP_SENSORS else "DC-bus / driver"),
            "distinct_ADC_levels": int(len(np.unique(col))),
            "ADC_min": int(col.min()), "ADC_max": int(col.max()),
            "ADC_span": int(col.max() - col.min()),
            "mean": round(float(col.mean()), 2), "std": round(float(col.std()), 2),
            "between_class_mean_spread": round(float(per_class_mean.max() - per_class_mean.min()), 2),
            "median_within_run_std": round(float(np.median(
                [r.data[:, i].std() for r in runs])), 2),
            "median_lag1_autocorr": round(float(np.median(ac)) if ac else float("nan"), 3),
            "median_abs_time_drift": round(float(np.median(np.abs(drift))) if drift else float("nan"), 3),
            "verdict": ("informative" if (col.max() - col.min()) > 100
                        else "UNINFORMATIVE - span < 100 ADC counts, "
                             "class means differ by < 1 count, lag-1 autocorr ~ 0"),
        })
    res.put("03_Sensor_Diagnostics", pd.DataFrame(srows))

    # ---- per-class, per-sensor ADC statistics -------------------------------
    stat_rows = []
    for c in CLASSES:
        m = lab == c
        row: Dict[str, Any] = {"class": c}
        for i, s in enumerate(SENSORS):
            row[f"{s}_mean"] = round(float(alld[m, i].mean()), 1)
            row[f"{s}_std"] = round(float(alld[m, i].std()), 2)
        stat_rows.append(row)
    res.put("03b_PerClass_ADC_Stats", pd.DataFrame(stat_rows))

    # ---- autocorrelation / aliasing evidence --------------------------------
    f_elec = 10.0 * 6 / (2 * math.pi)
    arows = []
    for r in runs:
        row = {"class": r.label, "samples": r.n}
        for s in ("Ia", "Ib"):
            v = r.data[:, SENSORS.index(s)].astype(float)
            v = v - v.mean()
            if len(v) >= 32:
                freq = np.fft.rfftfreq(len(v), d=1.0 / fs)
                power = np.abs(np.fft.rfft(v)) ** 2
                power[0] = 0.0
                row[f"{s}_dominant_Hz"] = round(float(freq[int(power.argmax())]), 3)
            row[f"{s}_lag1_autocorr"] = round(float(np.corrcoef(v[:-1], v[1:])[0, 1]), 3)
        for s in TEMP_SENSORS:
            v = r.data[:, SENSORS.index(s)].astype(float)
            row[f"{s}_time_drift_r"] = round(float(np.corrcoef(np.arange(len(v)), v)[0, 1]), 2)
        arows.append(row)
    adf = pd.DataFrame(arows)
    res.put("03c_Aliasing_Autocorrelation", adf)
    res.scalars["electrical_hz"] = round(f_elec, 2)
    res.scalars["sampling_hz"] = round(fs, 3)
    res.scalars["alias_hz"] = round(abs(fs - f_elec), 3)
    res.scalars["duplicate_rows"] = int(pd.DataFrame(alld).duplicated().sum())
    journal.log(f"  electrical {f_elec:.2f} Hz vs sampling {fs:.2f} Hz -> aliased beat "
                f"near {abs(fs - f_elec):.2f} Hz; measured dominant component "
                f"{adf['Ia_dominant_Hz'].median():.3f} Hz")


def _subset_cv(wd: WindowedData, classes: Sequence[str], cols: np.ndarray,
               model_name: str, args: argparse.Namespace,
               tag: str = "") -> Dict[str, float]:
    """Blocked-CV macro F1 restricted to a subset of the conditions.

    Used for the physics check: the current channels must win on the electrical
    faults and the thermistors on the thermal ones. If that ordering is
    inverted, the model is reading something other than the fault.
    """
    m = np.isin(wd.y, list(classes))
    sub = WindowedData(X=wd.X[m], y=wd.y[m], run_id=wd.run_id[m], pos=wd.pos[m],
                       start=wd.start[m], window_samples=wd.window_samples,
                       window_seconds=wd.window_seconds,
                       stride_samples=wd.stride_samples)
    folds = blocked_purged_splits(sub, classes=list(classes))
    folds = folds[:tiered(args, 4, 8, len(folds))]
    sc = []
    for f in folds:
        est = model_zoo(derive_seed("subset", tag, len(sc)))[model_name]
        pred = fit_predict(model_name, est, sub.X[np.ix_(f.train, cols)],
                           sub.y[f.train], sub.X[np.ix_(f.test, cols)])
        sc.append(float(f1_score(sub.y[f.test], pred, labels=list(classes),
                                 average="macro", zero_division=0)))
    if not sc:
        return {"macro_f1_mean": float("nan"), "macro_f1_std": float("nan"),
                "n_folds": 0}
    return {"macro_f1_mean": round(float(np.mean(sc)), 4),
            "macro_f1_std": round(float(np.std(sc, ddof=1)), 4) if len(sc) > 1 else 0.0,
            "n_folds": len(sc)}


ELECTRICAL_CLASSES = ["F0", "F1", "F2", "F3", "F4", "F5"]
THERMAL_CLASSES    = ["F0", "F6", "F7", "F8"]


def stage_confound_diagnostics(res: Results, bank: FeatureBank, runs: List[RawRun],
                               args: argparse.Namespace, journal: Journal) -> None:
    """
    Does any feature encode WHICH RECORDING rather than WHICH FAULT?

    Each condition in this dataset was recorded exactly once, sequentially,
    while the rig's thermal state drifted across a single session. "Which
    fault" and "which recording" are therefore the same question, and a feature
    that reads the rig's state at that moment separates all nine classes
    perfectly while carrying no diagnostic information whatever.

    Three diagnostics are reported per feature:

      separation_ratio  between-condition spread divided by the typical
                        within-condition spread. Large values mean the feature
                        separates the classes - which is what we want from a
                        real signature and also exactly what a fingerprint
                        looks like, so this alone proves nothing.

      time_corr_elec    |correlation| between the feature's per-condition mean
                        and the wall-clock time at which that condition was
                        recorded, computed over the six ELECTRICAL conditions
                        only. Those six differ by under 1.5 C in absolute
                        temperature, so a thermal feature has no legitimate
                        reason to track the clock across them.

      fingerprint_flag  set when a feature separates the classes strongly AND
                        tracks acquisition time across conditions that it has
                        no physical reason to distinguish.
    """
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    clock = {r.label: r.clock[0] for r in runs}
    t0 = min(_clock_seconds(v) for v in clock.values())
    tmin = {c: (_clock_seconds(clock[c]) - t0) / 60.0 for c in CLASSES}

    rows = []
    for i, spec in enumerate(FEATURE_SPECS):
        v = wd.X[:, i]
        means, withins = {}, []
        for c in CLASSES:
            m = wd.y == c
            if m.sum() < 2:
                continue
            means[c] = float(v[m].mean())
            withins.append(float(v[m].std(ddof=1)))
        if len(means) < len(CLASSES):
            continue
        between = float(np.std(list(means.values()), ddof=1))
        within = float(np.median(withins)) + 1e-9
        sep = between / within
        el = [c for c in ELECTRICAL_CLASSES if c in means]
        tc = abs(float(np.corrcoef([tmin[c] for c in el],
                                   [means[c] for c in el])[0, 1])) if len(el) > 2 else np.nan
        thermal_only = set(spec.sensors).issubset(set(TEMP_SENSORS))
        flag = bool(sep > 3.0 and np.isfinite(tc) and tc > 0.5 and thermal_only)
        rows.append({"feature": spec.name, "block": spec.block,
                     "sensors": "+".join(spec.sensors),
                     "between_condition_sd": round(between, 3),
                     "median_within_condition_sd": round(within, 3),
                     "separation_ratio": round(sep, 2),
                     "time_corr_electrical": round(tc, 3) if np.isfinite(tc) else np.nan,
                     "thermal_sensors_only": thermal_only,
                     "fingerprint_flag": flag})
    df = pd.DataFrame(rows).sort_values("separation_ratio", ascending=False)
    res.put("04c_Confound_Feature_Screen", df)
    n_flag = int(df["fingerprint_flag"].sum())
    res.scalars["n_fingerprint_flagged_features"] = n_flag

    # per-condition feature means against acquisition time
    key = [f.name for f in FEATURE_SPECS if f.block == "rel_temp"][:4]
    ki = [FEATURE_NAMES.index(k) for k in key]
    arows = []
    for c in CLASSES:
        m = wd.y == c
        r = {"class": c, "group": CLASS_INFO[c][0], "location": CLASS_INFO[c][1],
             "recorded_at_minute": round(tmin[c], 1)}
        for k, i in zip(key, ki):
            r[k] = round(float(wd.X[m, i].mean()), 2)
        arows.append(r)
    adf = pd.DataFrame(arows).sort_values("recorded_at_minute")
    res.put("04d_Acquisition_Time_Drift", adf)

    sc = adf[adf["class"].isin(["F3", "F4", "F5"])]
    if len(sc) == 3 and key:
        journal.log(f"  the three short-circuit conditions, recorded back to back: " +
                    ", ".join(f"{r['class']} at t+{r['recorded_at_minute']:.0f}min "
                              f"{key[0]}={r[key[0]]:+.1f}" for _, r in sc.iterrows()))
    journal.log(f"  {n_flag} of {len(df)} features flagged as possible recording "
                f"fingerprints (strong separation + tracks acquisition clock "
                f"across conditions they cannot physically distinguish)")


def stage_modality_arms(res: Results, bank: FeatureBank, reference: str,
                        args: argparse.Namespace, journal: Journal) -> None:
    """
    The physics check.

    Open- and short-circuit faults change the phase currents; overheating
    changes the half-bridge temperatures. A model that is genuinely reading the
    fault must therefore do better with current on the electrical conditions
    and better with temperature on the thermal ones. If temperature wins on the
    electrical conditions - which differ by under 1.5 C - the model is reading
    something that is not the fault.
    """
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    arms = {
        "current only (Ia, Ib)": pool_indices(["cur_stat", "cur_pair"]),
        "absolute temperature only": pool_indices(["abs_temp"]),
        "relative temperature only": pool_indices(["rel_temp"]),
        "temperature (abs + rel)": pool_indices(["abs_temp", "rel_temp"]),
        "current + temperature": pool_indices(BLOCK_POOLS["no_dead"]),
        "all 81 features": pool_indices(BLOCK_POOLS["all_blocks"]),
    }
    subsets = {"all nine conditions": CLASSES,
               "electrical only (F0-F5)": ELECTRICAL_CLASSES,
               "thermal only (F0, F6-F8)": THERMAL_CLASSES}

    def job(aname, cols, sname, classes):
        r = _subset_cv(wd, classes, cols, reference, args, tag=f"{aname}|{sname}")
        return dict(feature_arm=aname, n_features=len(cols), condition_subset=sname,
                    n_conditions=len(classes), model=reference, **r)

    jobs = [delayed(job)(a, c, s, cl) for a, c in arms.items()
            for s, cl in subsets.items()]
    rows = parallel_map(jobs, args.jobs, journal, "modality arms")
    df = pd.DataFrame(rows)
    res.put("08b_Sensor_Modality_Arms", df)
    piv = df.pivot_table(index="feature_arm", columns="condition_subset",
                         values="macro_f1_mean")
    res.put("08c_Modality_Pivot", piv.round(4).reset_index())

    try:
        e_cur = float(piv.loc["current only (Ia, Ib)", "electrical only (F0-F5)"])
        e_tmp = float(piv.loc["relative temperature only", "electrical only (F0-F5)"])
        res.scalars["electrical_current_only"] = round(e_cur, 4)
        res.scalars["electrical_temperature_only"] = round(e_tmp, 4)
        res.scalars["physics_ordering_holds"] = bool(e_cur >= e_tmp)
        journal.log(f"  electrical conditions: current {e_cur:.4f} vs relative "
                    f"temperature {e_tmp:.4f} -> physics ordering "
                    f"{'HOLDS' if e_cur >= e_tmp else 'INVERTED (confound indicated)'}")
    except Exception:                                          # noqa: BLE001
        pass


def stage_window_viability(res: Results, bank: FeatureBank, journal: Journal) -> None:
    """Probe which window lengths the purged protocol can actually support.

    A long window plus a one-window embargo needs a recording long enough to
    supply train, gap and test. F4 lasted 34.8 s, so windows beyond about 6 s
    starve it out of the training set entirely and those folds are discarded.
    Reporting the probe makes the choice of window lengths evidence rather than
    preference.
    """
    rows = []
    shortest = min(r.n for r in bank.runs)
    for ws in WINDOW_PROBE:
        wd = bank.get(ws, "clean")
        folds = blocked_purged_splits(wd)
        counts = pd.Series(wd.y).value_counts()
        rows.append({
            "window_s": ws, "window_samples": wd.window_samples,
            "stride_samples": wd.stride_samples, "total_windows": int(len(wd.y)),
            "windows_in_smallest_class": int(counts.min()),
            "usable_folds_of_20": len(folds),
            "verdict": ("usable" if len(folds) >= 18 else
                        "partial" if len(folds) >= 8 else
                        "not viable - embargo starves the 34.8 s F4 recording"),
            "selected_for_study": ws in WINDOW_SECONDS,
        })
        bank._cache.pop((float(ws), "clean"), None)            # noqa: SLF001
    res.put("04_Window_Viability", pd.DataFrame(rows))
    res.scalars["shortest_recording_samples"] = int(shortest)
    journal.log(f"  window viability probed over {WINDOW_PROBE}; "
                f"study uses {WINDOW_SECONDS} (primary {PRIMARY_WINDOW_S} s)")


def stage_feature_catalog(res: Results) -> None:
    rows = [{"index": i, "feature": f.name, "block": f.block,
             "sensors_required": "+".join(f.sensors),
             "n_sensors": len(f.sensors), "description": f.description}
            for i, f in enumerate(FEATURE_SPECS)]
    res.put("05_Feature_Catalog", pd.DataFrame(rows))
    pool_rows = [{"pool": k, "blocks": "+".join(v), "n_features": len(pool_indices(v))}
                 for k, v in BLOCK_POOLS.items()]
    res.put("05b_Feature_Pools", pd.DataFrame(pool_rows))


# ------------------------------------------------------------------------------
# Cross-validated model evaluation
# ------------------------------------------------------------------------------

def cv_evaluate(wd: WindowedData, folds: List[Fold], model_name: str,
                cols: Optional[np.ndarray] = None, seed: int = GLOBAL_SEED,
                resampler: Optional[str] = None
                ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Evaluate one model over a fixed list of folds. Returns per-fold metrics
    plus pooled out-of-fold predictions for confusion matrices and tests."""
    cols = np.arange(wd.X.shape[1]) if cols is None else np.asarray(cols, dtype=int)
    rows = []
    y_true_all: List[np.ndarray] = []
    y_pred_all: List[np.ndarray] = []
    for fi, fold in enumerate(folds):
        est = model_zoo(derive_seed("model", seed, model_name, fi))[model_name]
        Xtr, ytr = wd.X[np.ix_(fold.train, cols)], wd.y[fold.train]
        Xte, yte = wd.X[np.ix_(fold.test, cols)], wd.y[fold.test]
        if resampler:
            Xtr, ytr = apply_resampler(resampler, Xtr, ytr,
                                       derive_seed("resample", seed, fi))
        t0 = time.time()
        pred = fit_predict(model_name, est, Xtr, ytr, Xte)
        secs = time.time() - t0
        m = evaluate_predictions(yte, pred)
        m.update(fold=fi, rep=fold.rep, block=fold.k, n_train=len(ytr),
                 n_test=len(yte), fit_predict_s=round(secs, 3))
        rows.append(m)
        y_true_all.append(yte)
        y_pred_all.append(pred)
    return (pd.DataFrame(rows),
            np.concatenate(y_true_all), np.concatenate(y_pred_all))


def summarise_cv(df: pd.DataFrame, **extra) -> Dict[str, Any]:
    out: Dict[str, Any] = dict(extra)
    for col in ["macro_f1", "accuracy", "balanced_accuracy", "weighted_f1",
                "macro_precision", "macro_recall", "min_class_f1", "mcc",
                "kappa", "missed_fault_rate", "false_alarm_rate"]:
        if col in df:
            out[f"{col}_mean"] = round(float(df[col].mean()), 4)
            out[f"{col}_std"] = round(float(df[col].std(ddof=1)), 4)
    for c in CLASSES:
        k = f"f1_{c}"
        if k in df:
            out[f"{k}_mean"] = round(float(df[k].mean()), 4)
    out["fit_predict_s_mean"] = round(float(df["fit_predict_s"].mean()), 3)
    out["n_folds"] = int(len(df))
    return out


# ------------------------------------------------------------------------------
# Imbalance treatments
# ------------------------------------------------------------------------------

RESAMPLERS = ["none", "class_weight", "SMOTE", "ADASYN", "SMOTE-ENN",
              "SMOTE-Tomek", "RandomUnder"]


def apply_resampler(name: str, X: np.ndarray, y: np.ndarray, seed: int
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Resample TRAINING rows only. Fitting a resampler before the split would
    place synthetic neighbours of test rows into training - the same leak the
    blocked protocol exists to prevent."""
    if name in ("none", "class_weight") or not HAS_IMB:
        return X, y
    counts = pd.Series(y).value_counts()
    k = int(max(1, min(5, counts.min() - 1)))
    try:
        if name == "SMOTE":
            from imblearn.over_sampling import SMOTE
            return SMOTE(random_state=seed, k_neighbors=k).fit_resample(X, y)
        if name == "ADASYN":
            from imblearn.over_sampling import ADASYN
            return ADASYN(random_state=seed, n_neighbors=k).fit_resample(X, y)
        if name == "SMOTE-ENN":
            from imblearn.combine import SMOTEENN
            from imblearn.over_sampling import SMOTE
            return SMOTEENN(random_state=seed,
                            smote=SMOTE(random_state=seed, k_neighbors=k)
                            ).fit_resample(X, y)
        if name == "SMOTE-Tomek":
            from imblearn.combine import SMOTETomek
            from imblearn.over_sampling import SMOTE
            return SMOTETomek(random_state=seed,
                              smote=SMOTE(random_state=seed, k_neighbors=k)
                              ).fit_resample(X, y)
        if name == "RandomUnder":
            from imblearn.under_sampling import RandomUnderSampler
            return RandomUnderSampler(random_state=seed).fit_resample(X, y)
    except Exception:                                          # noqa: BLE001
        return X, y
    return X, y


# ------------------------------------------------------------------------------
# Conventional (filter) feature selection - the reference point
# ------------------------------------------------------------------------------

def traditional_feature_selection(wd: WindowedData, folds: List[Fold],
                                  pool_idx: np.ndarray, target_k: int = 18,
                                  corr_cut: float = 0.90,
                                  seed: int = GLOBAL_SEED) -> Tuple[np.ndarray, pd.DataFrame]:
    """Correlation screen, then chi-square and mutual information, exactly the
    filter trio used as the reference subset in the earlier IDS paper.

    Fitted on the training rows of the first fold only, so it enjoys no more
    information than the metaheuristics it is compared against.
    """
    from sklearn.feature_selection import chi2, mutual_info_classif
    from sklearn.preprocessing import MinMaxScaler

    tr = folds[0].train
    X = wd.X[np.ix_(tr, pool_idx)]
    y = wd.y[tr]
    names = [FEATURE_SPECS[i].name for i in pool_idx]

    keep = list(range(X.shape[1]))
    var = X.var(axis=0)
    keep = [j for j in keep if var[j] > 1e-12]
    dropped_const = [names[j] for j in range(X.shape[1]) if var[j] <= 1e-12]

    C = np.corrcoef(X[:, keep], rowvar=False)
    C = np.nan_to_num(C)
    dropped_corr: List[str] = []
    survivors: List[int] = []
    for pos, j in enumerate(keep):
        redundant = False
        for pos2, j2 in enumerate(survivors):
            if abs(C[pos, keep.index(j2)]) > corr_cut:
                redundant = True
                break
        if redundant:
            dropped_corr.append(names[j])
        else:
            survivors.append(j)

    Xs = MinMaxScaler().fit_transform(X[:, survivors])
    chi_stat, _ = chi2(Xs, y)
    mi = mutual_info_classif(X[:, survivors], y,
                             random_state=derive_seed("mi", seed))
    chi_stat = np.nan_to_num(chi_stat)
    r_chi = pd.Series(chi_stat).rank(ascending=False).to_numpy()
    r_mi = pd.Series(mi).rank(ascending=False).to_numpy()
    combined = (r_chi + r_mi) / 2.0
    order = np.argsort(combined)
    chosen_local = [survivors[i] for i in order[:min(target_k, len(survivors))]]

    mask = np.zeros(len(pool_idx), dtype=np.uint8)
    mask[chosen_local] = 1

    audit = pd.DataFrame({
        "feature": [names[j] for j in survivors],
        "chi2": np.round(chi_stat, 3),
        "mutual_information": np.round(mi, 4),
        "mean_rank": np.round(combined, 1),
        "selected": [j in chosen_local for j in survivors],
    }).sort_values("mean_rank")
    audit.attrs["dropped_constant"] = dropped_const
    audit.attrs["dropped_correlated"] = dropped_corr
    return mask, audit


# ==============================================================================
# SECTION 9 - EXPERIMENT STAGES (PART B: baselines and ablations)
# ==============================================================================

def stage_baselines(res: Results, bank: FeatureBank, args: argparse.Namespace,
                    journal: Journal) -> str:
    """Benchmark the model zoo on every window length, with no feature
    selection, so that any later gain is attributable."""
    pool = pool_indices(BLOCK_POOLS["no_dead"])
    names = list(model_zoo(0).keys())
    rows: List[Dict[str, Any]] = []
    per_fold_store: Dict[Tuple[str, float], pd.DataFrame] = {}

    windows = WINDOW_SECONDS if args.full else [PRIMARY_WINDOW_S]
    total = len(names) * len(windows)
    done = 0
    for ws in windows:
        wd = bank.get(ws, "clean")
        folds = evaluation_folds(wd, args)

        def job(mn=None, _wd=wd, _folds=folds, _ws=ws):
            t0 = time.time()
            df, yt, yp = cv_evaluate(_wd, _folds, mn, cols=pool)
            journal.log(f"    {mn:22s} window {_ws}s  "
                        f"macro F1 {df['macro_f1'].mean():.4f}  "
                        f"({time.time()-t0:.0f}s)")
            return mn, _ws, df

        out = parallel_map([delayed(job)(mn) for mn in names],
                           args.jobs, journal, "baselines")
        for mn, w, df in out:
            per_fold_store[(mn, w)] = df
            rows.append(summarise_cv(df, model=mn, window_s=w,
                                     n_features=len(pool),
                                     n_windows=int(len(wd.y)),
                                     window_samples=wd.window_samples))
        done += len(names)
        journal.progress(done, total, f"baselines (window {ws}s)")

    if not args.full:
        journal.warn(f"{tier(args).upper()} mode: baselines used the primary "
                     f"window and {len(evaluation_folds(bank.get(PRIMARY_WINDOW_S), args))} "
                     "folds only; use --full for the paper numbers")

    df = pd.DataFrame(rows).sort_values(["window_s", "macro_f1_mean"],
                                        ascending=[True, False])
    res.put("06_Baselines", df)

    pf = pd.concat([d.assign(model=k[0], window_s=k[1])
                    for k, d in per_fold_store.items()], ignore_index=True)
    res.put("06b_Baselines_PerFold", pf)
    res.arrays["baseline_per_fold"] = per_fold_store

    prim = df[df["window_s"] == PRIMARY_WINDOW_S]
    reference = str(prim.iloc[0]["model"]) if len(prim) else str(df.iloc[0]["model"])
    if args.reference_model:
        reference = args.reference_model
    elif tier(args) == "smoke" and "RandomForest" in prim["model"].values:
        # Smoke mode exists to prove the pipeline, not to produce numbers. The
        # auto-pick is usually the stacking ensemble, which is roughly seven
        # times slower and would make the rehearsal pointlessly long.
        reference = "RandomForest"
        journal.log("  SMOKE mode: reference pinned to RandomForest for speed "
                    "(pass --reference-model to override)")
    res.scalars["reference_model"] = reference
    journal.log(f"  reference model at {PRIMARY_WINDOW_S}s window: {reference} "
                f"(blocked macro F1 {prim.iloc[0]['macro_f1_mean']:.4f} "
                f"+/- {prim.iloc[0]['macro_f1_std']:.4f})")

    # window length vs score vs decision latency
    lat = []
    for ws in windows:
        sub = df[(df["window_s"] == ws) & (df["model"] == reference)]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        lat.append({"window_s": ws, "model": reference,
                    "macro_f1_mean": r["macro_f1_mean"],
                    "macro_f1_std": r["macro_f1_std"],
                    "min_class_f1_mean": r["min_class_f1_mean"],
                    "missed_fault_rate_mean": r["missed_fault_rate_mean"],
                    "decision_latency_s": ws,
                    "fit_predict_s_mean": r["fit_predict_s_mean"],
                    "n_windows": r["n_windows"]})
    res.put("07_Window_Latency_Tradeoff", pd.DataFrame(lat))
    return reference


def stage_leakage_ablation(res: Results, bank: FeatureBank, reference: str,
                           args: argparse.Namespace, journal: Journal) -> None:
    """Quantify how much of the conventional score is protocol optimism.

    Four protocols on identical data and an identical model:
      A  shuffled stratified CV              - the usual choice, leaky
      B  blocked CV without the purge        - blocks only
      C  blocked CV with the purge           - this study's protocol
      D  protocol C plus a row-index feature - reproduces the published
         processed file's `Timestamp` column, which is 0.1 x row number and
         therefore encodes the label outright
    """
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    pool = pool_indices(BLOCK_POOLS["no_dead"])
    rows = []
    n_keep = len(evaluation_folds(wd, args))

    protocols = [
        ("A_shuffled_random_CV", random_shuffled_splits(wd)[:n_keep], False,
         "conventional shuffled k-fold; neighbouring windows overlap across the split"),
        ("B_blocked_no_purge", evaluation_folds(wd, args, purge=False), False,
         "contiguous time blocks, no embargo at the boundary"),
        ("C_blocked_purged", evaluation_folds(wd, args, purge=True), False,
         "contiguous blocks plus a one-window embargo - THIS STUDY"),
        ("D_blocked_purged_plus_rowindex", evaluation_folds(wd, args, purge=True), True,
         "protocol C with a row-index column added, reproducing the published "
         "Timestamp leak"),
    ]

    # --- the same two protocols on the PER-SAMPLE representation -------------
    # This is how the dataset is normally used, and where the optimism is
    # largest. Window features already average away much of the duplication,
    # so protocols A-D understate what a per-reading study would gain from a
    # shuffled split.
    wsamp = per_sample_data(bank.runs)
    ps_cols = np.array([SENSORS.index(c) for c in
                        CUR_SENSORS + TEMP_SENSORS + DEAD_SENSORS], dtype=int)
    ps_blocked = evaluation_folds(wsamp, args, purge=True)
    ps_random = random_shuffled_splits(wsamp)[:len(ps_blocked)]
    ps_model = "RandomForest"       # tractable on 10,892 rows, and the usual choice
    ps_rows = []
    for nm, fds, desc in [
            ("E_per_sample_shuffled_random_CV", ps_random,
             "one row per reading, shuffled k-fold - the conventional setup for "
             "this dataset"),
            ("F_per_sample_blocked_purged", ps_blocked,
             "one row per reading, contiguous blocks plus embargo")]:
        df, _, _ = cv_evaluate(wsamp, fds, ps_model, cols=ps_cols)
        fold_scores_ps = df["macro_f1"].to_numpy()
        ps_rows.append((nm, fold_scores_ps,
                        summarise_cv(df, protocol=nm, description=desc,
                                     model=ps_model, n_folds_used=len(fds))))
        journal.log(f"  {nm:32s} macro F1 = {df['macro_f1'].mean():.4f} "
                    f"+/- {df['macro_f1'].std(ddof=1):.4f}")
    def job(name, folds, add_index, desc):
        if add_index:
            wd2 = WindowedData(
                X=np.column_stack([wd.X, wd.start.astype(float)
                                   + 1e6 * wd.run_id.astype(float)]),
                y=wd.y, run_id=wd.run_id, pos=wd.pos, start=wd.start,
                window_samples=wd.window_samples,
                window_seconds=wd.window_seconds,
                stride_samples=wd.stride_samples)
            cols = np.append(pool, wd.X.shape[1])
        else:
            wd2, cols = wd, pool
        df, yt, yp = cv_evaluate(wd2, folds, reference, cols=cols)
        journal.log(f"  {name:32s} macro F1 = {df['macro_f1'].mean():.4f} "
                    f"+/- {df['macro_f1'].std(ddof=1):.4f}")
        return (name, df["macro_f1"].to_numpy(),
                summarise_cv(df, protocol=name, description=desc,
                             model=reference, n_folds_used=len(folds)))

    results = parallel_map([delayed(job)(*pr) for pr in protocols],
                           min(4, args.jobs), journal, "leakage ablation")
    fold_scores: Dict[str, np.ndarray] = {}
    order = [p[0] for p in protocols]
    results = sorted(results, key=lambda r: order.index(r[0]))
    for name, sc, row in list(results) + ps_rows:
        fold_scores[name] = sc
        rows.append(row)

    out = pd.DataFrame(rows)
    out["representation"] = np.where(
        out["protocol"].str.startswith(("E_", "F_")),
        "per-sample (one row per reading)", "window features")
    a = float(out.loc[out["protocol"] == "A_shuffled_random_CV", "macro_f1_mean"].iloc[0])
    c = float(out.loc[out["protocol"] == "C_blocked_purged", "macro_f1_mean"].iloc[0])
    # Optimism is only meaningful against the honest protocol of the SAME
    # representation; comparing a per-sample score to a windowed baseline mixes
    # two different quantities.
    ref = {"window features": c}
    try:
        ref["per-sample (one row per reading)"] = float(out.loc[
            out["protocol"] == "F_per_sample_blocked_purged", "macro_f1_mean"].iloc[0])
    except Exception:                                          # noqa: BLE001
        ref["per-sample (one row per reading)"] = c
    out["optimism_vs_blocked_purged_same_representation"] = (
        out["macro_f1_mean"] - out["representation"].map(ref)).round(4)
    res.put("08_Leakage_Ablation", out)
    res.arrays["leakage_fold_scores"] = fold_scores
    res.scalars["leakage_gap_macro_f1_windowed"] = round(a - c, 4)
    journal.log(f"  ==> windowed representation: shuffled CV is optimistic by "
                f"{a - c:+.4f} macro F1")
    try:
        e = float(out.loc[out["protocol"] == "E_per_sample_shuffled_random_CV",
                          "macro_f1_mean"].iloc[0])
        f_ = float(out.loc[out["protocol"] == "F_per_sample_blocked_purged",
                           "macro_f1_mean"].iloc[0])
        res.scalars["leakage_gap_macro_f1_per_sample"] = round(e - f_, 4)
        res.scalars["leakage_gap_macro_f1"] = round(e - f_, 4)
        journal.log(f"  ==> per-sample representation (how the dataset is "
                    f"normally used): shuffled CV is optimistic by "
                    f"{e - f_:+.4f} macro F1")
    except Exception:                                          # noqa: BLE001
        res.scalars["leakage_gap_macro_f1"] = round(a - c, 4)


def stage_temperature_ablation(res: Results, bank: FeatureBank, reference: str,
                               args: argparse.Namespace, journal: Journal) -> None:
    """Absolute vs relative temperature, clean and under an ambient shift.

    The acquisition log shows the nine recordings were made across one
    afternoon in the order F0,F1,F2,F6,F7,F8,F3,F4,F5 while the rig heated and
    cooled, so an absolute temperature partly encodes the time of day rather
    than the fault. Subtracting the three-bridge mean removes any common-mode
    thermal offset and leaves only *which* bridge is hot.
    """
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = evaluation_folds(wd, args)
    shifts = ["clean", "ambient_+3", "ambient_+5", "ambient_+10", "ambient_-5"]
    pert_mats = {p: bank.get(PRIMARY_WINDOW_S, p) for p in shifts}

    def job(pool_name: str):
        cols = pool_indices(BLOCK_POOLS[pool_name])
        fitted = [tagged_fit(reference,
                             model_zoo(derive_seed("tempabl", reference, fi))[reference],
                             wd.X[np.ix_(fold.train, cols)], wd.y[fold.train])
                  for fi, fold in enumerate(folds)]
        out_rows, out_scores = [], {}
        for pert in shifts:
            wp = pert_mats[pert]
            scores = []
            for fi, fold in enumerate(folds):
                te = (fold.test if wp.X.shape[0] == wd.X.shape[0]
                      else test_indices_on(wp, fold))
                pred = tagged_predict(fitted[fi], wp.X[np.ix_(te, cols)])
                scores.append(evaluate_predictions(wp.y[te], pred))
            sdf = pd.DataFrame(scores)
            out_scores[(pool_name, pert)] = sdf["macro_f1"].to_numpy()
            out_rows.append(summarise_cv(
                sdf.assign(fit_predict_s=0.0),
                temperature_representation=pool_name, n_features=len(cols),
                perturbation=pert,
                perturbation_description=PERTURBATION_DESCRIPTION[pert],
                model=reference))
        return out_rows, out_scores

    results = parallel_map(
        [delayed(job)(pn) for pn in ["absolute_T", "relative_T", "both_T"]],
        min(3, args.jobs), journal, "temperature ablation")
    rows: List[Dict[str, Any]] = []
    fold_scores: Dict[Tuple[str, str], np.ndarray] = {}
    for rws, scs in results:
        rows.extend(rws)
        fold_scores.update(scs)
    for pn in ["absolute_T", "relative_T", "both_T"]:
        cl = [r for r in rows if r["temperature_representation"] == pn
              and r["perturbation"] == "clean"]
        hi = [r for r in rows if r["temperature_representation"] == pn
              and r["perturbation"] == "ambient_+10"]
        if cl and hi:
            journal.log(f"  {pn:12s} clean={cl[0]['macro_f1_mean']:.4f}  "
                        f"+10C={hi[0]['macro_f1_mean']:.4f}")

    df = pd.DataFrame(rows)
    res.put("09_Temperature_Representation", df)
    res.arrays["temp_fold_scores"] = fold_scores
    piv = df.pivot_table(index="perturbation", columns="temperature_representation",
                         values="macro_f1_mean")
    res.put("09b_Temperature_Pivot", piv.reset_index())


def stage_surrogate_fidelity(res: Results, bank: FeatureBank, args: argparse.Namespace,
                             journal: Journal) -> None:
    """
    Compare the search surrogate against the XGBoost evaluator used by the
    earlier papers, and report what the comparison actually shows.

    This is not a rubber stamp. The informative statistic is not whether the two
    agree, but whether each surrogate's fitness tracks subset informativeness at
    all: a candidate subset with more of the discriminative features should
    score higher. Masks are therefore drawn across densities from 0.04 to 0.95,
    because uniformly dense random masks all saturate on clean data and a rank
    correlation computed over them measures nothing.

    On this dataset the two do NOT agree, and the reason is diagnostic rather
    than ambiguous: with roughly 560 inner-training rows and up to 81 columns,
    the boosted evaluator becomes unstable on the larger subsets - its clean
    macro F1 falls back to 0.75-0.87 where the tree ensemble reaches 1.0 - so
    its ranking reflects its own variance. The reported monotonicity
    coefficients make that visible, and the substitution rests on it together
    with the thirty-fold speed difference. Either way the surrogate only RANKS
    candidates: every number reported in the paper comes from the full model zoo
    evaluated under the outer blocked protocol.
    """
    from scipy.stats import kendalltau, spearmanr

    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = blocked_purged_splits(wd)
    pool = pool_indices(BLOCK_POOLS["all_blocks"])
    n_masks = tiered(args, 8, 14, 30)
    rng = np.random.default_rng(derive_seed("fidelity", GLOBAL_SEED))

    densities = np.linspace(0.04, 0.95, n_masks)
    masks = np.zeros((n_masks, len(pool)), dtype=np.uint8)
    for i, d in enumerate(densities):
        k = max(1, int(round(d * len(pool))))
        masks[i, rng.choice(len(pool), size=k, replace=False)] = 1

    fast = FitnessEvaluator(bank, PRIMARY_WINDOW_S, folds[0], pool,
                            seed=1, budget=n_masks + 5,
                            surrogate=surrogate_factory)
    slow = FitnessEvaluator(bank, PRIMARY_WINDOW_S, folds[0], pool,
                            seed=1, budget=n_masks + 5,
                            surrogate=reference_surrogate_factory)
    rows = []
    for i in range(n_masks):
        a_ = fast.parts(masks[i])
        b_ = slow.parts(masks[i])
        rows.append({
            "mask_id": i, "n_features": a_.n_features,
            "search_surrogate": surrogate_factory(0).__class__.__name__,
            "phi_search_surrogate": round(a_.phi, 5),
            "macro_f1_search_surrogate": round(a_.macro_f1, 4),
            "robustness_search_surrogate": round(a_.robust, 4),
            "reference_surrogate": reference_surrogate_factory(0).__class__.__name__,
            "phi_reference": round(b_.phi, 5),
            "macro_f1_reference": round(b_.macro_f1, 4),
            "robustness_reference": round(b_.robust, 4),
        })
    df = pd.DataFrame(rows)

    nf = df["n_features"].to_numpy()
    mono_fast = spearmanr(nf, df["phi_search_surrogate"])
    mono_slow = spearmanr(nf, df["phi_reference"])
    agree = spearmanr(df["phi_search_surrogate"], df["phi_reference"])
    tau = kendalltau(df["phi_search_surrogate"], df["phi_reference"])
    sat_fast = int((df["macro_f1_search_surrogate"] >= 0.999).sum())
    sat_slow = int((df["macro_f1_reference"] >= 0.999).sum())
    res.put("10_Surrogate_Comparison", df)

    verdict = ("the search surrogate's fitness increases monotonically with "
               "subset informativeness while the boosted reference does not, "
               "so the reference is the less reliable evaluator on this sample "
               "size"
               if mono_fast.statistic > mono_slow.statistic + 0.2 else
               "the two surrogates behave comparably")
    summary = pd.DataFrame([
        {"quantity": "monotonicity of the SEARCH surrogate "
                     "(Spearman of fitness vs subset size)",
         "value": round(float(mono_fast.statistic), 4),
         "p_value": float(mono_fast.pvalue),
         "reading": "higher is better: fitness should rise as informative "
                    "features are added"},
        {"quantity": "monotonicity of the REFERENCE (XGBoost) surrogate",
         "value": round(float(mono_slow.statistic), 4),
         "p_value": float(mono_slow.pvalue),
         "reading": "compare with the row above"},
        {"quantity": "agreement between the two (Spearman of the two fitnesses)",
         "value": round(float(agree.statistic), 4),
         "p_value": float(agree.pvalue),
         "reading": "reported for completeness; low agreement here reflects "
                    "reference instability, not search-surrogate error"},
        {"quantity": "agreement (Kendall tau)",
         "value": round(float(tau.statistic), 4), "p_value": float(tau.pvalue),
         "reading": ""},
        {"quantity": "masks on which the search surrogate reached macro F1 >= 0.999",
         "value": f"{sat_fast} of {n_masks}", "p_value": np.nan,
         "reading": "clean accuracy saturates, which is why the objective "
                    "carries worst-class and robustness terms"},
        {"quantity": "masks on which the reference reached macro F1 >= 0.999",
         "value": f"{sat_slow} of {n_masks}", "p_value": np.nan,
         "reading": "a competent evaluator should saturate at least as often"},
        {"quantity": "verdict", "value": verdict, "p_value": np.nan,
         "reading": "the substitution also buys a ~30x speed-up; the surrogate "
                    "only ranks candidates, and all reported numbers come from "
                    "the full model zoo"},
    ])
    res.put("10b_Surrogate_Verdict", summary)
    res.scalars["surrogate_monotonicity_search"] = round(float(mono_fast.statistic), 4)
    res.scalars["surrogate_monotonicity_reference"] = round(float(mono_slow.statistic), 4)
    res.scalars["surrogate_agreement_spearman"] = round(float(agree.statistic), 4)
    res.scalars["surrogate_verdict"] = verdict
    journal.log(f"  surrogate monotonicity (fitness vs subset size): "
                f"search={mono_fast.statistic:+.3f}, "
                f"reference={mono_slow.statistic:+.3f}; "
                f"agreement rho={agree.statistic:+.3f}")
    journal.log(f"  verdict: {verdict}")


# ==============================================================================
# SECTION 10 - EXPERIMENT STAGES (PART C: selection, tuning, robustness)
# ==============================================================================

def _mask_to_cols(mask: np.ndarray, pool_idx: np.ndarray) -> np.ndarray:
    return pool_idx[np.asarray(mask, dtype=bool)]


def stage_feature_selection(res: Results, bank: FeatureBank, reference: str,
                            args: argparse.Namespace, journal: Journal
                            ) -> Dict[str, np.ndarray]:
    """
    Nested metaheuristic feature selection.

    For every outer fold the search runs on that fold's TRAINING rows only
    (split blocked again into inner train/validation) and the resulting subset
    is then scored on that fold's untouched test rows. This is properly nested:
    no subset is ever evaluated on data that helped choose it. Each
    (method, fold, seed) combination is one independent run, and every method
    receives an identical unique-evaluation budget.

    The earlier papers reported single unseeded runs. Here every method is run
    over several seeds and several folds, and the comparison is made with
    paired tests over those matched runs.
    """
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    all_folds = blocked_purged_splits(wd)
    outer = [f for f in all_folds if f.rep == 0]
    outer = outer[:tiered(args, 1, 2, len(outer))]
    seeds = list(range(1, tiered(args, 1, 2, FS_SEEDS_FULL) + 1))
    budget = tiered(args, 3 * POP_SIZE, FS_BUDGET, FS_BUDGET)
    pool = pool_indices(BLOCK_POOLS["all_blocks"])
    journal.log(f"  nested FS: {len(ALL_FS_METHODS)} methods x {len(outer)} outer folds "
                f"x {len(seeds)} seeds = {len(ALL_FS_METHODS)*len(outer)*len(seeds)} runs, "
                f"budget {budget} unique evaluations each")

    def job(method: str, fold: Fold, fold_i: int, seed: int):
        o = search_once(bank, PRIMARY_WINDOW_S, fold, pool, method, seed, budget)
        cols = _mask_to_cols(o.mask, pool)
        est = model_zoo(derive_seed("fs_eval", reference, fold_i, seed))[reference]
        pred = fit_predict(reference, est,
                           wd.X[np.ix_(fold.train, cols)], wd.y[fold.train],
                           wd.X[np.ix_(fold.test, cols)])
        m = evaluate_predictions(wd.y[fold.test], pred)
        return dict(
            method=method, fold=fold_i, seed=seed,
            fitness_phi=round(o.phi, 5),
            inner_macro_f1=round(o.parts.macro_f1, 4) if o.parts else np.nan,
            inner_min_class_f1=round(o.parts.min_class_f1, 4) if o.parts else np.nan,
            inner_robustness=round(o.parts.robust, 4) if o.parts else np.nan,
            n_features=int(o.mask.sum()),
            n_sensors=len(sensors_required(cols)),
            sensors_used="+".join(sensors_required(cols)),
            unique_evaluations=o.unique_evaluations,
            total_calls=o.total_calls,
            search_seconds=round(o.seconds, 1),
            test_macro_f1=round(m["macro_f1"], 4),
            test_min_class_f1=round(m["min_class_f1"], 4),
            test_accuracy=round(m["accuracy"], 4),
            test_balanced_accuracy=round(m["balanced_accuracy"], 4),
            test_mcc=round(m["mcc"], 4),
            test_missed_fault_rate=round(m["missed_fault_rate"], 4),
            mask="".join(str(int(b)) for b in o.mask),
        ), (method, [float(v) for v in o.history])

    jobs = [delayed(job)(mth, f, fi, sd)
            for mth in ALL_FS_METHODS
            for fi, f in enumerate(outer)
            for sd in seeds]
    returned = parallel_map(jobs, args.jobs, journal, "feature selection")
    rows = [r[0] for r in returned]
    histories: Dict[str, List[List[float]]] = {}
    for _, (mth, hist) in returned:
        histories.setdefault(mth, []).append(hist)
    res.arrays["fs_histories"] = histories
    runs_df = pd.DataFrame(rows)

    # ---- reference subsets: no selection, and the classical filter trio ------
    trad_mask, trad_audit = traditional_feature_selection(wd, outer, pool)
    res.put("11c_TraditionalFS_Audit", trad_audit)

    extra_rows = []
    for label, mask in [("AllFeatures", np.ones(len(pool), dtype=np.uint8)),
                        ("NoDeadSensors",
                         np.isin(pool, pool_indices(BLOCK_POOLS["no_dead"])).astype(np.uint8)),
                        ("TraditionalFS", trad_mask)]:
        cols = _mask_to_cols(mask, pool)
        for fi, f in enumerate(outer):
            est = model_zoo(derive_seed("ref_eval", reference, fi))[reference]
            pred = fit_predict(reference, est,
                               wd.X[np.ix_(f.train, cols)], wd.y[f.train],
                               wd.X[np.ix_(f.test, cols)])
            m = evaluate_predictions(wd.y[f.test], pred)
            extra_rows.append(dict(
                method=label, fold=fi, seed=0, fitness_phi=np.nan,
                inner_macro_f1=np.nan, inner_min_class_f1=np.nan,
                inner_robustness=np.nan,
                n_features=int(mask.sum()), n_sensors=len(sensors_required(cols)),
                sensors_used="+".join(sensors_required(cols)),
                unique_evaluations=0, total_calls=0, search_seconds=0.0,
                test_macro_f1=round(m["macro_f1"], 4),
                test_min_class_f1=round(m["min_class_f1"], 4),
                test_accuracy=round(m["accuracy"], 4),
                test_balanced_accuracy=round(m["balanced_accuracy"], 4),
                test_mcc=round(m["mcc"], 4),
                test_missed_fault_rate=round(m["missed_fault_rate"], 4),
                mask="".join(str(int(b)) for b in mask)))
    runs_df = pd.concat([runs_df, pd.DataFrame(extra_rows)], ignore_index=True)
    res.put("11_FS_Runs", runs_df)

    # ---- per-method summary -------------------------------------------------
    agg = runs_df.groupby("method").agg(
        n_runs=("test_macro_f1", "size"),
        fitness_phi_mean=("fitness_phi", "mean"),
        n_features_mean=("n_features", "mean"),
        n_features_std=("n_features", "std"),
        n_sensors_mean=("n_sensors", "mean"),
        unique_evaluations_mean=("unique_evaluations", "mean"),
        search_seconds_mean=("search_seconds", "mean"),
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),
        test_min_class_f1_mean=("test_min_class_f1", "mean"),
        test_balanced_accuracy_mean=("test_balanced_accuracy", "mean"),
        test_mcc_mean=("test_mcc", "mean"),
        test_missed_fault_rate_mean=("test_missed_fault_rate", "mean"),
        inner_robustness_mean=("inner_robustness", "mean"),
    ).reset_index().round(4).sort_values("test_macro_f1_mean", ascending=False)
    res.put("12_FS_Summary", agg)

    # Selecting the "winner" by its held-out score and then reporting that same
    # score would be selection on the evaluation data. The winner is therefore
    # chosen by mean INNER fitness, which never saw an outer test fold; the
    # held-out ranking is kept alongside as descriptive information only.
    searched = agg[agg["method"].isin(ALL_FS_METHODS)].copy()
    if len(searched) and searched["fitness_phi_mean"].notna().any():
        winner_by_fitness = str(searched.sort_values(
            "fitness_phi_mean", ascending=False).iloc[0]["method"])
    else:
        winner_by_fitness = str(searched.iloc[0]["method"]) if len(searched) \
            else "GA"
    res.scalars["fs_winner_by_inner_fitness"] = winner_by_fitness
    res.scalars["fs_winner_by_heldout_test"] = str(
        searched.iloc[0]["method"]) if len(searched) else winner_by_fitness
    res.put("12b_Selection_Rule", pd.DataFrame([{
        "quantity": "selector used downstream",
        "value": winner_by_fitness,
        "chosen_by": "highest mean inner fitness Phi (never sees an outer test fold)",
        "why": "choosing by held-out score and then reporting that score would "
               "be selection on the evaluation data",
    }, {
        "quantity": "selector that happened to score best on held-out folds",
        "value": res.scalars["fs_winner_by_heldout_test"],
        "chosen_by": "mean held-out macro F1",
        "why": "reported as descriptive information only; not used to pick the "
               "final configuration",
    }]))

    # ---- stability selection: consensus subset per method -------------------
    names = [FEATURE_SPECS[i].name for i in pool]
    freq_rows = []
    consensus: Dict[str, np.ndarray] = {}
    # The AllFeatures / NoDeadSensors / TraditionalFS rows are fixed reference
    # subsets, not searches, so a "consensus" over them would just duplicate
    # them under a misleading name.
    for mth, g in runs_df[runs_df["method"].isin(ALL_FS_METHODS)].groupby("method"):
        M = np.array([[int(ch) for ch in m] for m in g["mask"]], dtype=float)
        freq = M.mean(axis=0)
        sel = (freq >= 0.5).astype(np.uint8)
        if sel.sum() == 0:                                  # keep the top few
            sel = np.zeros_like(sel)
            sel[np.argsort(-freq)[:3]] = 1
        consensus[mth] = sel
        for j, nm in enumerate(names):
            freq_rows.append({"method": mth, "feature": nm,
                              "block": FEATURE_SPECS[pool[j]].block,
                              "selection_frequency": round(float(freq[j]), 3),
                              "in_consensus": bool(sel[j])})
    res.put("13_Feature_Selection_Frequency", pd.DataFrame(freq_rows))

    cons_rows = []
    for mth, sel in consensus.items():
        cols = _mask_to_cols(sel, pool)
        cons_rows.append({
            "method": mth, "n_features": int(sel.sum()),
            "n_sensors": len(sensors_required(cols)),
            "sensors": "+".join(sensors_required(cols)),
            "features": ", ".join(FEATURE_SPECS[i].name for i in cols),
        })
    res.put("13b_Consensus_Subsets", pd.DataFrame(cons_rows))
    res.arrays["fs_pool"] = pool
    res.arrays["fs_consensus"] = consensus
    res.arrays["fs_outer_folds"] = outer

    res.scalars["fs_winner"] = winner_by_fitness
    wrow = agg[agg["method"] == winner_by_fitness].iloc[0]
    journal.log(f"  selector carried forward (best INNER fitness): "
                f"{winner_by_fitness} -> held-out macro F1 "
                f"{wrow['test_macro_f1_mean']:.4f}, "
                f"{wrow['n_features_mean']:.1f} features, "
                f"{wrow['n_sensors_mean']:.1f} sensors")
    journal.log(f"  (best on held-out folds was "
                f"{res.scalars['fs_winner_by_heldout_test']}, reported "
                f"descriptively only)")
    return consensus


def stage_weight_sensitivity(res: Results, bank: FeatureBank, reference: str,
                             args: argparse.Namespace, journal: Journal) -> None:
    """Does the robustness term actually drive the selection?

    The same optimisers are re-run under three objective weightings, from
    accuracy-only to robustness-heavy. If the chosen subsets and their sensor
    counts do not move, the robustness term is decoration and should be dropped.
    """
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = [f for f in blocked_purged_splits(wd) if f.rep == 0]
    fold = folds[0]
    pool = pool_indices(BLOCK_POOLS["all_blocks"])
    seeds = [1, 2] if args.full else [1]
    methods = list(STANDALONE_OPTIMIZERS)
    ws_budget = tiered(args, 3 * POP_SIZE, FS_BUDGET, FS_BUDGET)
    if tier(args) == "smoke":
        methods = methods[:2]

    def job(variant: str, weights: dict, method: str, seed: int):
        ev = FitnessEvaluator(bank, PRIMARY_WINDOW_S, fold, pool,
                              seed=derive_seed("ws", seed, method, variant),
                              budget=ws_budget, **weights)
        rng = np.random.default_rng(derive_seed("wsrng", seed, method, variant))
        try:
            mask, _ = STANDALONE_OPTIMIZERS[method](ev, rng)
        except BudgetExhausted:
            mask = ev.best_mask if ev.best_mask is not None else \
                _random_population(rng, 1, ev.n_pool)[0]
        mask = np.asarray(mask, dtype=np.uint8)
        cols = _mask_to_cols(mask, pool)
        est = model_zoo(derive_seed("wsm", reference, seed))[reference]
        pred = fit_predict(reference, est,
                           wd.X[np.ix_(fold.train, cols)], wd.y[fold.train],
                           wd.X[np.ix_(fold.test, cols)])
        m = evaluate_predictions(wd.y[fold.test], pred)
        blocks = pd.Series([FEATURE_SPECS[i].block for i in cols]).value_counts()
        return dict(weighting=variant, method=method, seed=seed,
                    w_macro=weights["w_macro"], w_mincls=weights["w_mincls"],
                    w_robust=weights["w_robust"],
                    n_features=int(mask.sum()),
                    n_sensors=len(sensors_required(cols)),
                    sensors="+".join(sensors_required(cols)),
                    n_abs_temp_features=int(blocks.get("abs_temp", 0)),
                    n_rel_temp_features=int(blocks.get("rel_temp", 0)),
                    n_dead_sensor_features=int(blocks.get("dead", 0)),
                    test_macro_f1=round(m["macro_f1"], 4))

    jobs = [delayed(job)(v, w, mth, sd)
            for v, w in FITNESS_WEIGHT_VARIANTS.items()
            for mth in methods for sd in seeds]
    rows = parallel_map(jobs, args.jobs, journal, "weight sensitivity")
    df = pd.DataFrame(rows)
    res.put("14_Objective_Sensitivity", df)
    piv = df.groupby("weighting").agg(
        n_features=("n_features", "mean"), n_sensors=("n_sensors", "mean"),
        abs_temp_features=("n_abs_temp_features", "mean"),
        rel_temp_features=("n_rel_temp_features", "mean"),
        dead_features=("n_dead_sensor_features", "mean"),
        test_macro_f1=("test_macro_f1", "mean")).round(2).reset_index()
    res.put("14b_Objective_Sensitivity_Pivot", piv)
    journal.log("  objective sensitivity (mean over optimisers and seeds):")
    for _, r in piv.iterrows():
        journal.log(f"    {r['weighting']:18s} {r['n_features']:5.1f} feats  "
                    f"{r['n_sensors']:4.1f} sensors  "
                    f"abs_T={r['abs_temp_features']:4.1f} rel_T={r['rel_temp_features']:4.1f} "
                    f"dead={r['dead_features']:4.1f}")


# ------------------------------------------------------------------------------
# Hyperparameter optimisation
# ------------------------------------------------------------------------------

HP_SPACES: Dict[str, List[dict]] = {
    "RandomForest": [
        dict(name="n_estimators", kind="int", lo=100, hi=600),
        dict(name="max_depth", kind="int", lo=3, hi=30),
        dict(name="min_samples_leaf", kind="int", lo=1, hi=8),
        dict(name="max_features", kind="float", lo=0.1, hi=1.0),
    ],
    "ExtraTrees": [
        dict(name="n_estimators", kind="int", lo=100, hi=600),
        dict(name="max_depth", kind="int", lo=3, hi=30),
        dict(name="min_samples_leaf", kind="int", lo=1, hi=8),
        dict(name="max_features", kind="float", lo=0.1, hi=1.0),
    ],
    "HistGradientBoosting": [
        dict(name="max_iter", kind="int", lo=60, hi=400),
        dict(name="learning_rate", kind="logfloat", lo=0.01, hi=0.5),
        dict(name="max_leaf_nodes", kind="int", lo=8, hi=64),
        dict(name="min_samples_leaf", kind="int", lo=2, hi=30),
        dict(name="l2_regularization", kind="logfloat", lo=1e-6, hi=1.0),
    ],
    "XGBoost": [
        dict(name="n_estimators", kind="int", lo=60, hi=400),
        dict(name="max_depth", kind="int", lo=2, hi=10),
        dict(name="learning_rate", kind="logfloat", lo=0.01, hi=0.5),
        dict(name="subsample", kind="float", lo=0.5, hi=1.0),
        dict(name="colsample_bytree", kind="float", lo=0.4, hi=1.0),
        dict(name="min_child_weight", kind="int", lo=1, hi=10),
    ],
    "LightGBM": [
        dict(name="n_estimators", kind="int", lo=60, hi=400),
        dict(name="num_leaves", kind="int", lo=8, hi=80),
        dict(name="learning_rate", kind="logfloat", lo=0.01, hi=0.5),
        dict(name="min_child_samples", kind="int", lo=2, hi=40),
    ],
    "SVM-RBF": [
        dict(name="C", kind="logfloat", lo=0.1, hi=1000.0),
        dict(name="gamma", kind="logfloat", lo=1e-4, hi=1.0),
    ],
    "kNN": [
        dict(name="n_neighbors", kind="int", lo=1, hi=25),
        dict(name="p", kind="int", lo=1, hi=2),
    ],
    "DecisionTree": [
        dict(name="max_depth", kind="int", lo=2, hi=30),
        dict(name="min_samples_leaf", kind="int", lo=1, hi=20),
    ],
    "Stacking": [
        dict(name="rf__n_estimators", kind="int", lo=80, hi=400),
        dict(name="rf__max_depth", kind="int", lo=4, hi=30),
        dict(name="et__n_estimators", kind="int", lo=80, hi=400),
        dict(name="hgb__max_iter", kind="int", lo=60, hi=300),
        dict(name="final_estimator__C", kind="logfloat", lo=0.01, hi=100.0),
    ],
    "BalancedRandomForest": [
        dict(name="n_estimators", kind="int", lo=100, hi=600),
        dict(name="max_depth", kind="int", lo=3, hi=30),
        dict(name="min_samples_leaf", kind="int", lo=1, hi=8),
    ],
}


def hp_decode(space: List[dict], vec: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for d, u in zip(space, np.clip(np.asarray(vec, dtype=float), 0.0, 1.0)):
        if d["kind"] == "int":
            out[d["name"]] = int(round(d["lo"] + u * (d["hi"] - d["lo"])))
        elif d["kind"] == "logfloat":
            lo, hi = math.log(d["lo"]), math.log(d["hi"])
            out[d["name"]] = float(math.exp(lo + u * (hi - lo)))
        else:
            out[d["name"]] = float(d["lo"] + u * (d["hi"] - d["lo"]))
    return out


def hp_build(model_name: str, params: Dict[str, Any], seed: int):
    base = model_zoo(seed)[model_name]
    if isinstance(base, Pipeline):
        base = clone(base)
        base.set_params(**{f"clf__{k}": v for k, v in params.items()})
        return base
    base = clone(base)
    base.set_params(**params)
    return base


def stage_hyperparameters(res: Results, bank: FeatureBank, reference: str,
                          consensus: Dict[str, np.ndarray],
                          args: argparse.Namespace, journal: Journal) -> Dict[str, Any]:
    """
    Metaheuristic hyperparameter tuning against random search at a MATCHED
    budget, on the selected subset, scored on an inner blocked split.

    The budget is kept deliberately small. With roughly a thousand windows,
    stacking an optimiser on top of an optimiser starts fitting the protocol
    rather than the physics, and a gain that random search matches at the same
    budget is not a gain. Reporting the matched-budget comparison is what makes
    the claim checkable either way.
    """
    space = HP_SPACES.get(reference)
    if space is None:
        journal.warn(f"no hyperparameter space defined for {reference}; "
                     "tuning stage falls back to RandomForest")
        reference = "RandomForest"
        space = HP_SPACES[reference]

    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = [f for f in blocked_purged_splits(wd) if f.rep == 0]
    pool = res.arrays["fs_pool"]
    winner = res.scalars.get("fs_winner", "GA")
    sel = consensus.get(winner, np.ones(len(pool), dtype=np.uint8))
    cols = _mask_to_cols(sel, pool)
    budget = tiered(args, HP_BUDGET_SMOKE, HP_BUDGET_QUICK, HP_BUDGET_FULL)
    d = len(space)

    def inner_score(vec: np.ndarray, fold: Fold, seed: int) -> float:
        params = hp_decode(space, vec)
        sub_tr, sub_va = inner_split(wd, fold.train)
        est = hp_build(reference, params, seed)
        try:
            pred = fit_predict(reference, est,
                               wd.X[np.ix_(sub_tr, cols)], wd.y[sub_tr],
                               wd.X[np.ix_(sub_va, cols)])
        except Exception:                                      # noqa: BLE001
            return -1.0
        return float(f1_score(wd.y[sub_va], pred, labels=CLASSES,
                              average="macro", zero_division=0))

    def real_ga(fold: Fold, seed: int) -> Tuple[np.ndarray, float, int]:
        rng = np.random.default_rng(derive_seed("hpga", seed))
        pop = 12
        iters = max(1, budget // pop - 1)
        P = rng.random((pop, d))
        f = np.array([inner_score(P[i], fold, seed) for i in range(pop)])
        used = pop
        for _ in range(iters):
            elite = P[int(np.argmax(f))].copy()
            new = [elite]
            while len(new) < pop:
                i1, i2 = rng.integers(pop), rng.integers(pop)
                a = P[i1] if f[i1] >= f[i2] else P[i2]
                i3, i4 = rng.integers(pop), rng.integers(pop)
                b = P[i3] if f[i3] >= f[i4] else P[i4]
                alpha = rng.random(d)
                child = alpha * a + (1 - alpha) * b
                mut = rng.random(d) < 0.2
                child[mut] = np.clip(child[mut] + rng.normal(0, 0.15, mut.sum()), 0, 1)
                new.append(child)
            P = np.array(new[:pop])
            f = np.array([inner_score(P[i], fold, seed) for i in range(pop)])
            used += pop
        return P[int(np.argmax(f))], float(f.max()), used

    def real_pso(fold: Fold, seed: int) -> Tuple[np.ndarray, float, int]:
        rng = np.random.default_rng(derive_seed("hppso", seed))
        pop = 12
        iters = max(1, budget // pop - 1)
        X = rng.random((pop, d))
        V = rng.normal(0, 0.1, (pop, d))
        f = np.array([inner_score(X[i], fold, seed) for i in range(pop)])
        used = pop
        pb, pbf = X.copy(), f.copy()
        g = int(np.argmax(f))
        gb, gbf = X[g].copy(), float(f[g])
        for _ in range(iters):
            r1, r2 = rng.random((pop, d)), rng.random((pop, d))
            V = 0.6 * V + 1.4 * r1 * (pb - X) + 1.4 * r2 * (gb[None, :] - X)
            X = np.clip(X + V, 0.0, 1.0)
            f = np.array([inner_score(X[i], fold, seed) for i in range(pop)])
            used += pop
            imp = f > pbf
            pb[imp], pbf[imp] = X[imp], f[imp]
            if f.max() > gbf:
                gb, gbf = X[int(np.argmax(f))].copy(), float(f.max())
        return gb, gbf, used

    def random_search(fold: Fold, seed: int) -> Tuple[np.ndarray, float, int]:
        rng = np.random.default_rng(derive_seed("hprs", seed))
        best, bestf = None, -np.inf
        for _ in range(budget):
            v = rng.random(d)
            s = inner_score(v, fold, seed)
            if s > bestf:
                best, bestf = v, s
        return best, float(bestf), budget

    searchers = {"GA": real_ga, "PSO": real_pso, "RandomSearch": random_search}
    seeds = [1, 2, 3] if args.full else [1]

    def job(name: str, fn, fold: Fold, fold_i: int, seed: int):
        t0 = time.time()
        vec, inner, used = fn(fold, seed)
        params = hp_decode(space, vec)
        est = hp_build(reference, params, derive_seed("hpfinal", seed))
        pred = fit_predict(reference, est,
                           wd.X[np.ix_(fold.train, cols)], wd.y[fold.train],
                           wd.X[np.ix_(fold.test, cols)])
        m = evaluate_predictions(wd.y[fold.test], pred)
        return dict(searcher=name, model=reference, fold=fold_i, seed=seed,
                    budget_evaluations=used,
                    inner_macro_f1=round(inner, 4),
                    test_macro_f1=round(m["macro_f1"], 4),
                    test_min_class_f1=round(m["min_class_f1"], 4),
                    test_mcc=round(m["mcc"], 4),
                    seconds=round(time.time() - t0, 1),
                    **{f"hp_{k}": (round(v, 5) if isinstance(v, float) else v)
                       for k, v in params.items()})

    use_folds = folds[:tiered(args, 1, 2, len(folds))]
    jobs = [delayed(job)(nm, fn, f, fi, sd)
            for nm, fn in searchers.items()
            for fi, f in enumerate(use_folds) for sd in seeds]
    rows = parallel_map(jobs, args.jobs, journal, "hyperparameters")
    df = pd.DataFrame(rows)
    res.put("15_Hyperparameter_Runs", df)

    # default (untuned) reference on the same subset and folds
    base_rows = []
    for fi, f in enumerate(use_folds):
        est = model_zoo(derive_seed("hpdef", fi))[reference]
        pred = fit_predict(reference, est,
                           wd.X[np.ix_(f.train, cols)], wd.y[f.train],
                           wd.X[np.ix_(f.test, cols)])
        m = evaluate_predictions(wd.y[f.test], pred)
        base_rows.append(dict(searcher="Defaults", model=reference, fold=fi, seed=0,
                              budget_evaluations=0, inner_macro_f1=np.nan,
                              test_macro_f1=round(m["macro_f1"], 4),
                              test_min_class_f1=round(m["min_class_f1"], 4),
                              test_mcc=round(m["mcc"], 4), seconds=0.0))
    allrows = pd.concat([df, pd.DataFrame(base_rows)], ignore_index=True)
    summ = allrows.groupby("searcher").agg(
        n_runs=("test_macro_f1", "size"),
        budget_evaluations=("budget_evaluations", "mean"),
        inner_macro_f1_mean=("inner_macro_f1", "mean"),
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),
        test_mcc_mean=("test_mcc", "mean"),
        seconds_mean=("seconds", "mean")).round(4).reset_index()
    res.put("15b_Hyperparameter_Summary", summ)

    best = df.sort_values("inner_macro_f1", ascending=False)
    tuned = {k[3:]: v for k, v in best.iloc[0].items() if str(k).startswith("hp_")} \
        if len(best) else {}
    res.scalars["tuned_model"] = reference
    res.scalars["tuned_params"] = tuned
    res.put("15c_Tuning_Applicability", pd.DataFrame([{
        "reference_classifier": res.scalars.get("reference_model"),
        "model_actually_tuned": reference,
        "tuned_configuration_applies_to_final_model":
            reference == res.scalars.get("reference_model"),
        "note": ("the tuned configuration is applied to the final model"
                 if reference == res.scalars.get("reference_model") else
                 "no hyperparameter space is defined for the reference "
                 "classifier, so tuning was run on a stand-in and the final "
                 "model keeps its default configuration"),
    }]))
    journal.log(f"  tuning summary: " + "; ".join(
        f"{r['searcher']}={r['test_macro_f1_mean']:.4f}" for _, r in summ.iterrows()))
    return tuned


def stage_imbalance(res: Results, bank: FeatureBank, reference: str,
                    consensus: Dict[str, np.ndarray],
                    args: argparse.Namespace, journal: Journal) -> None:
    """
    Seven imbalance treatments on the selected subset.

    This stage is expected to come out flat, and the reason is worth reporting.
    Resampling helps when the rare classes are the hard ones. Here they are the
    easy ones: F4 and F5 are the smallest conditions but their phase current
    collapses to roughly an eighth of healthy, so they separate trivially. The
    residual error is F0 against F1 and F2 - a LARGE class confused with a
    MEDIUM one, which no amount of rebalancing addresses.

    Every resampler is fitted inside the training rows of each fold only.
    """
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = evaluation_folds(wd, args)
    pool = res.arrays["fs_pool"]
    winner = res.scalars.get("fs_winner", "GA")
    subsets = {
        f"selected ({winner})": _mask_to_cols(consensus.get(
            winner, np.ones(len(pool), dtype=np.uint8)), pool),
        "all features": pool_indices(BLOCK_POOLS["no_dead"]),
    }
    treatments = RESAMPLERS if HAS_IMB else ["none", "class_weight"]
    if tier(args) == "smoke":
        treatments = ["none", "class_weight", "SMOTE"] if HAS_IMB else treatments
    if not HAS_IMB:
        journal.warn("imbalanced-learn not installed: only 'none' and "
                     "'class_weight' evaluated")

    def job(subset_name: str, cols: np.ndarray, treatment: str):
        mname = reference
        if treatment == "none":
            base = model_zoo(0)[mname]
            unweighted = None
            try:
                params = base.get_params()
                if "class_weight" in params:
                    unweighted = {"class_weight": None}
                elif "clf__class_weight" in params:
                    unweighted = {"clf__class_weight": None}
            except Exception:                                  # noqa: BLE001
                pass
            rows = []
            for fi, f in enumerate(folds):
                est = model_zoo(derive_seed("imb", mname, fi))[mname]
                if unweighted:
                    est = clone(est)
                    est.set_params(**unweighted)
                pred = fit_predict(mname, est,
                                   wd.X[np.ix_(f.train, cols)], wd.y[f.train],
                                   wd.X[np.ix_(f.test, cols)])
                m = evaluate_predictions(wd.y[f.test], pred)
                m["fit_predict_s"] = 0.0
                rows.append(m)
            df = pd.DataFrame(rows)
        else:
            df, _, _ = cv_evaluate(
                wd, folds, mname, cols=cols,
                resampler=None if treatment == "class_weight" else treatment)
        return summarise_cv(df, subset=subset_name, treatment=treatment,
                            n_features=len(cols), model=reference)

    jobs = [delayed(job)(sn, cols, t)
            for sn, cols in subsets.items() for t in treatments]
    rows = parallel_map(jobs, args.jobs, journal, "imbalance")
    df = pd.DataFrame(rows).sort_values(["subset", "macro_f1_mean"],
                                        ascending=[True, False])
    res.put("16_Imbalance_Treatments", df)
    spread = float(df.groupby("subset")["macro_f1_mean"].agg(lambda s: s.max() - s.min()).max())
    res.scalars["imbalance_spread_macro_f1"] = round(spread, 4)
    journal.log(f"  best-to-worst spread across treatments: {spread:.4f} macro F1")


def stage_robustness(res: Results, bank: FeatureBank, reference: str,
                     consensus: Dict[str, np.ndarray],
                     args: argparse.Namespace, journal: Journal) -> None:
    """
    The stress battery - the real evaluation.

    Each candidate subset is fitted once per fold on clean training data, then
    asked to predict from perturbed sensor streams. Perturbations are injected
    into the raw ADC signal and the features recomputed, so a gain error or a
    failed sensor propagates the way it physically would.

    The table separates HELD-OUT perturbations from the four the search
    optimised against. Only the held-out block supports a robustness claim.
    """
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = evaluation_folds(wd, args)
    pool = res.arrays["fs_pool"]

    subsets: Dict[str, np.ndarray] = {
        "AllFeatures(81)": pool,
        "NoDeadSensors": pool_indices(BLOCK_POOLS["no_dead"]),
        "AbsoluteTemp": pool_indices(BLOCK_POOLS["absolute_T"]),
        "RelativeTemp": pool_indices(BLOCK_POOLS["relative_T"]),
    }
    for mth, sel in consensus.items():
        subsets[f"consensus:{mth}"] = _mask_to_cols(sel, pool)

    perts = PERTURBATIONS if args.full else (
        ["clean", "ambient_+5", "noise_0.20", "drop_T2", "downsample_2"]
        + FITNESS_ROBUST_SET)
    if tier(args) == "smoke":
        # the offset-jitter column must be present even in smoke mode, because
        # the confound screen and the final-model gate both depend on it
        perts = (["clean", "ambient_+5", "noise_0.20", "recording_offset_T_strong"]
                 + FITNESS_ROBUST_SET[:2])
        keep = f"consensus:{res.scalars.get('fs_winner', '')}"
        trimmed = dict(list(subsets.items())[:4])
        if keep in subsets:
            trimmed[keep] = subsets[keep]
        subsets = trimmed
    pert_mats = {p: bank.get(PRIMARY_WINDOW_S, p) for p in perts}

    # v3: the screen's jitter is calibrated on the genuine thermal signal
    # BEFORE any candidate is scored, then every verdict is a mean over draws
    sigma_gate = calibrate_screen(res, bank, reference, args, journal)
    k_draws = SCREEN_DRAWS[tier(args)]
    gate_draws = screen_draws(bank.runs, bank.fs, list(TEMP_SENSORS),
                              sigma_gate, k_draws, wd)
    ref_draws = (gate_draws if sigma_gate == SCREEN_REFERENCE_SIGMA else
                 screen_draws(bank.runs, bank.fs, list(TEMP_SENSORS),
                              SCREEN_REFERENCE_SIGMA, k_draws, wd))

    def job(sname: str, cols: np.ndarray):
        fitted = []
        for fi, f in enumerate(folds):
            est = model_zoo(derive_seed("rob", reference, fi))[reference]
            fitted.append(tagged_fit(reference, est,
                                     wd.X[np.ix_(f.train, cols)], wd.y[f.train]))
        out = []
        for p in perts:
            wp = pert_mats[p]
            scores = []
            for fi, f in enumerate(folds):
                te = (f.test if wp.X.shape[0] == wd.X.shape[0]
                      else test_indices_on(wp, f))
                pred = tagged_predict(fitted[fi], wp.X[np.ix_(te, cols)])
                scores.append(evaluate_predictions(wp.y[te], pred))
            sdf = pd.DataFrame(scores).assign(fit_predict_s=0.0)
            out.append(summarise_cv(
                sdf, subset=sname, n_features=len(cols),
                n_sensors=len(sensors_required(cols)),
                perturbation=p,
                perturbation_description=PERTURBATION_DESCRIPTION[p],
                used_by_search=(p in FITNESS_ROBUST_SET),
                model=reference))
        clean_f1, d_gate = multi_draw_drop(fitted, folds, cols, wd, gate_draws)
        _, d_ref = multi_draw_drop(fitted, folds, cols, wd, ref_draws)
        srow = dict(
            subset=sname, n_features=int(len(cols)),
            clean_macro_f1=round(clean_f1, 4),
            under_offset_jitter=round(clean_f1 - float(d_gate.mean()), 4),
            confound_drop=round(float(d_gate.mean()), 4),
            confound_drop_sd=round(float(d_gate.std(ddof=1)) if len(d_gate) > 1
                                   else 0.0, 4),
            confound_drop_max=round(float(d_gate.max()), 4),
            fail_rate_across_draws=round(float((d_gate > CONFOUND_DROP_LIMIT).mean()), 4),
            passes_confound_screen=bool(d_gate.mean() <= CONFOUND_DROP_LIMIT),
            sigma_gate=sigma_gate, n_draws=int(len(d_gate)),
            drop_at_sigma16_mean=round(float(d_ref.mean()), 4),
            fail_rate_at_sigma16=round(float((d_ref > CONFOUND_DROP_LIMIT).mean()), 4),
            passes_at_sigma16=bool(d_ref.mean() <= CONFOUND_DROP_LIMIT))
        return out, srow

    jobs = [delayed(job)(sn, cols) for sn, cols in subsets.items()]
    nested = parallel_map(jobs, args.jobs, journal, "robustness battery")
    rows = [r for group, _ in nested for r in group]
    screen_rows = [srow for _, srow in nested]
    df = pd.DataFrame(rows)
    res.put("17_Robustness_Battery", df)

    piv_all = df.pivot_table(index="subset", columns="perturbation",
                             values="macro_f1_mean")
    heldout = df[~df["used_by_search"]]
    piv = heldout.pivot_table(index="subset", columns="perturbation",
                              values="macro_f1_mean")
    clean_col = piv["clean"] if "clean" in piv else piv.mean(axis=1)
    summary = pd.DataFrame({
        "clean_macro_f1": clean_col.round(4),
        "heldout_mean_macro_f1": piv.mean(axis=1).round(4),
        "heldout_worst_macro_f1": piv.min(axis=1).round(4),
        "worst_case_drop": (clean_col - piv.min(axis=1)).round(4),
    })
    meta = df.groupby("subset").agg(n_features=("n_features", "first"),
                                    n_sensors=("n_sensors", "first"))
    summary = meta.join(summary).reset_index().sort_values(
        "heldout_mean_macro_f1", ascending=False)

    # ---- confound screen ----------------------------------------------------
    # A per-recording fingerprint is perfectly stable under noise, gain error
    # and ambient shift, so ordinary robustness rewards it. It cannot survive
    # its own offset being scrambled. This screen is what separates the two.
    # v3: calibrated jitter, mean over independent draws (see SECTION 11a)
    screen = pd.DataFrame(screen_rows)
    jcol = "recording_offset_T_strong"
    if jcol in piv_all.columns and "clean" in piv_all.columns:
        v2 = (piv_all["clean"] - piv_all[jcol]).round(4)
        screen["v2_single_draw_drop"] = screen["subset"].map(v2)
        screen["v2_single_draw_passes"] = (screen["v2_single_draw_drop"]
                                           <= CONFOUND_DROP_LIMIT)
    screen["verdict"] = np.where(
        screen["passes_confound_screen"],
        "survives - the signal is not a recording fingerprint",
        "FAILS - on average most of its accuracy disappears once the "
        "per-recording offset is scrambled, so it is reading the recording, "
        "not the fault")
    screen = screen.sort_values("confound_drop")
    res.put("17d_Confound_Screen", screen)
    summary = summary.merge(
        screen[["subset", "under_offset_jitter", "confound_drop",
                "passes_confound_screen"]], on="subset", how="left")
    n_fail = int((~screen["passes_confound_screen"]).sum())
    res.scalars["n_subsets_failing_confound_screen"] = n_fail
    res.scalars["n_subsets_failing_at_sigma16"] = int((~screen["passes_at_sigma16"]).sum())
    if "v2_single_draw_passes" in screen.columns:
        res.scalars["n_verdicts_changed_vs_v2"] = int(
            (screen["v2_single_draw_passes"] != screen["passes_confound_screen"]).sum())
    journal.log(f"  confound screen (sigma {sigma_gate:g}, mean of {k_draws} draws): "
                f"{n_fail} of {len(screen)} candidate subsets lose more than "
                f"{CONFOUND_DROP_LIMIT:.2f} macro F1 when the per-recording offset "
                f"is scrambled")
    res.put("17b_Robustness_Summary", summary)
    res.put("17c_Robustness_Pivot", piv.round(4).reset_index())
    res.arrays["robustness_subsets"] = subsets

    best = summary.iloc[0]
    res.scalars["most_robust_subset"] = str(best["subset"])
    journal.log(f"  most robust on held-out perturbations: {best['subset']} "
                f"(mean {best['heldout_mean_macro_f1']:.4f}, "
                f"worst {best['heldout_worst_macro_f1']:.4f}, "
                f"{int(best['n_features'])} features, {int(best['n_sensors'])} sensors)")


# ==============================================================================
# SECTION 11a - CALIBRATED MULTI-DRAW CONFOUND SCREEN
# ==============================================================================
#
# v2 judged each subset on ONE random draw of recording offsets: one number per
# thermistor per recording, 27 numbers in all. Re-running that screen over many
# independent draws showed the verdict depends on which draw you happen to
# take, and that at sigma = 16 even the genuine thermal signal can collapse in
# an unlucky draw (healthy F0 carries a weaker copy of F8's temperature
# pattern, so a single coherent offset can move one onto the other).
#
# v3 therefore fixes two things, by rules declared here before any candidate
# is scored:
#
#   1. Many draws. A subset's confound drop is its MEAN drop over
#      SCREEN_DRAWS independent offset draws. It passes when that mean is at
#      most CONFOUND_DROP_LIMIT.
#
#   2. A calibrated magnitude. The jitter is the largest sigma in
#      SCREEN_SIGMA_GRID, capped at SCREEN_SIGMA_MAX (v2's own value), at which
#      the GENUINE thermal signature - relative-temperature features scored on
#      the overheating faults where they are physically informative - still
#      passes, counting up from the smallest sigma and stopping at the first
#      failure. Only that genuine signal is used to choose sigma; no candidate
#      subset plays any part. Phase currents on the electrical faults are
#      scored the same way and reported, but they do not set the gate, because
#      the gate jitters the thermistors only.
#
# The v2 single-draw value and the multi-draw result at sigma = 16 are kept
# beside every verdict, so the change is visible rather than hidden.

SCREEN_SIGMA_GRID_FULL  = [2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
SCREEN_SIGMA_GRID_SMOKE = [4.0, 8.0, 16.0]
SCREEN_SIGMA_MAX        = 16.0
SCREEN_REFERENCE_SIGMA  = 16.0
SCREEN_DRAWS            = {"smoke": 4, "quick": 10, "full": 20}


def jitter_offset(runs: List[RawRun], channels: Sequence[str], sigma: float,
                  seed: int) -> List[RawRun]:
    """The screen's perturbation on arbitrary channels: one independent
    N(0, sigma) offset per channel per recording - the same procedure
    apply_perturbation uses for 'recording_offset_*'."""
    rng = np.random.default_rng(seed)
    idx = [SENSORS.index(c) for c in channels]
    out: List[RawRun] = []
    for run in runs:
        d = run.data.astype(float).copy()
        for ci in idx:
            d[:, ci] += rng.normal(0.0, sigma)
        d = np.clip(np.rint(d), 0.0, ADC_MAX).astype(np.int32)
        out.append(RawRun(label=run.label, source_file=run.source_file,
                          data=d, clock=list(run.clock)))
    return out


def _aligned_or_fail(ref: WindowedData, other: WindowedData, what: str) -> None:
    if (other.X.shape != ref.X.shape or not np.array_equal(other.y, ref.y)
            or not np.array_equal(other.run_id, ref.run_id)):
        raise AssertionError(f"{what} is not row-aligned with the clean features")


def _restrict(wd: WindowedData, classes: Sequence[str]) -> WindowedData:
    m = np.isin(wd.y, list(classes))
    return WindowedData(X=wd.X[m], y=wd.y[m], run_id=wd.run_id[m], pos=wd.pos[m],
                        start=wd.start[m], window_samples=wd.window_samples,
                        window_seconds=wd.window_seconds,
                        stride_samples=wd.stride_samples)


def screen_draws(runs: List[RawRun], fs: float, channels: Sequence[str],
                 sigma: float, n_draws: int, ref: WindowedData,
                 tag: str = "screen_draw") -> List[WindowedData]:
    """n_draws independently jittered feature matrices. Seeds depend only on
    the tag, the channels, sigma and the draw index, so the same draw is
    reproduced wherever it is asked for."""
    key = "+".join(channels)
    out = []
    for k in range(n_draws):
        w = featurise(jitter_offset(runs, channels, sigma,
                                    derive_seed(tag, key, sigma, k)),
                      PRIMARY_WINDOW_S, fs)
        _aligned_or_fail(ref, w, f"screen draw {k} ({key}, sigma {sigma:g})")
        out.append(w)
    return out


def multi_draw_drop(fitted: List[Any], folds: List[Fold], cols: np.ndarray,
                    clean: WindowedData, draws: List[WindowedData]
                    ) -> Tuple[float, np.ndarray]:
    """Clean macro F1 (mean over folds) and the drop under each draw."""
    def score(w: WindowedData) -> float:
        return float(np.mean([evaluate_predictions(
            w.y[f.test], tagged_predict(fitted[fi], w.X[np.ix_(f.test, cols)]))["macro_f1"]
            for fi, f in enumerate(folds)]))
    c = score(clean)
    return c, np.array([c - score(w) for w in draws])


def calibrate_screen(res: Results, bank: FeatureBank, reference: str,
                     args: argparse.Namespace, journal: Journal) -> float:
    """Choose the screen's jitter from the genuine thermal signal alone."""
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    grid = tiered(args, SCREEN_SIGMA_GRID_SMOKE, SCREEN_SIGMA_GRID_FULL,
                  SCREEN_SIGMA_GRID_FULL)
    k_draws = SCREEN_DRAWS[tier(args)]
    arms = {
        "relative_temp_thermal": (pool_indices(["rel_temp"]), THERMAL_CLASSES,
                                  list(TEMP_SENSORS), True),
        "phase_currents_electrical": (pool_indices(["cur_stat", "cur_pair"]),
                                      ELECTRICAL_CLASSES, list(CUR_SENSORS), False),
    }
    journal.log(f"  calibrating the screen: {len(arms)} genuine signals x "
                f"{len(grid)} jitter sizes x {k_draws} draws")

    fitted_arm: Dict[str, Tuple[WindowedData, List[Fold], List[Any]]] = {}
    for arm, (cols, classes, _, _) in arms.items():
        sc = _restrict(wd, classes)
        fl = blocked_purged_splits(sc, classes=list(classes))
        fl = fl[:tiered(args, 4, 8, len(fl))]
        fitted = []
        for fi, f in enumerate(fl):
            est = model_zoo(derive_seed("calib", arm, fi))[reference]
            fitted.append(tagged_fit(reference, est, sc.X[np.ix_(f.train, cols)],
                                     sc.y[f.train]))
        fitted_arm[arm] = (sc, fl, fitted)

    def job(arm: str, sig: float) -> List[Dict[str, Any]]:
        cols, classes, chans, calibrates = arms[arm]
        sc, fl, fitted = fitted_arm[arm]

        def score(w: WindowedData) -> float:
            return float(np.mean([f1_score(
                w.y[f.test], tagged_predict(fitted[fi], w.X[np.ix_(f.test, cols)]),
                labels=list(classes), average="macro", zero_division=0)
                for fi, f in enumerate(fl)]))

        c = score(sc)
        rows = []
        for k, w in enumerate(screen_draws(bank.runs, bank.fs, chans, sig,
                                           k_draws, wd)):
            rows.append(dict(signal=arm, classes="+".join(classes),
                             jitter_channels="+".join(chans),
                             jitter_sigma_counts=sig, draw=k,
                             sets_the_gate=calibrates, n_features=int(len(cols)),
                             clean_macro_f1=round(c, 4),
                             jitter_macro_f1=round(score(_restrict(w, classes)), 4),
                             n_folds=len(fl)))
            rows[-1]["drop"] = round(rows[-1]["clean_macro_f1"]
                                     - rows[-1]["jitter_macro_f1"], 4)
        return rows

    nested = parallel_map([delayed(job)(a, s) for a in arms for s in grid],
                          args.jobs, journal, "screen calibration")
    draws_df = pd.DataFrame([r for g in nested for r in g])
    summ = (draws_df.groupby(["signal", "classes", "jitter_channels",
                              "jitter_sigma_counts", "sets_the_gate"])
                    .agg(clean_macro_f1=("clean_macro_f1", "first"),
                         jitter_macro_f1_mean=("jitter_macro_f1", "mean"),
                         drop_mean=("drop", "mean"), drop_sd=("drop", "std"),
                         drop_max=("drop", "max"),
                         fail_rate=("drop", lambda x: float(
                             (x > CONFOUND_DROP_LIMIT).mean())),
                         n_draws=("draw", "nunique"))
                    .reset_index().round(4))
    summ["passes"] = summ["drop_mean"] <= CONFOUND_DROP_LIMIT

    th = summ[summ["sets_the_gate"]].sort_values("jitter_sigma_counts")
    sigma_gate = None
    for _, r in th.iterrows():
        if r["jitter_sigma_counts"] > SCREEN_SIGMA_MAX:
            break
        if r["passes"]:
            sigma_gate = float(r["jitter_sigma_counts"])
        else:
            break
    if sigma_gate is None:
        sigma_gate = float(min(grid))
        journal.warn(f"the genuine thermal signal fails the screen even at the "
                     f"smallest jitter; the gate uses sigma {sigma_gate:g}")
    summ["is_gate_sigma"] = (summ["sets_the_gate"]
                             & (summ["jitter_sigma_counts"] == sigma_gate))

    def tolerance(arm: str) -> Any:
        r = summ[summ["signal"] == arm].sort_values("jitter_sigma_counts")
        best = None
        for _, x in r.iterrows():
            if x["passes"]:
                best = float(x["jitter_sigma_counts"])
            else:
                break
        return best if best is not None else f"< {r['jitter_sigma_counts'].min():g}"

    res.put("17c1_Screen_Calibration_Draws", draws_df)
    res.put("17c2_Screen_Calibration", summ)
    res.scalars["screen_sigma_gate"] = sigma_gate
    res.scalars["screen_draws"] = k_draws
    res.scalars["screen_sigma_cap"] = SCREEN_SIGMA_MAX
    res.scalars["screen_reltemp_tolerance_sigma"] = tolerance("relative_temp_thermal")
    res.scalars["screen_currents_tolerance_sigma"] = tolerance("phase_currents_electrical")
    for arm, key in (("relative_temp_thermal", "reltemp"),
                     ("phase_currents_electrical", "currents")):
        r = summ[(summ["signal"] == arm)
                 & (summ["jitter_sigma_counts"] == SCREEN_REFERENCE_SIGMA)]
        if len(r):
            res.scalars[f"screen_{key}_drop_at_16"] = float(r["drop_mean"].iloc[0])
            res.scalars[f"screen_{key}_fail_rate_at_16"] = float(r["fail_rate"].iloc[0])
    journal.log(f"  screen jitter set to sigma {sigma_gate:g} counts (genuine "
                f"relative temperature tolerates "
                f"{res.scalars['screen_reltemp_tolerance_sigma']}; phase currents "
                f"tolerate {res.scalars['screen_currents_tolerance_sigma']}); "
                f"{k_draws} draws per verdict")
    return sigma_gate


# ==============================================================================
# SECTION 11b - PLANTED-CONFOUND CONTROL (ground-truth validation of the screen)
# ==============================================================================
#
# The confound screen is a detector, and a detector is validated by planting
# the thing it should find where the right answer is known in advance.
#
# VD is one of the three channels shown to carry no signal
# (03_Sensor_Diagnostics): its per-condition means differ by a fraction of one
# ADC count. Adding an independent constant offset to VD for each recording
# creates a pure recording fingerprint. By construction it carries no fault
# information, so any accuracy it supplies is the artefact and nothing else.
#
# The screen is applied exactly as the gate applies it - the calibrated jitter
# (screen_sigma_gate) and the mean drop over SCREEN_DRAWS independent draws -
# but pointed at the planted channel.
#
#   sensitivity  - is the planted fingerprint caught, across a sweep of planted
#                  magnitudes? Subset: VD features only.
#   exploitation - with genuine features available, does a trained model lean
#                  on a fingerprint planted beside them? Subset: the final
#                  configuration (it contains VD_mean).
#   selection    - at one magnitude declared here in advance (equal to the gate
#                  jitter), does the robustness-aware search choose the planted
#                  fingerprint, and does the screen refuse what it chose? Each
#                  search is compared with the identical (method, fold, seed)
#                  search from the main run on unplanted data, scored the same
#                  way with the same jitter draws.
#
# Specificity - how much jitter a genuine signal tolerates - is measured by the
# screen calibration itself (sheet 17c2) and is not repeated here.

PLANT_CHANNEL      = "VD"
PLANT_DELTAS_FULL  = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
PLANT_DELTAS_SMOKE = [0.0, 4.0, 16.0, 64.0]
PLANT_REPLICATES   = {"smoke": 2, "quick": 4, "full": 10}
PLANT_SEL_METHODS  = ["HybridFixed", "GA"]
PLANT_DETECT_RATE  = 0.80                   # "reliably detected"


def plant_offset(runs: List[RawRun], channel: str, delta: float,
                 seed: int) -> Tuple[List[RawRun], np.ndarray]:
    """Add one constant offset per recording to one channel.

    Recording r receives delta * z_r with z_r ~ N(0, 1). Returns the planted
    runs and the z values. Never mutates the input."""
    rng = np.random.default_rng(seed)
    ci = SENSORS.index(channel)
    z = rng.standard_normal(len(runs))
    out: List[RawRun] = []
    for run, zi in zip(runs, z):
        d = run.data.astype(float).copy()
        d[:, ci] += delta * zi
        d = np.clip(np.rint(d), 0.0, ADC_MAX).astype(np.int32)
        out.append(RawRun(label=run.label, source_file=run.source_file,
                          data=d, clock=list(run.clock)))
    return out, z


def _fit_folds(reference: str, w: WindowedData, folds: List[Fold],
               cols: np.ndarray, tag: Tuple[Any, ...]) -> List[Any]:
    fitted = []
    for fi, f in enumerate(folds):
        est = model_zoo(derive_seed(*tag, fi))[reference]
        fitted.append(tagged_fit(reference, est, w.X[np.ix_(f.train, cols)],
                                 w.y[f.train]))
    return fitted


def stage_planted_control(res: Results, bank: FeatureBank, reference: str,
                          args: argparse.Namespace, journal: Journal) -> None:
    """Validate the confound screen against a fingerprint planted where the
    answer is known. The section header explains the design."""
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = evaluation_folds(wd, args)
    deltas = tiered(args, PLANT_DELTAS_SMOKE, PLANT_DELTAS_FULL, PLANT_DELTAS_FULL)
    n_rep = PLANT_REPLICATES[tier(args)]
    k_draws = SCREEN_DRAWS[tier(args)]
    sigma = float(res.scalars.get("screen_sigma_gate", SCREEN_REFERENCE_SIGMA))

    plant_cols = np.array([i for i, f in enumerate(FEATURE_SPECS)
                           if PLANT_CHANNEL in f.sensors], dtype=int)
    final_names = res.scalars.get("final_features") or []
    name_to_idx = {f.name: i for i, f in enumerate(FEATURE_SPECS)}
    final_cols = np.array([name_to_idx[n] for n in final_names if n in name_to_idx],
                          dtype=int)
    if final_cols.size == 0:
        final_cols = res.arrays.get("fs_pool", pool_indices(BLOCK_POOLS["all_blocks"]))
        journal.warn("planted control: final feature list unavailable, "
                     "using the full search pool for the exploitation arm")

    # ---- (1) sensitivity and exploitation, swept over the planted magnitude ---
    dose_subsets = {
        "planted_channel_only": (plant_cols, "sensitivity"),
        "final_configuration":  (final_cols, "exploitation"),
    }
    journal.log(f"  planted fingerprint on {PLANT_CHANNEL}: {len(deltas)} magnitudes "
                f"x {n_rep} replicates x {len(dose_subsets)} subsets; screen = mean "
                f"of {k_draws} draws at the calibrated sigma {sigma:g}")

    def dose_job(delta: float, rep: int) -> List[Dict[str, Any]]:
        planted, z = plant_offset(bank.runs, PLANT_CHANNEL, delta,
                                  derive_seed("plant", PLANT_CHANNEL, delta, rep))
        wp = featurise(planted, PRIMARY_WINDOW_S, bank.fs)
        _aligned_or_fail(wd, wp, "planted data")
        draws = screen_draws(planted, bank.fs, [PLANT_CHANNEL], sigma, k_draws, wd,
                             tag=f"plantjit:{delta:g}:{rep}")
        rows = []
        for sname, (cols, role) in dose_subsets.items():
            fitted = _fit_folds(reference, wp, folds, cols,
                                ("plantfit", sname, delta, rep))
            cl, drops = multi_draw_drop(fitted, folds, cols, wp, draws)
            rows.append(dict(
                delta_counts=delta, delta_over_sigma=round(delta / sigma, 4),
                replicate=rep, subset=sname, role=role,
                jitter_channels=PLANT_CHANNEL, jitter_sigma_counts=sigma,
                n_draws=k_draws, n_features=int(len(cols)),
                planted_spread_counts=round(float(np.std(delta * z)), 3),
                clean_macro_f1=round(cl, 4),
                jitter_macro_f1=round(cl - float(drops.mean()), 4),
                confound_drop=round(float(drops.mean()), 4),
                fail_rate_across_draws=round(float((drops > CONFOUND_DROP_LIMIT).mean()), 4),
                detected=bool(drops.mean() > CONFOUND_DROP_LIMIT),
                n_folds=len(folds)))
        return rows

    rows: List[Dict[str, Any]] = []
    for di, delta in enumerate(deltas):
        nested = parallel_map([delayed(dose_job)(delta, r) for r in range(n_rep)],
                              args.jobs, journal, f"planted delta={delta:g}")
        rows += [r for group in nested for r in group]
        journal.progress(di + 1, len(deltas), "planted dose-response")
    dose = pd.DataFrame(rows)
    res.put("17e_Planted_Dose", dose)
    dose_summ = (dose.groupby(["subset", "role", "delta_counts", "delta_over_sigma"])
                     .agg(clean_macro_f1_mean=("clean_macro_f1", "mean"),
                          jitter_macro_f1_mean=("jitter_macro_f1", "mean"),
                          confound_drop_mean=("confound_drop", "mean"),
                          confound_drop_std=("confound_drop", "std"),
                          detection_rate=("detected", "mean"),
                          n_replicates=("replicate", "nunique"))
                     .reset_index().round(4))
    dose_summ["jitter_sigma_counts"] = sigma
    res.put("17f_Planted_Summary", dose_summ)

    # ---- (2) selection, matched against the main run's unplanted searches ----
    d_sel = sigma                                   # pre-declared: = gate jitter
    planted, _ = plant_offset(bank.runs, PLANT_CHANNEL, d_sel,
                              derive_seed("plant", PLANT_CHANNEL, d_sel, "selection"))
    pbank = FeatureBank(planted, bank.fs, bank.calib, journal)
    pw = pbank.get(PRIMARY_WINDOW_S, "clean")
    _aligned_or_fail(wd, pw, "selection data")
    # identical VD offsets for planted and unplanted data; the thermistor draws
    # are the very draws the main gate used
    vd_plant = screen_draws(planted, bank.fs, [PLANT_CHANNEL], sigma, k_draws, wd,
                            tag="plantsel")
    vd_unpl = screen_draws(bank.runs, bank.fs, [PLANT_CHANNEL], sigma, k_draws, wd,
                           tag="plantsel")
    t_plant = screen_draws(planted, bank.fs, list(TEMP_SENSORS), sigma, k_draws, wd)

    outer = [f for f in blocked_purged_splits(pw) if f.rep == 0]
    outer_u = [f for f in blocked_purged_splits(wd) if f.rep == 0]
    for a_, b_ in zip(outer, outer_u):
        if not (np.array_equal(a_.train, b_.train) and np.array_equal(a_.test, b_.test)):
            raise AssertionError("planted control: planted folds differ from the "
                                 "main run's folds")
    outer = outer[:tiered(args, 1, 2, len(outer))]
    seeds = list(range(1, tiered(args, 1, 1, 2) + 1))
    methods = PLANT_SEL_METHODS[:tiered(args, 1, 2, len(PLANT_SEL_METHODS))]
    budget = tiered(args, 3 * POP_SIZE, FS_BUDGET, FS_BUDGET)
    pool = pool_indices(BLOCK_POOLS["all_blocks"])
    plant_set = set(int(c) for c in plant_cols)
    fsr = res.tables.get("11_FS_Runs")
    journal.log(f"  planted selection at delta={d_sel:g}: {len(methods)} methods x "
                f"{len(outer)} folds x {len(seeds)} seeds, budget {budget}")

    def sel_job(method: str, fold_i: int, fold: Fold, seed: int) -> Dict[str, Any]:
        o = search_once(pbank, PRIMARY_WINDOW_S, fold, pool, method, seed, budget)
        cols = _mask_to_cols(o.mask, pool)
        one = [fold]
        tag = ("plant_sel_eval", reference, fold_i, seed)
        fitted = _fit_folds(reference, pw, one, cols, tag)
        f_cl, d_main = multi_draw_drop(fitted, one, cols, pw, t_plant)
        _, d_pl = multi_draw_drop(fitted, one, cols, pw, vd_plant)
        planted_here = [FEATURE_SPECS[c].name for c in cols if int(c) in plant_set]
        row = dict(
            method=method, fold=fold_i, seed=seed, delta_counts=d_sel,
            jitter_sigma_counts=sigma, n_draws=k_draws,
            fitness_phi=round(o.phi, 5),
            inner_robustness=round(o.parts.robust, 4) if o.parts else np.nan,
            n_features=int(len(cols)), n_planted_channel_features=len(planted_here),
            planted_channel_share=round(len(planted_here) / max(1, len(cols)), 4),
            planted_channel_features=", ".join(planted_here),
            sensors_used="+".join(sensors_required(cols)),
            test_macro_f1_clean=round(f_cl, 4),
            main_screen_drop=round(float(d_main.mean()), 4),
            passes_main_screen=bool(d_main.mean() <= CONFOUND_DROP_LIMIT),
            planted_channel_drop=round(float(d_pl.mean()), 4),
            passes_planted_channel_screen=bool(d_pl.mean() <= CONFOUND_DROP_LIMIT),
            unique_evaluations=o.unique_evaluations,
            search_seconds=round(o.seconds, 1),
            unplanted_n_features=np.nan,
            unplanted_n_planted_channel_features=np.nan,
            unplanted_planted_channel_share=np.nan,
            unplanted_test_macro_f1_clean=np.nan,
            unplanted_planted_channel_drop=np.nan,
            unplanted_passes_planted_channel_screen=np.nan)
        # the identical search from the main run, on unplanted data
        if fsr is not None and "mask" in fsr.columns:
            hit = fsr[(fsr["method"] == method) & (fsr["fold"] == fold_i)
                      & (fsr["seed"] == seed)]
            if len(hit) and len(str(hit.iloc[0]["mask"])) == len(pool):
                umask = np.array([int(ch) for ch in str(hit.iloc[0]["mask"])],
                                 dtype=np.uint8)
                ucols = _mask_to_cols(umask, pool)
                ufit = _fit_folds(reference, wd, one, ucols, tag)
                u_cl, u_d = multi_draw_drop(ufit, one, ucols, wd, vd_unpl)
                u_pc = sum(1 for c in ucols if int(c) in plant_set)
                row.update(
                    unplanted_n_features=int(len(ucols)),
                    unplanted_n_planted_channel_features=u_pc,
                    unplanted_planted_channel_share=round(u_pc / max(1, len(ucols)), 4),
                    unplanted_test_macro_f1_clean=round(u_cl, 4),
                    unplanted_planted_channel_drop=round(float(u_d.mean()), 4),
                    unplanted_passes_planted_channel_screen=bool(
                        u_d.mean() <= CONFOUND_DROP_LIMIT))
        return row

    sel_rows = parallel_map(
        [delayed(sel_job)(m, fi, f, s) for m in methods
         for fi, f in enumerate(outer) for s in seeds],
        args.jobs, journal, "planted selection")
    sel = pd.DataFrame(sel_rows)
    res.put("17g_Planted_Selection", sel)

    # ---- verdict ----------------------------------------------------------------
    def drate(sub: str, delta: float) -> float:
        r = dose_summ[(dose_summ["subset"] == sub) & (dose_summ["delta_counts"] == delta)]
        return float(r["detection_rate"].iloc[0]) if len(r) else float("nan")

    def frac(series) -> float:
        s_ = pd.Series(series).dropna()
        return round(float(s_.astype(float).mean()), 4) if len(s_) else float("nan")

    po = dose_summ[dose_summ["subset"] == "planted_channel_only"].sort_values("delta_counts")
    band = po[po["detection_rate"] >= PLANT_DETECT_RATE]["delta_counts"].tolist()
    usable = po[po["clean_macro_f1_mean"] >= 0.90]["delta_counts"].tolist()
    fin = dose_summ[dose_summ["subset"] == "final_configuration"]
    matched = min(deltas, key=lambda d: abs(d - sigma))

    def at_zero(df_: pd.DataFrame) -> float:
        r = df_[df_["delta_counts"] == 0]
        return round(float(r["confound_drop_mean"].iloc[0]), 4) if len(r) else np.nan

    verdict = {
        "plant_channel": PLANT_CHANNEL,
        "plant_screen_sigma_counts": sigma,
        "plant_screen_draws": k_draws,
        "plant_replicates": n_rep,
        "plant_matched_delta_counts": matched,
        "plant_sensitivity_at_matched_delta":
            round(drate("planted_channel_only", matched), 4),
        "plant_detection_band_counts":
            (f"{min(band):g} to {max(band):g}" if band else "none"),
        "plant_fingerprint_usable_from_counts": (min(usable) if usable else "never"),
        "plant_planted_only_drop_at_zero": at_zero(po),
        "plant_final_drop_at_zero": at_zero(fin),
        "plant_final_drop_max":
            round(float(fin["confound_drop_mean"].max()), 4) if len(fin) else np.nan,
        "plant_final_detection_rate_max":
            round(float(fin["detection_rate"].max()), 4) if len(fin) else np.nan,
        "plant_selection_delta_counts": d_sel,
        "plant_selection_runs": int(len(sel)),
        "plant_selection_planted_share_mean": frac(sel["planted_channel_share"]),
        "plant_selection_unplanted_share_mean":
            frac(sel["unplanted_planted_channel_share"]),
        "plant_selection_refused_by_planted_screen":
            frac(~sel["passes_planted_channel_screen"].astype(bool)),
        "plant_selection_unplanted_refused_by_same_screen":
            frac(sel["unplanted_passes_planted_channel_screen"].dropna()
                 .astype(bool).map(lambda v: not v)),
        "plant_selection_caught_by_main_screen":
            frac(~sel["passes_main_screen"].astype(bool)),
    }
    res.scalars.update(verdict)
    res.put("17h_Planted_Verdict", pd.DataFrame(
        [{"quantity": k, "value": v} for k, v in verdict.items()]))

    journal.log(f"  sensitivity: detected in "
                f"{verdict['plant_sensitivity_at_matched_delta']:.0%} of replicates at "
                f"delta={matched:g}; reliable band "
                f"{verdict['plant_detection_band_counts']} counts")
    journal.log(f"  exploitation: final configuration drop "
                f"{verdict['plant_final_drop_at_zero']} unplanted, "
                f"up to {verdict['plant_final_drop_max']} planted")
    journal.log(f"  selection: planted-channel share "
                f"{verdict['plant_selection_planted_share_mean']} planted vs "
                f"{verdict['plant_selection_unplanted_share_mean']} unplanted; refused "
                f"{verdict['plant_selection_refused_by_planted_screen']} planted vs "
                f"{verdict['plant_selection_unplanted_refused_by_same_screen']} "
                f"unplanted; thermistor-only screen caught "
                f"{verdict['plant_selection_caught_by_main_screen']}")


def stage_centring_control(res: Results, bank: FeatureBank, reference: str,
                           args: argparse.Namespace, journal: Journal) -> None:
    """
    Second, independent confound control: remove each recording's own mean from
    every feature and re-evaluate.

    This is deliberately reported with its caveat attached. Subtracting a
    recording's mean removes any constant per-recording offset - which is the
    fingerprint we are hunting - but it also removes genuine fault signal that
    happens to be constant across that recording, which for a sustained fault
    is most of it. The result is therefore a LOWER BOUND on what survives, not
    a clean measurement, and it should be read alongside the offset-jitter
    screen rather than instead of it.
    """
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = evaluation_folds(wd, args)
    subsets = res.arrays.get("robustness_subsets", {})
    if not subsets:
        return

    def job(name, cols):
        out = {}
        for centred in (False, True):
            X = wd.X[:, cols].copy()
            if centred:
                for ri in np.unique(wd.run_id):
                    m = wd.run_id == ri
                    X[m] -= X[m].mean(axis=0)
            sc = []
            for fi, f in enumerate(folds):
                est = model_zoo(derive_seed("centre", name, fi))[reference]
                pred = fit_predict(reference, est, X[f.train], wd.y[f.train],
                                   X[f.test])
                sc.append(float(f1_score(wd.y[f.test], pred, labels=CLASSES,
                                         average="macro", zero_division=0)))
            out["centred" if centred else "as_is"] = float(np.mean(sc))
        return dict(subset=name, n_features=len(cols),
                    macro_f1_as_is=round(out["as_is"], 4),
                    macro_f1_recording_centred=round(out["centred"], 4),
                    drop=round(out["as_is"] - out["centred"], 4))

    rows = parallel_map([delayed(job)(n, c) for n, c in subsets.items()],
                        args.jobs, journal, "centring control")
    df = pd.DataFrame(rows).sort_values("drop")
    df["reading"] = ("lower bound only - centring also removes genuine signal "
                     "that is constant within a recording")
    res.put("17e_Recording_Centring_Control", df)
    journal.log("  centring control (lower bound): " + "; ".join(
        f"{r['subset']} {r['macro_f1_as_is']:.3f}->{r['macro_f1_recording_centred']:.3f}"
        for _, r in df.head(3).iterrows()))


def stage_final_model(res: Results, bank: FeatureBank, reference: str,
                      consensus: Dict[str, np.ndarray], tuned: Dict[str, Any],
                      args: argparse.Namespace, journal: Journal) -> None:
    """Headline configuration, with everything a referee will ask to see:
    pooled out-of-fold predictions, per-class metrics, the confusion matrix,
    bootstrap intervals, probability diagnostics and a learning curve."""
    from sklearn.inspection import permutation_importance

    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = evaluation_folds(wd, args)
    pool = res.arrays["fs_pool"]
    subsets = res.arrays["robustness_subsets"]
    # Chosen by inner fitness upstream, so this headline is an unbiased estimate
    # on folds that played no part in choosing it.
    # Ordered by inner fitness (never by test score), then filtered through the
    # confound screen: a subset whose accuracy collapses when the per-recording
    # offset is scrambled is reading the recording, not the fault, and must not
    # become the headline configuration however well it scores.
    screen = res.tables.get("17d_Confound_Screen")
    passing = set()
    if screen is not None and len(screen):
        passing = set(screen.loc[screen["passes_confound_screen"], "subset"])
    order = [f"consensus:{res.scalars.get('fs_winner', 'GA')}"]
    fs_sum = res.tables.get("12_FS_Summary")
    if fs_sum is not None and "fitness_phi_mean" in fs_sum.columns:
        ranked = fs_sum.dropna(subset=["fitness_phi_mean"]).sort_values(
            "fitness_phi_mean", ascending=False)["method"].tolist()
        order += [f"consensus:{m}" for m in ranked]
    order += ["NoDeadSensors", "AllFeatures(81)"]

    chosen_name, rejected = None, []
    for cand in order:
        if cand not in subsets:
            continue
        if passing and cand not in passing:
            rejected.append(cand)
            continue
        chosen_name = cand
        break
    if chosen_name is None:
        chosen_name = res.scalars.get("most_robust_subset", next(iter(subsets)))
    if rejected:
        journal.warn(f"confound screen rejected {len(rejected)} higher-fitness "
                     f"subset(s) before settling on '{chosen_name}': "
                     + ", ".join(rejected[:4]))
    res.scalars["confound_rejected_subsets"] = rejected
    cols = subsets.get(chosen_name, pool)
    res.scalars["final_subset_name"] = chosen_name
    res.scalars["final_subset_selection_rule"] = (
        "highest inner fitness that also PASSES the confound screen (mean loss "
        f"of at most {CONFOUND_DROP_LIMIT:.2f} macro F1 over "
        f"{res.scalars.get('screen_draws')} independent per-recording offset "
        f"draws at the calibrated jitter sigma "
        f"{res.scalars.get('screen_sigma_gate')} counts); the outer folds "
        "played no part in choosing it")
    res.scalars["final_features"] = [FEATURE_SPECS[i].name for i in cols]
    res.scalars["final_sensors"] = sensors_required(cols)

    y_true: List[np.ndarray] = []
    y_pred: List[np.ndarray] = []
    proba: List[np.ndarray] = []
    fold_rows = []
    has_proba = True
    for fi, f in enumerate(folds):
        est = model_zoo(derive_seed("final", reference, fi))[reference]
        if tuned:
            try:
                est = hp_build(reference, tuned, derive_seed("final", reference, fi))
            except Exception:                                  # noqa: BLE001
                pass
        Xtr, ytr = wd.X[np.ix_(f.train, cols)], wd.y[f.train]
        Xte, yte = wd.X[np.ix_(f.test, cols)], wd.y[f.test]
        e = tagged_fit(reference, est, Xtr, ytr)
        pred = tagged_predict(e, Xte)
        y_true.append(yte)
        y_pred.append(pred)
        if has_proba and hasattr(e, "predict_proba"):
            try:
                P = e.predict_proba(Xte)
                order = (list(range(len(CLASSES))) if needs_label_encoding(reference)
                         else [list(e.classes_).index(c) for c in CLASSES])
                proba.append(P[:, order])
            except Exception:                                  # noqa: BLE001
                has_proba = False
        else:
            has_proba = False
        m = evaluate_predictions(yte, pred)
        m.update(fold=fi, rep=f.rep, block=f.k, fit_predict_s=0.0)
        fold_rows.append(m)

    yt = np.concatenate(y_true)
    yp = np.concatenate(y_pred)
    fdf = pd.DataFrame(fold_rows)
    res.put("18_FinalModel_PerFold", fdf)

    head = summarise_cv(fdf, model=reference, subset=chosen_name,
                        n_features=len(cols),
                        n_sensors=len(sensors_required(cols)),
                        sensors="+".join(sensors_required(cols)),
                        window_s=PRIMARY_WINDOW_S,
                        features=", ".join(FEATURE_SPECS[i].name for i in cols))
    ci = bootstrap_ci(yt, yp, n_boot=tiered(args, 120, N_BOOTSTRAP_QUICK,
                                            N_BOOTSTRAP_FULL))
    head.update({f"bootstrap_{k}": v for k, v in ci.items()})
    res.put("19_FinalModel_Headline", pd.DataFrame([head]))

    p, r, f1, sup = precision_recall_fscore_support(yt, yp, labels=CLASSES, zero_division=0)
    per_class = pd.DataFrame({
        "class": CLASSES,
        "group": [CLASS_INFO[c][0] for c in CLASSES],
        "location": [CLASS_INFO[c][1] for c in CLASSES],
        "description": [CLASS_INFO[c][2] for c in CLASSES],
        "support_windows": sup, "precision": p.round(4),
        "recall": r.round(4), "f1": f1.round(4),
    })
    res.put("20_PerClass_Metrics", per_class)

    cm = confusion_matrix(yt, yp, labels=CLASSES)
    cmdf = pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES],
                        columns=[f"pred_{c}" for c in CLASSES])
    res.put("21_Confusion_Counts", cmdf.reset_index().rename(columns={"index": "true"}))
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    res.put("21b_Confusion_Normalised",
            pd.DataFrame(cmn.round(4), index=[f"true_{c}" for c in CLASSES],
                         columns=[f"pred_{c}" for c in CLASSES]
                         ).reset_index().rename(columns={"index": "true"}))
    res.arrays["final_confusion"] = cm
    res.arrays["final_y_true"] = yt
    res.arrays["final_y_pred"] = yp
    if has_proba and proba:
        res.arrays["final_proba"] = np.vstack(proba)
        try:
            Y = np.zeros((len(yt), len(CLASSES)))
            for i, c in enumerate(CLASSES):
                Y[:, i] = (yt == c).astype(float)
            res.scalars["ovr_macro_auc"] = round(float(roc_auc_score(
                Y, res.arrays["final_proba"], average="macro", multi_class="ovr")), 4)
        except Exception:                                      # noqa: BLE001
            pass

    # ---- permutation importance on the final subset -------------------------
    f0 = folds[0]
    est = model_zoo(derive_seed("perm", reference))[reference]
    e = tagged_fit(reference, est, wd.X[np.ix_(f0.train, cols)], wd.y[f0.train])
    if needs_label_encoding(reference):
        lut = {c: i for i, c in enumerate(CLASSES)}
        yv = np.array([lut[v] for v in wd.y[f0.test]])
    else:
        yv = wd.y[f0.test]
    try:
        pi = permutation_importance(e, wd.X[np.ix_(f0.test, cols)], yv,
                                    n_repeats=tiered(args, 2, 4, 10),
                                    random_state=GLOBAL_SEED, n_jobs=1,
                                    scoring="f1_macro")
        imp = pd.DataFrame({
            "feature": [FEATURE_SPECS[i].name for i in cols],
            "block": [FEATURE_SPECS[i].block for i in cols],
            "sensors": ["+".join(FEATURE_SPECS[i].sensors) for i in cols],
            "permutation_importance_mean": pi.importances_mean.round(5),
            "permutation_importance_std": pi.importances_std.round(5),
        }).sort_values("permutation_importance_mean", ascending=False)
        res.put("22_Permutation_Importance", imp)
    except Exception as exc:                                   # noqa: BLE001
        journal.warn(f"permutation importance unavailable: {exc}")

    # ---- learning curve -----------------------------------------------------
    lc_rows = []
    fractions = ([0.2, 0.5, 1.0] if tier(args) == "smoke"
                 else [0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0])
    for frac in fractions:
        sc = []
        for fi, f in enumerate(folds[:5]):
            rng = np.random.default_rng(derive_seed("lc", fi, frac))
            tr = f.train
            keep: List[int] = []
            for c in CLASSES:                         # stratified subsample
                idx = tr[wd.y[tr] == c]
                k = max(2, int(round(len(idx) * frac)))
                keep.extend(rng.choice(idx, size=min(k, len(idx)), replace=False).tolist())
            keep = np.asarray(keep, dtype=int)
            est = model_zoo(derive_seed("lcm", fi, frac))[reference]
            try:
                pred = fit_predict(reference, est,
                                   wd.X[np.ix_(keep, cols)], wd.y[keep],
                                   wd.X[np.ix_(f.test, cols)])
            except Exception:                                  # noqa: BLE001
                continue
            sc.append(f1_score(wd.y[f.test], pred, labels=CLASSES,
                               average="macro", zero_division=0))
        if sc:
            lc_rows.append({"training_fraction": frac,
                            "mean_train_windows": int(round(len(folds[0].train) * frac)),
                            "macro_f1_mean": round(float(np.mean(sc)), 4),
                            "macro_f1_std": round(float(np.std(sc, ddof=1)) if len(sc) > 1 else 0.0, 4)})
    res.put("23_Learning_Curve", pd.DataFrame(lc_rows))

    # ---- inference cost -----------------------------------------------------
    timing = []
    for mn in [reference] + [m for m in ["DecisionTree", "kNN", "RandomForest"]
                             if m != reference]:
        try:
            est = model_zoo(GLOBAL_SEED)[mn]
        except KeyError:
            continue
        Xtr, ytr = wd.X[np.ix_(folds[0].train, cols)], wd.y[folds[0].train]
        Xte = wd.X[np.ix_(folds[0].test, cols)]
        t0 = time.time()
        e = tagged_fit(mn, est, Xtr, ytr)
        t_fit = time.time() - t0
        t0 = time.time()
        for _ in range(20):
            e.predict(Xte)
        t_pred = (time.time() - t0) / 20
        timing.append({"model": mn, "n_features": len(cols),
                       "train_seconds": round(t_fit, 3),
                       "predict_seconds_per_batch": round(t_pred, 5),
                       "batch_windows": len(Xte),
                       "microseconds_per_window": round(1e6 * t_pred / max(1, len(Xte)), 1)})
    res.put("24_Inference_Cost", pd.DataFrame(timing))

    journal.log(f"  FINAL: {reference} on '{chosen_name}' "
                f"({len(cols)} features, {len(sensors_required(cols))} sensors) "
                f"blocked macro F1 = {head['macro_f1_mean']:.4f} "
                f"+/- {head['macro_f1_std']:.4f}  "
                f"[95% CI {ci.get('macro_f1_lo')}, {ci.get('macro_f1_hi')}]")


# ==============================================================================
# SECTION 11 - STATISTICAL INFERENCE
# ==============================================================================
#
# Everything a referee is likely to ask for:
#   * repeated blocked CV, so every comparison is PAIRED on identical folds
#   * Friedman omnibus test + Nemenyi post-hoc (Demsar's protocol for
#     comparing several methods over several datasets/folds)
#   * pairwise Wilcoxon signed-rank with Holm correction for multiplicity
#   * Nadeau-Bengio corrected resampled t-test, which inflates the variance to
#     account for the overlapping training sets that ordinary CV produces and
#     that an uncorrected paired t-test ignores
#   * McNemar's test on pooled out-of-fold predictions for two final models
#   * percentile bootstrap intervals on the headline metric
#   * matched-pairs rank-biserial correlation and Cliff's delta as effect sizes

from scipy import stats as sps

# Nemenyi two-tailed critical values at alpha = 0.05 (Demsar 2006, Table 5)
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
               8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313,
               14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489,
               19: 3.517, 20: 3.544}


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000,
                 alpha: float = ALPHA, seed: int = GLOBAL_SEED) -> Dict[str, float]:
    """Stratified percentile bootstrap over pooled out-of-fold predictions."""
    rng = np.random.default_rng(derive_seed("boot", seed))
    n = len(y_true)
    by_class = {c: np.where(y_true == c)[0] for c in CLASSES}
    stats_acc: Dict[str, List[float]] = {"macro_f1": [], "accuracy": [],
                                         "balanced_accuracy": [], "mcc": []}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(v, size=len(v), replace=True)
                              for v in by_class.values() if len(v) > 0])
        yt, yp = y_true[idx], y_pred[idx]
        stats_acc["macro_f1"].append(f1_score(yt, yp, labels=CLASSES,
                                              average="macro", zero_division=0))
        stats_acc["accuracy"].append(accuracy_score(yt, yp))
        stats_acc["balanced_accuracy"].append(balanced_accuracy_score(yt, yp))
        try:
            stats_acc["mcc"].append(matthews_corrcoef(yt, yp))
        except Exception:                                      # noqa: BLE001
            stats_acc["mcc"].append(np.nan)
    out: Dict[str, float] = {"n_boot": int(n_boot), "n_pooled_windows": int(n)}
    for k, v in stats_acc.items():
        arr = np.asarray(v, dtype=float)
        out[f"{k}_lo"] = round(float(np.nanpercentile(arr, 100 * alpha / 2)), 4)
        out[f"{k}_hi"] = round(float(np.nanpercentile(arr, 100 * (1 - alpha / 2))), 4)
    return out


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = float(np.sum(a[:, None] > b[None, :]))
    lt = float(np.sum(a[:, None] < b[None, :]))
    return (gt - lt) / max(1.0, a.size * b.size)


def effect_label(d: float) -> str:
    x = abs(d)
    return ("negligible" if x < 0.147 else "small" if x < 0.33
            else "medium" if x < 0.474 else "large")


def rank_biserial_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """Matched-pairs effect size for the Wilcoxon signed-rank test."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = sps.rankdata(np.abs(d))
    rp = float(r[d > 0].sum())
    rm = float(r[d < 0].sum())
    return (rp - rm) / (rp + rm)


def friedman_nemenyi(scores: np.ndarray, names: Sequence[str]
                     ) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """scores: (n_blocks, n_methods), higher is better."""
    scores = np.asarray(scores, dtype=float)
    N, k = scores.shape
    ok = ~np.isnan(scores).any(axis=1)
    scores = scores[ok]
    N = scores.shape[0]
    if N < 3 or k < 2:
        return ({"test": "Friedman", "note": "too few blocks or methods"},
                pd.DataFrame(), pd.DataFrame())

    ranks = np.vstack([sps.rankdata(-row) for row in scores])
    avg = ranks.mean(axis=0)
    chi2, p = sps.friedmanchisquare(*[scores[:, j] for j in range(k)])
    q = NEMENYI_Q05.get(k, 3.544)
    cd = q * math.sqrt(k * (k + 1) / (6.0 * N))

    omnibus = {"test": "Friedman", "n_blocks": int(N), "n_methods": int(k),
               "chi_square": round(float(chi2), 4), "p_value": float(p),
               "significant_at_0.05": bool(p < ALPHA),
               "nemenyi_critical_difference": round(float(cd), 4),
               "interpretation": ("methods differ; pairs whose mean ranks differ "
                                  f"by more than {cd:.3f} are separated"
                                  if p < ALPHA else
                                  "no detectable difference between methods")}
    rank_df = pd.DataFrame({"method": list(names), "mean_rank": avg.round(3)}
                           ).sort_values("mean_rank")
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(avg[i] - avg[j])
            pairs.append({"method_a": names[i], "method_b": names[j],
                          "mean_rank_a": round(float(avg[i]), 3),
                          "mean_rank_b": round(float(avg[j]), 3),
                          "rank_difference": round(float(diff), 3),
                          "critical_difference": round(float(cd), 3),
                          "separated_by_nemenyi": bool(diff > cd)})
    return omnibus, rank_df, pd.DataFrame(pairs)


def wilcoxon_holm(scores: np.ndarray, names: Sequence[str],
                  baseline: Optional[str] = None) -> pd.DataFrame:
    """Pairwise Wilcoxon signed-rank with Holm-Bonferroni correction.

    If `baseline` is given, only comparisons against that method are made,
    which keeps the correction factor small and the comparison focused.
    """
    scores = np.asarray(scores, dtype=float)
    names = list(names)
    pairs: List[Tuple[int, int]] = []
    if baseline and baseline in names:
        b = names.index(baseline)
        pairs = [(i, b) for i in range(len(names)) if i != b]
    else:
        pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]

    rows = []
    for i, j in pairs:
        a, b = scores[:, i], scores[:, j]
        m = ~(np.isnan(a) | np.isnan(b))
        a, b = a[m], b[m]
        if len(a) < 5 or np.allclose(a, b):
            rows.append({"method_a": names[i], "method_b": names[j],
                         "n_pairs": int(len(a)),
                         "median_difference": round(float(np.median(a - b)), 5)
                         if len(a) else np.nan,
                         "statistic": np.nan, "p_value": 1.0,
                         "rank_biserial": 0.0, "cliffs_delta": 0.0,
                         "effect_size_label": "negligible",
                         "note": "identical or too few pairs"})
            continue
        try:
            st = sps.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            statistic, pval = float(st.statistic), float(st.pvalue)
        except Exception:                                      # noqa: BLE001
            statistic, pval = np.nan, 1.0
        d = cliffs_delta(a, b)
        rows.append({"method_a": names[i], "method_b": names[j],
                     "n_pairs": int(len(a)),
                     "median_difference": round(float(np.median(a - b)), 5),
                     "statistic": statistic, "p_value": pval,
                     "rank_biserial": round(rank_biserial_paired(a, b), 3),
                     "cliffs_delta": round(d, 3),
                     "effect_size_label": effect_label(d), "note": ""})
    df = pd.DataFrame(rows)
    if len(df):
        order = np.argsort(df["p_value"].to_numpy())
        m = len(df)
        adj = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            val = (m - rank) * df["p_value"].to_numpy()[idx]
            running = max(running, min(1.0, val))
            adj[idx] = running
        df["p_value_holm"] = np.round(adj, 6)
        df["significant_at_0.05_holm"] = df["p_value_holm"] < ALPHA
        df["p_value"] = df["p_value"].round(6)
    return df


def nadeau_bengio_test(a: Sequence[float], b: Sequence[float],
                       n_train: int, n_test: int) -> Dict[str, Any]:
    """
    Corrected resampled t-test (Nadeau & Bengio, 2003).

    Repeated cross-validation reuses most of the training data from fold to
    fold, so the per-fold differences are positively correlated and an ordinary
    paired t-test is anti-conservative. The correction inflates the variance by
    (1/n + n_test/n_train), which is the standard remedy and the one a careful
    referee expects to see on repeated-CV comparisons.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    n = d.size
    if n < 3:
        return {"test": "Nadeau-Bengio corrected t", "n": int(n),
                "note": "too few folds"}
    var = float(d.var(ddof=1))
    if var <= 0:
        return {"test": "Nadeau-Bengio corrected t", "n": int(n),
                "mean_difference": round(float(d.mean()), 6),
                "t_statistic": np.nan, "p_value": 1.0,
                "significant_at_0.05": False,
                "note": "zero variance in the paired differences"}
    corr = (1.0 / n) + (n_test / max(1.0, float(n_train)))
    t = float(d.mean() / math.sqrt(corr * var))
    p = float(2.0 * (1.0 - sps.t.cdf(abs(t), df=n - 1)))
    return {"test": "Nadeau-Bengio corrected t", "n": int(n),
            "mean_difference": round(float(d.mean()), 6),
            "std_difference": round(math.sqrt(var), 6),
            "variance_inflation": round(corr * n, 4),
            "t_statistic": round(t, 4), "degrees_of_freedom": int(n - 1),
            "p_value": p, "significant_at_0.05": bool(p < ALPHA)}


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray,
                 pred_b: np.ndarray) -> Dict[str, Any]:
    """Exact (binomial) McNemar on pooled out-of-fold predictions."""
    ca = pred_a == y_true
    cb = pred_b == y_true
    n01 = int(np.sum(~ca & cb))
    n10 = int(np.sum(ca & ~cb))
    if n01 + n10 == 0:
        return {"test": "McNemar (exact)", "a_only_correct": n10,
                "b_only_correct": n01, "p_value": 1.0,
                "significant_at_0.05": False,
                "note": "the two models never disagree on a correct answer"}
    p = float(sps.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
    return {"test": "McNemar (exact)", "a_only_correct": n10,
            "b_only_correct": n01, "n_discordant": n01 + n10,
            "p_value": p, "significant_at_0.05": bool(p < ALPHA)}


def stage_statistics(res: Results, bank: FeatureBank, reference: str,
                     args: argparse.Namespace, journal: Journal) -> None:
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = evaluation_folds(wd, args)
    n_train = int(np.mean([len(f.train) for f in folds]))
    n_test = int(np.mean([len(f.test) for f in folds]))
    omnibus_rows: List[Dict[str, Any]] = []
    pair_frames: List[pd.DataFrame] = []

    # ---- (1) classifiers at the primary window ------------------------------
    store = res.arrays.get("baseline_per_fold", {})
    models = sorted({k[0] for k in store if k[1] == PRIMARY_WINDOW_S})
    if len(models) >= 3:
        mat = np.column_stack([store[(m, PRIMARY_WINDOW_S)]["macro_f1"].to_numpy()
                               for m in models])
        om, rk, pr = friedman_nemenyi(mat, models)
        om["comparison"] = f"classifiers, no selection, {PRIMARY_WINDOW_S}s window"
        if "chi_square" in om:
            omnibus_rows.append(om)
        res.put("25_Friedman_Classifiers_Ranks", rk)
        pr["comparison"] = "classifiers"
        pair_frames.append(pr)
        best = rk.iloc[0]["method"]
        w = wilcoxon_holm(mat, models, baseline=best)
        w["comparison"] = f"classifiers vs best ({best})"
        pair_frames.append(w)
        journal.log(f"  Friedman over {len(models)} classifiers: "
                    f"chi2={om['chi_square']}, p={om['p_value']:.3g}; "
                    f"CD={om['nemenyi_critical_difference']}")

    # ---- (2) feature-selection methods, paired on (fold, seed) --------------
    fsr = res.tables.get("11_FS_Runs")
    if fsr is not None:
        sub = fsr[fsr["method"].isin(ALL_FS_METHODS)]
        piv = sub.pivot_table(index=["fold", "seed"], columns="method",
                              values="test_macro_f1")
        piv = piv.dropna(axis=0, how="any")
        if len(piv) >= 3 and piv.shape[1] >= 3:
            om, rk, pr = friedman_nemenyi(piv.to_numpy(), list(piv.columns))
            om["comparison"] = "feature-selection methods (paired on fold x seed)"
            if "chi_square" in om:
                omnibus_rows.append(om)
            res.put("26_Friedman_FS_Ranks", rk)
            pr["comparison"] = "feature selection"
            pair_frames.append(pr)
            best = rk.iloc[0]["method"]
            w = wilcoxon_holm(piv.to_numpy(), list(piv.columns), baseline=best)
            w["comparison"] = f"FS methods vs best ({best})"
            pair_frames.append(w)
            res.arrays["fs_paired_matrix"] = piv
            journal.log(f"  Friedman over {piv.shape[1]} FS methods on "
                        f"{len(piv)} paired runs: p={om['p_value']:.3g}")

            nb_rows = []
            for m in piv.columns:
                if m == best:
                    continue
                r = nadeau_bengio_test(piv[best].to_numpy(), piv[m].to_numpy(),
                                       n_train, n_test)
                r.update(method_a=best, method_b=m,
                         comparison="feature selection")
                nb_rows.append(r)
            if nb_rows:
                res.put("27_CorrectedTTest_FS", pd.DataFrame(nb_rows))

    # ---- (3) leakage: protocol A vs protocol C ------------------------------
    pool = pool_indices(BLOCK_POOLS["no_dead"])
    cache = res.arrays.get("leakage_fold_scores", {})
    if "A_shuffled_random_CV" in cache and "C_blocked_purged" in cache:
        a_scores = cache["A_shuffled_random_CV"]
        c_scores = cache["C_blocked_purged"]
    else:                                      # recompute only if unavailable
        a_scores = cv_evaluate(wd, random_shuffled_splits(wd), reference,
                               cols=pool)[0]["macro_f1"].to_numpy()
        c_scores = cv_evaluate(wd, folds, reference, cols=pool)[0]["macro_f1"].to_numpy()
    k = min(len(a_scores), len(c_scores))
    nb = nadeau_bengio_test(a_scores[:k], c_scores[:k], n_train, n_test)
    nb.update(method_a="shuffled random CV", method_b="blocked purged CV",
              comparison="evaluation protocol (leakage)")
    wl = wilcoxon_holm(np.column_stack([a_scores[:k], c_scores[:k]]),
                       ["shuffled_random_CV", "blocked_purged_CV"])
    wl["comparison"] = "evaluation protocol (leakage)"
    pair_frames.append(wl)
    leak_rows = [nb]

    # ---- (4) relative vs absolute temperature, clean and shifted -----------
    tcache = res.arrays.get("temp_fold_scores", {})
    for pert in ["clean", "ambient_+5", "ambient_+10"]:
        per_rep: Dict[str, List[float]] = {"absolute_T": [], "relative_T": []}
        for pn in ["absolute_T", "relative_T"]:
            if (pn, pert) in tcache:
                per_rep[pn] = list(tcache[(pn, pert)])
                continue
            wp = bank.get(PRIMARY_WINDOW_S, pert)
            cols = pool_indices(BLOCK_POOLS[pn])
            for fi, f in enumerate(folds):
                est = model_zoo(derive_seed("stat_temp", pn, fi))[reference]
                e = tagged_fit(reference, est, wd.X[np.ix_(f.train, cols)],
                               wd.y[f.train])
                te = (f.test if wp.X.shape[0] == wd.X.shape[0]
                      else test_indices_on(wp, f))
                pred = tagged_predict(e, wp.X[np.ix_(te, cols)])
                per_rep[pn].append(f1_score(wp.y[te], pred, labels=CLASSES,
                                            average="macro", zero_division=0))
        if not per_rep["absolute_T"] or not per_rep["relative_T"]:
            continue
        nb = nadeau_bengio_test(per_rep["relative_T"], per_rep["absolute_T"],
                                n_train, n_test)
        nb.update(method_a="relative temperature", method_b="absolute temperature",
                  comparison=f"temperature representation under {pert}")
        leak_rows.append(nb)
        w = wilcoxon_holm(np.column_stack([per_rep["relative_T"],
                                           per_rep["absolute_T"]]),
                          ["relative_T", "absolute_T"])
        w["comparison"] = f"temperature representation under {pert}"
        pair_frames.append(w)

    # ---- (5) tuned vs default hyperparameters, and vs random search ---------
    hp = res.tables.get("15_Hyperparameter_Runs")
    if hp is not None and len(hp):
        piv = hp.pivot_table(index=["fold", "seed"], columns="searcher",
                             values="test_macro_f1").dropna()
        if len(piv) >= 3 and "RandomSearch" in piv.columns:
            for m in piv.columns:
                if m == "RandomSearch":
                    continue
                nb = nadeau_bengio_test(piv[m].to_numpy(),
                                        piv["RandomSearch"].to_numpy(),
                                        n_train, n_test)
                nb.update(method_a=m, method_b="RandomSearch",
                          comparison="hyperparameter search at matched budget")
                leak_rows.append(nb)
    res.put("28_CorrectedTTest_Key_Claims", pd.DataFrame(leak_rows))

    # ---- (6) McNemar: final subset vs all features --------------------------
    yt = res.arrays.get("final_y_true")
    yp = res.arrays.get("final_y_pred")
    if yt is not None:
        all_cols = pool_indices(BLOCK_POOLS["no_dead"])
        preds = []
        for fi, f in enumerate(folds):
            est = model_zoo(derive_seed("mcn", reference, fi))[reference]
            preds.append(fit_predict(reference, est,
                                     wd.X[np.ix_(f.train, all_cols)], wd.y[f.train],
                                     wd.X[np.ix_(f.test, all_cols)]))
        pb = np.concatenate(preds)
        if len(pb) == len(yp):
            mc = mcnemar_test(yt, yp, pb)
            fname = res.scalars.get("final_subset_name")
            tuned_on = bool(res.scalars.get("tuned_params"))
            mc.update(
                model_a=(f"final ({fname}, "
                         f"{'tuned' if tuned_on else 'default'} hyperparameters)"),
                model_b=(f"{reference} with default hyperparameters on "
                         f"NoDeadSensors ({len(all_cols)} features)"),
                note=("same feature set on both sides: this compares tuned "
                      "against default hyperparameters"
                      if fname == "NoDeadSensors" else
                      "compares the final subset against all working-sensor "
                      "features"))
            res.put("29_McNemar_Final_vs_AllFeatures", pd.DataFrame([mc]))

    if omnibus_rows:
        res.put("30_Omnibus_Tests", pd.DataFrame(omnibus_rows))
    if pair_frames:
        res.put("31_Pairwise_Tests", pd.concat(pair_frames, ignore_index=True))


# ==============================================================================
# SECTION 12 - FIGURES
# ==============================================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": FIG_DPI, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


class FigureMaker:
    """Writes every figure as a 300-dpi PNG and a vector PDF, then zips them.
    Each figure is independently guarded: one failure cannot abort the run."""

    def __init__(self, outdir: Path, journal: Journal):
        self.dir = outdir / "figures"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.journal = journal
        self.index: List[Dict[str, str]] = []
        self.n_ok = 0
        self.n_fail = 0

    def save(self, fig, stem: str, caption: str) -> None:
        for ext in FIG_FORMATS:
            fig.savefig(self.dir / f"{stem}.{ext}")
        plt.close(fig)
        self.index.append({"figure": stem, "caption": caption,
                           "files": ", ".join(f"{stem}.{e}" for e in FIG_FORMATS)})
        self.n_ok += 1

    def attempt(self, fn: Callable, *a, **k) -> None:
        name = getattr(fn, "__name__", "figure")
        try:
            fn(self, *a, **k)
        except Exception as exc:                               # noqa: BLE001
            self.n_fail += 1
            self.journal.warn(f"figure {name} failed: {type(exc).__name__}: {exc}")

    def finalise(self, outdir: Path) -> Path:
        pd.DataFrame(self.index).to_csv(self.dir / "figure_index.csv", index=False)
        zpath = outdir / "figures.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=p.relative_to(self.dir))
        self.journal.log(f"  {self.n_ok} figures written ({self.n_fail} failed) -> "
                         f"{zpath.name}")
        return zpath


def _class_colors() -> List[str]:
    return [GROUP_COLORS[CLASS_INFO[c][0]] for c in CLASSES]


def _bar_labels(ax, bars, fmt="{:.3f}", dy=0.004, size=7.5):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h),
                    ha="center", va="bottom", fontsize=size)


# ---- dataset description -----------------------------------------------------

def fig_class_distribution(fm: FigureMaker, res: Results) -> None:
    d = res.tables["02_Dataset_Summary"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    b = ax[0].bar(d["class"], d["samples"], color=_class_colors(),
                  edgecolor="white", linewidth=0.8)
    for bb, n, s in zip(b, d["samples"], d["share_%"]):
        ax[0].text(bb.get_x() + bb.get_width() / 2, n + 60, f"{n}\n{s:.1f}%",
                   ha="center", va="bottom", fontsize=7.5)
    ax[0].set_ylabel("raw readings")
    ax[0].set_title("Samples per operating condition")
    ax[0].set_ylim(0, d["samples"].max() * 1.22)
    ax[1].barh(d["class"], d["duration_s"], color=_class_colors(),
               edgecolor="white", linewidth=0.8)
    for i, (c, v) in enumerate(zip(d["class"], d["duration_s"])):
        ax[1].text(v + 5, i, f"{v:.0f} s", va="center", fontsize=8)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("recording duration (s)")
    ax[1].set_title("How long each condition was recorded")
    ax[1].set_xlim(0, d["duration_s"].max() * 1.2)
    handles = [Patch(facecolor=v, label=k) for k, v in GROUP_COLORS.items()]
    ax[0].legend(handles=handles, loc="upper right", ncol=1)
    fig.suptitle("Class balance and acquisition length", y=1.02, fontsize=12)
    fm.save(fig, "F01_class_distribution",
            "Samples and recording duration per condition. The short-circuit "
            "conditions were recorded for well under a minute.")


def fig_raw_timeseries(fm: FigureMaker, runs: List[RawRun], fs: float) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
    t0 = 0.0
    bounds = []
    for r in runs:
        t = t0 + np.arange(r.n) / fs
        axes[0].plot(t, r.data[:, 0], lw=0.35, color="#3B6FB6")
        axes[0].plot(t, r.data[:, 1], lw=0.35, color="#D9822B", alpha=0.75)
        for j, s in enumerate(TEMP_SENSORS):
            axes[1].plot(t, r.data[:, 4 + j], lw=0.7, color=PALETTE[j])
        bounds.append((t0, t0 + r.n / fs, r.label))
        t0 += r.n / fs
    for a in axes:
        for lo, hi, lab in bounds:
            a.axvspan(lo, hi, color=GROUP_COLORS[CLASS_INFO[lab][0]], alpha=0.07)
            a.axvline(hi, color="0.75", lw=0.5)
    for lo, hi, lab in bounds:
        axes[0].text((lo + hi) / 2, 1.02, lab, transform=axes[0].get_xaxis_transform(),
                     ha="center", fontsize=8, fontweight="bold")
    axes[0].set_ylabel("ADC counts")
    axes[0].set_title("Phase currents Ia (blue) and Ib (orange)")
    axes[1].set_ylabel("ADC counts")
    axes[1].set_xlabel("time within the concatenated session (s)")
    axes[1].set_title("Half-bridge temperatures T1, T2, T3 "
                      "(NTC: LOWER counts mean HOTTER)")
    axes[1].legend([plt.Line2D([], [], color=PALETTE[i], lw=1.4) for i in range(3)],
                   TEMP_SENSORS, loc="lower left", ncol=3)
    fm.save(fig, "F02_raw_timeseries",
            "Raw sensor traces with condition bands. Current amplitude collapses "
            "in the short-circuit blocks; temperature ramps in the overheating blocks.")


def fig_temperature_profile(fm: FigureMaker, res: Results) -> None:
    d = res.tables["02_Dataset_Summary"]
    x = np.arange(len(d))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    for i, (col, lab) in enumerate([("T1_mean_C", "HB1"), ("T2_mean_C", "HB2"),
                                    ("T3_mean_C", "HB3")]):
        bars = ax.bar(x + (i - 1) * w, d[col], w, label=lab,
                      color=PALETTE[i], edgecolor="white", linewidth=0.7)
        _bar_labels(ax, bars, "{:.0f}", dy=0.3, size=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{CLASS_INFO[c][0]}" for c in d["class"]], fontsize=8)
    ax.set_ylabel("mean temperature (deg C, recalibrated)")
    ax.set_ylim(28, max(52, d[["T1_mean_C", "T2_mean_C", "T3_mean_C"]].to_numpy().max() + 4))
    ax.set_title("Thermal faults announce themselves; electrical faults do not")
    ax.legend(title="half-bridge", ncol=3, loc="upper left")
    fm.save(fig, "F04_temperature_profile",
            "Mean half-bridge temperature per condition. Only F6-F8 separate "
            "thermally; F1-F5 sit within about 1.5 C of healthy.")


def fig_current_profile(fm: FigureMaker, res: Results) -> None:
    d = res.tables["02_Dataset_Summary"]
    x = np.arange(len(d))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0))
    w = 0.38
    ax[0].bar(x - w / 2, d["Ia_swing_A"], w, label="Ia", color=PALETTE[0],
              edgecolor="white", linewidth=0.7)
    ax[0].bar(x + w / 2, d["Ib_swing_A"], w, label="Ib", color=PALETTE[1],
              edgecolor="white", linewidth=0.7)
    ax[0].set_xticks(x); ax[0].set_xticklabels(d["class"])
    ax[0].set_ylabel("current swing (A)")
    ax[0].set_title("Phase-current amplitude")
    ax[0].legend(ncol=2)
    rel = d[["Ia_swing_vs_healthy", "Ib_swing_vs_healthy"]].mean(axis=1)
    bars = ax[1].bar(x, rel, color=_class_colors(), edgecolor="white", linewidth=0.7)
    ax[1].axhline(1.0, color="0.4", ls="--", lw=1)
    _bar_labels(ax[1], bars, "{:.2f}", dy=0.02)
    ax[1].set_xticks(x); ax[1].set_xticklabels(d["class"])
    ax[1].set_ylabel("swing relative to healthy")
    ax[1].set_title("F2 is electrically almost invisible; F4/F5 are obvious")
    fm.save(fig, "F05_current_profile",
            "Phase-current amplitude per condition, absolute and relative to "
            "healthy. F2 sits at ~1.0 - the hard class.")


def fig_sensor_diagnostics(fm: FigureMaker, res: Results) -> None:
    d = res.tables["03_Sensor_Diagnostics"]
    colors = ["#B5485D" if "UNINFORMATIVE" in v else "#2E8B57" for v in d["verdict"]]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for a, col, title, ylab in [
            (ax[0], "distinct_ADC_levels", "Distinct ADC levels used", "levels"),
            (ax[1], "between_class_mean_spread",
             "Spread of class means", "ADC counts"),
            (ax[2], "median_lag1_autocorr",
             "Lag-1 autocorrelation within a run", "r")]:
        bars = a.bar(d["sensor"], d[col], color=colors, edgecolor="white", linewidth=0.8)
        _bar_labels(a, bars, "{:.2f}" if col == "median_lag1_autocorr" else "{:.0f}",
                    dy=max(d[col]) * 0.02 if max(d[col]) > 0 else 0.01)
        a.set_title(title); a.set_ylabel(ylab)
        a.tick_params(axis="x", rotation=45)
    handles = [Patch(facecolor="#2E8B57", label="informative"),
               Patch(facecolor="#B5485D", label="uninformative")]
    ax[0].legend(handles=handles, loc="upper right")
    fig.suptitle("VDC, IDC and VD carry no usable signal: a current sensor was "
                 "used to measure voltage", y=1.04, fontsize=11.5)
    fm.save(fig, "F06_sensor_diagnostics",
            "Three of the eight channels span under 100 ADC counts, show class "
            "means differing by under one count, and have near-zero "
            "autocorrelation - the signature of noise.")


def fig_aliasing(fm: FigureMaker, runs: List[RawRun], fs: float,
                 res: Results) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0))
    for i, r in enumerate([r for r in runs if r.label in ("F0", "F2", "F7")]):
        v = r.data[:, 0].astype(float)
        v = v - v.mean()
        freq = np.fft.rfftfreq(len(v), d=1.0 / fs)
        power = np.abs(np.fft.rfft(v)) ** 2
        power[0] = 0.0
        ax[0].semilogy(freq, power / power.max(), lw=0.9, color=PALETTE[i],
                       label=f"{r.label}")
    f_el = res.scalars.get("electrical_hz", 9.55)
    alias = res.scalars.get("alias_hz", 0.24)
    ax[0].axvline(alias, color="#B5485D", ls="--", lw=1.2,
                  label=f"predicted alias {alias:.2f} Hz")
    ax[0].axvline(fs / 2, color="0.5", ls=":", lw=1.2,
                  label=f"Nyquist {fs/2:.2f} Hz")
    ax[0].set_xlabel("frequency (Hz)"); ax[0].set_ylabel("normalised power")
    ax[0].set_title(f"Ia spectrum: electrical {f_el:.2f} Hz is above Nyquist")
    ax[0].legend(fontsize=8)
    r0 = [r for r in runs if r.label == "F0"][0]
    n = min(400, r0.n)
    ax[1].plot(np.arange(n) / fs, r0.data[:n, 0], lw=1.0, color=PALETTE[0],
               marker="o", ms=2.0)
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("Ia (ADC counts)")
    ax[1].set_title("The recorded waveform is a slow aliased beat,\n"
                    "so one sample catches it at an arbitrary phase")
    fm.save(fig, "F07_aliasing",
            "The motor's electrical frequency exceeds the Nyquist limit of the "
            "sampler, so the recorded current is an aliased slow beat. Window "
            "statistics, not single samples, recover the fault signature.")


def fig_autocorr_heatmaps(fm: FigureMaker, res: Results) -> None:
    d = res.tables["03c_Aliasing_Autocorrelation"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    cols = [c for c in d.columns if c.endswith("lag1_autocorr")]
    M = d[cols].to_numpy().T
    im = ax[0].imshow(M, cmap="RdYlBu_r", vmin=-1, vmax=1, aspect="auto")
    ax[0].set_xticks(range(len(d))); ax[0].set_xticklabels(d["class"])
    ax[0].set_yticks(range(len(cols)))
    ax[0].set_yticklabels([c.replace("_lag1_autocorr", "") for c in cols])
    ax[0].set_title("Lag-1 autocorrelation: neighbouring rows are near-twins")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax[0].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax[0], fraction=0.03)
    dcols = [c for c in d.columns if c.endswith("time_drift_r")]
    D = d[dcols].to_numpy().T
    im2 = ax[1].imshow(D, cmap="PuOr", vmin=-1, vmax=1, aspect="auto")
    ax[1].set_xticks(range(len(d))); ax[1].set_xticklabels(d["class"])
    ax[1].set_yticks(range(len(dcols)))
    ax[1].set_yticklabels([c.replace("_time_drift_r", "") for c in dcols])
    ax[1].set_title("Temperature drift within a recording")
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            ax[1].text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im2, ax=ax[1], fraction=0.03)
    fm.save(fig, "F08_autocorrelation_drift",
            "Left: within-run lag-1 autocorrelation of 0.92-0.98 is why a "
            "shuffled split leaks. Right: strong within-run thermal drift is "
            "why absolute temperature is not a stable feature.")


# ---- feature space -----------------------------------------------------------

def fig_confound_screen(fm: FigureMaker, res: Results) -> None:
    scr = res.tables.get("04c_Confound_Feature_Screen")
    drift = res.tables.get("04d_Acquisition_Time_Drift")
    if scr is None or drift is None or not len(scr):
        return
    key = [c for c in drift.columns if c.startswith("dT")]
    fig, ax = plt.subplots(1, 2, figsize=(13.2, 4.8))

    ok = scr[~scr["fingerprint_flag"]]
    bad = scr[scr["fingerprint_flag"]]
    ax[0].scatter(ok["time_corr_electrical"], ok["separation_ratio"], s=26,
                  color="#3B6FB6", alpha=0.75, edgecolors="none", label="ordinary feature")
    ax[0].scatter(bad["time_corr_electrical"], bad["separation_ratio"], s=52,
                  color="#B5485D", edgecolors="white", linewidth=0.8, zorder=3,
                  label="flagged as a possible fingerprint")
    for _, r in bad.sort_values("separation_ratio", ascending=False).head(6).iterrows():
        ax[0].annotate(r["feature"], (r["time_corr_electrical"], r["separation_ratio"]),
                       fontsize=7.5, xytext=(5, 3), textcoords="offset points")
    ax[0].axvline(0.5, color="0.5", ls="--", lw=1)
    ax[0].axhline(3.0, color="0.5", ls="--", lw=1)
    ax[0].set_xlabel("|correlation with acquisition time| across the electrical conditions")
    ax[0].set_ylabel("between-condition separation ratio")
    ax[0].set_title("A feature in the upper right separates the classes well\n"
                    "AND tracks the clock - the signature of a fingerprint")
    ax[0].legend(fontsize=8, loc="upper left")

    if key:
        d = drift.sort_values("recorded_at_minute")
        for i, k in enumerate(key[:3]):
            ax[1].plot(d["recorded_at_minute"], d[k], marker="o", lw=1.4, ms=5,
                       color=PALETTE[i], label=k)
        for _, r in d.iterrows():
            ax[1].annotate(r["class"], (r["recorded_at_minute"], r[key[0]]),
                           fontsize=7.5, xytext=(3, 5), textcoords="offset points")
        sc3 = d[d["class"].isin(["F3", "F4", "F5"])]
        if len(sc3) == 3:
            ax[1].plot(sc3["recorded_at_minute"], sc3[key[0]], lw=3.2,
                       color="#B5485D", alpha=0.55, zorder=0,
                       label="F3/F4/F5: three different short circuits")
        ax[1].set_xlabel("minutes from the start of the acquisition session")
        ax[1].set_ylabel("per-condition mean (ADC counts)")
        ax[1].set_title("Relative-temperature features against WHEN each\n"
                        "condition was recorded")
        ax[1].legend(fontsize=8)
    fm.save(fig, "F09_confound_screen",
            "Each condition was recorded once, sequentially, while the rig's "
            "thermal state drifted. Features that track that drift separate the "
            "classes without carrying any fault information.")


def fig_modality_arms(fm: FigureMaker, res: Results) -> None:
    d = res.tables.get("08b_Sensor_Modality_Arms")
    if d is None or not len(d):
        return
    piv = d.pivot_table(index="feature_arm", columns="condition_subset",
                        values="macro_f1_mean")
    order = [c for c in ["electrical only (F0-F5)", "thermal only (F0, F6-F8)",
                         "all nine conditions"] if c in piv.columns]
    piv = piv[order]
    rows = [r for r in ["current only (Ia, Ib)", "relative temperature only",
                        "absolute temperature only", "temperature (abs + rel)",
                        "current + temperature", "all 81 features"]
            if r in piv.index]
    piv = piv.loc[rows]
    x = np.arange(len(piv)); w = 0.8 / max(1, len(order))
    fig, ax = plt.subplots(figsize=(11.4, 4.6))
    for i, c in enumerate(order):
        b = ax.bar(x + (i - (len(order) - 1) / 2) * w, piv[c], w, label=c,
                   color=PALETTE[i], edgecolor="white", linewidth=0.7)
        _bar_labels(ax, b, "{:.3f}", dy=0.006, size=7)
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace(" (", "\n(") for r in piv.index], fontsize=8.5)
    ax.set_ylabel("macro F1")
    ax.set_ylim(0, 1.09)
    ax.set_title("Physics check: open- and short-circuit faults live in the CURRENT,\n"
                 "overheating lives in the TEMPERATURE")
    ax.legend(fontsize=8.5, ncol=3, loc="lower right")
    fm.save(fig, "F12_modality_arms",
            "If temperature beats current on the six electrical conditions - "
            "which differ by under 1.5 C - the model is not reading the fault.")


def fig_confound_subset_screen(fm: FigureMaker, res: Results) -> None:
    d = res.tables.get("17d_Confound_Screen")
    if d is None or not len(d):
        return
    d = d.sort_values("confound_drop", ascending=True)
    y = np.arange(len(d)); h = 0.38
    fig, ax = plt.subplots(figsize=(10.2, 0.46 * len(d) + 2.4))
    ax.barh(y + h/2, d["clean_macro_f1"], h, color="#3B6FB6",
            edgecolor="white", linewidth=0.6, label="clean data")
    ax.barh(y - h/2, d["under_offset_jitter"], h,
            color=["#2E8B57" if ok else "#B5485D" for ok in d["passes_confound_screen"]],
            edgecolor="white", linewidth=0.6,
            label="per-recording offset scrambled")
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(r["under_offset_jitter"] + 0.01, i - h/2,
                f"-{r['confound_drop']:.3f}", va="center", fontsize=7.5,
                color="#2E8B57" if r["passes_confound_screen"] else "#B5485D")
    ax.set_yticks(y); ax.set_yticklabels(d["subset"], fontsize=8.5)
    ax.set_xlabel("macro F1"); ax.set_xlim(0, 1.16)
    ax.axvline(1.0, color="0.85", lw=0.8)
    ax.set_title("Confound screen: what survives when the per-recording\n"
                 "offset is scrambled (red = fails, reading the recording)")
    ax.legend(fontsize=8.5, loc="lower right")
    fm.save(fig, "F21b_confound_screen",
            "A recording fingerprint is perfectly stable under noise, gain error "
            "and ambient shift, so ordinary robustness rewards it. It cannot "
            "survive its own offset being scrambled.")


def fig_feature_correlation(fm: FigureMaker, bank: FeatureBank) -> None:
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    pool = pool_indices(BLOCK_POOLS["all_blocks"])
    X = wd.X[:, pool]
    C = np.nan_to_num(np.corrcoef(X, rowvar=False))
    blocks = [FEATURE_SPECS[i].block for i in pool]
    order = np.argsort([["cur_stat", "abs_temp", "rel_temp", "cur_pair", "dead"]
                        .index(b) for b in blocks], kind="stable")
    C = C[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    bl = [blocks[i] for i in order]
    edges = [0] + [i for i in range(1, len(bl)) if bl[i] != bl[i - 1]] + [len(bl)]
    for e in edges[1:-1]:
        ax.axhline(e - 0.5, color="k", lw=0.8)
        ax.axvline(e - 0.5, color="k", lw=0.8)
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
    labels = [bl[edges[i]] for i in range(len(edges) - 1)]
    ax.set_xticks(centres); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(centres); ax.set_yticklabels(labels)
    ax.set_title(f"Feature correlation, grouped by block ({len(pool)} features)")
    ax.grid(False)
    fig.colorbar(im, fraction=0.045, label="Pearson r")
    fm.save(fig, "F10_feature_correlation",
            "Correlation of the candidate features, blocked by origin. Heavy "
            "within-block redundancy is what the selection stage exploits.")


def fig_projections(fm: FigureMaker, bank: FeatureBank, args) -> None:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    wd = bank.get(PRIMARY_WINDOW_S, "clean")
    pool = pool_indices(BLOCK_POOLS["no_dead"])
    X = StandardScaler().fit_transform(wd.X[:, pool])
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.0))
    pca = PCA(n_components=2, random_state=GLOBAL_SEED).fit(X)
    Z = pca.transform(X)
    for c in CLASSES:
        m = wd.y == c
        ax[0].scatter(Z[m, 0], Z[m, 1], s=9, alpha=0.7, label=c,
                      color=GROUP_COLORS[CLASS_INFO[c][0]],
                      edgecolors="none")
    ax[0].set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
    ax[0].set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
    ax[0].set_title("PCA of the window feature space")
    try:
        ts = TSNE(n_components=2, random_state=GLOBAL_SEED,
                  perplexity=min(30, max(5, len(X) // 40)),
                  init="pca", learning_rate="auto")
        T = ts.fit_transform(X)
        for c in CLASSES:
            m = wd.y == c
            ax[1].scatter(T[m, 0], T[m, 1], s=9, alpha=0.75, label=c,
                          color=GROUP_COLORS[CLASS_INFO[c][0]], edgecolors="none")
        ax[1].set_title("t-SNE of the same space")
        ax[1].set_xticks([]); ax[1].set_yticks([])
    except Exception:                                          # noqa: BLE001
        ax[1].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=GROUP_COLORS[v[0]],
                          label=f"{k} ({v[0]})") for k, v in CLASS_INFO.items()]
    ax[0].legend(handles=handles, fontsize=7.5, ncol=2, loc="best")
    fm.save(fig, "F11_projections",
            "Two-dimensional projections of the window features, coloured by "
            "condition. Thermal and collapsed-current groups separate cleanly; "
            "F0/F1/F2 overlap.")


# ---- protocol ----------------------------------------------------------------

def fig_leakage(fm: FigureMaker, res: Results) -> None:
    d = res.tables["08_Leakage_Ablation"].copy()
    nice = {"A_shuffled_random_CV": "windows\nshuffled CV",
            "B_blocked_no_purge": "windows\nblocked,\nno purge",
            "C_blocked_purged": "windows\nblocked+purge\n(THIS STUDY)",
            "D_blocked_purged_plus_rowindex": "windows\n+ row-index\nleak",
            "E_per_sample_shuffled_random_CV": "per-sample\nshuffled CV",
            "F_per_sample_blocked_purged": "per-sample\nblocked+purge"}
    d["lab"] = d["protocol"].map(nice).fillna(d["protocol"])
    colors = ["#B5485D", "#D9822B", "#2E8B57", "#7E5BB0", "#B5485D", "#2E8B57"]
    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    bars = ax.bar(d["lab"], d["macro_f1_mean"], yerr=d["macro_f1_std"],
                  capsize=4, color=colors[:len(d)], edgecolor="white", linewidth=0.8)
    for b, v, s in zip(bars, d["macro_f1_mean"], d["macro_f1_std"]):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 0.004, f"{v:.4f}",
                ha="center", fontsize=9, fontweight="bold")
    base = float(d.loc[d["protocol"] == "C_blocked_purged", "macro_f1_mean"].iloc[0])
    ax.axhline(base, color="#2E8B57", ls="--", lw=1.1)
    gap = res.scalars.get("leakage_gap_macro_f1_per_sample",
                          res.scalars.get("leakage_gap_macro_f1", 0.0))
    ax.annotate(f"per-sample shuffled CV is\noptimistic by {gap:+.4f} macro F1",
                xy=(0, d["macro_f1_mean"].iloc[0]), xytext=(0.6, base - 0.055),
                fontsize=9, color="#B5485D",
                arrowprops=dict(arrowstyle="->", color="#B5485D", lw=1.1))
    ax.set_ylabel("macro F1 (mean over folds)")
    ax.set_ylim(min(d["macro_f1_mean"]) - 0.09, 1.015)
    ax.set_title("How much of the usual number is protocol optimism\n"
                 "(left four: window features; right two: one row per reading)")
    fm.save(fig, "F13_leakage_ablation",
            "Identical data and model under four protocols. The published "
            "processed file's Timestamp column is reproduced in the rightmost bar.")


def fig_window_latency(fm: FigureMaker, res: Results) -> None:
    v = res.tables["04_Window_Viability"]
    l = res.tables.get("07_Window_Latency_Tradeoff")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0))
    colors = ["#2E8B57" if s == "usable" else "#D9822B" if s == "partial"
              else "#B5485D" for s in v["verdict"]]
    bars = ax[0].bar(v["window_s"].astype(str), v["usable_folds_of_20"],
                     color=colors, edgecolor="white", linewidth=0.8)
    _bar_labels(ax[0], bars, "{:.0f}", dy=0.3)
    ax[0].axhline(18, color="0.4", ls="--", lw=1, label="viability threshold")
    ax[0].set_xlabel("window length (s)"); ax[0].set_ylabel("usable folds of 20")
    ax[0].set_title("Long windows starve the 35-second F4 recording")
    ax[0].legend()
    if l is not None and len(l):
        ax[1].errorbar(l["window_s"], l["macro_f1_mean"], yerr=l["macro_f1_std"],
                       marker="o", lw=1.6, capsize=4, color=PALETTE[0],
                       label="macro F1")
        ax[1].plot(l["window_s"], l["min_class_f1_mean"], marker="s", lw=1.4,
                   ls="--", color=PALETTE[1], label="worst-class F1")
        ax[1].set_xlabel("window length = decision latency (s)")
        ax[1].set_ylabel("macro F1")
        ax[1].set_title(f"Accuracy against detection latency "
                        f"({res.scalars.get('reference_model','')})")
        ax[1].legend()
    fm.save(fig, "F14_window_latency",
            "Left: protocol viability by window length. Right: the "
            "accuracy-latency trade-off over the viable range.")


def fig_temperature_representation(fm: FigureMaker, res: Results) -> None:
    d = res.tables["09_Temperature_Representation"]
    order = ["ambient_-5", "clean", "ambient_+3", "ambient_+5", "ambient_+10"]
    xlab = ["-5 C", "as recorded", "+3 C", "+5 C", "+10 C"]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    styles = {"absolute_T": ("#B5485D", "o", "-", "absolute temperature"),
              "relative_T": ("#2E8B57", "s", "-", "relative temperature"),
              "both_T": ("#3B6FB6", "^", "--", "both")}
    for rep, (col, mk, ls, lab) in styles.items():
        sub = d[d["temperature_representation"] == rep].set_index("perturbation")
        ys = [sub.loc[p, "macro_f1_mean"] if p in sub.index else np.nan for p in order]
        es = [sub.loc[p, "macro_f1_std"] if p in sub.index else 0.0 for p in order]
        ax.errorbar(range(len(order)), ys, yerr=es, marker=mk, ls=ls, lw=1.8,
                    capsize=4, color=col, label=lab, ms=6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(xlab)
    ax.set_xlabel("ambient temperature shift applied at test time")
    ax.set_ylabel("macro F1")
    ax.set_title("Relative temperature is ambient-invariant; absolute is not")
    ax.legend(loc="lower left")
    fm.save(fig, "F15_temperature_representation",
            "Asking which bridge is hotter than its neighbours, rather than how "
            "hot it is, removes the dependence on ambient conditions entirely.")


# ---- search ------------------------------------------------------------------

def fig_convergence(fm: FigureMaker, res: Results) -> None:
    hist = res.arrays.get("fs_histories")
    if not hist:
        return
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    for i, (method, curves) in enumerate(sorted(hist.items())):
        L = max(len(c) for c in curves)
        M = np.full((len(curves), L), np.nan)
        for r, c in enumerate(curves):
            M[r, :len(c)] = c
            if len(c) < L:
                M[r, len(c):] = c[-1]
        mean = np.nanmean(M, axis=0)
        sd = np.nanstd(M, axis=0)
        x = np.arange(L)
        ax.plot(x, mean, lw=1.8, color=PALETTE[i % len(PALETTE)], label=method)
        ax.fill_between(x, mean - sd, mean + sd, color=PALETTE[i % len(PALETTE)],
                        alpha=0.13, lw=0)
    ax.set_xlabel("iteration")
    ax.set_ylabel("best fitness so far  $\\Phi$")
    ax.set_title("Search convergence (mean +/- 1 sd over folds and seeds, "
                 "matched budgets)")
    ax.legend(ncol=2, fontsize=8.5)
    fm.save(fig, "F16_convergence",
            "Best-so-far fitness against iteration for every selector, "
            "averaged over independent runs at an identical evaluation budget.")


def fig_fs_comparison(fm: FigureMaker, res: Results) -> None:
    d = res.tables["11_FS_Runs"]
    sub = d[d["method"].isin(ALL_FS_METHODS)]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    methods = sorted(sub["method"].unique(),
                     key=lambda m: -sub[sub["method"] == m]["test_macro_f1"].mean())
    data = [sub[sub["method"] == m]["test_macro_f1"].dropna().to_numpy() for m in methods]
    try:        # matplotlib >= 3.9 renamed `labels` to `tick_labels`
        bp = ax[0].boxplot(data, tick_labels=methods, patch_artist=True,
                           widths=0.6, medianprops=dict(color="black", lw=1.4))
    except TypeError:
        bp = ax[0].boxplot(data, labels=methods, patch_artist=True, widths=0.6,
                           medianprops=dict(color="black", lw=1.4))
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(PALETTE[i % len(PALETTE)])
        patch.set_alpha(0.75)
    for i, arr in enumerate(data):
        ax[0].scatter(np.full(len(arr), i + 1) + np.random.default_rng(i).normal(0, 0.05, len(arr)),
                      arr, s=12, color="0.2", alpha=0.55, zorder=3)
    for label, ls, col in [("TraditionalFS", "--", "#B5485D"),
                           ("AllFeatures", ":", "0.35")]:
        if label in d["method"].values:
            v = d[d["method"] == label]["test_macro_f1"].mean()
            ax[0].axhline(v, ls=ls, lw=1.3, color=col, label=f"{label} ({v:.4f})")
    ax[0].set_ylabel("held-out macro F1")
    ax[0].set_title("Selector comparison on nested outer folds")
    ax[0].tick_params(axis="x", rotation=30)
    ax[0].legend(fontsize=8)

    agg = d.groupby("method").agg(nf=("n_features", "mean"),
                                  f1=("test_macro_f1", "mean"),
                                  ns=("n_sensors", "mean")).reset_index()
    sizes = 28 + 24 * (agg["ns"] - agg["ns"].min() + 1)
    for i, r in agg.iterrows():
        ax[1].scatter(r["nf"], r["f1"], s=sizes.iloc[i],
                      color=PALETTE[i % len(PALETTE)], edgecolor="white",
                      linewidth=1.0, zorder=3)
        ax[1].annotate(r["method"], (r["nf"], r["f1"]), fontsize=8,
                       xytext=(5, 4), textcoords="offset points")
    ax[1].set_xlabel("features selected (mean)")
    ax[1].set_ylabel("held-out macro F1")
    ax[1].set_title("Parsimony against accuracy\n(marker size = physical sensors needed)")
    fm.save(fig, "F17_fs_comparison",
            "Left: distribution of held-out macro F1 per selector over nested "
            "runs. Right: the accuracy-parsimony-hardware trade-off.")


def fig_selection_frequency(fm: FigureMaker, res: Results) -> None:
    d = res.tables["13_Feature_Selection_Frequency"]
    piv = d.pivot_table(index="feature", columns="method",
                        values="selection_frequency")
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    keep = piv.head(40)
    blocks = {f.name: f.block for f in FEATURE_SPECS}
    fig, ax = plt.subplots(figsize=(9.4, 10.5))
    im = ax.imshow(keep.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(keep.shape[1]))
    ax.set_xticklabels(keep.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels([f"{n}  [{blocks.get(n,'')}]" for n in keep.index], fontsize=7.5)
    ax.set_title("How often each feature was selected\n(top 40 by mean frequency)")
    ax.grid(False)
    fig.colorbar(im, fraction=0.03, label="selection frequency")
    fm.save(fig, "F19_selection_frequency",
            "Stability selection across every nested run. Features chosen in at "
            "least half the runs form each method's consensus subset.")


def fig_sensor_usage(fm: FigureMaker, res: Results) -> None:
    d = res.tables["13b_Consensus_Subsets"]
    methods = d["method"].tolist()
    M = np.zeros((len(methods), len(SENSORS)))
    for i, r in d.iterrows():
        for j, s in enumerate(SENSORS):
            M[i, j] = 1.0 if s in str(r["sensors"]).split("+") else 0.0
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(methods) + 2.4))
    ax.imshow(M, cmap="Greens", vmin=0, vmax=1.4, aspect="auto")
    ax.set_xticks(range(len(SENSORS)))
    ax.set_xticklabels([f"{s}\n{'DEAD' if s in DEAD_SENSORS else ''}" for s in SENSORS])
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods, fontsize=8.5)
    for i in range(len(methods)):
        for j in range(len(SENSORS)):
            ax.text(j, i, "yes" if M[i, j] else "-", ha="center", va="center",
                    fontsize=8, color="white" if M[i, j] else "0.5",
                    fontweight="bold" if M[i, j] else "normal")
    ax.set_title("Which physical sensors each consensus subset needs")
    ax.grid(False)
    fm.save(fig, "F20_sensor_usage",
            "The selection is also a hardware decision: a sensor with no "
            "selected feature comes off the board.")


def fig_objective_sensitivity(fm: FigureMaker, res: Results) -> None:
    d = res.tables.get("14b_Objective_Sensitivity_Pivot")
    if d is None or not len(d):
        return
    order = ["accuracy_only", "balanced", "robustness_heavy"]
    d = d.set_index("weighting").reindex([o for o in order if o in d["weighting"].values]
                                         ).reset_index()
    x = np.arange(len(d))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    w = 0.38
    ax[0].bar(x - w / 2, d["n_features"], w, label="features", color=PALETTE[0],
              edgecolor="white")
    ax[0].bar(x + w / 2, d["n_sensors"], w, label="physical sensors",
              color=PALETTE[2], edgecolor="white")
    ax[0].set_xticks(x); ax[0].set_xticklabels(d["weighting"], rotation=15)
    ax[0].set_title("Subset size as the objective shifts")
    ax[0].legend()
    ax[1].bar(x - w / 2, d["abs_temp_features"], w, label="absolute temperature",
              color="#B5485D", edgecolor="white")
    ax[1].bar(x + w / 2, d["rel_temp_features"], w, label="relative temperature",
              color="#2E8B57", edgecolor="white")
    ax[1].set_xticks(x); ax[1].set_xticklabels(d["weighting"], rotation=15)
    ax[1].set_title("Weighting robustness moves the search toward\n"
                    "ambient-invariant features")
    ax[1].legend()
    fm.save(fig, "F18_objective_sensitivity",
            "Evidence that the robustness term drives the selection: the chosen "
            "subset composition changes with the weighting.")


# ---- robustness, final model, statistics -------------------------------------

def fig_robustness_heatmap(fm: FigureMaker, res: Results) -> None:
    d = res.tables["17_Robustness_Battery"]
    piv = d.pivot_table(index="subset", columns="perturbation",
                        values="macro_f1_mean")
    held = [p for p in d[~d["used_by_search"]]["perturbation"].unique()]
    srch = [p for p in d[d["used_by_search"]]["perturbation"].unique()]
    cols = (["clean"] if "clean" in piv.columns else []) + \
           sorted([c for c in held if c != "clean"]) + sorted(srch)
    cols = [c for c in cols if c in piv.columns]
    piv = piv[cols]
    piv = piv.loc[piv[[c for c in cols if c not in srch]].mean(axis=1)
                  .sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(cols), 0.44 * len(piv) + 2.6))
    im = ax.imshow(piv.to_numpy(), cmap="RdYlGn", vmin=0.3, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c + ("  *" if c in srch else "") for c in cols],
                       rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index, fontsize=8.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.to_numpy()[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="black" if v > 0.55 else "white")
    if srch:
        ax.axvline(len(cols) - len(srch) - 0.5, color="black", lw=1.6)
    ax.set_title("Stress battery: macro F1 by subset and perturbation\n"
                 "(columns marked * were used by the search and are NOT "
                 "evidence of robustness)")
    ax.grid(False)
    fig.colorbar(im, fraction=0.025, label="macro F1")
    fm.save(fig, "F21_robustness_heatmap",
            "Every subset fitted once on clean training data, then asked to "
            "predict from perturbed sensor streams. The held-out block left of "
            "the rule is what supports a robustness claim.")


def fig_robustness_curves(fm: FigureMaker, res: Results) -> None:
    d = res.tables["17_Robustness_Battery"]
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.4))
    noise = [("clean", 0.0)] + [(f"noise_{v:.2f}", v)
                                for v in (0.05, 0.10, 0.20, 0.40)]
    amb = [("ambient_-5", -5), ("clean", 0), ("ambient_+3", 3),
           ("ambient_+5", 5), ("ambient_+10", 10)]
    subsets = sorted(d["subset"].unique())
    for i, s in enumerate(subsets):
        sub = d[d["subset"] == s].set_index("perturbation")
        xs = [v for p, v in noise if p in sub.index]
        ys = [sub.loc[p, "macro_f1_mean"] for p, v in noise if p in sub.index]
        if len(ys) >= 3:
            ax[0].plot(xs, ys, marker="o", lw=1.5, ms=4.5,
                       color=PALETTE[i % len(PALETTE)], label=s)
        xs2 = [v for p, v in amb if p in sub.index]
        ys2 = [sub.loc[p, "macro_f1_mean"] for p, v in amb if p in sub.index]
        if len(ys2) >= 3:
            ax[1].plot(xs2, ys2, marker="s", lw=1.5, ms=4.5,
                       color=PALETTE[i % len(PALETTE)], label=s)
    ax[0].set_xlabel("additive sensor noise (fraction of in-run variability)")
    ax[0].set_ylabel("macro F1")
    ax[0].set_title("Graceful degradation under noise")
    ax[1].set_xlabel("ambient temperature shift (deg C)")
    ax[1].set_ylabel("macro F1")
    ax[1].set_title("Sensitivity to ambient conditions")
    ax[1].legend(fontsize=7.0, ncol=1, loc="lower left")
    fm.save(fig, "F22_robustness_curves",
            "Degradation profiles. Lean subsets are the most accurate on clean "
            "data but not always the most durable.")


def fig_critical_difference(fm: FigureMaker, res: Results) -> None:
    for sheet, title, stem in [
            ("26_Friedman_FS_Ranks", "Feature-selection methods", "F23_cd_feature_selection"),
            ("25_Friedman_Classifiers_Ranks", "Classifiers", "F23b_cd_classifiers")]:
        rk = res.tables.get(sheet)
        om = res.tables.get("30_Omnibus_Tests")
        if rk is None or not len(rk) or om is None:
            continue
        key = "feature-selection" if "FS" in sheet else "classifiers"
        row = om[om["comparison"].astype(str).str.contains(key, case=False)]
        if len(row) == 0 or "nemenyi_critical_difference" not in row.columns:
            continue
        cd = float(row.iloc[0]["nemenyi_critical_difference"])
        pval = float(row.iloc[0]["p_value"])
        rk = rk.sort_values("mean_rank").reset_index(drop=True)
        n = len(rk)
        fig, ax = plt.subplots(figsize=(9.2, 1.1 + 0.42 * n))
        lo, hi = 0.6, n + 0.4
        ax.set_xlim(lo, hi); ax.set_ylim(-0.6, n * 0.42 + 0.9)
        ax.hlines(n * 0.42 + 0.45, lo, hi, color="black", lw=1.4)
        for t in range(1, n + 1):
            ax.vlines(t, n * 0.42 + 0.38, n * 0.42 + 0.52, color="black", lw=1.0)
            ax.text(t, n * 0.42 + 0.62, str(t), ha="center", fontsize=8.5)
        for i, r in rk.iterrows():
            y = n * 0.42 + 0.45 - (i + 1) * 0.42
            ax.plot([r["mean_rank"], r["mean_rank"]], [y, n * 0.42 + 0.45],
                    color=PALETTE[i % len(PALETTE)], lw=1.2)
            ax.plot([r["mean_rank"], lo + 0.12], [y, y],
                    color=PALETTE[i % len(PALETTE)], lw=1.2)
            ax.text(lo + 0.06, y, f"{r['method']}  ({r['mean_rank']:.2f})",
                    ha="right", va="center", fontsize=8.5)
        if np.isfinite(cd):
            groups = []
            ranks = rk["mean_rank"].to_numpy()
            for i in range(n):
                j = i
                while j + 1 < n and ranks[j + 1] - ranks[i] <= cd:
                    j += 1
                if j > i:
                    groups.append((i, j))
            merged = [g for g in groups
                      if not any(g != h and h[0] <= g[0] and g[1] <= h[1] for h in groups)]
            for gi, (a, b) in enumerate(merged):
                y = -0.08 - gi * 0.14
                ax.hlines(y, ranks[a] - 0.04, ranks[b] + 0.04, color="0.25", lw=3.2)
            ax.hlines(n * 0.42 + 0.84, lo + 0.2, lo + 0.2 + cd, color="black", lw=2.2)
            ax.text(lo + 0.2 + cd / 2, n * 0.42 + 0.9, f"CD = {cd:.2f}",
                    ha="center", fontsize=8.5)
        ax.set_title(f"{title}: Nemenyi critical-difference diagram"
                     + (f"  (Friedman p = {pval:.3g})" if np.isfinite(pval) else ""),
                     fontsize=10.5)
        ax.axis("off")
        fm.save(fig, stem,
                "Mean ranks over paired folds. Methods joined by a bar are not "
                "separated at the 5% level.")


def fig_confusion(fm: FigureMaker, res: Results) -> None:
    cm = res.arrays.get("final_confusion")
    if cm is None:
        return
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(1, 2, figsize=(13.2, 5.4))
    for a, M, title, fmt, cmap in [
            (ax[0], cm, "Counts (pooled out-of-fold)", "{:d}", "Blues"),
            (ax[1], cmn, "Row-normalised (recall)", "{:.2f}", "Blues")]:
        im = a.imshow(M, cmap=cmap, vmin=0,
                      vmax=M.max() if M is cm else 1.0)
        a.set_xticks(range(len(CLASSES)))
        a.set_xticklabels([f"{c}" for c in CLASSES])
        a.set_yticks(range(len(CLASSES)))
        a.set_yticklabels([f"{c} ({CLASS_INFO[c][0][:5]})" for c in CLASSES],
                          fontsize=8.5)
        a.set_xlabel("predicted"); a.set_ylabel("true")
        a.set_title(title)
        thr = (M.max() if M is cm else 1.0) * 0.55
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                v = M[i, j]
                if (v if M is cm else v) > 0:
                    a.text(j, i, fmt.format(int(v) if M is cm else v),
                           ha="center", va="center", fontsize=7.8,
                           color="white" if v > thr else "black")
        a.grid(False)
    fig.suptitle(f"Final configuration: {res.scalars.get('reference_model','')} on "
                 f"{res.scalars.get('final_subset_name','')}", y=1.01, fontsize=11.5)
    fm.save(fig, "F24_confusion_matrix",
            "Pooled out-of-fold confusion. The residual error concentrates on "
            "F0 against the two open-circuit conditions.")


def fig_per_class(fm: FigureMaker, res: Results) -> None:
    d = res.tables.get("20_PerClass_Metrics")
    if d is None:
        return
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    w = 0.27
    for i, (col, lab) in enumerate([("precision", "precision"),
                                    ("recall", "recall"), ("f1", "F1")]):
        bars = ax.bar(x + (i - 1) * w, d[col], w, label=lab,
                      color=PALETTE[i], edgecolor="white", linewidth=0.7)
        _bar_labels(ax, bars, "{:.2f}", dy=0.008, size=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['class']}\nn={int(r['support_windows'])}"
                        for _, r in d.iterrows()], fontsize=8)
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("score")
    ax.set_title("Per-condition performance of the final configuration")
    ax.legend(ncol=3, loc="lower right")
    fm.save(fig, "F25_per_class_metrics",
            "Per-condition precision, recall and F1 with window support.")


def fig_roc_pr_calibration(fm: FigureMaker, res: Results) -> None:
    P = res.arrays.get("final_proba")
    yt = res.arrays.get("final_y_true")
    if P is None or yt is None or len(P) != len(yt):
        return
    from sklearn.metrics import (average_precision_score, precision_recall_curve,
                                 roc_curve)
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(1, 3, figsize=(15.0, 4.3))
    for i, c in enumerate(CLASSES):
        yb = (yt == c).astype(int)
        if yb.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(yb, P[:, i])
        ax[0].plot(fpr, tpr, lw=1.3, color=PALETTE[i % len(PALETTE)],
                   label=f"{c} (AUC {roc_auc_score(yb, P[:, i]):.3f})")
        pr, rc, _ = precision_recall_curve(yb, P[:, i])
        ax[1].plot(rc, pr, lw=1.3, color=PALETTE[i % len(PALETTE)],
                   label=f"{c} (AP {average_precision_score(yb, P[:, i]):.3f})")
    ax[0].plot([0, 1], [0, 1], ls=":", color="0.5", lw=1)
    ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate")
    ax[0].set_title("ROC, one-vs-rest"); ax[0].legend(fontsize=6.6, loc="lower right")
    ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
    ax[1].set_title("Precision-recall, one-vs-rest")
    ax[1].legend(fontsize=6.6, loc="lower left")
    conf = P.max(axis=1)
    correct = (np.array(CLASSES)[P.argmax(axis=1)] == yt).astype(int)
    try:
        frac, mean_pred = calibration_curve(correct, conf, n_bins=10, strategy="quantile")
        ax[2].plot(mean_pred, frac, marker="o", lw=1.6, color=PALETTE[0],
                   label="observed")
        ax[2].plot([0, 1], [0, 1], ls=":", color="0.5", lw=1, label="perfect")
        ax[2].set_xlabel("predicted confidence"); ax[2].set_ylabel("observed accuracy")
        ax[2].set_title("Reliability of the top-class confidence")
        ax[2].legend()
    except Exception:                                          # noqa: BLE001
        ax[2].set_visible(False)
    fm.save(fig, "F26_roc_pr_calibration",
            "Threshold-free diagnostics for the final configuration, plus a "
            "reliability curve for its confidence scores.")


def fig_learning_curve(fm: FigureMaker, res: Results) -> None:
    d = res.tables.get("23_Learning_Curve")
    if d is None or not len(d):
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.errorbar(d["mean_train_windows"], d["macro_f1_mean"],
                yerr=d["macro_f1_std"], marker="o", lw=1.8, capsize=4,
                color=PALETTE[0])
    ax.set_xlabel("training windows")
    ax.set_ylabel("macro F1")
    ax.set_title("Learning curve: how much data the task actually needs")
    fm.save(fig, "F29_learning_curve",
            "Performance against training-set size, which bounds how much a "
            "larger dataset could help.")


def fig_permutation_importance(fm: FigureMaker, res: Results) -> None:
    d = res.tables.get("22_Permutation_Importance")
    if d is None or not len(d):
        return
    d = d.head(25).iloc[::-1]
    colors = {"cur_stat": PALETTE[0], "abs_temp": "#B5485D",
              "rel_temp": "#2E8B57", "cur_pair": PALETTE[1], "dead": "0.6"}
    fig, ax = plt.subplots(figsize=(8.2, 0.33 * len(d) + 1.8))
    ax.barh(range(len(d)), d["permutation_importance_mean"],
            xerr=d["permutation_importance_std"],
            color=[colors.get(b, "0.5") for b in d["block"]],
            edgecolor="white", linewidth=0.6, capsize=2.5)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["feature"], fontsize=8)
    ax.set_xlabel("drop in macro F1 when shuffled")
    ax.set_title("Permutation importance on the final subset")
    ax.legend(handles=[Patch(facecolor=v, label=k) for k, v in colors.items()
                       if k in set(d["block"])], fontsize=8, loc="lower right")
    fm.save(fig, "F30_permutation_importance",
            "Which features the final model actually relies on.")


def fig_imbalance(fm: FigureMaker, res: Results) -> None:
    d = res.tables.get("16_Imbalance_Treatments")
    if d is None or not len(d):
        return
    subs = sorted(d["subset"].unique())
    fig, ax = plt.subplots(1, len(subs), figsize=(6.4 * len(subs), 4.3), squeeze=False)
    for k, s in enumerate(subs):
        a = ax[0][k]
        sub = d[d["subset"] == s].sort_values("macro_f1_mean", ascending=False)
        bars = a.bar(sub["treatment"], sub["macro_f1_mean"],
                     yerr=sub["macro_f1_std"], capsize=3.5,
                     color=[PALETTE[i % len(PALETTE)] for i in range(len(sub))],
                     edgecolor="white", linewidth=0.7)
        _bar_labels(a, bars, "{:.4f}", dy=0.004, size=7)
        a.set_title(f"subset: {s}")
        a.set_ylabel("macro F1")
        a.tick_params(axis="x", rotation=40)
        lo = max(0.0, sub["macro_f1_mean"].min() - 0.05)
        a.set_ylim(lo, min(1.02, sub["macro_f1_mean"].max() + 0.04))
    fig.suptitle("Imbalance treatments change almost nothing - the rare classes "
                 "are the easy ones", y=1.03, fontsize=11.5)
    fm.save(fig, "F31_imbalance_treatments",
            "Seven treatments, all fitted inside the training folds. The flat "
            "result is explained by which classes are actually hard.")


def fig_hyperparameters(fm: FigureMaker, res: Results) -> None:
    d = res.tables.get("15b_Hyperparameter_Summary")
    if d is None or not len(d):
        return
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    bars = ax.bar(d["searcher"], d["test_macro_f1_mean"],
                  yerr=d["test_macro_f1_std"].fillna(0), capsize=4,
                  color=[PALETTE[i] for i in range(len(d))],
                  edgecolor="white", linewidth=0.8)
    _bar_labels(ax, bars, "{:.4f}", dy=0.003)
    for b, n in zip(bars, d["budget_evaluations"]):
        ax.text(b.get_x() + b.get_width() / 2, 0.002 + ax.get_ylim()[0],
                f"{int(n)} evals", ha="center", fontsize=7.5, color="white")
    ax.set_ylabel("held-out macro F1")
    ax.set_title("Hyperparameter search at a matched budget")
    lo = max(0.0, d["test_macro_f1_mean"].min() - 0.03)
    ax.set_ylim(lo, min(1.02, d["test_macro_f1_mean"].max() + 0.02))
    fm.save(fig, "F32_hyperparameter_search",
            "Metaheuristic tuning against random search at the same number of "
            "evaluations, plus untuned defaults.")


def fig_inference_cost(fm: FigureMaker, res: Results) -> None:
    d = res.tables.get("24_Inference_Cost")
    if d is None or not len(d):
        return
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 3.9))
    b1 = ax[0].bar(d["model"], d["train_seconds"], color=PALETTE[0],
                   edgecolor="white", linewidth=0.8)
    _bar_labels(ax[0], b1, "{:.2f}", dy=0.01)
    ax[0].set_ylabel("seconds"); ax[0].set_title("Training time")
    ax[0].tick_params(axis="x", rotation=25)
    b2 = ax[1].bar(d["model"], d["microseconds_per_window"], color=PALETTE[2],
                   edgecolor="white", linewidth=0.8)
    _bar_labels(ax[1], b2, "{:.0f}", dy=1.0)
    ax[1].set_ylabel("microseconds per decision")
    ax[1].set_title("Inference cost per window")
    ax[1].tick_params(axis="x", rotation=25)
    fm.save(fig, "F34_inference_cost",
            "Training and per-decision cost, relevant to running the detector "
            "on embedded hardware.")


def build_all_figures(res: Results, bank: FeatureBank, runs: List[RawRun],
                      fs: float, args: argparse.Namespace,
                      outdir: Path, journal: Journal) -> Path:
    fm = FigureMaker(outdir, journal)
    fm.attempt(fig_class_distribution, res)
    fm.attempt(fig_raw_timeseries, runs, fs)
    fm.attempt(fig_temperature_profile, res)
    fm.attempt(fig_current_profile, res)
    fm.attempt(fig_sensor_diagnostics, res)
    fm.attempt(fig_aliasing, runs, fs, res)
    fm.attempt(fig_autocorr_heatmaps, res)
    fm.attempt(fig_confound_screen, res)
    fm.attempt(fig_modality_arms, res)
    fm.attempt(fig_confound_subset_screen, res)
    fm.attempt(fig_feature_correlation, bank)
    fm.attempt(fig_projections, bank, args)
    fm.attempt(fig_leakage, res)
    fm.attempt(fig_window_latency, res)
    fm.attempt(fig_temperature_representation, res)
    fm.attempt(fig_convergence, res)
    fm.attempt(fig_fs_comparison, res)
    fm.attempt(fig_objective_sensitivity, res)
    fm.attempt(fig_selection_frequency, res)
    fm.attempt(fig_sensor_usage, res)
    fm.attempt(fig_robustness_heatmap, res)
    fm.attempt(fig_robustness_curves, res)
    fm.attempt(fig_critical_difference, res)
    fm.attempt(fig_confusion, res)
    fm.attempt(fig_per_class, res)
    fm.attempt(fig_roc_pr_calibration, res)
    fm.attempt(fig_learning_curve, res)
    fm.attempt(fig_permutation_importance, res)
    fm.attempt(fig_imbalance, res)
    fm.attempt(fig_hyperparameters, res)
    fm.attempt(fig_inference_cost, res)
    return fm.finalise(outdir)


# ==============================================================================
# SECTION 13 - EXCEL REPORT
# ==============================================================================

SHEET_NOTES = {
    "00_Key_Findings": "Headline numbers and the claims they support.",
    "00_Sheet_Index": "What every other sheet contains.",
    "01_Environment": "Package versions, seeds, protocol constants, file hashes.",
    "02_Dataset_Summary": "Per-condition counts, durations, temperatures and currents.",
    "02b_Acquisition_Order": "Wall-clock acquisition order - the ambient confound.",
    "03_Sensor_Diagnostics": "Evidence that VDC, IDC and VD carry no signal.",
    "03b_PerClass_ADC_Stats": "Per-condition mean and sd of every raw channel.",
    "03c_Aliasing_Autocorrelation": "Dominant frequency, lag-1 autocorrelation, thermal drift.",
    "04_Window_Viability": "Which window lengths the purged protocol can support.",
    "04c_Confound_Feature_Screen": "Per-feature test for recording-fingerprint behaviour.",
    "04d_Acquisition_Time_Drift": "Per-condition feature means against when each was recorded.",
    "08b_Sensor_Modality_Arms": "Physics check: current vs temperature on electrical vs thermal faults.",
    "08c_Modality_Pivot": "The same result as a compact matrix.",
    "17d_Confound_Screen": "Which candidate subsets survive their per-recording offset being scrambled.",
    "17e_Recording_Centring_Control": "Second confound control, reported as a lower bound.",
    "05_Feature_Catalog": "All candidate features, their block and the sensors each needs.",
    "05b_Feature_Pools": "Named feature pools used by the ablations.",
    "06_Baselines": "Model zoo on every window length, no selection, blocked CV.",
    "06b_Baselines_PerFold": "Per-fold scores behind the baseline table.",
    "07_Window_Latency_Tradeoff": "Accuracy against decision latency.",
    "08_Leakage_Ablation": "Four protocols on identical data - the optimism measurement.",
    "09_Temperature_Representation": "Absolute vs relative temperature under ambient shifts.",
    "09b_Temperature_Pivot": "The same result as a compact pivot.",
    "10_Surrogate_Comparison": "Per-mask behaviour of the search surrogate and the XGBoost reference.",
    "10b_Surrogate_Verdict": "Monotonicity and agreement statistics, and what they justify.",
    "11_FS_Runs": "Every nested feature-selection run, one row each.",
    "11c_TraditionalFS_Audit": "Filter-trio scores for the classical reference subset.",
    "12_FS_Summary": "Per-selector summary with subset size, sensors and budget.",
    "12b_Selection_Rule": "How the downstream selector was chosen, and why not by test score.",
    "13_Feature_Selection_Frequency": "Stability selection: how often each feature was chosen.",
    "13b_Consensus_Subsets": "The consensus subset each selector converged on.",
    "14_Objective_Sensitivity": "Selection under three objective weightings.",
    "14b_Objective_Sensitivity_Pivot": "Mean subset composition per weighting.",
    "15_Hyperparameter_Runs": "Every tuning run with the configuration found.",
    "15b_Hyperparameter_Summary": "Tuning versus random search at a matched budget.",
    "15c_Tuning_Applicability": "Whether the tuned configuration reaches the final model.",
    "16_Imbalance_Treatments": "Seven resampling and weighting treatments.",
    "17_Robustness_Battery": "Full stress battery; 'used_by_search' flags non-held-out rows.",
    "17b_Robustness_Summary": "Held-out robustness per subset, with worst-case drop.",
    "17c_Robustness_Pivot": "Held-out battery as a subset-by-perturbation matrix.",
    "18_FinalModel_PerFold": "Per-fold scores of the final configuration.",
    "19_FinalModel_Headline": "Final configuration with bootstrap intervals.",
    "20_PerClass_Metrics": "Per-condition precision, recall, F1 and support.",
    "21_Confusion_Counts": "Pooled out-of-fold confusion matrix, counts.",
    "21b_Confusion_Normalised": "The same matrix normalised by true class.",
    "22_Permutation_Importance": "What the final model relies on.",
    "23_Learning_Curve": "Macro F1 against training-set size.",
    "24_Inference_Cost": "Training and per-decision timing.",
    "25_Friedman_Classifiers_Ranks": "Mean ranks of the classifiers.",
    "26_Friedman_FS_Ranks": "Mean ranks of the selectors.",
    "27_CorrectedTTest_FS": "Nadeau-Bengio corrected t-tests among selectors.",
    "28_CorrectedTTest_Key_Claims": "Corrected t-tests for leakage, temperature and tuning.",
    "29_McNemar_Final_vs_AllFeatures": "McNemar on pooled predictions: final model vs default-settings reference model on all working-sensor features (see the note column).",
    "30_Omnibus_Tests": "Friedman omnibus results and Nemenyi critical differences.",
    "31_Pairwise_Tests": "All pairwise Wilcoxon tests with Holm-corrected p-values.",
    "17e_Planted_Dose": "Planted-confound control: every magnitude x replicate x subset.",
    "17c1_Screen_Calibration_Draws": "Screen calibration: genuine signals under every jitter size x draw.",
    "17c2_Screen_Calibration": "Screen calibration: how much jitter each genuine signal tolerates; sets the gate.",
    "17f_Planted_Summary": "Planted-confound control: detection rate per magnitude and subset.",
    "17g_Planted_Selection": "Planted-confound control: what the search chose, and the screen verdicts.",
    "17h_Planted_Verdict": "Planted-confound control: headline quantities.",
    "32_Figure_Index": "Every figure in figures.zip with its caption.",
    "33_Runtime": "Wall time per stage.",
}


def _safe_sheet(name: str, used: set) -> str:
    bad = set(':\\/?*[]')
    s = "".join("_" if ch in bad else ch for ch in str(name))[:31]
    base = s
    i = 2
    while s.lower() in used:
        suffix = f"_{i}"
        s = base[:31 - len(suffix)] + suffix
        i += 1
    used.add(s.lower())
    return s


def build_key_findings(res: Results) -> pd.DataFrame:
    s = res.scalars
    rows: List[Dict[str, Any]] = []

    def add(claim: str, value: Any, detail: str) -> None:
        rows.append({"claim": claim, "value": value, "where_to_look": detail})

    add("Reconstruction of the published master table from the nine "
        "per-condition files", "exact" if s.get("reconstruction_exact", True) else "mismatch",
        "01_Environment")
    add("Dead sensors identified (span < 100 ADC counts, class means within "
        "1 count, near-zero autocorrelation)", ", ".join(DEAD_SENSORS),
        "03_Sensor_Diagnostics, F06")
    add("Electrical frequency vs sampling rate (aliasing)",
        f"{s.get('electrical_hz')} Hz electrical vs {s.get('sampling_hz')} Hz sampled "
        f"-> aliased beat near {s.get('alias_hz')} Hz",
        "03c_Aliasing_Autocorrelation, F07")
    add("CLAIM 1a - optimism of shuffled CV, PER-SAMPLE representation "
        "(how this dataset is normally used)",
        s.get("leakage_gap_macro_f1_per_sample"), "08_Leakage_Ablation, F13")
    add("CLAIM 1b - optimism of shuffled CV, WINDOWED representation "
        "(windowing already averages away much of the duplication)",
        s.get("leakage_gap_macro_f1_windowed"), "08_Leakage_Ablation, F13")
    add("CLAIM 2 - relative temperature under a +10 C ambient shift",
        s.get("relative_vs_absolute_plus10", "see sheet"),
        "09_Temperature_Representation, F15")
    add("CONFOUND - features flagged as possible recording fingerprints",
        s.get("n_fingerprint_flagged_features"), "04c_Confound_Feature_Screen, F09")
    add("CONFOUND SCREEN - jitter SD, calibrated on the genuine thermal "
        "signal (capped at v2's 16 counts) / draws per verdict",
        f"{s.get('screen_sigma_gate')} counts / {s.get('screen_draws')}",
        "17c2_Screen_Calibration")
    add("CONFOUND SCREEN - largest jitter SD tolerated by genuine relative "
        "temperature (thermal faults) / by genuine phase currents (electrical "
        "faults)",
        f"{s.get('screen_reltemp_tolerance_sigma')} / "
        f"{s.get('screen_currents_tolerance_sigma')}", "17c2_Screen_Calibration, Fig7")
    add("CONFOUND - candidate subsets failing the offset-jitter screen",
        s.get("n_subsets_failing_confound_screen"), "17d_Confound_Screen, F21")
    add("CONFOUND - failing at sigma 16 (v2 magnitude, multi-draw) / verdicts "
        "that differ from v2's single draw",
        f"{s.get('n_subsets_failing_at_sigma16')} / "
        f"{s.get('n_verdicts_changed_vs_v2')}", "17d_Confound_Screen")
    add("CONFOUND - subsets rejected before the final pick",
        ", ".join(s.get("confound_rejected_subsets", [])) or "none",
        "17d_Confound_Screen")
    add("PHYSICS CHECK - electrical faults: current-only vs temperature-only",
        f"{s.get('electrical_current_only')} vs {s.get('electrical_temperature_only')} "
        f"(ordering {'holds' if s.get('physics_ordering_holds') else 'INVERTED'})",
        "08b_Sensor_Modality_Arms, F12")
    add("CLAIM 3 - most robust subset on HELD-OUT perturbations",
        s.get("most_robust_subset"), "17b_Robustness_Summary, F21")
    add("CLAIM 4 - selector carried forward (chosen by inner fitness)",
        s.get("fs_winner_by_inner_fitness"), "12_FS_Summary, 12b_Selection_Rule")
    add("Selector that scored best on held-out folds (descriptive only)",
        s.get("fs_winner_by_heldout_test"), "12b_Selection_Rule")
    add("How the final configuration was chosen",
        s.get("final_subset_selection_rule"), "12b_Selection_Rule")
    add("Final configuration", f"{s.get('reference_model')} on "
        f"{s.get('final_subset_name')}", "19_FinalModel_Headline")
    add("Final feature count / physical sensors needed",
        f"{len(s.get('final_features', []))} features, "
        f"{len(s.get('final_sensors', []))} sensors "
        f"({'+'.join(s.get('final_sensors', []))})", "19_FinalModel_Headline")
    add("Spread across all imbalance treatments (expected to be small)",
        s.get("imbalance_spread_macro_f1"), "16_Imbalance_Treatments, F31")
    add("Search surrogate: fitness monotonicity vs subset size "
        "(higher is a better evaluator)",
        f"search {s.get('surrogate_monotonicity_search')} vs "
        f"XGBoost reference {s.get('surrogate_monotonicity_reference')}",
        "10b_Surrogate_Verdict")
    add("Why the search surrogate was substituted",
        s.get("surrogate_verdict"), "10b_Surrogate_Verdict")
    add("Shortest recording - the binding constraint on window length",
        f"{s.get('shortest_recording_samples')} samples (F4, 34.8 s)",
        "04_Window_Viability")
    add("PLANTED CONTROL - sensitivity: planted fingerprint detected at the "
        "matched magnitude (planted offset SD = calibrated screen jitter SD)",
        f"{s.get('plant_sensitivity_at_matched_delta')} at "
        f"{s.get('plant_matched_delta_counts')} counts", "17f_Planted_Summary, Fig7")
    add("PLANTED CONTROL - planted magnitudes detected in at least "
        f"{PLANT_DETECT_RATE:.0%} of replicates (ADC counts)",
        s.get("plant_detection_band_counts"), "17f_Planted_Summary, Fig7")
    add("PLANTED CONTROL - exploitation: drop of the final configuration "
        "under VD jitter, unplanted / largest with a plant beside it",
        f"{s.get('plant_final_drop_at_zero')} / {s.get('plant_final_drop_max')}",
        "17f_Planted_Summary, Fig7")
    add("PLANTED CONTROL - selection: share of chosen features from the planted "
        "channel, planted vs the identical searches on unplanted data",
        f"{s.get('plant_selection_planted_share_mean')} vs "
        f"{s.get('plant_selection_unplanted_share_mean')}", "17g_Planted_Selection")
    add("PLANTED CONTROL - selection: chosen subsets refused by the screen pointed "
        "at the planted channel, planted vs unplanted; and by the thermistor-only "
        "screen",
        f"{s.get('plant_selection_refused_by_planted_screen')} vs "
        f"{s.get('plant_selection_unplanted_refused_by_same_screen')}; "
        f"{s.get('plant_selection_caught_by_main_screen')}", "17g_Planted_Selection")
    add("One recording per condition: cross-event generalisation is NOT testable",
        "stated limitation", "report this in the paper's limitations section")
    return pd.DataFrame(rows)


def write_excel(res: Results, outdir: Path, journal: Journal,
                figure_index: Optional[pd.DataFrame]) -> Path:
    path = outdir / "results.xlsx"
    engine = None
    for cand in ("xlsxwriter", "openpyxl"):
        try:
            __import__(cand)
            engine = cand
            break
        except Exception:                                      # noqa: BLE001
            continue
    if engine is None:
        journal.warn("no Excel writer available - exporting CSVs instead")
        csvdir = outdir / "csv_tables"
        csvdir.mkdir(exist_ok=True)
        for name, df in res.tables.items():
            df.to_csv(csvdir / f"{name}.csv", index=False)
        return csvdir

    res.tables["00_Key_Findings"] = build_key_findings(res)
    if figure_index is not None:
        res.tables["32_Figure_Index"] = figure_index
    res.tables["33_Runtime"] = pd.DataFrame(
        [{"stage": k, "seconds": round(v, 1), "minutes": round(v / 60, 2)}
         for k, v in journal.stage_times.items()])

    order = (["00_Key_Findings", "00_Sheet_Index"]
             + sorted([k for k in res.tables if not k.startswith("00_")]))
    idx_rows = [{"sheet": k, "contents": SHEET_NOTES.get(k, ""),
                 "rows": int(len(res.tables[k])) if k in res.tables else 0}
                for k in order if k in res.tables or k == "00_Sheet_Index"]
    res.tables["00_Sheet_Index"] = pd.DataFrame(idx_rows)

    used: set = set()
    with pd.ExcelWriter(path, engine=engine) as xl:
        for name in order:
            df = res.tables.get(name)
            if df is None:
                continue
            sheet = _safe_sheet(name, used)
            out = df.copy()
            for c in out.columns:
                if out[c].dtype == object:
                    out[c] = out[c].astype(str).str.slice(0, 32000)
            out.to_excel(xl, sheet_name=sheet, index=False)
            try:
                ws = xl.sheets[sheet]
                if engine == "xlsxwriter":
                    ws.freeze_panes(1, 0)
                    for ci, col in enumerate(out.columns):
                        width = min(46, max(11, int(out[col].astype(str)
                                                    .str.len().max() if len(out) else 11),
                                            len(str(col)) + 2))
                        ws.set_column(ci, ci, width)
                else:
                    ws.freeze_panes = "A2"
            except Exception:                                  # noqa: BLE001
                pass
    journal.log(f"  workbook written: {path.name} ({len(res.tables)} sheets)")
    return path


# ==============================================================================
# SECTION 13b - PAPER FIGURES (journal-ready, built from the run's own workbook)
# ==============================================================================
#
# The diagnostic figures above are for reading the run. These are the ones that
# go in the manuscript. They are drawn from results.xlsx rather than from
# memory, so every plotted number is the number in the workbook.
#
# Springer Nature artwork rules, as applied to IJST Transactions of Electrical
# Engineering:
#   * lettering in Helvetica or Arial, 8-12 pt at final size, little variation
#   * every line at least 0.3 pt (0.75 pt is the thinnest drawn here)
#   * 174 mm wide (single-column text area), never taller than 234 mm
#   * vector EPS and PDF with fonts embedded; 1200-dpi LZW TIFF; PNG preview
#   * colour is free, but colour is never the only cue (markers and line
#     styles carry the same information)
#   * no titles inside the artwork - captions belong in the manuscript

PAPER_FIG_WIDTH_MM = 174.0
_MM = 1.0 / 25.4
_P_BLUE, _P_ORANGE, _P_AQUA = "#257de0", "#f47230", "#00b894"
_P_GOOD, _P_CRIT = "#0aac23", "#dc3c3d"
_P_INK, _P_INK2, _P_GRID = "#191919", "#555555", "#d8d8d8"

PAPER_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans",
                        "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "sans",
    "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
    "mathtext.default": "regular",
    "font.size": 8.0, "axes.labelsize": 8.5, "axes.titlesize": 9.0,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 8.0,
    "axes.linewidth": 0.75, "xtick.major.width": 0.75, "ytick.major.width": 0.75,
    "xtick.minor.width": 0.75, "ytick.minor.width": 0.75,
    "grid.linewidth": 0.75, "lines.linewidth": 1.0, "patch.linewidth": 0.75,
    "axes.edgecolor": _P_INK2, "xtick.color": _P_INK2, "ytick.color": _P_INK2,
    "text.color": _P_INK, "axes.labelcolor": _P_INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.unicode_minus": True,
    # EPS cannot carry transparency: every artist is drawn fully opaque
    "grid.alpha": 1.0, "legend.framealpha": 1.0, "patch.force_edgecolor": False,
}


def _xl_sheet(xlsx: Path, name: str) -> Optional[pd.DataFrame]:
    try:
        return pd.read_excel(xlsx, sheet_name=name)
    except Exception:                                          # noqa: BLE001
        return None


def _paper_save(fig, outdir: Path, stem: str, manifest: List[Dict[str, Any]],
                source: str) -> None:
    w_in, h_in = fig.get_size_inches()
    for ext, kw in (("pdf", {}), ("eps", {}), ("png", {"dpi": 600}),
                    ("tiff", {"dpi": 1200,
                              "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(outdir / f"{stem}.{ext}", **kw)
    plt.close(fig)
    manifest.append({"figure": stem, "source_sheets": source,
                     "width_mm": round(w_in / _MM, 1),
                     "height_mm": round(h_in / _MM, 1),
                     "files": f"{stem}.pdf, {stem}.eps, {stem}.tiff, {stem}.png"})


def _pfig_drift(xlsx: Path, outdir: Path, manifest: List[Dict[str, Any]]) -> None:
    d = _xl_sheet(xlsx, "04d_Acquisition_Time_Drift")
    if d is None or not len(d):
        raise ValueError("sheet 04d_Acquisition_Time_Drift missing")
    d = d.sort_values("recorded_at_minute").reset_index(drop=True)
    mins = d["recorded_at_minute"].to_numpy(float)
    series = d[["dT1", "dT2", "dT3"]].to_numpy(float).T
    ylo = float(np.nanmin(series)) - 8.7
    yhi = float(np.nanmax(series)) + 15.9

    fig, ax = plt.subplots(figsize=(PAPER_FIG_WIDTH_MM * _MM, 84 * _MM))
    ax.axhline(0, color=_P_GRID, lw=0.75, zorder=1)
    styles = [(_P_BLUE, "o", "-", "dT1 (HB1)"), (_P_ORANGE, "s", "--", "dT2 (HB2)"),
              (_P_AQUA, "^", ":", "dT3 (HB3)")]
    for vals, (c, m, ls, lab) in zip(series, styles):
        ax.plot(mins, vals, ls, color=c, marker=m, ms=4.4, mew=0.75, mfc="white",
                lw=1.0, label=lab, zorder=3)

    sc = d[d["group"].astype(str).str.lower() == "short-circuit"]
    if len(sc) >= 2:
        a = float(sc["recorded_at_minute"].min()) - 1.6
        b = float(sc["recorded_at_minute"].max()) + 1.9
        ax.axvspan(a, b, color="#f0f0f0", zorder=0, lw=0)
        yb = ylo + 22.0
        ax.plot([a, b], [yb, yb], color=_P_INK2, lw=0.75)
        for xb in (a, b):
            ax.plot([xb, xb], [yb, yb + 4], color=_P_INK2, lw=0.75)
        ax.text((a + b) / 2, yb - 5, f"last {len(sc)} runs", ha="center", va="top",
                fontsize=8, color=_P_INK2)
        labs = ", ".join(sc["class"].astype(str))
        vals = ", ".join(f"{v:.2f}" for v in sc["dT1"])
        ax.text(a - 2.5, ylo + 56.0,
                f"{labs} are short circuits on {len(sc)}\n"
                f"different bridges, yet dT1 decays with\n"
                f"recording time: {vals}",
                ha="right", va="top", fontsize=8, color=_P_INK)
    for x, lab in zip(mins, d["class"].astype(str)):
        ax.annotate(lab, (x, 1.02), xycoords=("data", "axes fraction"),
                    ha="center", va="bottom", fontsize=8, color=_P_INK2)
    ax.set_xlabel("Minute within the acquisition session")
    ax.set_ylabel("Relative bridge temperature (ADC counts)")
    ax.set_xlim(float(mins.min()) - 4, float(mins.max()) + 5)
    ax.set_ylim(ylo, yhi)
    ax.grid(axis="y", color=_P_GRID, lw=0.75, zorder=0)
    ax.legend(frameon=False, loc="upper left", handlelength=2.4,
              borderaxespad=0.3, labelspacing=0.3)
    _paper_save(fig, outdir, "Fig3_acquisition_drift", manifest,
                "04d_Acquisition_Time_Drift")


def _pfig_screen(xlsx: Path, outdir: Path, manifest: List[Dict[str, Any]]) -> None:
    d = _xl_sheet(xlsx, "17d_Confound_Screen")
    if d is None or not len(d):
        raise ValueError("sheet 17d_Confound_Screen missing")
    d = d.sort_values("confound_drop").reset_index(drop=True)
    names = d["subset"].astype(str).str.replace("consensus:", "", regex=False)
    n = len(d)
    fig, ax = plt.subplots(figsize=(PAPER_FIG_WIDTH_MM * _MM, (34 + 5.2 * n) * _MM))
    for k, r in d.iterrows():
        ok = bool(r["passes_confound_screen"])
        col = _P_GOOD if ok else _P_CRIT
        c, j, dr = float(r["clean_macro_f1"]), float(r["under_offset_jitter"]), \
            float(r["confound_drop"])
        ax.plot([j, c], [k, k], "-", color=col, lw=1.0, zorder=2,
                solid_capstyle="butt")
        ax.plot(c, k, "o", ms=4.6, mfc="white", mec=_P_INK2, mew=0.75, zorder=3)
        ax.plot(j, k, "D" if ok else "X", ms=4.8, color=col, mec=col, mew=0.75,
                zorder=3)
        ax.text(1.012, k, f"{dr:.4f}", va="center", ha="left", fontsize=8,
                color=_P_INK if ok else _P_CRIT, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(n))
    ax.set_yticklabels(names)
    lo = max(0.0, float(d["under_offset_jitter"].min()) - 0.05)
    ax.set_xlim(lo, 1.02)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Macro F1")
    ax.grid(axis="x", color=_P_GRID, lw=0.75, zorder=0)
    ax.text(1.012, n - 0.28, "drop", fontsize=8, color=_P_INK2, fontweight="bold",
            transform=ax.get_yaxis_transform(), ha="left", va="center")
    h = [plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=_P_INK2,
                    mew=0.75, ms=4.6, label="clean"),
         plt.Line2D([], [], marker="D", ls="none", color=_P_GOOD, ms=4.8,
                    label="jittered, passes screen"),
         plt.Line2D([], [], marker="X", ls="none", color=_P_CRIT, ms=4.8,
                    label="jittered, fails screen")]
    ax.legend(handles=h, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.11 - 0.6 / max(n, 4)), ncol=3,
              handletextpad=0.3, columnspacing=1.6)
    _paper_save(fig, outdir, "Fig4_confound_screen", manifest, "17d_Confound_Screen")


def _pfig_size_drop(xlsx: Path, outdir: Path, manifest: List[Dict[str, Any]]) -> None:
    from scipy.stats import spearmanr
    d = _xl_sheet(xlsx, "17b_Robustness_Summary")
    if d is None or not len(d) or "confound_drop" not in d.columns:
        raise ValueError("sheet 17b_Robustness_Summary missing or has no screen")
    d = d.dropna(subset=["confound_drop"])
    nm = d["subset"].astype(str)
    searched = nm.str.startswith("consensus").to_numpy()
    label = nm.str.replace("consensus:", "", regex=False).to_numpy()
    nf = d["n_features"].to_numpy(float)
    dr = d["confound_drop"].to_numpy(float)
    ok = d["passes_confound_screen"].astype(bool).to_numpy()

    fig, ax = plt.subplots(figsize=(PAPER_FIG_WIDTH_MM * _MM, 92 * _MM))
    xmax = float(nf.max()) + 9
    ax.axhline(CONFOUND_DROP_LIMIT, color=_P_INK2, lw=0.75, ls="--", zorder=1)
    ax.text(xmax - 4, CONFOUND_DROP_LIMIT + 0.012,
            f"screen threshold {CONFOUND_DROP_LIMIT:.2f}",
            fontsize=8, color=_P_INK2, ha="right")
    off = {"GWO": (7, 2, "left"), "FOA": (7, 2, "left"), "GA": (7, 2, "left"),
           "PSO": (7, 2, "left"), "EVO": (7, 2, "left"),
           "HybridFixed": (0, 9, "center"), "FeatureSetHybrid": (-8, -12, "right"),
           "RelativeTemp": (7, -3, "left"), "AbsoluteTemp": (0, 8, "center"),
           "NoDeadSensors": (0, 8, "center"), "AllFeatures(81)": (-7, 2, "right")}
    for i in range(len(d)):
        col = _P_GOOD if ok[i] else _P_CRIT
        ax.plot(nf[i], dr[i], "o" if searched[i] else "s", ms=5.4,
                mfc=col if searched[i] else "white", mec=col, mew=0.9, zorder=3)
        dx, dy, ha = off.get(label[i], (6, 4, "left"))
        ax.annotate(label[i], (nf[i], dr[i]), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8, color=_P_INK2, ha=ha)
    ax.set_xlabel("Features in subset")
    ax.set_ylabel("Confound drop in macro F1")
    ax.set_xlim(-3, xmax)
    ax.set_ylim(-0.05, max(0.25, float(dr.max()) + 0.08))
    ax.grid(color=_P_GRID, lw=0.75, zorder=0)
    lines = []
    if len(d) >= 3:
        r_a, p_a = spearmanr(nf, dr)
        lines.append(f"all {len(d)}:  \u03c1 = {r_a:.3f}, p = {p_a:.5f}")
    if searched.sum() >= 3:
        r_s, p_s = spearmanr(nf[searched], dr[searched])
        lines.append(f"searched only:  \u03c1 = {r_s:.3f}, p = {p_s:.3f}")
    if lines:
        ax.text(0.97, 0.95, "\n".join(lines), transform=ax.transAxes, ha="right",
                va="top", fontsize=8, color=_P_INK)
    h = [plt.Line2D([], [], marker="o", ls="none", color=_P_INK2, ms=5.4,
                    label="searched subset"),
         plt.Line2D([], [], marker="s", ls="none", mfc="white", mec=_P_INK2,
                    mew=0.9, ms=5.4, label="fixed reference subset"),
         plt.Line2D([], [], marker="o", ls="none", color=_P_GOOD, ms=5.4,
                    label="passes screen"),
         plt.Line2D([], [], marker="o", ls="none", color=_P_CRIT, ms=5.4,
                    label="fails screen")]
    ax.legend(handles=h, frameon=False, loc="center right", handletextpad=0.3)
    _paper_save(fig, outdir, "Fig5_size_vs_drop", manifest, "17b_Robustness_Summary")


def _pfig_cd(xlsx: Path, outdir: Path, manifest: List[Dict[str, Any]]) -> None:
    rk = _xl_sheet(xlsx, "26_Friedman_FS_Ranks")
    om = _xl_sheet(xlsx, "30_Omnibus_Tests")
    if rk is None or om is None or not len(rk):
        raise ValueError("no Friedman test over the selectors in this run "
                         "(expected in --smoke mode, which runs one fold and "
                         "one seed; --full produces it)")
    row = om[om["comparison"].astype(str).str.contains("feature-selection", case=False)]
    if not len(row):
        raise ValueError("no feature-selection row in 30_Omnibus_Tests")
    cd = float(row.iloc[0]["nemenyi_critical_difference"])
    rk = rk.sort_values("mean_rank").reset_index(drop=True)
    names, ranks = rk["method"].astype(str).tolist(), rk["mean_rank"].to_numpy(float)

    lo = math.floor((ranks.min() - 0.25) * 10) / 10
    hi = max(math.ceil((ranks.max() + 0.25) * 10) / 10, lo + cd + 0.12)
    span = hi - lo
    step = 0.1 if span <= 1.2 else (0.2 if span <= 2.6 else 0.5)
    n = len(names)
    n_side = math.ceil(n / 2)
    fig, ax = plt.subplots(figsize=(PAPER_FIG_WIDTH_MM * _MM, (30 + 8 * n_side) * _MM))
    ax.set_xlim(lo - 0.02 * span, hi + 0.02 * span)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ay = 0.72
    ax.plot([lo, hi], [ay, ay], color=_P_INK2, lw=0.75)
    t = lo
    while t <= hi + 1e-9:
        ax.plot([t, t], [ay, ay + 0.035], color=_P_INK2, lw=0.75)
        ax.text(t, ay + 0.05, f"{t:.1f}", ha="center", va="bottom", fontsize=8,
                color=_P_INK2)
        t = round(t + step, 6)
    ystep = 0.62 / max(1, n_side)
    left = list(zip(names, ranks))[:n_side]
    right = list(zip(names, ranks))[n_side:][::-1]
    for side, items in (("L", left), ("R", right)):
        for k, (nm, r) in enumerate(items):
            yy = ay - 0.12 - ystep * k
            ax.plot([r, r], [ay, yy], color=_P_INK, lw=0.75)
            xe = lo + 0.03 * span if side == "L" else hi - 0.03 * span
            ax.plot([r, xe], [yy, yy], color=_P_INK, lw=0.75)
            ax.text(xe + (-0.012 if side == "L" else 0.012) * span, yy,
                    f"{nm} ({r:.3f})", ha="right" if side == "L" else "left",
                    va="center", fontsize=8, color=_P_INK)
    # cliques: maximal runs of methods whose ranks differ by less than CD
    bars: List[Tuple[int, int]] = []
    for i in range(n):
        j = i
        while j + 1 < n and ranks[j + 1] - ranks[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in bars):
            bars.append((i, j))
    for bi, (a, b) in enumerate(bars):
        yb = ay - 0.06 - 0.03 * bi
        ax.plot([ranks[a] - 0.01 * span, ranks[b] + 0.01 * span], [yb, yb],
                color=_P_INK, lw=1.6, solid_capstyle="butt")
    x0 = lo
    ax.plot([x0, x0 + cd], [0.93, 0.93], color=_P_INK, lw=1.0)
    for xx in (x0, x0 + cd):
        ax.plot([xx, xx], [0.91, 0.95], color=_P_INK, lw=1.0)
    ax.text(x0 + cd / 2, 0.965, f"CD = {cd:.4f}", ha="center", va="bottom",
            fontsize=8, color=_P_INK)
    _paper_save(fig, outdir, "Fig6_nemenyi_cd", manifest,
                "26_Friedman_FS_Ranks, 30_Omnibus_Tests")


def _pfig_planted(xlsx: Path, outdir: Path, manifest: List[Dict[str, Any]]) -> None:
    s = _xl_sheet(xlsx, "17f_Planted_Summary")
    sp = _xl_sheet(xlsx, "17c2_Screen_Calibration")
    if s is None or not len(s) or sp is None or not len(sp):
        raise ValueError("planted-control or screen-calibration sheet missing")
    sig_gate = float(s["jitter_sigma_counts"].iloc[0])
    deltas = sorted(s["delta_counts"].unique())
    xs = np.arange(len(deltas))
    k_sig = int(np.argmin([abs(dv - sig_gate) for dv in deltas]))

    def by(sub: str) -> pd.DataFrame:
        return s[s["subset"] == sub].set_index("delta_counts").reindex(deltas)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(PAPER_FIG_WIDTH_MM * _MM, 70 * _MM))

    # (a) the planted fingerprint, and what the jitter does to it
    po = by("planted_channel_only")
    a1.plot(xs, po["clean_macro_f1_mean"].to_numpy(float), "-", color=_P_INK,
            marker="o", ms=4.4, mfc="white", mew=0.9, lw=1.0, zorder=3,
            label="planted channel, clean")
    a1.plot(xs, po["jitter_macro_f1_mean"].to_numpy(float), "--", color=_P_CRIT,
            marker="X", ms=4.8, mew=0.75, lw=1.0, zorder=3,
            label="planted channel, jittered")
    a1.axhline(1.0 / len(CLASSES), color=_P_INK2, lw=0.75, ls=":", zorder=1)
    a1.text(xs[-1], 1.0 / len(CLASSES) - 0.035, "chance", ha="right", va="top",
            fontsize=8, color=_P_INK2)
    a1.set_ylabel("Macro F1")

    # (b) detection rate: the plant alone, and the plant beside genuine features
    # the exploitation arm is drawn only when the final configuration reads the
    # planted channel; otherwise its drop is zero by construction and says nothing
    arms_b = [("planted_channel_only", "planted channel only", _P_CRIT, "o", "-")]
    fin = by("final_configuration")
    if fin["confound_drop_mean"].abs().max() > 0:
        arms_b.append(("final_configuration", "final configuration + plant",
                       _P_BLUE, "s", "--"))
    for sub, txt, col, mk, ls in arms_b:
        r = by(sub)
        a2.plot(xs, r["detection_rate"].to_numpy(float), ls, color=col, marker=mk,
                ms=4.4, mfc="white", mew=0.9, lw=1.0, zorder=3, label=txt)
    a2.axhline(PLANT_DETECT_RATE, color=_P_INK2, lw=0.75, ls=":", zorder=1)
    a2.set_ylabel(f"Detection rate (drop > {CONFOUND_DROP_LIMIT:.2f})")

    for ax in (a1, a2):
        if abs(deltas[k_sig] - sig_gate) < 1e-9:     # mark only an exact match
            ax.axvline(xs[k_sig], color=_P_INK2, lw=0.75, ls="--", zorder=2.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{dv:g}" for dv in deltas], rotation=90)
        ax.set_xlabel("Planted offset SD (counts)")
        ax.set_ylim(-0.03, 1.05)
        ax.grid(color=_P_GRID, lw=0.75, zorder=0)

    # (c) genuine signals: how much jitter they tolerate
    for sig_name, txt, col, mk, ls in (
            ("phase_currents_electrical", "currents, electrical faults", _P_GOOD, "^", "-"),
            ("relative_temp_thermal", "relative temp., thermal faults", _P_ORANGE, "D", "--")):
        r = sp[sp["signal"] == sig_name].sort_values("jitter_sigma_counts")
        a3.plot(r["jitter_sigma_counts"].to_numpy(float), r["drop_mean"].to_numpy(float),
                ls, color=col, marker=mk, ms=4.4, mfc="white", mew=0.9, lw=1.0,
                zorder=3, label=txt)
    a3.axhline(CONFOUND_DROP_LIMIT, color=_P_INK2, lw=0.75, ls=":", zorder=1)
    a3.axvline(sig_gate, color=_P_INK2, lw=0.75, ls="--", zorder=2.5)
    a3.set_xlabel("Jitter SD on own channels (counts)")
    a3.set_ylabel("Drop in macro F1")
    top = max(0.25, float(np.nanmax(sp["drop_mean"].to_numpy(float))) + 0.05)
    a3.set_ylim(-0.02, top)
    a3.text(sig_gate, top_y_label(a3), " gate", fontsize=8, color=_P_INK2,
            va="top", ha="left")
    a3.grid(color=_P_GRID, lw=0.75, zorder=0)

    for ax, tag in ((a1, "(a)"), (a2, "(b)"), (a3, "(c)")):
        ax.text(-0.30, 1.03, tag, transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="bottom")
    handles, labels = [], []
    for ax in (a1, a2, a3):
        h, l_ = ax.get_legend_handles_labels()
        handles += h
        labels += l_
    fig.legend(handles, labels, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=3, handletextpad=0.4,
               columnspacing=1.2)
    fig.tight_layout(w_pad=1.6)
    _paper_save(fig, outdir, "Fig7_planted_control", manifest,
                "17f_Planted_Summary, 17c2_Screen_Calibration")


def top_y_label(ax) -> float:
    lo, hi = ax.get_ylim()
    return hi - 0.02 * (hi - lo)


PAPER_FIGURES = [_pfig_drift, _pfig_screen, _pfig_size_drop, _pfig_cd, _pfig_planted]


def build_paper_figures(xlsx: Path, outdir: Path,
                        journal: Optional[Journal] = None) -> Tuple[int, int]:
    """Write every manuscript figure from a finished workbook. Each figure is
    guarded on its own, so one missing sheet cannot block the others.
    Returns (written, failed)."""
    xlsx, outdir = Path(xlsx), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []
    ok = fail = 0
    say = journal.log if journal else print
    warn = journal.warn if journal else (lambda m: print("WARNING:", m))
    with plt.rc_context(PAPER_RC):
        for fn in PAPER_FIGURES:
            try:
                fn(xlsx, outdir, manifest)
                ok += 1
            except Exception as exc:                           # noqa: BLE001
                fail += 1
                plt.close("all")
                warn(f"paper figure {fn.__name__} failed: "
                     f"{type(exc).__name__}: {exc}")
    pd.DataFrame(manifest).to_csv(outdir / "paper_figure_manifest.csv", index=False)
    say(f"  paper figures: {ok} written, {fail} failed -> {outdir}")
    return ok, fail


# ==============================================================================
# SECTION 14 - DRIVER
# ==============================================================================

STAGE_PLAN = [
    "setup and provenance",
    "dataset description",
    "confound diagnostics",
    "window viability and feature catalogue",
    "classifier baselines",
    "sensor modality arms (physics check)",
    "leakage ablation",
    "temperature representation ablation",
    "surrogate fidelity",
    "metaheuristic feature selection",
    "objective sensitivity",
    "hyperparameter search",
    "imbalance treatments",
    "robustness battery",
    "recording-centring control",
    "final model",
    "statistical inference",
    "planted-confound control",
    "figures and workbook",
]


def run_experiment(args: argparse.Namespace) -> Path:
    set_global_determinism(GLOBAL_SEED)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(args.out).expanduser().resolve() if args.out else \
        Path(__file__).resolve().parent / f"pmsm_results_{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "artifacts").mkdir(exist_ok=True)

    journal = Journal(outdir, len(STAGE_PLAN))
    journal.rule("PMSM INVERTER FAULT DIAGNOSIS - REPRODUCIBLE EXPERIMENT")
    journal.log(f"output directory : {outdir}")
    journal.log(f"mode             : {tier(args).upper()}")
    journal.log(f"worker threads   : {args.jobs}")
    caps = capability_report()
    journal.log("libraries        : " + ", ".join(
        f"{k}={v}" for k, v in caps.items() if k in
        ("python", "numpy", "pandas", "scipy", "sklearn", "imblearn",
         "xgboost", "lightgbm")))
    for opt in ("xgboost", "lightgbm", "imblearn"):
        if "MISSING" in str(caps.get(opt, "")):
            journal.warn(f"{opt} not installed - the affected models or "
                         "treatments are skipped and the run continues")

    res = Results()
    try:
        journal.stage(1, STAGE_PLAN[0])
        root = locate_dataset(args.data, journal)
        runs = parse_runs(root, journal)
        verify = verify_against_master(runs, root, journal)
        calib = fit_thermistor_calibration(root, journal)
        fs = float(np.median([r.effective_fs for r in runs if r.effective_fs > 0]))
        if not (5.0 < fs < 20.0):
            journal.warn(f"implausible sampling rate {fs:.2f} Hz - "
                         f"falling back to the nominal {NOMINAL_FS} Hz")
            fs = NOMINAL_FS
        res.scalars["reconstruction_exact"] = verify.get("reconstruction_exact")
        stage_provenance(res, root, runs, verify, calib, args, journal)
        bank = FeatureBank(runs, fs, calib["fitted_coefficients"], journal)

        journal.stage(2, STAGE_PLAN[1])
        stage_dataset_description(res, runs, fs, calib, journal)

        journal.stage(3, STAGE_PLAN[2])
        stage_confound_diagnostics(res, bank, runs, args, journal)

        journal.stage(4, STAGE_PLAN[3])
        stage_window_viability(res, bank, journal)
        stage_feature_catalog(res)

        journal.stage(5, STAGE_PLAN[4])
        reference = stage_baselines(res, bank, args, journal)

        journal.stage(6, STAGE_PLAN[5])
        stage_modality_arms(res, bank, reference, args, journal)

        journal.stage(7, STAGE_PLAN[6])
        stage_leakage_ablation(res, bank, reference, args, journal)

        journal.stage(8, STAGE_PLAN[7])
        stage_temperature_ablation(res, bank, reference, args, journal)
        t = res.tables["09_Temperature_Representation"]
        try:
            rel = float(t[(t["temperature_representation"] == "relative_T")
                          & (t["perturbation"] == "ambient_+10")]["macro_f1_mean"].iloc[0])
            ab = float(t[(t["temperature_representation"] == "absolute_T")
                         & (t["perturbation"] == "ambient_+10")]["macro_f1_mean"].iloc[0])
            res.scalars["relative_vs_absolute_plus10"] = f"{rel:.4f} vs {ab:.4f}"
        except Exception:                                      # noqa: BLE001
            pass

        journal.stage(9, STAGE_PLAN[8])
        stage_surrogate_fidelity(res, bank, args, journal)

        journal.stage(10, STAGE_PLAN[9])
        consensus = stage_feature_selection(res, bank, reference, args, journal)

        journal.stage(11, STAGE_PLAN[10])
        stage_weight_sensitivity(res, bank, reference, args, journal)

        journal.stage(12, STAGE_PLAN[11])
        tuned = stage_hyperparameters(res, bank, reference, consensus, args, journal)

        journal.stage(13, STAGE_PLAN[12])
        stage_imbalance(res, bank, reference, consensus, args, journal)

        journal.stage(14, STAGE_PLAN[13])
        stage_robustness(res, bank, reference, consensus, args, journal)

        journal.stage(15, STAGE_PLAN[14])
        stage_centring_control(res, bank, reference, args, journal)

        journal.stage(16, STAGE_PLAN[15])
        stage_final_model(res, bank, reference, consensus, tuned, args, journal)

        journal.stage(17, STAGE_PLAN[16])
        stage_statistics(res, bank, reference, args, journal)

        journal.stage(18, STAGE_PLAN[17])
        stage_planted_control(res, bank, reference, args, journal)

        journal.stage(19, STAGE_PLAN[18])
        zpath = build_all_figures(res, bank, runs, fs, args, outdir, journal)
        fig_index = None
        fidx = outdir / "figures" / "figure_index.csv"
        if fidx.exists():
            fig_index = pd.read_csv(fidx)
        xl = write_excel(res, outdir, journal, fig_index)
        try:
            pf_ok, pf_fail = build_paper_figures(xl, outdir / "paper_figures", journal)
            res.scalars["paper_figures_written"] = pf_ok
            res.scalars["paper_figures_failed"] = pf_fail
        except Exception as exc:                               # noqa: BLE001
            journal.warn(f"paper figures could not be built: {exc}")

        with open(outdir / "run_manifest.json", "w") as fh:
            json.dump({
                "scalars": {k: (v if isinstance(v, (int, float, str, bool, list, dict))
                                else str(v)) for k, v in res.scalars.items()},
                "stage_seconds": {k: round(v, 1) for k, v in journal.stage_times.items()},
                "capabilities": caps, "seed": GLOBAL_SEED,
                "window_seconds": WINDOW_SECONDS,
                "primary_window_s": PRIMARY_WINDOW_S,
                "search_perturbations": FITNESS_ROBUST_SET,
                "heldout_perturbations": HELDOUT_PERTURBATIONS,
                "warnings": journal.notes,
            }, fh, indent=2, default=str)

        journal.finish("completed")
        journal.rule("DONE")
        journal.log(f"workbook : {xl}")
        journal.log(f"figures  : {zpath}")
        journal.log(f"paper    : {outdir / 'paper_figures'}")
        journal.log(f"total    : {(time.time() - journal.t0)/60:.1f} minutes")
        if journal.notes:
            journal.log(f"warnings : {len(journal.notes)} (see the log and manifest)")
        return outdir

    except Exception:                                          # noqa: BLE001
        journal.error("run failed:\n" + traceback.format_exc())
        journal.finish("failed")
        try:
            write_excel(res, outdir, journal, None)
            journal.log("partial results were still written")
        except Exception:                                      # noqa: BLE001
            pass
        raise


def cmd_status(args: argparse.Namespace) -> None:
    here = Path(__file__).resolve().parent
    cand = [Path(args.out)] if args.out else sorted(
        here.glob("pmsm_results_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    cand = [c for c in cand if (c / "status.json").exists()]
    if not cand:
        print("No run found yet. Start one with:\n"
              "  nohup caffeinate -i nice -n 10 python pmsm_experiment.py run --full "
              "> run.log 2>&1 &")
        return
    d = cand[0]
    st = json.loads((d / "status.json").read_text())
    bar_n = int(20 * st["stage_index"] / max(1, st["total_stages"]))
    print(f"\n  run         : {d.name}")
    print(f"  state       : {st['state'].upper()}   (pid {st.get('pid')})")
    print(f"  progress    : [{'#'*bar_n}{'.'*(20-bar_n)}] "
          f"stage {st['stage_index']}/{st['total_stages']}")
    print(f"  current     : {st['current_stage']}")
    if st.get("substep"):
        print(f"  substep     : {st['substep']} "
              f"{st.get('substep_done')}/{st.get('substep_total')}")
    print(f"  elapsed     : {st['elapsed_minutes']:.1f} min")
    print(f"  last update : {st['updated_utc']}")
    done = st.get("completed_stages", {})
    if done:
        print("  finished stages:")
        for k, v in done.items():
            print(f"      {v/60:7.2f} min  {k}")
    if st.get("warnings"):
        print(f"  warnings    : {len(st['warnings'])}")
        for w in st["warnings"][-5:]:
            print(f"      - {w[:110]}")
    if st["state"] == "completed":
        print(f"\n  results     : {d/'results.xlsx'}")
        print(f"  figures     : {d/'figures.zip'}")
        print(f"  paper figs  : {d/'paper_figures'}")
    print()


def cmd_figures(args: argparse.Namespace) -> None:
    """Rebuild the manuscript figures from a finished run, without rerunning."""
    here = Path(__file__).resolve().parent
    if args.out:
        run_dir = Path(args.out).expanduser().resolve()
    else:
        cands = sorted([p for p in here.glob("pmsm_results_*")
                        if (p / "results.xlsx").exists()],
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            print("No finished run with a results.xlsx was found beside this script.")
            sys.exit(1)
        run_dir = cands[0]
    xl = run_dir / "results.xlsx"
    if not xl.exists():
        print(f"No results.xlsx in {run_dir}")
        sys.exit(1)
    print(f"\nBuilding paper figures from {xl}")
    ok, fail = build_paper_figures(xl, run_dir / "paper_figures")
    print(f"Done: {ok} written, {fail} failed -> {run_dir / 'paper_figures'}\n")
    if fail:
        sys.exit(1)


def cmd_estimate(args: argparse.Namespace) -> None:
    print("\nRuntime estimate\n" + "-" * 58)
    cores = os.cpu_count() or 4
    jobs = args.jobs or max(1, cores - 1)
    n_models = len(model_zoo(0))
    fs_runs_full = len(ALL_FS_METHODS) * N_SPLITS * FS_SEEDS_FULL
    fs_runs_quick = len(ALL_FS_METHODS) * 2 * 2
    per_search_s = 45.0
    base_full = n_models * N_SPLITS * N_REPEATS * len(WINDOW_SECONDS) * 1.1
    print(f"  detected cores            : {cores}  (using {jobs} threads)")
    print(f"  models in the zoo         : {n_models}")
    print(f"  search runs, FULL         : {fs_runs_full}")
    print(f"  search runs, QUICK        : {fs_runs_quick}")
    print()
    for label, fsr, basef, boot in [("QUICK", fs_runs_quick, base_full * 0.35, 1),
                                    ("FULL", fs_runs_full, base_full, 3)]:
        secs = (fsr * per_search_s + basef
                + len(FITNESS_WEIGHT_VARIANTS) * 5 * 2 * per_search_s * (1 if label == "FULL" else 0.3)
                + 400 * boot) / max(1, jobs) + 240
        print(f"  {label:5s} estimated wall time : {secs/60:5.0f} min "
              f"(~{secs/3600:.1f} h)")
    print("  (FULL includes roughly 25-35 min for the planted-confound control)")
    print("\n  These are rough. QUICK exists to prove the pipeline end to end;")
    print("  run FULL for the numbers that go in the paper.\n")


def cmd_selftest(args: argparse.Namespace) -> None:
    print("\nSelf-test\n" + "-" * 58)
    ok = True

    def check(label: str, fn) -> Any:
        nonlocal ok
        try:
            v = fn()
            print(f"  [ OK ] {label}" + (f"  -> {v}" if v is not None else ""))
            return v
        except Exception as exc:                               # noqa: BLE001
            ok = False
            print(f"  [FAIL] {label}\n         {type(exc).__name__}: {exc}")
            return None

    caps = capability_report()
    for lib in ["numpy", "pandas", "scipy", "sklearn", "matplotlib"]:
        if "MISSING" in str(caps[lib]):
            print(f"  [FAIL] required library missing: {lib}")
            ok = False
        else:
            print(f"  [ OK ] {lib} {caps[lib]}")
    for lib in ["xgboost", "lightgbm", "imblearn", "joblib",
                "openpyxl", "xlsxwriter"]:
        state = "OK " if "MISSING" not in str(caps[lib]) else "warn"
        print(f"  [{state}] {lib} {caps[lib]}"
              + ("   (optional - run continues without it)" if state == "warn" else ""))

    tmp = Path(__file__).resolve().parent / "_selftest_tmp"
    tmp.mkdir(exist_ok=True)
    j = Journal(tmp, 1)
    root = check("locate dataset", lambda: locate_dataset(args.data, j))
    if root is None:
        print("\n  Self-test FAILED: no dataset. Put the Zenodo zip next to this "
              "script.\n")
        shutil.rmtree(tmp, ignore_errors=True)
        sys.exit(1)
    runs = check("parse the nine recordings",
                 lambda: f"{len(parse_runs(root, j))} runs")
    rl = parse_runs(root, j)
    check("reconstruction matches the published master table",
          lambda: verify_against_master(rl, root, j)["reconstruction_exact"])
    cal = check("refit thermistor calibration",
                lambda: fit_thermistor_calibration(root, j)["source"])
    calib = fit_thermistor_calibration(root, j)
    fsr = float(np.median([r.effective_fs for r in rl]))
    check("effective sampling rate", lambda: f"{fsr:.3f} Hz")
    bank = FeatureBank(rl, fsr, calib["fitted_coefficients"], j)
    wd = check("build window features",
               lambda: str(bank.get(PRIMARY_WINDOW_S, 'clean').X.shape))
    w = bank.get(PRIMARY_WINDOW_S, "clean")
    folds = check("blocked purged folds",
                  lambda: f"{len(blocked_purged_splits(w))} folds")
    fo = blocked_purged_splits(w)
    def _ov():
        v = verify_no_overlap(w, fo)
        if not v["clean"]:
            raise AssertionError(f"{v['overlap_violations']} overlapping "
                                 "train/test windows found")
        return (f"0 violations across {v['folds_checked']} folds / "
                f"{v['test_windows_checked']} test windows")
    check("no train/test window overlap (purge verified)", _ov)
    check("perturbation engine", lambda: ", ".join(
        f"{p}:{bank.get(PRIMARY_WINDOW_S, p).X.shape[0]}"
        for p in ["ambient_+5", "noise_0.20", "drop_T2", "downsample_2"]))
    check("one optimiser run (short budget)", lambda: (
        lambda o: f"{o.name} phi={o.phi:.4f} feats={int(o.mask.sum())} "
                  f"evals={o.unique_evaluations}")(
        search_once(bank, PRIMARY_WINDOW_S, fo[0],
                    pool_indices(BLOCK_POOLS["all_blocks"]), "GA", 1,
                    budget=3 * POP_SIZE)))
    check("one model fit", lambda: (
        lambda d: f"macro F1 = {d[0]['macro_f1'].mean():.4f}")(
        cv_evaluate(w, fo[:2], "RandomForest",
                    cols=pool_indices(BLOCK_POOLS['no_dead']))))
    def _plant():
        pr, _ = plant_offset(rl, PLANT_CHANNEL, SCREEN_REFERENCE_SIGMA, 1)
        jr = jitter_offset(pr, [PLANT_CHANNEL], SCREEN_REFERENCE_SIGMA, 2)
        a = featurise(pr, PRIMARY_WINDOW_S, fsr)
        b = featurise(jr, PRIMARY_WINDOW_S, fsr)
        _aligned_or_fail(w, a, "planted")
        _aligned_or_fail(w, b, "jittered")
        return f"planted + jittered features row-aligned {a.X.shape}"
    check("planted-confound engine", _plant)

    def _font():
        from matplotlib import font_manager
        with plt.rc_context(PAPER_RC):
            path = font_manager.findfont(font_manager.FontProperties(
                family=["sans-serif"]), fallback_to_default=True)
        name = Path(path).name
        if "DejaVu" in name:
            return f"{name}  (Arial/Helvetica not found - figures still build)"
        return name
    check("paper-figure font", _font)
    check("Excel writer", lambda: next(
        c for c in ("xlsxwriter", "openpyxl")
        if "MISSING" not in str(caps[c])))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n  Self-test {'PASSED - ready to run' if ok else 'FAILED'}\n")
    if not ok:
        sys.exit(1)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(
        prog="pmsm_experiment.py",
        description="Confound-screened, robustness-aware feature selection "
                    "for PMSM inverter fault diagnosis (v3.0.1).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples
  python pmsm_experiment.py selftest
  python pmsm_experiment.py estimate
  python pmsm_experiment.py run --quick
  nohup caffeinate -i nice -n 10 python pmsm_experiment.py run --full > run.log 2>&1 &
  python pmsm_experiment.py status
  python pmsm_experiment.py figures
""")
    sub = p.add_subparsers(dest="command")

    def common(sp):
        sp.add_argument("--data", default=None,
                        help="path to the dataset zip or folder "
                             "(default: auto-detect beside this script)")
        sp.add_argument("--out", default=None, help="output directory")
        sp.add_argument("--jobs", type=int, default=None,
                        help="worker threads (default: cores - 1)")
        sp.add_argument("--reference-model", default=None,
                        help="pin the reference classifier instead of picking "
                             "the best baseline (e.g. RandomForest). Useful if "
                             "the winner is expensive, such as Stacking.")
        return sp

    r = common(sub.add_parser("run", help="run the experiment"))
    g = r.add_mutually_exclusive_group()
    g.add_argument("--full", action="store_true",
                   help="paper-grade run: all seeds, folds and perturbations")
    g.add_argument("--quick", action="store_true",
                   help="rehearsal on reduced folds and seeds (default)")
    g.add_argument("--smoke", action="store_true",
                   help="a few minutes: proves every stage, figure and sheet "
                        "is produced. Numbers are not meaningful.")
    common(sub.add_parser("selftest", help="verify the environment and the data"))
    common(sub.add_parser("estimate", help="print a runtime estimate"))
    common(sub.add_parser("status", help="show progress of the latest run"))
    common(sub.add_parser("figures", help="rebuild the manuscript figures from a "
                          "finished run (latest, or --out RUN_DIR)"))

    args = p.parse_args(argv)
    if args.command is None:
        p.print_help()
        return
    if not hasattr(args, "full"):
        args.full = False
    if not hasattr(args, "smoke"):
        args.smoke = False
    if getattr(args, "quick", False) or getattr(args, "smoke", False):
        args.full = False
    if args.jobs is None:
        args.jobs = max(1, (os.cpu_count() or 4) - 1)

    if args.command == "status":
        cmd_status(args)
    elif args.command == "estimate":
        cmd_estimate(args)
    elif args.command == "selftest":
        cmd_selftest(args)
    elif args.command == "figures":
        cmd_figures(args)
    elif args.command == "run":
        out = run_experiment(args)
        print(f"\nResults in: {out}\n")


if __name__ == "__main__":
    main()

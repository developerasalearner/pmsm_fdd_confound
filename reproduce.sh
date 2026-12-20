#!/usr/bin/env bash
# Reproduce the full experiment from a clean checkout.
#   bash reproduce.sh            full run, the paper configuration (~220 min on 8 cores)
#   bash reproduce.sh --smoke    ten-minute end-to-end check; numbers NOT meaningful
#   bash reproduce.sh --quick    rehearsal on reduced folds and seeds
set -euo pipefail
cd "$(dirname "$0")"

TIER="${1:---full}"
ZIP="PMSM-inverter-fault-diagnosis-3.0.zip"
ZENODO="https://zenodo.org/records/14482932/files/${ZIP}?download=1"
PY="${PYTHON:-python3}"

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

say "1/4  Python environment"
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
  echo "created .venv"
else
  echo ".venv already present, reusing it"
fi
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt --quiet || {
  echo "NOTE: a package failed to install. XGBoost and LightGBM are optional;"
  echo "      on macOS they need OpenMP first:  brew install libomp"
  echo "      Installing the required core only and continuing."
  python -m pip install --quiet numpy pandas scipy scikit-learn matplotlib \
         joblib openpyxl xlsxwriter imbalanced-learn
}
python -c "import numpy,pandas,sklearn;print('core libraries OK')"

say "2/4  Dataset"
if [ -f "$ZIP" ]; then
  echo "$ZIP already present, not downloading again"
else
  echo "fetching from Zenodo (record 14482932) ..."
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 -o "$ZIP" "$ZENODO" || rm -f "$ZIP"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$ZIP" "$ZENODO" || rm -f "$ZIP"
  fi
fi
if [ ! -f "$ZIP" ]; then
  cat <<'MSG'

  The automatic download did not succeed. Fetch the dataset by hand:

      1. open  https://doi.org/10.5281/zenodo.14482932
      2. download  PMSM-inverter-fault-diagnosis-3.0.zip
      3. put it in this folder, beside pmsm_experiment.py
      4. run this script again

  The experiment locates the archive on its own; no path needs editing.

MSG
  exit 1
fi
echo "dataset: $ZIP  ($(du -h "$ZIP" | cut -f1))"

say "3/4  Verification"
python pmsm_experiment.py selftest

say "4/4  Experiment  (tier: $TIER)"
python pmsm_experiment.py estimate
python pmsm_experiment.py run "$TIER"

LATEST="$(ls -dt pmsm_results_* 2>/dev/null | head -1 || true)"
if [ -n "$LATEST" ]; then
  say "Done"
  echo "  workbook : $LATEST/results.xlsx"
  echo "  figures  : $LATEST/figures/   (and $LATEST/figures.zip)"
  echo "  paper    : $LATEST/paper_figures/"
  echo "  log      : $LATEST/experiment.log"
  echo "  manifest : $LATEST/run_manifest.json"
  echo
  echo "  Compare against the committed run in:"
  echo "    results/pmsm_results_20261219_201337/"
fi

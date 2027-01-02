#!/bin/sh
# Run one notebook with its saved DEV_MODE; the copy with outputs goes to outputs/executed/.
# Usage: scripts/run_notebook.sh 03_retinotopy_metric
cd "$(dirname "$0")/.." || exit 1
PYTHONWARNINGS=ignore .venv/bin/python scripts/run_notebook.py "notebooks/$1.ipynb" "outputs/executed/$1.ipynb"

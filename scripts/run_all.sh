#!/usr/bin/env bash
# Run all notebooks in order. Usage: bash scripts/run_all.sh dev|full
# Run again to continue after a stop. CONNECTIONS sets the parallel downloads (default 256).
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  dev)  FLAG=True ;;
  full) FLAG=False ;;
  *) echo "usage: bash scripts/run_all.sh dev|full"; exit 1 ;;
esac
mkdir -p outputs/executed
echo "=== download  ($(date '+%F %T'))"
DFLAG=""; [ "$1" = "dev" ] && DFLAG="--dev"
PYTHONWARNINGS=ignore .venv/bin/python -m retinopath.pipeline $DFLAG --connections "${CONNECTIONS:-256}"
for nb in notebooks/[0-9][0-9]_*.ipynb; do
  name=$(basename "$nb" .ipynb)
  printf "\n\n"; echo "=== $name  ($(date '+%F %T'))"
  PYTHONWARNINGS=ignore .venv/bin/python scripts/run_notebook.py "$nb" "outputs/executed/$name.ipynb" --dev "$FLAG"
done
printf "\n"; echo "=== all notebooks finished. Executed copies with their outputs: outputs/executed/"

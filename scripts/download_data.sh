#!/usr/bin/env bash
# Download all data of a run. Usage: bash scripts/download_data.sh [dev]
# Needs .env with the HCP keys; run again to continue. CONNECTIONS sets the parallel downloads (default 256).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || { echo "run setup first: bash scripts/setup.sh"; exit 1; }
[ -f .env ] || { echo ".env missing: cp .env.example .env and add your HCP keys"; exit 1; }
FLAG=""; [ "${1:-full}" = "dev" ] && FLAG="--dev"
PYTHONWARNINGS=ignore .venv/bin/python -m retinopath.pipeline $FLAG --connections "${CONNECTIONS:-256}"
du -sh data/hcp data/nsd data/osf 2>/dev/null || true

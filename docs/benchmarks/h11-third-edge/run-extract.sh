#!/usr/bin/env bash
set -eu
export PYTHONPATH=src:scripts
root=data/evaluation/h11-third-edge
split=${1:-dev}
case "$split" in
  dev) ;;
  train) root="$root/reserve" ;;
  *) exit 2 ;;
esac
.venv/bin/python -u scripts/factkg_e1_pilot.py extract --data-dir "$root/input" --work-dir "$root/extract" --split dev --limit 120 --server-url https://api.duckduck.cloud --model iairlab/qwen3.8-27b --kilo-auth-provider itmo_lab --json-mode object --extract-views 1 --open-relations --extract-max-tokens 512 --workers 6 > "$root/extract.log" 2>&1

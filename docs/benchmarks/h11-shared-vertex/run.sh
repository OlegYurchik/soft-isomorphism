#!/usr/bin/env bash
# Run from the repository root with the e4 dependencies installed.
set -eu
export PYTHONPATH=src:scripts
py=${PYTHON:-.venv/bin/python}
run=data/evaluation/h11-shared-vertex
case "${1:-}" in
  baseline)
    "$py" scripts/factkg_h11_shared_sample.py
    "$py" scripts/factkg_e1_pilot.py extract --data-dir "$run/input" --work-dir "$run/extract" --split dev --limit 180 --server-url https://api.duckduck.cloud --model iairlab/qwen3.8-27b --kilo-auth-provider itmo_lab --json-mode object --extract-views 1 --open-relations --extract-max-tokens 512 --workers 6
    "$py" scripts/factkg_prepare_candidate_pools.py --extract-file "$run/extract/extract.jsonl" --out-dir "$run/pools"
    "$py" scripts/factkg_h11_unknown_fallback.py --phase b1 --candidate-file "$run/pools/candidate-pools.jsonl" --split dev --out-dir "$run/reader"
    "$py" scripts/factkg_h10_component_ablation.py --variants full --candidate-file "$run/pools/candidate-pools.jsonl" --b1-predictions "$run/reader/b1-predictions.jsonl" --out-dir "$run/match"
    "$py" scripts/factkg_h10_ablation_reader.py --retrieval-dir "$run/match" --b1-predictions "$run/reader/b1-predictions.jsonl" --out-dir "$run/reader" --variants full --split dev
    ;;
  compare)
    "$py" scripts/factkg_h11_shared_vertex.py
    "$py" scripts/factkg_h10_ablation_reader.py --retrieval-dir "$run/match" --b1-predictions "$run/reader/b1-predictions.jsonl" --full-predictions "$run/reader/full-predictions.jsonl" --full-arm full --out-dir "$run/reader" --variants independent shared --split dev
    "$py" scripts/factkg_h11_shared_score.py pack
    "$py" scripts/factkg_h11_shared_score.py score
    ;;
  *) echo "Usage: bash $0 baseline|compare" >&2; exit 2 ;;
esac

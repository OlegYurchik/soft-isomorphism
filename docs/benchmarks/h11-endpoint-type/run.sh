#!/usr/bin/env bash
# From the repository root, with the e4 dependencies installed.
set -eu
export PYTHONPATH=src:scripts
py=${PYTHON:-.venv/bin/python}
r=data/evaluation/h11-endpoint-type
case "${1:-}" in
  baseline)
    "$py" scripts/factkg_h11_type_sample.py
    n=$("$py" -c 'from factkg_h11_type_sample import MANIFEST; import json; print(len(json.loads(MANIFEST.read_text())))')
    "$py" -u scripts/factkg_e1_pilot.py extract --data-dir "$r/input" --work-dir "$r/extract" --split dev --limit "$n" --server-url https://api.duckduck.cloud --model iairlab/qwen3.8-27b --kilo-auth-provider itmo_lab --json-mode object --extract-views 1 --open-relations --extract-max-tokens 512 --workers 6 > "$r/extract.log" 2>&1
    "$py" -u scripts/factkg_prepare_candidate_pools.py --extract-file "$r/extract/extract.jsonl" --out-dir "$r/pools" > "$r/pools.log" 2>&1
    "$py" -u scripts/factkg_h11_unknown_fallback.py --phase b1 --candidate-file "$r/pools/candidate-pools.jsonl" --split dev --out-dir "$r/reader" > "$r/b1.log" 2>&1
    "$py" -u scripts/factkg_h10_component_ablation.py --variants full --candidate-file "$r/pools/candidate-pools.jsonl" --b1-predictions "$r/reader/b1-predictions.jsonl" --out-dir "$r/match" > "$r/match.log" 2>&1
    "$py" -u scripts/factkg_h10_ablation_reader.py --retrieval-dir "$r/match" --b1-predictions "$r/reader/b1-predictions.jsonl" --out-dir "$r/reader" --variants full --split dev > "$r/full.log" 2>&1
    ;;
  compare)
    "$py" -u scripts/factkg_h11_endpoint_type.py
    "$py" -u scripts/factkg_h10_ablation_reader.py --retrieval-dir "$r/match" --b1-predictions "$r/reader/b1-predictions.jsonl" --full-predictions "$r/reader/full-predictions.jsonl" --full-arm full --out-dir "$r/reader" --variants strict loose typed typed-independent --split dev
    "$py" scripts/factkg_h11_type_score.py pack
    "$py" scripts/factkg_h11_type_score.py score
    ;;
  *) echo "Usage: bash $0 baseline|compare" >&2; exit 2 ;;
esac

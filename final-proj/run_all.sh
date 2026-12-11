#!/usr/bin/env bash
# Reproduces every number and figure in the report (about 1.5 h on a 20-thread CPU).
set -euo pipefail
cd "$(dirname "$0")/src"
export PYTHONIOENCODING=utf-8
python prepare.py      # download RAGTruth, quality checks, source-grouped splits
python lexical.py      # lexical features, TF-IDF retrieval, lexical and length classifiers
python nli.py 14       # exhaustive sentence x chunk NLI scores for val + test (cached, resumable)
python nli_concat.py 14   # concatenated top-3 evidence variant
python evaluate.py     # thresholds on val, test metrics, grouped bootstrap
python budget.py      # matched 30% review-budget comparison
python diagnose.py     # retrieval miss vs. misread analysis of flagged answers
python latency.py 14   # per-response wall-clock latency
python figures.py      # figures for the report

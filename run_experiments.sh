#!/usr/bin/env bash
# Runs the Paper 2 experiments and refreshes the paper's tables/figures.
#
#   ./run_experiments.sh test   # 5-10 min check that everything (incl. the Apple GPU) works
#   ./run_experiments.sh full   # all experiments; resumable, finished models are skipped
#   ./run_experiments.sh paper  # only regenerate the paper tables/figures and compile
#
# Options (environment variables): SEEDS="42,13,7" (default) or SEEDS=42 for a faster run.
set -e
cd "$(dirname "$0")"
ROOT="$(pwd)"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
export DATA_DIR="$ROOT/data" REPO_DIR="$ROOT/repos"
export KAGGLE_CSV="$ROOT/data/Modified_SQL_Dataset.csv" SQLI_CSV="$ROOT/data/sqli.csv"
MODE=${1:-full}

compile_paper () {
  python code/make_paper_assets.py "$ROOT/outputs/p2_outputs" "$ROOT/paper/conference"
  if command -v latexmk >/dev/null 2>&1; then
    (cd paper/conference && latexmk -pdf -interaction=nonstopmode -quiet paper2_conference.tex) \
      && echo "Paper compiled: paper/conference/paper2_conference.pdf"
  else
    echo "LaTeX not installed: upload the paper/conference folder to Overleaf to compile."
  fi
}

case "$MODE" in
  test)
    rm -rf outputs/smoke_test && mkdir -p outputs/smoke_test/results
    cp -r outputs/p2_outputs/data outputs/smoke_test/
    cp outputs/p2_outputs/results/dataset_stats.json outputs/smoke_test/results/
    QUICK=1 SEEDS=42 EPOCHS=1 CHAR_EPOCHS=1 RUN_LOSO=0 OUT_DIR="$ROOT/outputs/smoke_test" \
      python code/p2_pipeline.py
    echo; echo "Test finished. Scores are meaningless on this tiny sample; what matters is that it ran"
    echo "and that the log above says device=mps. Next: caffeinate -i ./run_experiments.sh full"
    ;;
  full)
    SEEDS=${SEEDS:-42,13,7} OUT_DIR="$ROOT/outputs/p2_outputs" python code/p2_pipeline.py
    compile_paper
    ;;
  paper)
    compile_paper
    ;;
  *) echo "usage: ./run_experiments.sh [test|full|paper]"; exit 1 ;;
esac

#!/bin/bash
# Waits until Two-stage BERT's result is saved, then restarts the pipeline with
# LOSO-BERT (single-stage) skipped. Finished models are reused on restart.
ROOT=/Users/avasheenshishir/Desktop/Paper2_WebAttack
LOG=$ROOT/outputs/p2_outputs/logs/run.log
RES=$ROOT/outputs/p2_outputs/results/TwoStage-BERT__s42.json
echo "$(date) watcher started"
until [ -f "$RES" ] && grep -q ">> TwoStage-BERT seed=42" "$LOG"; do
  pgrep -f p2_pipeline.py >/dev/null || { echo "$(date) pipeline gone before TwoStage finished; not restarting"; exit 1; }
  sleep 30
done
echo "$(date) TwoStage-BERT saved; stopping run"
sleep 5
pkill -f p2_pipeline.py; sleep 3; pkill -f "run_experiments.sh full"
sleep 20
cd "$ROOT"
RUN_LOSO_BERT=0 SEEDS=42 nohup caffeinate -i -s ./run_experiments.sh full >> outputs/p2_outputs/logs/terminal_restart2.log 2>&1 &
echo "$(date) restarted with RUN_LOSO_BERT=0 (pid $!)"

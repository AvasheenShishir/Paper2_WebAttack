# Paper 2 — how to run on your Mac

1. One-time setup (creates `.venv` and installs the libraries):
       ./setup.sh
2. Quick check (5–10 min; downloads BERT once, ~440 MB):
       ./run_experiments.sh test
   The log must show `device=mps` (Apple GPU). Scores in this test are meaningless.
3. Full run (several hours; keep the Mac plugged in — `caffeinate` stops it sleeping):
       caffeinate -i ./run_experiments.sh full
   Faster first pass with one seed:
       SEEDS=42 caffeinate -i ./run_experiments.sh full
   If it stops for any reason, run the same command again; finished models are skipped.
4. Results: `outputs/p2_outputs/SUMMARY.md`, tables in `outputs/p2_outputs/tables/`,
   figures in `outputs/p2_outputs/figures/`, and the updated paper in `paper/conference/`.

To compile the paper on the Mac you need LaTeX (MacTeX). Without it, upload the
`paper/conference` folder to Overleaf.

If the Mac has no Apple Silicon GPU, use `colab/P2_Colab.ipynb` on a Colab T4 instead
(upload the five files it asks for; `p2_starter.zip` = zip of `outputs/p2_outputs`).

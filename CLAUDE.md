# Paper 2 — Two-stage BERT for multi-class web attack payload classification

Authors: Vikas Tiwari (NIT Jalandhar, corresponding), Avasheen Shishir Temurkar (ICAR-NSRI Indore),
Samayveer Singh (NIT Jalandhar). Target: IEEE conference paper for the professor's review now,
an IEEE Access journal version later.

## Non-negotiable rules
1. **Never invent or estimate a result.** Every number in the paper must come from a file in
   `outputs/p2_outputs/` produced by `code/p2_pipeline.py`. If a number is missing, run the
   experiment or leave it as a red `\pend` / `\todo{}`. An earlier draft of this paper contained
   fabricated results (585K dataset, 96.8% accuracy, a 12.4M-request "production deployment");
   all of that was removed and must never come back.
2. **Tables and dataset numbers are generated, not typed.** `code/make_paper_assets.py` writes
   `paper/conference/generated/*.tex` (tables + `macros.tex`). Edit the generator, never the
   generated files. Re-run it after every experiment.
3. Report results as they are. If the two-stage model does not beat single-stage BERT or
   TF-IDF + SVM on a metric, say so and frame the contribution around what the data support.
4. Citations: only use entries in `paper/conference/references_p2.bib`; every entry there was
   verified against publisher / DBLP / Crossref. Verify any new reference before adding it.
5. Writing style: plain, specific academic English; varied sentences; no filler ("novel
   paradigm", "establishes a new benchmark"). Do not tune text to evade AI detectors; the
   acknowledgement already discloses AI assistance, as IEEE requires.

## Folder map
- `code/build_dataset.py` — builds the 6-class corpus from public repos (only needed to rebuild;
  the fixed split is already in `outputs/p2_outputs/data/dataset_splits.csv`).
- `code/p2_pipeline.py` — all experiments (resumable: finished models in `outputs/p2_outputs/results/`
  are skipped). Device: CUDA > Apple MPS > CPU automatically.
- `code/make_paper_assets.py` — results -> LaTeX tables/macros + figures for the paper.
- `run_experiments.sh test|full|paper` — the commands to use (see README.md).
- `paper/conference/paper2_conference.tex` — the IEEE conference paper (main deliverable).
- `paper/journal_ieee_access_draft/` — older IEEE Access-format draft (reference only).
- `colab/P2_Colab.ipynb` — fallback for running on a Colab T4 GPU.
- `docs/original_draft_Vulnerability2.pdf` — the original draft with fabricated results (do not reuse its numbers).

## Dataset (fixed; do not rebuild unless asked)
65,418 unique payloads, 6 classes: Benign 15,000, SQLi 15,000, XSS 10,657, CMDi 9,058,
PathTraversal 15,000, OtherInjection 703 (SSTI, LDAP, XXE/XML, NoSQL, XPath, SSI).
Sources: HttpParamsDataset, PayloadsAllTheThings, SecLists, FuzzDB, Kaggle SQLi, SQLi sentences.
Template-grouped stratified split 70/10/20 (train 45,793 / val 6,541 / test 13,084; 0 shared groups).

## Status
Done (real results, CPU): dataset + split, near-duplicate audit, novel-only subset,
TF-IDF NB / LR / SVM / RF incl. robustness and LOSO for SVM.
Key findings so far:
- TF-IDF + SVM: 97.57% macro-F1, 99.18% accuracy, benign FPR 0.03% (strong baseline).
- 27.0% of test payloads have a training neighbour with TF-IDF cosine >= 0.90 (PathTraversal 77.0%,
  SQLi 29.1%, Benign 0.1%); on the novel-only subset (9,556 payloads) SVM drops only 0.38 points.
- Double URL-encoding drops SVM detection rate to 87.5% (RF 80.8%); other transforms barely matter.
- LOSO (train without HttpParamsDataset): SVM detects 100% of attacks but flags 72.9% of benign
  values (macro-F1 56.5%) — benign-distribution shift is the main weakness.

Pending (needs GPU — Apple MPS or Colab T4): Char-CNN, Char-BiLSTM, frozen BERT + LR,
DistilBERT, single-stage BERT, two-stage BERT (3 seeds), their robustness/LOSO/ablation/latency.

## Next steps for Claude Code
1. `./run_experiments.sh test` — confirm it runs and the log shows `device=mps`.
2. `caffeinate -i ./run_experiments.sh full` — long run (resumable). `SEEDS=42` for a faster first pass.
3. After it finishes: `./run_experiments.sh paper`, then read `outputs/p2_outputs/SUMMARY.md`
   and the generated tables, and replace every `\todo{...}` in `paper/conference/paper2_conference.tex`
   with interpretation grounded in those numbers (abstract, main results, novel subset, per-class,
   ablation, robustness, LOSO, cost, comparison, conclusion).
4. Check that the paper compiles with no errors and no undefined references, and that every
   number quoted in prose matches the generated tables.
5. Remove `\pend` / `\todo` macros only when nothing pending remains.

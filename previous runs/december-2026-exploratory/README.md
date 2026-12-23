# Exploratory December runs (7–12 December 2026): older setup

These files come from the **earlier framework**, before the clean rebuild in `results/`. They are kept because two
tables in the report use them:

- **Table IV** (block-selection strategies on PG19, seed 42);
- **Table X** (earlier predictor experiments).

Everything else in the report comes from `results/`. Treat these runs as exploratory.

## How this setup differs from the clean results

| | December runs (this folder) | Clean results (`results/`) |
|---|---|---|
| Code | modified copy of the authors' repository plus `code/blythe/` scripts (`code/changes_to_authors_src.diff`) | pinned authors' commit + a one-line hook, `jrepro/` framework |
| Jenga MLP in fine-tuning | **pruned MLP backward** (authors' default; `finetune_llama.py` never sets `config.time`) | dense MLP (time-script variant) |
| Fine-tuning data / evaluation | RedPajama, PG19 perplexity (2 M-token test subset) | PubMed train, PubMed test perplexity |
| Seeds | 42 (fixed and adaptive also seed 1) | 42, 1, 123 |
| Run records | `train_summary.json` + logs | per-run manifest, status, metrics, code hashes |

The clean ablation (`docs/RESULTS.md`, section 5) shows that the MLP variant alone changes PPL by 0.10–0.19 on
PubMed. So these numbers cannot be compared directly with the clean ones.

## Where the report's numbers come from

| Report | Value | File |
|---|---|---|
| Table IV, PPL and step time | Fixed 6.452 / 3738 ms, Gradual 6.437 / 3798, Linear 6.431 / 3793, Adaptive 6.288 / 3834 | `results/tables/novelty_ppl.csv` (rows `fixed`, `gradual`, `linear`, `adaptive`) |
| Table X, recall at 4K and parameters | Released 38.1 / 34.4 M, Base 39.1 / 178.2, Pool 34.2 / 109.9, Headw 39.0 / 178.2, Base-fix 41.8 / 170.1, Pool-fix 47.0 / 105.1, Headw-fix 46.6 / 170.7 | `results/tables/novelty_predictor.csv` (recall × 100) |
| Table X, PPL | Released 6.452, Base 6.499, Pool 6.746, Base-fix 6.439, Pool-fix 6.593 | `results/tables/novelty_ppl.csv` |
| Text under Table X, peak reserved memory | Base-fix 17.72 GiB, Pool-fix 17.59 GiB | `results/train_summaries/*predictor-base-fix.json`, `*predictor-pool-fix.json` |
| Seed variation of Fixed | 6.452 (seed 42) and 6.471 (seed 1) | `results/tables/novelty_ppl.csv` |

Raw logs: `results/ppl_logs/` (perplexity) and `results/slurm_logs/` (Slurm jobs 1567687–1578435).

## Known caveats
- The Headw predictor's head weights stayed at exactly 1.0 under the original training, so the Headw row is
  effectively Base. Only Headw-fix tests the idea, and it was not fine-tuned downstream.
- The first predictor evaluation silently skipped the checkpoint's biases. It was rerun after the fix:
  `novelty_coverage_summary_INVALID_no_biases.txt` is the invalid first run, kept for the record.
- The "-fix" predictors changed several training settings at once (`code/RUN_FIX_PREDICTORS.md`).
- Cluster paths and usernames were replaced by `$CLUSTER_HOME`, `$WORK_ROOT`, `$JENGA_AE_DIR` and `<user>`.

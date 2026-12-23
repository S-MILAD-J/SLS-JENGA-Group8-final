# Jenga (USENIX ATC '25): clean reproduction and PubMed extension

This is a self-contained framework for the Scalable Learning Systems project. It covers:

1. **Original reproduction** of the paper's key findings: memory, step time and PG19 perplexity, using the authors' code, inputs, predictor and released adapters.
2. **PubMed reproduction** with the same measurements on `ccdv/pubmed-summarization` (articles, causal LM), plus PubMed fine-tuning.
3. **Adaptive Jenga extension**: a coverage-based selection policy, plus a fixed-retention baseline matched to it on validation data.

Bug fixes to the authors' predictor-training tool are a separate, optional component. They are never used by the experiments above.

**Status: complete.** All experiments in `results/` ran on one NVIDIA L40 (Blythe, University of Warwick) on 21–22 December 2026. Results are in `results/`; every table of the report is summarised in [`docs/RESULTS.md`](docs/RESULTS.md).

## Main results

PubMed fine-tuning of Llama-2-7B at 8192 tokens, 400 steps, 3 seeds (PubMed test perplexity, lower is better):

| Method | Blocks kept (layers 15–30) | PPL (mean ± sd) | s/step | Peak reserved GiB |
|---|---|---|---|---|
| Base model, no fine-tuning | – | 4.915 | – | – |
| LoRA | 100% | 4.351 ± 0.001 | 4.27 | 18.97 |
| Jenga, fixed 0.4 | 39.8% | 4.932 ± 0.049 | 3.65 | 16.87 |
| Jenga, fixed at matched budget | 44.5% | 4.840 ± 0.028 | 3.78 | 16.83 |
| Jenga, adaptive (ours) | 44.0% | 4.740 ± 0.026 | 3.79 | 16.87 |

Adaptive beats the matched-budget fixed policy in every seed (−0.100 PPL, 95% CI [−0.149, −0.051]). The memory and
speed reproduction, released-adapter perplexities and the MLP ablation are in `docs/RESULTS.md`.

## Layout

| Path | Content |
|---|---|
| `jrepro/` | library: run logging (unique IDs, manifests, status), hashing, strict predictor and adapter loading, model construction mirroring the authors' scripts, selection policies, retention recorder, token artefacts, statistics |
| `scripts/` | data download, preparation and validation; benchmark; PPL; calibration; fine-tuning; upstream-verbatim runner; aggregation; result and source ZIPs |
| `slurm/` | one job per stage, `sub.sh` (site options from `configs/cluster.env`), `submit_all.sh` (dry run unless `--submit`) |
| `setup/` | environment, pinned upstream checkout + core patch, CPU checks |
| `upstream/patches/core/` | the only change to the authors' code: a 1-line selection hook (default = authors' rule) |
| `upstream/patches/optional-predictor-training/` | optional predictor-training corrections (never applied to the experiment checkout) |
| `predictor_ablation/` | CPU verification of the four predictor-training findings |
| `tests/` | CPU test suite (pytest) |
| `results/` | every run's records, the tables built from them, Slurm logs and job records ([`results/README.md`](results/README.md)) |
| `configs/` | `cluster.env.example`, `requirements.txt`, `experiments.json` (manifest of every proposed experiment), `pinned_checkpoints.json` (written on the cluster) |
| `docs/` | `RESULTS.md` (all result tables), `EXPERIMENT_PROTOCOL.md`, `AUDIT.md` (Stage 0), `PREDICTOR_TRAINING_ISSUES.md`, `EXPERIMENT_PLAN.md`, `CHANGES.md`; `operator/`: the step-by-step instructions and patches used on the cluster |
| `previous runs/december-2026-exploratory/` | earlier exploratory code and results (older setup, pruned MLP); source of report Tables IV and X only |

**Start here:**

* `CLUSTER_RUN_GUIDE.md`: how to run.
* `docs/EXPERIMENT_PROTOCOL.md`: how everything is measured, plus the list of ambiguous decisions.
* `docs/AUDIT.md`: what the paper, the code and our previous work actually do.

## CPU tests (no GPU, no weights)

```bash
git clone https://github.com/Pairshoe/Jenga-AE <dir> && cd <dir> && git checkout 23764a675c8a85ab5af546f4f0ea7c241550b335
git apply <repo>/upstream/patches/core/0001-selection-policy-hook.patch
cd <repo> && JENGA_AE_DIR=<dir> python -m pytest -q tests
```

## Repository notes

`.gitignore` excludes `configs/cluster.env` (personal cluster settings), local data, runs and ZIPs. Run IDs record the git commit when the repo is a git checkout, and a source-tree SHA-256 otherwise. Model weights, datasets and trained adapters are not in the repository.

## Authors

See [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## Licence note

The authors' repository has no LICENSE file. This repository therefore does **not** vendor their code. It clones the pinned commit and applies a small patch.

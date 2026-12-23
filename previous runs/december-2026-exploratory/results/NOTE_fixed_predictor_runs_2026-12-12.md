# Job 11 with the corrected predictors: note on the files (12 Dec 2026)

- Jobs: 1578434 (base-fix) and 1578435 (pool-fix), both COMPLETED with exit code 0 (31.5 min each, same node, run in parallel).
- Predictor load check (Slurm logs):
  - base-fix: 192/192 tensors; 169.64M saved, 170.06M in the model; predictor.pth dated 2026-12-11 10:31.
  - pool-fix: 192/192 tensors; 104.67M saved, 105.09M in the model; predictor.pth dated 2026-12-11 10:44.
- Before submitting, predictor_size.py gave exactly the expected values:
  - base-fix: 169.6M, first layer 128 in 32/32 layers, second layer mean 6260;
  - pool-fix: 104.7M, first layer 128 in 32/32 layers, second layer mean 6325.
- **About "FAILED" in `novelty-ppl_1578435.log`:**
  - The pool-fix job finished first and ran `summarize.py` while the base-fix job was still computing its PPL, so the base-fix row printed as FAILED. This was a timing race, not a failure.
  - `summarize.py novelty-ppl` and `make_overview.py` were re-run after both jobs ended. The `novelty_ppl.csv`, `novelty_ppl_summary.txt` and `overview.html/pdf` in this package are the final versions.
  - base-fix PPL = 6.439.
- `overview.pdf` was printed from `overview.html` with headless Chrome on a Mac, because Blythe has no Chrome.

| run (rule fixed, seed 42, 8K, 400 steps) | PPL | last loss | train min |
| --- | --- | --- | --- |
| authors' predictor | 6.452 | 2.093 | ~24.9 |
| our base (original training) | 6.499 | 2.093 | ~25.4 |
| **our base-fix** | **6.439** | 2.063 | 25.6 |
| our pool (original training) | 6.746 | 2.311 | ~25.2 |
| **our pool-fix** | **6.593** | 2.207 | 25.1 |

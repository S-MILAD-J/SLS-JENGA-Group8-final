# Predictor-training ablation (prepared, NOT run)

* `verify_predictor_training_issues.py`: CPU-only verification of findings F1–F4 against the authors' classes. It is run by the CPU test suite (`tests/test_upstream_patches.py`).
* The corrections are in `../upstream/patches/optional-predictor-training/`. They are applied only to a **separate** checkout and switched on by `JENGA_PRED_FIX_OPTIM=1`, `JENGA_PRED_FIX_FP32=1` or `JENGA_PRED_FIX=1`.

Full description and reproduction commands are in `../docs/PREDICTOR_TRAINING_ISSUES.md`.

No experiment in this repository trains a predictor. Experiment scripts refuse to run when any of these flags is set.

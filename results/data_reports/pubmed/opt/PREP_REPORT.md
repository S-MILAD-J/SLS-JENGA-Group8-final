# PubMed preparation report (opt)

- dataset: `ccdv/pubmed-summarization` config `section`, revision `66e9cb45550d76e3c55703d0b55694c2ba988b00` (source: local-parquet)
- tokenizer: `$JENGA_AE_DIR/checkpoints/opt-1.3b` (GPT2TokenizerFast, transformers 4.45.2)
- selection seed: 1234
- cross-split duplicates: {'train&validation': 3, 'train&test': 6, 'validation&test': 1, 'empty_articles': {'train': 2816, 'validation': 2, 'test': 0}}

## Splits (all documents)

| split | docs | tokens | mean | median | p90 | max | >4096 | >8192 | tokens in docs >8192 |
|---|---|---|---|---|---|---|---|---|---|
| train | 119924 | 483209505 | 4029 | 3313 | 7530 | 395780 | 37.8% | 7.8% | 23.5% |
| validation | 6633 | 27529549 | 4150 | 3351 | 7455 | 408060 | 38.6% | 7.5% | 23.5% |
| test | 6658 | 27169890 | 4081 | 3341 | 7459 | 118127 | 37.9% | 7.5% | 22.1% |

## Long-context composition of the packed inputs

| subset | chunks | docs/chunk (mean) | largest single-doc share (mean) | chunks inside one doc |
|---|---|---|---|---|
| train_ft_L8192 | 400 | 2.82 | 0.63 | 16.0% |
| train_ft_L4096 | 400 | 1.77 | 0.82 | 42.8% |
| train_bench_L4096 | 60 | 2.05 | 0.73 | 23.3% |
| train_bench_L8192 | 60 | 3.15 | 0.55 | 6.7% |
| val_calib_L8192 | 64 | 2.84 | 0.62 | 10.9% |
| val_calib_L4096 | 64 | 1.95 | 0.78 | 28.1% |
| test_ppl_2M_at_8192 | 244 | 3.02 | 0.59 | 5.3% |

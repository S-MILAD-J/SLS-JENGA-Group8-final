# PubMed preparation report (llama2)

- dataset: `ccdv/pubmed-summarization` config `section`, revision `66e9cb45550d76e3c55703d0b55694c2ba988b00` (source: local-parquet)
- tokenizer: `$JENGA_AE_DIR/checkpoints/llama2` (LlamaTokenizerFast, transformers 4.45.2)
- selection seed: 1234
- cross-split duplicates: {'train&validation': 3, 'train&test': 6, 'validation&test': 1, 'empty_articles': {'train': 2816, 'validation': 2, 'test': 0}}

## Splits (all documents)

| split | docs | tokens | mean | median | p90 | max | >4096 | >8192 | tokens in docs >8192 |
|---|---|---|---|---|---|---|---|---|---|
| train | 119924 | 565459792 | 4715 | 3895 | 8814 | 410269 | 47.2% | 12.2% | 31.4% |
| validation | 6633 | 32130763 | 4844 | 3920 | 8724 | 380933 | 47.8% | 12.0% | 31.0% |
| test | 6658 | 31802100 | 4777 | 3927 | 8751 | 115038 | 47.3% | 12.4% | 30.9% |

## Long-context composition of the packed inputs

| subset | chunks | docs/chunk (mean) | largest single-doc share (mean) | chunks inside one doc |
|---|---|---|---|---|
| train_ft_L8192 | 400 | 2.55 | 0.68 | 17.8% |
| train_ft_L4096 | 400 | 1.68 | 0.84 | 46.5% |
| train_bench_L4096 | 60 | 2.03 | 0.74 | 25.0% |
| train_bench_L8192 | 60 | 2.87 | 0.62 | 10.0% |
| val_calib_L8192 | 64 | 2.62 | 0.67 | 15.6% |
| val_calib_L4096 | 64 | 1.86 | 0.79 | 34.4% |
| test_ppl_2M_at_8192 | 244 | 2.72 | 0.64 | 8.2% |

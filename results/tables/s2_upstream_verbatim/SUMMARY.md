# Stage 2: authors' scripts run verbatim (pilot, 3 trials, Blythe L40)

Memory = authors' plot metric (last reserved GiB). Time = mean ms/step over steps 2-4. Method names as in the authors' scripts (paper name in brackets).

| purpose | model | L | method | n ok | statuses | mean | sd |
|---|---|---|---|---|---|---|---|
| memory | llama2 | 4096 | base (LoRA) | 3/3 | completed | 42.04 | 0.00 |
| memory | llama2 | 4096 | jenga (Jenga) | 3/3 | completed | 28.07 | 0.00 |
| memory | llama2 | 4096 | llora (LongLoRA) | 0/3 | oom (CUBLAS_STATUS_ALLOC_FAILED, reclassified) | – | – |
| memory | llama2 | 8192 | base (LoRA) | 0/3 | oom | – | – |
| memory | llama2 | 8192 | jenga (Jenga) | 3/3 | completed | 43.46 | 0.00 |
| memory | llama2 | 8192 | llora (LongLoRA) | 0/3 | oom | – | – |
| memory | opt-1.3b | 4096 | base (LoRA) | 3/3 | completed | 12.76 | 0.00 |
| memory | opt-1.3b | 4096 | jenga (Jenga) | 3/3 | completed | 9.03 | 0.00 |
| memory | opt-1.3b | 4096 | llora (LongLoRA) | 3/3 | completed | 13.48 | 0.00 |
| memory | opt-1.3b | 8192 | base (LoRA) | 3/3 | completed | 23.01 | 0.00 |
| memory | opt-1.3b | 8192 | jenga (Jenga) | 3/3 | completed | 15.04 | 0.00 |
| memory | opt-1.3b | 8192 | llora (LongLoRA) | 3/3 | completed | 24.46 | 0.00 |
| time | llama2 | 4096 | base (LoRA) | 3/3 | completed | 1241.38 | 2.56 |
| time | llama2 | 4096 | jenga (Jenga) | 3/3 | completed | 1108.42 | 3.88 |
| time | llama2 | 4096 | llora (LongLoRA) | 0/3 | oom | – | – |
| time | llama2 | 8192 | base (LoRA) | 0/3 | oom | – | – |
| time | llama2 | 8192 | jenga (Jenga) | 0/3 | oom | – | – |
| time | llama2 | 8192 | llora (LongLoRA) | 0/3 | oom | – | – |
| time | opt-1.3b | 4096 | base (LoRA) | 3/3 | completed | 280.56 | 0.13 |
| time | opt-1.3b | 4096 | jenga (Jenga) | 3/3 | completed | 258.44 | 0.26 |
| time | opt-1.3b | 4096 | llora (LongLoRA) | 3/3 | completed | 263.12 | 0.39 |
| time | opt-1.3b | 8192 | base (LoRA) | 3/3 | completed | 680.34 | 0.41 |
| time | opt-1.3b | 8192 | jenga (Jenga) | 3/3 | completed | 601.59 | 0.22 |
| time | opt-1.3b | 8192 | llora (LongLoRA) | 3/3 | completed | 597.42 | 0.30 |

The 3 LongLoRA 4096 memory runs (job 1643637) were recorded as 'failed' by the v2.1 wrapper; their logs show CUBLAS_STATUS_ALLOC_FAILED with 43.9 GiB reserved, i.e. out of memory. v2.3 classifies this as oom; this table applies the same rule.

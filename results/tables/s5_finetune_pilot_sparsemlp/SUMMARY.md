# finetune summary

Selection: `selections/s5_ft_pilot_sparsemlp.txt` — 4 completed runs included, 0 excluded.

| method | seeds | ppl_s5_ppl_finetuned_pubmed_L8192 | train loss (last 50) | retention | step s | peak reserved GiB |
|---|---|---|---|---|---|---|
| jenga-adaptive | [42] | 4.8340 (n=1) | 1.6080 (n=1) | 0.440 (n=1) | 3.849 (n=1) | 16.87 (n=1) |
| jenga-fixed | [42] | 5.1424 (n=1) | 1.6664 (n=1) | 0.398 (n=1) | 3.764 (n=1) | 16.87 (n=1) |
| jenga-fixed-matched | [42] | 5.0298 (n=1) | 1.6440 (n=1) | 0.445 (n=1) | 3.878 (n=1) | 16.87 (n=1) |
| lora | [42] | 4.3507 (n=1) | 1.3715 (n=1) | n/a | 4.274 (n=1) | 18.97 (n=1) |

Paired differences (same seed; negative PPL difference = better than the reference):

| comparison | seeds | ppl_s5_ppl_finetuned_pubmed_L8192 |
|---|---|---|
| jenga-adaptive - lora | [42] | +0.4833 (n=1) |
| jenga-fixed - lora | [42] | +0.7917 (n=1) |
| jenga-fixed-matched - lora | [42] | +0.6791 (n=1) |
| jenga-adaptive - jenga-fixed | [42] | -0.3084 (n=1) |
| jenga-fixed-matched - jenga-fixed | [42] | -0.1127 (n=1) |
| lora - jenga-fixed | [42] | -0.7917 (n=1) |
| jenga-adaptive - jenga-fixed-matched | [42] | -0.1957 (n=1) |
| jenga-fixed - jenga-fixed-matched | [42] | +0.1127 (n=1) |
| lora - jenga-fixed-matched | [42] | -0.6791 (n=1) |

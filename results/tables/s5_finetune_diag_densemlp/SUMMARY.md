# finetune summary

Selection: `selections/s5_ft_diag_densemlp.txt` — 2 completed runs included, 0 excluded.

| method | seeds | ppl_s5_diag_densemlp_ppl_L8192 | train loss (last 50) | retention | step s | peak reserved GiB |
|---|---|---|---|---|---|---|
| jenga-adaptive | [42] | 4.7104 (n=1) | 1.5721 (n=1) | 0.440 (n=1) | 3.803 (n=1) | 16.87 (n=1) |
| jenga-fixed | [42] | 4.9654 (n=1) | 1.6237 (n=1) | 0.398 (n=1) | 3.711 (n=1) | 16.87 (n=1) |

Paired differences (same seed; negative PPL difference = better than the reference):

| comparison | seeds | ppl_s5_diag_densemlp_ppl_L8192 |
|---|---|---|
| jenga-adaptive - jenga-fixed | [42] | -0.2549 (n=1) |

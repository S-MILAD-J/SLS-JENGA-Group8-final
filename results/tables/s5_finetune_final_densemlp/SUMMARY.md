# finetune summary

Selection: `selections/s5_ft_final_densemlp.txt` — 12 completed runs included, 0 excluded.

| method | seeds | ppl_s5_ppl_finetuned_pubmed_densemlp_L8192 | train loss (last 50) | retention | step s | peak reserved GiB |
|---|---|---|---|---|---|---|
| jenga-adaptive | [1, 42, 123] | 4.7399 ± 0.0258 (n=3) | 1.5639 ± 0.0174 (n=3) | 0.440 ± 0.000 (n=3) | 3.789 ± 0.017 (n=3) | 16.87 ± 0.00 (n=3) |
| jenga-fixed | [1, 42, 123] | 4.9321 ± 0.0489 (n=3) | 1.6135 ± 0.0160 (n=3) | 0.398 ± 0.000 (n=3) | 3.653 ± 0.042 (n=3) | 16.87 ± 0.00 (n=3) |
| jenga-fixed-matched | [1, 42, 123] | 4.8396 ± 0.0281 (n=3) | 1.5917 ± 0.0164 (n=3) | 0.445 ± 0.000 (n=3) | 3.780 ± 0.032 (n=3) | 16.83 ± 0.00 (n=3) |
| lora | [1, 42, 123] | 4.3513 ± 0.0009 (n=3) | 1.3621 ± 0.0155 (n=3) | n/a | 4.268 ± 0.023 (n=3) | 18.97 ± 0.00 (n=3) |

Paired differences (same seed; negative PPL difference = better than the reference):

| comparison | seeds | ppl_s5_ppl_finetuned_pubmed_densemlp_L8192 |
|---|---|---|
| jenga-adaptive - lora | [1, 42, 123] | +0.3887 [+0.3680, +0.4185] (n=3), 95% t-CI [+0.3229, +0.4544] |
| jenga-fixed - lora | [1, 42, 123] | +0.5809 [+0.5249, +0.6201] (n=3), 95% t-CI [+0.4573, +0.7045] |
| jenga-fixed-matched - lora | [1, 42, 123] | +0.4883 [+0.4551, +0.5081] (n=3), 95% t-CI [+0.4164, +0.5603] |
| jenga-adaptive - jenga-fixed | [1, 42, 123] | -0.1922 [-0.2181, -0.1569] (n=3), 95% t-CI [-0.2709, -0.1135] |
| jenga-fixed-matched - jenga-fixed | [1, 42, 123] | -0.0925 [-0.1121, -0.0698] (n=3), 95% t-CI [-0.1454, -0.0396] |
| lora - jenga-fixed | [1, 42, 123] | -0.5809 [-0.6201, -0.5249] (n=3), 95% t-CI [-0.7045, -0.4573] |
| jenga-adaptive - jenga-fixed-matched | [1, 42, 123] | -0.0997 [-0.1224, -0.0870] (n=3), 95% t-CI [-0.1486, -0.0507] |
| jenga-fixed - jenga-fixed-matched | [1, 42, 123] | +0.0925 [+0.0698, +0.1121] (n=3), 95% t-CI [+0.0396, +0.1454] |
| lora - jenga-fixed-matched | [1, 42, 123] | -0.4883 [-0.5081, -0.4551] (n=3), 95% t-CI [-0.5603, -0.4164] |

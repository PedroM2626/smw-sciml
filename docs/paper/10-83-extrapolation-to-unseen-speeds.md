[← 10.82](10-82-compute-and-adaptation-costs.md) · [Contents](../../README.md#contents) · [11 →](11-complete-reproducibility-guide.md)

### 10.83 Extrapolation to unseen speeds

None of the four dashboard recordings exceeded the maximum horizontal speed of 49 in the archived gameplay data. To test genuine extrapolation, refit each architecture from scratch using only transitions with both endpoint speeds at most 24 in absolute value. Use 3,321 training rows and disjoint test episodes. The 935 slower test rows and 421 faster rows are separated by initial speed. The analytical rule has no fitted speed arm.

The table reports mean absolute horizontal velocity error in subpixels per frame across initialization seeds 42–44. Each model sees the same 120 minibatches of 128 rows per seed. The LSTM receives a one-frame sequence. The soft PINN retains its composite training objective. This experiment measures behavior at a fixed update budget.

| Model | At most 24 | Above 24 |
|---|---:|---:|
| MLP | 9.788 | 25.844 |
| Soft PINN | 10.098 | 27.248 |
| Hard residual PINN | 0.988 | 1.267 |
| DeepONet | 12.589 | 22.014 |
| Constrained DeepONet | 1.003 | 1.313 |
| FNO | 7.909 | 20.607 |
| Invariant PINN | 0.754 | 1.221 |
| LSTM | 11.122 | 24.128 |

![Held-out speed and stage errors](../../results/figures/transfer_comparison.png)

The invariant model gave the lowest mean error in this controlled comparison. Near ties among constrained models need more independent training seeds. Run `python -m src.evaluation.speed_transfer` and inspect [speed_transfer_metrics.json](../../results/speed_transfer_metrics.json).

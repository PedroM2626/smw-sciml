[← 10.81](10-81-prediction-intervals-under-shift.md) · [Contents](../../README.md#contents) · [10.83 →](10-83-extrapolation-to-unseen-speeds.md)

### 10.82 Compute and adaptation costs

The timer measures the median of 25 single-threaded CPU calls after a warmup on 256 rows, divided by batch size. Other jobs shared this computer. Small timing differences are unreliable. The last three columns give mean Euclidean position error in pixels after 120 predictions.

| Model | Parameters | µs per row | 0x29 | 0x27 | Water |
|---|---:|---:|---:|---:|---:|
| MLP | 36,744 | 5.67 | 2558.9 | 2688.8 | 856.7 |
| Soft PINN | 36,744 | 2.74 | 2694.7 | 2802.1 | 1044.1 |
| Hard residual PINN | 36,486 | 10.76 | 477.2 | 502.5 | 212.1 |
| DeepONet | 52,744 | 6.31 | 1928.7 | 2063.8 | 439.7 |
| Constrained DeepONet | 52,742 | 6.16 | 522.6 | 551.2 | 204.1 |
| FNO | 14,537 | 54.16 | 945.9 | 1192.3 | 276.3 |
| Invariant PINN | 36,230 | 3.18 | 335.5 | 357.5 | 210.2 |
| LSTM | 223,368 | 12.10 | 2587.0 | 2709.3 | 924.5 |
| Analytical | 0 | 1.97 | 363.2 | 311.3 | 533.9 |

#### How much water data helps?

Each budget starts from the same weights. Adam takes 30 full-batch updates at 0.0001 on the first 16, 64 or 128 eligible water transitions, minimizing smooth L1 over position and velocity. The zero-shot model receives no updates. Every column uses the same subsequent 483 water transitions and reports mean absolute velocity error over both axes in subpixels per frame.

| Model | Zero-shot | 16 | 64 | 128 |
|---|---:|---:|---:|---:|
| MLP | 3.224 | 2.601 | 2.704 | 2.596 |
| Soft PINN | 8.474 | 8.137 | 8.143 | 8.108 |
| Hard residual PINN | 2.428 | 2.113 | 2.040 | 2.088 |
| DeepONet | 2.763 | 3.294 | 3.366 | 2.817 |
| Constrained DeepONet | 2.583 | 2.573 | 2.450 | 2.280 |
| FNO | 2.347 | 2.302 | 2.651 | 2.420 |
| Invariant PINN | 2.698 | 1.932 | 1.944 | 1.949 |
| LSTM | 4.573 | 3.941 | 3.954 | 3.936 |

The invariant model improved with 16 examples. More data at the same number of updates did not consistently help. The examples belong to a single trajectory, so these curves cannot establish a universal sample requirement.

See [regime_transfer_metrics.json](../../results/regime_transfer_metrics.json).

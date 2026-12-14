[← 10.80](10-80-detecting-air-and-water-transitions.md) · [Contents](../../README.md#contents) · [10.82 →](10-82-compute-and-adaptation-costs.md)

### 10.81 Prediction intervals under shift

For each model, sort the 4,276 absolute one-step horizontal velocity errors on 0x2A. Use rank ceil(0.90 × 4,277), counting from one. Add and subtract that radius from each predicted horizontal velocity elsewhere. No target-stage labels enter calibration.

| Model | Radius (subpixels/frame) | 0x29 | 0x27 | Water |
|---|---:|---:|---:|---:|
| MLP | 40.94 | 87.8% | 71.7% | 100.0% |
| Soft PINN | 18.39 | 94.4% | 82.1% | 99.8% |
| Hard residual PINN | 3.40 | 96.4% | 97.4% | 100.0% |
| DeepONet | 25.16 | 91.6% | 78.6% | 100.0% |
| Constrained DeepONet | 3.02 | 96.0% | 93.8% | 100.0% |
| FNO | 37.40 | 79.5% | 47.1% | 100.0% |
| Invariant PINN | 2.57 | 94.7% | 95.7% | 74.1% |
| LSTM | 28.40 | 88.8% | 53.7% | 100.0% |
| Analytical | 3.00 | 96.9% | 100.0% | 100.0% |

A wide interval can cover all water observations while providing little precision. The invariant model's narrow interval lost coverage in water. Serial dependence, distribution shift and possible overlap between the source recording and prior model development preclude an exchangeability guarantee. These are empirical coverage measurements.

See [regime_transfer_metrics.json](../../results/regime_transfer_metrics.json).

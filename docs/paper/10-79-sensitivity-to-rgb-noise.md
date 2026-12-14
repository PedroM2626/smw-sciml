[← 10.78](10-78-zero-shot-dynamics-across-stages.md) · [Contents](../../README.md#contents) · [10.80 →](10-80-detecting-air-and-water-transitions.md)

### 10.79 Sensitivity to RGB noise

Independent Gaussian noise is added to RGB channels before preprocessing, clipped to [0, 255] and cast to bytes. Each pair uses the same noise seed until the histories diverge. The budget is 1,200 frames. The entries give mean forward progress in pixels for seeds 42, 43 and 44.

| Stage | RGB SD | Unfiltered | Beta 0.25 | Beta 1 | Beta 8 |
|---|---:|---:|---:|---:|---:|
| 0x2A | 0 | 1671.3 | 1671.3 | 1670.5 | 1306.8 |
| 0x2A | 16 | 1347.6 | 1347.6 | 1223.4 | 1413.7 |
| 0x2A | 40 | 1022.0 | 1015.4 | 1013.9 | 4.7 |
| 0x29 | 0 | 455.1 | 455.1 | 453.5 | 0.0 |
| 0x29 | 16 | 455.1 | 455.1 | 453.5 | 0.0 |
| 0x29 | 40 | 455.1 | 455.1 | 388.8 | 0.0 |
| 0x27 | 0 | 321.4 | 321.7 | 176.8 | 167.5 |
| 0x27 | 16 | 321.4 | 321.7 | 167.5 | 167.5 |
| 0x27 | 40 | 321.4 | 322.1 | 167.5 | 167.5 |

On 0x2A the strong penalty at noise SD 40 changed 316 of 317 decisions and left the agent within five pixels of the start on average. At SD 16 it performed better than the unfiltered actor. The direction depends on the condition. Neither a universal benefit nor a safety guarantee follows.

For the clean 0x2A run at beta 0.25, Pearson correlation between absolute horizontal velocity error and the executed penalty was 0.104. Constant series give a null correlation field. Each run stores counts and error sums for speed below or above 32 subpixels per frame, with and without wall or ceiling contact. The penalty magnitude and the fraction of actions with positive penalties are separate fields.

See [visual_robustness_metrics.json](../../results/visual_robustness_metrics.json).

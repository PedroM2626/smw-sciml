[← 10.75](10-75-what-the-physics-informed-terms-of-piml.md) · [Contents](../../README.md#contents) · [10.77 →](10-77-paired-ppo-and-component-ablations.md)

### 10.76 When the visual filter changes an action

The same distilled actor receives the same two-frame visual estimates in both arms. One arm uses the highest-scoring action directly. The other subtracts a physics penalty multiplied by beta before selecting the action. An intervention means that the selected macro-action changed on the same observation. The separate message-box operator can still add a button. The emulator provides the reference for scoring and stopping.

At 1,200 frames on 0x2A with clean images, beta 0.25 changed **none of 753 decisions** across three identical runs. Both actors reached 1,671.31 px and died on frame 1,001. The action-sequence hashes match. Beta 8 changed 153 decisions and reduced progress to 1,306.75 px. On 0x29 it prevented progress entirely. An episode can end in a stall without any recorded death.

| Stage | Beta | Changed / decisions | Mean progress (px) | Deaths |
|---|---:|---:|---:|---:|
| 0x2A | 0.25 | 0 / 753 | 1671.3 | 3 / 3 |
| 0x2A | 1 | 3 / 756 | 1670.5 | 3 / 3 |
| 0x2A | 8 | 153 / 765 | 1306.8 | 3 / 3 |
| 0x29 | 0.25 | 0 / 360 | 455.1 | 3 / 3 |
| 0x29 | 1 | 18 / 372 | 453.5 | 3 / 3 |
| 0x29 | 8 | 303 / 303 | 0.0 | 0 / 3 |
| 0x27 | 0.25 | 9 / 207 | 321.7 | 3 / 3 |
| 0x27 | 1 | 321 / 423 | 176.8 | 0 / 3 |
| 0x27 | 8 | 318 / 417 | 167.5 | 0 / 3 |

The three clean repeats check determinism. They do not supply three independent observations. The fixed-logit maximum from §10.73 changed from 2,639.3 to 2,540.8 px in the 1,200-frame replication. The historical action-selection code, hold logic and uncommitted edits prevent a unique attribution. The 500-frame and 2,000-frame budgets are recorded separately.

Run `python -m src.evaluation.visual_robustness`. Inspect [visual_robustness_metrics.json](../../results/visual_robustness_metrics.json).

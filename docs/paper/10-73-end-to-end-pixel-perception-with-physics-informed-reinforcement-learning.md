[← 10.72](10-72-aquatic-physics-parameter-identification-and-fluid-regime-change.md) · [Contents](../../README.md#contents) · [10.74 →](10-74-aquatic-stage-clearance-by-physics-informed-reinforcement-learning.md)

### 10.73 End-to-End Pixel Perception with Physics-Informed Reinforcement Learning (`Pixel-PIML`)

Sections 10.39 and 10.71 established that Physics-Informed Reinforcement Learning (`PIML-PPO`) clears long-horizon stages when conditioned on privileged WRAM states. Section 10.65 demonstrated that a 2-frame convolutional estimator (`PixelStateEstimator`, `in_channels=6`) successfully decodes kinematic velocity from scrolling PPU imagery ($R^2 \approx 0.81$ for $v_x$, $0.84$ for $v_y$). However, the closed-loop control evaluated in 10.31 relied on unconstrained MPC reading static menu frames.

`src/evaluation/pixel_piml_closed_loop.py` closes the loop on the authentic SNES console:
1. **Visual-Only Observation Stream:** The agent receives **no** privileged coordinate or velocity telemetry from WRAM during inference. It receives strictly native $256 \times 224$ RGB frames from the console's PPU via `emu.get_frame()`.
2. **Convolutional State Estimation:** A 2-frame stacked CNN front-end (`pixel_estimator_retrain_level_pair_best.pt`) decodes the continuous state vector $\hat s_t = [\hat x_t, \hat y_t, \hat v_{x,t}, \hat v_{y,t}, \hat c_{\text{gnd}}, \hat c_{\text{ceil}}, \hat c_{\text{left}}, \hat c_{\text{right}}]^\top \in \mathbb{R}^8$.
3. **Safety Projection Under Perceptual Uncertainty:** The Discrete Control Barrier Function filter (`DiscreteCBFCategoricalFilter`, $\beta_{\text{cbf}} = 0.25$) projects the policy logits onto the admissible action set using the *visually estimated* coordinates $\hat s_t$, filtering unsafe sprint commands and ceiling/wall collisions before sending the joypad signal to the emulator bus.
4. **Passive Ground-Truth Tracking:** Console WRAM is read in parallel strictly as an unprivileged evaluator to score visual tracking error ($\text{MAE}$, $R^2$), safety violations, and physical progress.

**Correction (December 2026).** The tables below preserve historical measurements. The random arm samples uniformly. The `unconstrained` arm chooses fixed logits plus Gaussian noise, and `piml_cbf` filters a heuristic proposal with a different noise scale. Only the two neural arms share a learned visual proposal. The current hold operator can inject a button independently of that proposal. A seed changes stochastic proposals but does not make deterministic neural repeats independent. The violation column averages penalty magnitudes per decision. A zero on one run is no guarantee.

#### 10.73.1 Closed-Loop Hardware Benchmark Results

Three comparative arms were flown from `smw_yoshi_island_1_level.state` over independent random seeds ($n=3$, seeds 42, 43, 44) under a 500-frame episode budget:

| Evaluated Control Arm | Input Sensing Modality | Safety Filter | Mean Forward Progress (px) | Max Progress Single Run (px) | Executed Action Physics Violation Rate | Deaths / Runs |
|---|---|---|:---:|:---:|:---:|:---:|
| **Random baseline** | No proposal input | None | 261.15 ± 83.24 px | 362.1 px | 0.0000 | 0 / 3 (0%) |
| **Fixed logits + noise** | No proposal input | None | 1041.40 ± 26.30 px | 1078.2 px | 0.0053 | 0 / 3 (0%) |
| **Physics-Informed Visual Policy (`Pixel-PIML`)** | 2-Frame RGB Pixels | **Discrete CBF** ($\beta = 0.25$) | **1198.04 ± 143.20 px** | **1308.5 px** | **0.0000 (0 violations)** | 0 / 3 (0%) |

Key empirical findings:

The historical filtered heuristic averaged 1,198.04 px at 500 frames. Both the proposal noise and the filter changed, so this difference cannot isolate the filter effect.

Current replication command `python -m src.evaluation.pixel_piml_closed_loop --output-dir runs/replication`. Historical data remain in `results/pixel_piml_closed_loop_metrics.json`.

---

#### 10.73.2 Extended Visual Navigation and Full-Stage Retraining

In the initial 500-frame benchmark (Section 10.73.1), the visual encoder was trained solely on early level frames ($X \le 794\text{ px}$). Beyond $X \approx 1308\text{ px}$, unfamiliar background parallax and terrain geometry caused perceptual degradation.

To achieve extended visual navigation, a comprehensive dataset ([`data/raw/smw_pixel_full_stage_t2a.npz`](../../data/raw/smw_pixel_full_stage_t2a.npz)) was assembled from 4,694 native $224 \times 256 \times 3$ RGB frames spanning the entire stage from $X = 16.0\text{ px}$ to $X = 5025.3\text{ px}$.

##### Full-Stage Estimator Performance

The 2-frame stacked CNN ([`PixelStateEstimator`](../../src/perception/pixel_encoder.py), `in_channels=6`) was retrained across the complete spatial domain for 25 epochs:

| Kinematic / Contact State | Validation Metric | Measured Value | Comparison vs Early-Stage Estimator |
|---|---|:---:|---|
| **$X$ Position** | Determination Coefficient ($R^2$) | **$0.9918$** | Baseline $R^2 = 0.893$ |
| | Mean Absolute Error ($\text{MAE}$) | $91.39\text{ px}$ | Spans full $5000\text{ px}$ level |
| **$Y$ Position** | Determination Coefficient ($R^2$) | **$0.9681$** | Baseline $R^2 = 0.841$ |
| | Mean Absolute Error ($\text{MAE}$) | **$3.73\text{ px}$** | Sub-block precision |
| **Horizontal Velocity ($v_x$)** | Determination Coefficient ($R^2$) | **$0.9504$** | $+0.140$ improvement over Section 10.65 ($0.810$) |
| | Mean Absolute Error ($\text{MAE}$) | **$2.14\text{ subpx/frame}$** | Highly accurate kinematic velocity |
| **Vertical Velocity ($v_y$)** | Determination Coefficient ($R^2$) | **$0.8132$** | Resilient through ballistic jumps |
| | Mean Absolute Error ($\text{MAE}$) | $10.85\text{ subpx/frame}$ | Stable air phase tracking |
| **Ground Contact ($c_{\text{ground}}$)** | Classification Accuracy | **$96.60\%$** | Robust contact detection |
| **Ceiling Contact ($c_{\text{ceiling}}$)** | Classification Accuracy | **$99.86\%$** | Near-zero false ceiling triggers |
| **Left Wall Contact ($c_{\text{left}}$)** | Classification Accuracy | **$100.00\%$** | Perfect wall boundary classification |
| **Right Wall Contact ($c_{\text{right}}$)** | Classification Accuracy | **$93.05\%$** | Consistent obstacle discrimination |

##### Extended Closed-Loop Visual Control Benchmark (1200 Frames)

The retrained full-stage estimator was evaluated in closed-loop pixel-to-action control under an expanded 1200-frame budget across multiple seeds ($n=3$, seeds 42, 43, 44):

| Evaluated Control Arm | Input Sensing Modality | Safety Filter | Mean Forward Progress (px) | Max Progress Single Run (px) | Executed Violation Rate | Deaths / Runs |
|---|---|---|:---:|:---:|:---:|:---:|
| **Random baseline** | No proposal input | None | $368.06 \pm 28.20\text{ px}$ | $405.2\text{ px}$ | $0.0000$ | 0 / 3 (All died in pits) |
| **Fixed logits + noise** | No proposal input | None | **$2381.50 \pm 190.14\text{ px}$** | **$2639.3\text{ px}$** | $0.0046$ | **2 / 3 survived (66.7%)** |
| **Physics-Informed Visual Policy (`Pixel-PIML`)** | 2-Frame RGB Pixels | **Discrete CBF** ($\beta = 0.25$) | **$1599.67 \pm 414.43\text{ px}$** | **$2185.8\text{ px}$** | $0.0267$ | 1 / 3 survived (33.3%) |

The historical maximum of 2,639.3 px came from the fixed proposal. It cannot demonstrate perception-driven navigation. The mean penalty increased to 0.0267 in the filtered heuristic. The original artifact records a modified working tree, so its exact source cannot be recovered from its revision alone.

Current replication command `python -m src.evaluation.pixel_piml_closed_loop --full-stage --output-dir runs/replication`.

Artifact: [`results/pixel_piml_full_clearance_metrics.json`](../../results/pixel_piml_full_clearance_metrics.json). Checkpoint: [`results/checkpoints/pixel_estimator_full_stage_best.pt`](../../results/checkpoints/pixel_estimator_full_stage_best.pt).

---

#### 10.73.3 Amortized Neural Policy Integration (`neural_pixel_piml`)

Section 10.73.2 utilized heuristic macro-action logits as the base proposal distribution before projection through `DiscreteCBFCategoricalFilter`. To evaluate end-to-end closed-loop neural control without heuristic base policies, `src/evaluation/pixel_piml_closed_loop.py` incorporates the amortized neural policy ([`DistilledActorPolicy`](../../src/training/distill_mpc_policy.py), checkpoint `results/checkpoints/dagger_policy_best.pt`).

##### Execution Mechanics and Visual Projection
1. **Perceptual State Mapping:** At step $t$, the 2-frame RGB convolutional encoder estimates $\hat s_t = [\hat x_t, \hat y_t, \hat v_{x,t}, \hat v_{y,t}, \hat c_{\text{gnd}}, \hat c_{\text{ceil}}, \hat c_{\text{left}}, \hat c_{\text{right}}]^\top$.
2. **Visual Message-Box Latch:** `PlayerHold` tracks the state sequence solely from visual coordinates ($\hat s_t[0:4]$), triggering the operator $A$-press override when stationary holding is visually detected ($v_x = 0, v_y = 0$).
3. **Joypad Logit Projection to Macro Primitives:** The neural actor outputs 6 joypad logits $z_{\text{pad}} \in \mathbb{R}^6$ ($B, Y, \text{UP}, \text{DOWN}, \text{LEFT}, \text{RIGHT}$). The marginal log-probabilities are mapped across the 8 macro-action primitives:

   $$\log P(a_i) = \sum_{j=1}^6 \left[ m_{ij} \log \sigma(z_j) + (1 - m_{ij}) \log (1 - \sigma(z_j)) \right]$$

4. **Safety Filter Projection:** The macro-action log-probabilities are reweighted by a finite penalty via `DiscreteCBFCategoricalFilter` ($\beta_{\text{cbf}} = 0.25$) conditioned on visual estimates $\hat s_t$.

##### Comparative Closed-Loop Benchmark (2000 Frames Budget, Seeds 42, 43, 44)

| Control Arm | Controller Architecture | Sensing Modality | Mean Progress (px) | Max Progress (px) | Horizontal Velocity MAE | Physics Violation Rate |
|---|---|---|:---:|:---:|:---:|:---:|
| **Random Baseline** | Uniform Stochastic | None | $368.06 \pm 28.20\text{ px}$ | $405.19\text{ px}$ | $20.46\text{ subpx/f}$ | **$0.0000$** |
| **Fixed logits + noise** | Heuristic Proposals | None | **$2737.56 \pm 780.87\text{ px}$** | **$3841.88\text{ px}$** | **$6.71\text{ subpx/f}$** | $0.0071$ |
| **Heuristic Pixel-PIML** | Heuristic + Discrete CBF | Pixels | $1599.71 \pm 414.49\text{ px}$ | $2185.75\text{ px}$ | $17.74\text{ subpx/f}$ | $0.0320$ |
| **Neural Pixel-PIML (`DistilledActorPolicy`)** | Neural Actor + Discrete CBF | Pixels | **$1671.31 \pm 0.00\text{ px}$** | $1671.31\text{ px}$ | **$8.20\text{ subpx/f}$** | **$0.0040$** |

The 2,000-frame table is a historical report without a matching archived JSON. The earlier 24-frame pulse claim is withdrawn pending a reproducible configuration. Re-run with `python -m src.evaluation.pixel_piml_closed_loop --full-stage --max-frames 2000 --output-dir runs/replication --output-file pixel_2000.json`.

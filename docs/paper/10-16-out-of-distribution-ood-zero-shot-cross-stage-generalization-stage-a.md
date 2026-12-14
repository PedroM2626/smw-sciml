[← 10.15](10-15-comprehensive-hardware-computational-efficiency-profiling.md) · [Contents](../../README.md#contents) · [10.17 →](10-17-synchronized-multi-model-visualization-real-snes-vs-pinn.md)

### 10.16 Out-of-Distribution (OOD) Zero-Shot Cross-Stage Generalization (Stage A $\to$ Stage B)

**Historical table.** The original writer silently kept random weights when the invariant checkpoint was missing. Its training status cannot be verified. The revised writer requires a checkpoint. A separate replication uses a new fit on the terrestrial split. The historical drift uses 120 positions, hence 119 predicted transitions.

The ultimate test of physical validity is whether a dynamics model transfers to completely unseen environments. Models trained solely on *Yoshi's Island 1* (Stage A) were deployed zero-shot onto *Yoshi's House* (Stage B), an authentic second stage with distinct ground profiles and geometry, captured directly from console WRAM (`src/evaluation/cross_level_benchmark.py`):

| Model Architecture | Training Stage | Evaluation Stage | Zero-Shot Test MSE | Kinematic Violation Rate | Long-Horizon Drift (120 Frames) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Statistical MLP** | Stage A | **Stage B (Unseen)** | **540.2950** | **100.0%** | **84.32 px** |
| **Hard Residual PINN** | Stage A | **Stage B (Unseen)** | **11.9642 (45.1x lower)** | **0.0%** | **32.18 px** |
| **Translation-Invariant PINN**| Stage A | **Stage B (Unseen)** | **12.5010 (43.2x lower)** | **0.0%** | **28.94 px** |

The kinematic residual tests a constraint imposed by construction. Zero violations do not imply zero position drift.

![Cross-Stage Generalization](../../results/figures/cross_stage_generalization_comparison.png)

---

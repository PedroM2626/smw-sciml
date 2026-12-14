[← 10.77](10-77-paired-ppo-and-component-ablations.md) · [Contents](../../README.md#contents) · [10.79 →](10-79-sensitivity-to-rgb-noise.md)

### 10.78 Zero-shot dynamics across stages

Each replay starts from its recorded state with zero warmup. The evaluator checks both coordinates against the recording at each step, stops at the first departure from interactive mode and excludes held frames, operator pulses and transitions across the water boundary. The model receives eight state channels and six buttons. A rollout receives recorded actions, never the future states. The LSTM starts with zero memory and carries its hidden state across the rollout.

On 0x27 the smallest mean 120-step endpoint error came from the analytical model (311.3 px). The invariant network led the learned predictors (357.5 px). In water, constrained DeepONet reached 204.1 px compared with 533.9 px for the analytical predictor. Initial states come from different regions of a single recording per stage. The 64 evenly spaced starts can overlap.

The separate house replication illustrates why one-step fit and rollout drift deserve separate columns. The new invariant fit gave 11.6696 MSE and 251.23 px final error. The MLP gave 461.8127 MSE and 121.20 px error. This older evaluation counts 120 positions including the starting point. It is separate from the 120-transition protocol here.

Run `python -m src.training.train_invariant` to fit the additional model using only the original terrestrial training split. The shipped weights let `python -m src.evaluation.cross_level_benchmark` and `python -m src.evaluation.regime_transfer` run without refitting. See [invariant_fit_metrics.json](../../results/invariant_fit_metrics.json), [cross_level_replication_metrics.json](../../results/cross_level_replication_metrics.json), [regime_transfer_metrics.json](../../results/regime_transfer_metrics.json).

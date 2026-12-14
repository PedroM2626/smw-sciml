[← 10.76](10-76-when-the-visual-filter-changes-an-action.md) · [Contents](../../README.md#contents) · [10.78 →](10-78-zero-shot-dynamics-across-stages.md)

### 10.77 Paired PPO and component ablations

The replication trained **600 policies** on a single CPU thread per worker. Each stage has 20 paired seeds (42–61), ten arms, 25 epochs, 64 on-policy decisions and eight updates per epoch. Each policy starts evaluation from the initial stage state. A successful pipe transition alone never counts as a clear.

The full treatment finished 40 of 60 stage-seed runs after polishing, compared with 40 without the four physics terms. Before polishing these counts were 4 and 7. With all demonstration access removed, 0 of 120 runs finished. No single-term removal produced a statistically detectable difference after adjustment.

The first four arms preserve §10.75. Removing imitation removes the cloning term and final polish but retains reference resets and value supervision. Removing demonstrations bypasses trajectory extraction, resets only at the start and trains on-policy without any anchor. Each `without_` arm turns off exactly one term. The CBF penalty shapes action scores, the HJB term regularizes the critic, the action penalty scores expected button combinations and the PINN term scores a dynamics head.

All counts are out of 20. Intervals are 95% Wilson intervals for the final rate. Each contrast compares the full arm to one other arm in the same stage, using the exact two-sided binomial test on discordant seed pairs. The final column adjusts all 27 comparisons using Holm's method. Pooled totals describe runs only.

| Stage | Arm | After PPO | Final | 95% interval | Adjusted p |
|---|---|---:|---:|---:|---:|
| 0x29 | `full` | 1 | 11 | 34.2%–74.2% | — |
| 0x29 | `no_sciml` | 1 | 14 | 48.1%–85.5% | 1 |
| 0x29 | `no_imitation` | 0 | 0 | 0.0%–16.1% | 0.02246 |
| 0x29 | `no_imitation_no_sciml` | 0 | 0 | 0.0%–16.1% | 0.02246 |
| 0x29 | `no_demo` | 0 | 0 | 0.0%–16.1% | 0.02246 |
| 0x29 | `no_demo_no_sciml` | 0 | 0 | 0.0%–16.1% | 0.02246 |
| 0x29 | `without_cbf_beta` | 0 | 8 | 21.9%–61.3% | 1 |
| 0x29 | `without_lambda_hjb` | 1 | 11 | 34.2%–74.2% | 1 |
| 0x29 | `without_lambda_phys_act` | 1 | 10 | 29.9%–70.1% | 1 |
| 0x29 | `without_lambda_pinn` | 0 | 11 | 34.2%–74.2% | 1 |
| 0x27 | `full` | 0 | 10 | 29.9%–70.1% | — |
| 0x27 | `no_sciml` | 0 | 7 | 18.1%–56.7% | 1 |
| 0x27 | `no_imitation` | 0 | 0 | 0.0%–16.1% | 0.03711 |
| 0x27 | `no_imitation_no_sciml` | 0 | 0 | 0.0%–16.1% | 0.03711 |
| 0x27 | `no_demo` | 0 | 0 | 0.0%–16.1% | 0.03711 |
| 0x27 | `no_demo_no_sciml` | 0 | 0 | 0.0%–16.1% | 0.03711 |
| 0x27 | `without_cbf_beta` | 0 | 9 | 25.8%–65.8% | 1 |
| 0x27 | `without_lambda_hjb` | 0 | 9 | 25.8%–65.8% | 1 |
| 0x27 | `without_lambda_phys_act` | 0 | 14 | 48.1%–85.5% | 1 |
| 0x27 | `without_lambda_pinn` | 0 | 8 | 21.9%–61.3% | 1 |
| 0x26 | `full` | 3 | 19 | 76.4%–99.1% | — |
| 0x26 | `no_sciml` | 6 | 19 | 76.4%–99.1% | 1 |
| 0x26 | `no_imitation` | 0 | 0 | 0.0%–16.1% | 0.000103 |
| 0x26 | `no_imitation_no_sciml` | 0 | 0 | 0.0%–16.1% | 0.000103 |
| 0x26 | `no_demo` | 0 | 0 | 0.0%–16.1% | 0.000103 |
| 0x26 | `no_demo_no_sciml` | 0 | 0 | 0.0%–16.1% | 0.000103 |
| 0x26 | `without_cbf_beta` | 3 | 20 | 83.9%–100.0% | 1 |
| 0x26 | `without_lambda_hjb` | 2 | 18 | 69.9%–97.2% | 1 |
| 0x26 | `without_lambda_phys_act` | 7 | 20 | 83.9%–100.0% | 1 |
| 0x26 | `without_lambda_pinn` | 5 | 17 | 64.0%–94.8% | 1 |

#### Sensitivity to sample size

The following calculation averages the exact paired test over the number of discordant pairs under two hypothetical alternatives. Power is for a single comparison at 5%, before multiplicity correction. This retrospective sensitivity analysis cannot establish equivalence. More seeds would be needed for moderate differences.

| Pairs | Full alone wins | Other alone wins | Power |
|---:|---:|---:|---:|
| 20 | 30% | 10% | 17.4% |
| 20 | 45% | 5% | 69.4% |
| 30 | 30% | 10% | 30.7% |
| 30 | 45% | 5% | 90.0% |
| 60 | 30% | 10% | 63.5% |
| 60 | 45% | 5% | 99.8% |
| 120 | 30% | 10% | 93.4% |
| 120 | 45% | 5% | 100.0% |

Run `python -m src.evaluation.paired_ppo --workers 12` followed by `python -m src.evaluation.paired_analysis`. Use a fresh directory for a new replication. The second command rejects missing or duplicate cells. CPU results may differ from earlier CUDA runs. The training revision and analysis revision are recorded separately in [paired_ppo_metrics.json](../../results/paired_ppo_metrics.json).

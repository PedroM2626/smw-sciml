# smw-pinn

[Read the research manuscript](manuscript.md) · [Download the PDF](smw-sciml-manuscript.pdf) · [Paired policy study](paper/10-77-paired-ppo-and-component-ablations.md) · [Transfer results](paper/10-83-extrapolation-to-unseen-speeds.md)

**Physics-Informed Neural Networks vs. Statistical Models in Super Mario World** -
discrete dynamics modeling without computer vision, from genuine WRAM telemetry of a
real SNES, with closed-loop control flown on the console itself.

This is the landing page of the documentation site. The research document is split into
one page per section - start at [Section 1](paper/01-project-overview-abstract.md), and the
navigation lists every study section of Section 10 - rendered here through MathJax so every
formula typesets. The same pages are what GitHub shows under `docs/paper/`, each one small
enough to stay inside GitHub's math budget (roughly 1,368 expressions per page, measured in
[Section 12](paper/12-scientific-integrity-statement.md)). The canonical repository, with the
issues, the releases and the artifacts behind every number, is
[PedroM2626/smw-sciml](https://github.com/PedroM2626/smw-sciml).

## The headline result

Four architectures, one benchmark, genuine frame-by-frame transitions recorded from
Working RAM during interactive gameplay (README Section 8):

| Architecture | Paradigm | Test loss (MSE) | Kinematic residual |
| :-- | :-- | :--: | :--: |
| Statistical MLP | black-box baseline | 16.4717 | 17,561.24 |
| Statistical LSTM | recurrent baseline | 39.2194 | 37,361.16 |
| Soft-Constrained PINN | loss-penalty regularization | 53.8167 | 108,520.99 |
| **Hard Residual PINN** | **structural inductive bias** | **0.5783** | **0.0019** |

Embedding the discrete kinematic identity into the computational graph beats penalizing
it in the loss by two orders of magnitude - and the sections after that benchmark
measure, among other things, where even that advantage is tolerance-bound, which
hand-written engine rules beat every learned model, and which conclusions had to be
corrected along the way.

## Study Map

The research document spans 75+ empirical studies organized into six thematic arcs:

| Sections | Theme | Highlights |
| :-- | :-- | :-- |
| [§1–§9](paper/01-project-overview-abstract.md) | Core PINN Benchmark | Hard Residual PINN vs. Soft PINN, MLP, and LSTM; sample efficiency (>25x) and kinematic consistency |
| [§10.1–§10.38](paper/10-01-quantitative-answer-how-much-does-knowing-the.md) | World Models, MBRL & Control | MPC, Dyna-PPO, Deep Ensembles, Online/Safe MBPO, Tilemap & Multi-Entity PINNs, DAgger, A\*+MPC, analytical & oracle baselines |
| [§10.39–§10.57](paper/10-39-physics-informed-model-free-rl-piml-mfrl.md) | Inverse Problems, Operators & Physics Audit | PIML-MFRL, parameter identification, DeepONet/FNO, symbolic regression (gplearn/PySR/SINDy), Neural ODEs, conformal intervals, and Section 4 physics audit |
| [§10.58–§10.68](paper/10-58-the-residue-of-section-4-1-is.md) | Telemetry, Perception & World-Map Forensics | Camera scroll scan, frame-buffer fix, moving-frame pixel retraining, world-map survey, empirical tile/sprite behavior probes |
| [§10.69–§10.75](paper/10-69-the-simple-reward-a-stage-no-agent-had.md) | Full-Campaign Clearance, Aquatic Regime & Ablations | Stage clearances across `0x2A`, `0x29`, `0x27`, and aquatic `0x26`; fluid parameter identification; end-to-end `Pixel-PIML` with Discrete CBFs; four-arm `PIML-PPO` ablation |
| [§11–§12](paper/11-complete-reproducibility-guide.md) | Reproducibility & Scientific Integrity | Full command index, hardware/CPU workflows, and audited self-corrections |

## Quickstart

```bash
git lfs install          # datasets, checkpoints, figures and savestates are LFS objects
git lfs pull             # or: python scripts/manage_states.py unpack --bundle assets/smw_states.tar.gz
python -m venv .venv
.venv\Scripts\activate   # Windows: the bundled Libretro core is a Windows DLL
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
python scripts/manage_states.py check   # verify ROM & 15 canonical savestates
make test                # or on Windows: smw-pinn test-cov
make reproduce           # the CPU benchmark of Section 8 in minutes
```

The commercial ROM is not distributed: supply your own dump and verify the SHA-1 the
README publishes (Section 11.2). Everything emulator-free - the identification studies,
the operator benchmarks, the conformal intervals of Section 10.56.1 - runs without it.

## Where things are

- [The research document](paper/01-project-overview-abstract.md) - one page per section.
- [results/MANIFEST.md](https://github.com/PedroM2626/smw-sciml/blob/master/results/MANIFEST.md) -
  every published number, indexed artifact-first, enforced by CI.
- [CHANGELOG.md](https://github.com/PedroM2626/smw-sciml/blob/master/CHANGELOG.md) -
  including the audited self-corrections the repository reports instead of quietly
  applying.
- [CITATION.cff](https://github.com/PedroM2626/smw-sciml/blob/master/CITATION.cff) -
  how to cite this software.

## License

MIT - see the repository. The Snes9x Libretro core and the commercial ROM follow their
own terms; neither is redistributed by the docs site.

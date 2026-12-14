# Prediction error and action selection in a discrete platform environment

**Research manuscript · 14 December 2026 · Reproducibility draft** · [Download the five-page PDF](smw-sciml-manuscript.pdf)

## Abstract

We ask when physical constraints improve prediction, whether they change a controller's actions and whether those changes lead to completed stages. We compare eight learned predictors and an analytical model on aligned emulator traces, train eight architectures under a controlled velocity restriction and evaluate 600 stage-specific policies. When trained only at horizontal speeds up to 24 subpixels per frame, a translation-invariant network achieved a mean absolute error of 1.22 at higher speeds, versus 25.84 for an unconstrained multilayer perceptron. In contrast, the default visual penalty left all 753 action decisions unchanged in three deterministic repetitions on the first stage. Both full training and training without the four physics terms yielded 40 of 60 completions after supervised polishing. Removing demonstrations yielded no completions in 120 trials. The evidence favors evaluating prediction, intervention and stage completion separately.

## 1. Research questions

A model can satisfy a kinematic equation exactly and still accumulate position error. A physical penalty can change an action distribution while leaving the most probable action unchanged. We investigate these gaps using recorded transitions and closed-loop trials. We use the term *physics-informed* for several explicit inductive biases. The discrete residual models here do not solve continuous partial differential equations.

Our design draws on the physics-informed learning framework of [Raissi, Perdikaris and Karniadakis](https://arxiv.org/abs/1711.10561), the operator representations of [Lu, Jin and Karniadakis](https://arxiv.org/abs/1910.03193) and [Li et al.](https://arxiv.org/abs/2010.08895), and the clipped policy update of [Schulman et al.](https://arxiv.org/abs/1707.06347). We adapt these tools to discrete state transitions.

## 2. Materials and methods

### 2.1. Prediction

We replay four archived action sequences through the Snes9x Libretro core on Windows. Each episode starts from the recorded state. We verify coordinates to 1/128 pixel at every frame before the first departure from interactive mode. We exclude held frames, auxiliary button presses and regime boundaries from prediction windows. The eight inputs comprise position, velocity and four contact flags. Six binary channels encode the action. The water indicator is withheld from dynamics models.

Each rollout starts from an observed state and uses recorded actions with recursively predicted states. For each domain and horizon we select up to 64 evenly spaced eligible starts. We score Euclidean endpoint drift in pixels at 1, 8, 32 and 120 steps. Recurrent memory starts at zero. Starts can overlap. The unit of evidence is an archived trajectory, not an independent sample of 64 stages.

The controlled speed experiment keeps entire episodes in separate splits. Training requires absolute horizontal velocity at both endpoints at most 24. The test split uses the initial velocity only. Three fresh initializations per model receive identical batches, 120 updates of 128 examples, and the same episode split. This deliberately limited training budget differs from the frozen-checkpoint comparison.

### 2.2. Distribution shift

A supervised forest uses the last eight observations of velocities, ground contact and actions to classify the current water flag. Training and testing are separated in time. For adaptation, we copy the original weights separately for each budget and fit on the initial 16, 64 or 128 valid water transitions. All models are evaluated on the remaining 483 after the largest budget.

For empirical uncertainty intervals we use the split-calibration order statistic described by [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511). We center an interval on predicted horizontal velocity with a radius learned from absolute errors on the first stage. Temporal dependence and shift limit the interpretation of nominal coverage.

### 2.3. Control

The visual experiment compares a frozen neural policy to the same proposal with a finite penalty subtracted from its action scores. An intervention is a change in the maximizing action on the same observation. We test three penalty multipliers and three noise levels on three stages. With clean images the three seeds simply repeat deterministic evaluation. With noise the seeds index RGB perturbations.

The training experiment crosses three stages, ten arms and 20 paired seeds. Each run uses 25 epochs. We compare full training with removal of the four constraints together, individual removals, removal of direct imitation and removal of all access to demonstrations. We score before and after the optional supervised fit. Stage completion uses the emulator verdict, including the distinction between entering another room and completing a stage. We report Wilson intervals and exact paired tests with Holm adjustment across 27 planned comparisons. These are exploratory analyses. No prospective registration is claimed.

## 3. Results

### 3.1. A change in the ranking across domains

The invariant network achieved the smallest mean velocity error in the high-speed test. On the terrestrial stage 0x27, its 120-step mean drift was 357.5 px, above the analytical model's 311.3 px. In water, the analytical model drifted by 533.9 px, while constrained DeepONet drifted by 204.1 px. The house replication also changed the ranking between one-step error and rollout drift. In particular, the invariant model achieved 11.67 one-step MSE against 461.81 for the MLP but reached 251.23 px endpoint drift against 121.20 px over 119 transitions.

[Figure 1 and complete speed table](paper/10-83-extrapolation-to-unseen-speeds.md) · [All nine predictors, parameter counts and timings](paper/10-82-compute-and-adaptation-costs.md)

### 3.2. A regime can be recognizable after a delayed transition

The regime classifier achieved 92.10% balanced accuracy. Only six of thirteen changes between eligible observations were correct on the first observation. The invariant model's 90% target interval covered approximately 74% in water. With 16 water observations its mean absolute velocity error fell from 2.698 to 1.932 subpixels per frame on the fixed tail. The 128-example result was 1.949. The training budget and temporal ordering limit claims about sample efficiency.

[Regime confusion matrix](paper/10-80-detecting-air-and-water-transitions.md) · [Interval coverage](paper/10-81-prediction-intervals-under-shift.md)

### 3.3. When a penalty changes behavior

On the initial stage the default filter yielded the same neural actions as the unfiltered policy, including the same failure at frame 1,001. Increasing beta to eight changed 153 of 765 decisions. Mean progress fell from 1,671.3 to 1,306.8 px. With RGB noise of standard deviation 40, the same strong filter left the actor almost stationary. Survival alone can conceal a stall.

[Intervention counts](paper/10-76-when-the-visual-filter-changes-an-action.md) · [Noise experiment](paper/10-79-sensitivity-to-rgb-noise.md)

### 3.4. Paired policy training

The full treatment finished 40 of 60 stage-seed runs after polishing, compared with 40 without the four physics terms. Before polishing these counts were 4 and 7. With all demonstration access removed, 0 of 120 runs finished. No single-term removal produced a statistically detectable difference after adjustment. The aggregate tie hides opposite differences. The full policy finished 11 versus 14 runs on 0x29, 10 versus 7 on 0x27 and 19 versus 19 on 0x26. With 20 pairs, power for an unadjusted test was only 17.4% under hypothetical discordance probabilities of 30% and 10%.

[Full results by stage, intervals, adjusted tests and sensitivity](paper/10-77-paired-ppo-and-component-ablations.md)

## 4. Interpretation and limitations

The strongest predictive results occurred when an architecture encoded useful structure and the test set exposed that structure. Such prediction gains do not establish that a physical penalty improves control. The policy may select exactly the same actions after reweighting, and errors in visual state estimates may trigger poor interventions.

The study covers one game, one emulator implementation and a small set of starting states. Timings were measured on shared hardware. Frozen checkpoints differ in training history. A single aquatic trajectory cannot establish performance on unseen aquatic stages. Repeated training seeds quantify algorithmic variability conditional on each stage. They do not sample a population of games. The study has limited power for modest differences. Future replications should vary the starting states and reserve separate aquatic trajectories for regime calibration and evaluation.

## 5. Availability

The [repository](https://github.com/PedroM2626/smw-sciml) provides the study code, test protocols, checkpoints and [indexed metrics](https://github.com/PedroM2626/smw-sciml/blob/master/results/MANIFEST.md). See the [reproduction guide](paper/11-complete-reproducibility-guide.md) for the exact commands. The commercial ROM is excluded. Readers must supply their own compatible dump. Historical values remain identified as such in sections 10.16 and 10.73.


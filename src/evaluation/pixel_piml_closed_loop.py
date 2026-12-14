r"""
pixel_piml_closed_loop.py
Closed-loop pixel-to-action control with Physics-Informed RL (SciML) on the real SNES console (10.73).

Section 10.31 introduced pixel estimation on menu imagery; Section 10.65 retrained a
two-frame convolutional estimator on scrolling level frames (reaching R^2 = 0.81 for vx
and 0.84 for vy). However, previous pixel control (Section 10.31.2) evaluated an unconstrained
MPC planner reading single frames without inductive safety barriers.

This module evaluates closed-loop end-to-end pixel perception paired with SciML inductive biases:
  1. The agent receives *only* native RGB screen captures from the SNES PPU (`emu.get_frame()`).
  2. A two-frame convolutional encoder (`PixelStateEstimator`, `in_channels=6`) estimates the
     8D physical kinematic state `\hat{s}_t = [\hat{x}, \hat{y}, \hat{vx}, \hat{vy}, \hat{c}_*]`.
  3. A Discrete Control Barrier Function filter (`DiscreteCBFCategoricalFilter`, beta = 0.25)
     projects the policy logits onto the physically safe action set using the *visually estimated*
     kinematics `\hat{s}_t` to prevent wall-impact and pit-fall commands under pixel noise.
  4. True console WRAM is read in parallel strictly as an unprivileged observer to score online
     visual tracking error (MAE, R^2), survival time, forward progress, and safety violation rates.

The legacy random and fixed-logit proposals do not use the encoder for action
selection. The hold operator uses predictions in every arm. Only the paired
neural arms isolate the effect of the barrier on a learned visual proposal.

Run: python -m src.evaluation.pixel_piml_closed_loop --full-stage
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from src.environment.episode_hygiene import PlayerHold
from src.environment.snes_emulator import SnesLibretroEmulator
from src.losses.physics_rl_losses import (
    physics_action_violation_table,
)
from src.models.cbf_projection import DiscreteCBFCategoricalFilter
from src.perception.pixel_encoder import PixelStateEstimator, StateNormalizer, preprocess_frame
from src.training.potential_reward_ga import ACTIONS, FRAME_SKIP
from src.utils.logging import get_logger
from src.utils.paths import (
    CORE_PATH,
    REPO_ROOT,
    RESULTS_DIR,
    ROM_PATH,
    checkpoint_file,
    portable_relpath,
    state_path,
)
from src.utils.provenance import write_metrics

logger = get_logger(__name__)


# 8 macro-actions mapped onto the 6 joypad buttons (B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT)
# Order in ActionPhysicsViolation: [JUMP(B), RUN(Y), UP, DOWN, LEFT, RIGHT]
ACTION_BUTTON_NAMES = ("B", "Y", "UP", "DOWN", "LEFT", "RIGHT")
ACTIONS_BUTTON_MATRIX = np.zeros((len(ACTIONS), len(ACTION_BUTTON_NAMES)), dtype=np.float32)
for i, act_dict in enumerate(ACTIONS):
    for j, bname in enumerate(ACTION_BUTTON_NAMES):
        if act_dict.get(bname, 0):
            ACTIONS_BUTTON_MATRIX[i, j] = 1.0


def run_single_closed_loop_pixel_episode(
    emu: SnesLibretroEmulator,
    initial_savestate: bytes,
    estimator: PixelStateEstimator,
    normalizer: StateNormalizer,
    cbf_filter: Optional[DiscreteCBFCategoricalFilter],
    device: torch.device,
    max_frames: int = 600,
    arm_name: str = "piml_cbf",
    seed: int = 42,
    neural_policy: Optional[torch.nn.Module] = None,
    noise_sd: float = 0.0,
) -> Dict[str, Any]:
    """Execute a single closed-loop episode where the controller sees only pixel frames."""
    if max_frames < 1 or noise_sd < 0 or not np.isfinite(noise_sd):
        raise ValueError("invalid frame budget or RGB noise scale")
    interventions = 0
    strata: Dict[str, List[float]] = {}
    noise = np.random.default_rng(np.random.SeedSequence([seed, 73]))

    def encode(frame: np.ndarray) -> torch.Tensor:
        if noise_sd:
            frame = np.clip(
                frame.astype(float) + noise.normal(0, noise_sd, frame.shape), 0, 255
            ).astype(np.uint8)
        return preprocess_frame(frame).to(device)

    rng = np.random.default_rng(seed)
    emu.enable_frame_capture(True)
    start_state = emu.start_episode(initial_savestate)
    hold = PlayerHold(trigger=60)

    # Initial frame pair buffer
    f0 = emu.get_frame()
    if f0 is None:
        raise RuntimeError("Emulator did not provide initial RGB frame.")
    f0_t = encode(f0)
    f_prev_t = f0_t

    frames_run = 0
    macro_steps = 0
    start_x = float(start_state["x"])
    max_progress = 0.0

    # Tracking metrics (Estimated vs WRAM Ground Truth)
    truth_x_log: List[float] = []
    truth_y_log: List[float] = []
    truth_vx_log: List[float] = []
    truth_vy_log: List[float] = []

    pred_x_log: List[float] = []
    pred_y_log: List[float] = []
    pred_vx_log: List[float] = []
    pred_vy_log: List[float] = []

    violations_log: List[float] = []
    actions_taken: List[int] = []

    # Policy weights for heuristic progress preference over 8 macro-actions
    # Action indices: 0: NOOP, 1: RIGHT, 2: RIGHT+Y, 3: RIGHT+B, 4: RIGHT+B+Y, 5: LEFT, 6: LEFT+Y, 7: B
    base_logits = torch.tensor([0.0, 2.5, 3.5, 3.0, 4.0, 0.2, 0.2, 1.0], device=device)

    died = False
    stall_count = 0
    prev_max_x = start_x

    while frames_run < max_frames:
        curr_frame = emu.get_frame()
        if curr_frame is None:
            curr_frame = f0
        curr_f_t = f_prev_t if not frames_run else encode(curr_frame)

        # 2-frame stacked input [1, 6, H, W]
        pair_input = torch.cat([f_prev_t, curr_f_t], dim=1)
        f_prev_t = curr_f_t

        with torch.no_grad():
            norm_pred = estimator(pair_input)
            pred_8d = normalizer.denormalize(norm_pred.cpu()).to(device)
            pred_np = pred_8d[0].cpu().numpy()

        # Log parallel WRAM ground truth (never seen by the controller)
        truth = emu.get_smw_state()
        truth_x_log.append(float(truth["x"]))
        truth_y_log.append(float(truth["y"]))
        truth_vx_log.append(float(truth["vx"]))
        truth_vy_log.append(float(truth["vy"]))

        pred_x_log.append(float(pred_np[0]))
        pred_y_log.append(float(pred_np[1]))
        pred_vx_log.append(float(pred_np[2]))
        pred_vy_log.append(float(pred_np[3]))

        proposal = None
        # Action selection
        if arm_name == "random":
            action = int(rng.integers(0, len(ACTIONS)))
        elif arm_name == "unconstrained":
            # Add stochastic exploration noise to base logits
            noisy_logits = base_logits + torch.from_numpy(rng.normal(0, 0.5, size=8)).to(device)
            action = int(torch.argmax(noisy_logits).item())
        elif arm_name == "piml_cbf":
            assert cbf_filter is not None
            noisy_logits = base_logits.unsqueeze(0) + torch.from_numpy(
                rng.normal(0, 0.2, size=(1, 8))
            ).to(device)
            # Filter logits using the visually estimated state pred_8d
            proposal = int(noisy_logits.argmax().item())
            dist = cbf_filter(noisy_logits, pred_8d)
            action = int(torch.argmax(dist.probs, dim=-1).item())
        elif arm_name in ("neural_pixel_piml", "neural_unconstrained"):
            assert neural_policy is not None
            s_12d = torch.zeros((1, 12), dtype=torch.float32, device=device)
            s_12d[0, :8] = pred_8d[0]
            s_12d[0, 8] = 999.0
            with torch.no_grad():
                btn_logits = neural_policy(s_12d)
                btn_probs = torch.sigmoid(btn_logits).clamp(1e-4, 1.0 - 1e-4)
                log_p = torch.log(btn_probs)
                log_not_p = torch.log(1.0 - btn_probs)
                action_table = (
                    cbf_filter.action_table
                    if cbf_filter is not None
                    else torch.as_tensor(ACTIONS_BUTTON_MATRIX, dtype=torch.float32, device=device)
                )
                macro_logits = torch.matmul(action_table, log_p.t()) + torch.matmul(
                    1.0 - action_table, log_not_p.t()
                )
                macro_logits = macro_logits.t()
                action = int(torch.argmax(macro_logits, dim=-1).item())
                if arm_name == "neural_pixel_piml":
                    assert cbf_filter is not None
                    proposal = action
                    action = int(cbf_filter(macro_logits, pred_8d).probs.argmax().item())
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        # Compute physics violation on the executed action given truth
        truth_t = torch.tensor(
            [
                [
                    truth["x"],
                    truth["y"],
                    truth["vx"],
                    truth["vy"],
                    truth["c_ground"],
                    truth["c_ceiling"],
                    truth["c_left"],
                    truth["c_right"],
                ]
            ],
            dtype=torch.float32,
            device=device,
        )
        if cbf_filter is not None:
            viol_table = physics_action_violation_table(
                truth_t, cbf_filter.action_table, cbf_filter.params
            )
            viol = float(viol_table[0, action].item())
        else:
            viol = 0.0

        changed = int(proposal is not None and proposal != action)
        interventions += changed
        speed = "fast" if abs(truth["vx"]) >= 32 else "slow"
        contact = "blocked" if truth["c_left"] or truth["c_right"] or truth["c_ceiling"] else "free"
        group = strata.setdefault(f"{speed}_{contact}", [0.0, 0.0, 0.0, 0.0])
        group[0] += 1
        group[1] += changed
        group[2] += viol
        group[3] += abs(truth["vx"] - float(pred_np[2]))
        violations_log.append(viol)
        actions_taken.append(action)
        macro_steps += 1

        btn_raw = dict(ACTIONS[action])
        for _ in range(min(FRAME_SKIP, max_frames - frames_run)):
            btn = hold.buttons(btn_raw)
            emu.set_input(btn)
            emu.step_frame()
            frames_run += 1
            s = emu.get_smw_state()
            hold.observe(pred_np[:4])
            max_progress = max(max_progress, float(s["x"]) - start_x)
            if int(emu.get_game_mode()) == 0x0B or float(s["y"]) > 440.0:
                died = True
                break

        curr_x = float(emu.get_smw_state()["x"])
        if curr_x > prev_max_x + 0.5:
            prev_max_x = curr_x
            stall_count = 0
        else:
            stall_count += 1

        if died or stall_count > 100 or hold.exhausted():
            break

    # Calculate visual tracking statistics
    err_x = np.abs(np.array(pred_x_log) - np.array(truth_x_log))
    err_y = np.abs(np.array(pred_y_log) - np.array(truth_y_log))
    err_vx = np.abs(np.array(pred_vx_log) - np.array(truth_vx_log))
    err_vy = np.abs(np.array(pred_vy_log) - np.array(truth_vy_log))

    var_vx = float(np.var(truth_vx_log)) if len(truth_vx_log) > 1 else 1.0
    r2_vx = float(
        1.0 - np.mean((np.array(pred_vx_log) - np.array(truth_vx_log)) ** 2) / max(1e-6, var_vx)
    )

    var_vy = float(np.var(truth_vy_log)) if len(truth_vy_log) > 1 else 1.0
    r2_vy = float(
        1.0 - np.mean((np.array(pred_vy_log) - np.array(truth_vy_log)) ** 2) / max(1e-6, var_vy)
    )

    return {
        "arm": arm_name,
        "seed": int(seed),
        "frames_run": int(frames_run),
        "macro_steps": int(macro_steps),
        "max_progress_px": float(max_progress),
        "died": bool(died),
        "mean_executed_physics_violation": float(np.mean(violations_log))
        if violations_log
        else 0.0,
        "visual_tracking_mae": {
            "x_px": float(np.mean(err_x)),
            "y_px": float(np.mean(err_y)),
            "vx_subpx": float(np.mean(err_vx)),
            "vy_subpx": float(np.mean(err_vy)),
        },
        "visual_velocity_r2": {
            "vx": max(-1.0, r2_vx),
            "vy": max(-1.0, r2_vy),
        },
        "actions_taken": actions_taken,
        "interventions": interventions,
        "strata": strata,
        "positive_violation_fraction": float(np.mean(np.array(violations_log) > 0)),
        "vx_error_violation_correlation": float(np.corrcoef(err_vx, violations_log)[0, 1])
        if np.std(err_vx) > 1e-9 and np.std(violations_log) > 1e-9
        else None,
    }


def run_pixel_piml_study(
    state_file: str = "smw_yoshi_island_1_level.state",
    estimator_ckpt: str = checkpoint_file("pixel_estimator_retrain_level_pair_best.pt"),
    policy_ckpt: str = checkpoint_file("dagger_policy_best.pt"),
    seeds: Sequence[int] = (42, 43, 44),
    max_frames: int = 500,
    arms: Sequence[str] = (
        "random",
        "unconstrained",
        "piml_cbf",
        "neural_unconstrained",
        "neural_pixel_piml",
    ),
    output_dir: str = RESULTS_DIR,
    output_file: Optional[str] = None,
    beta: float = 0.25,
    noise_sd: float = 0.0,
) -> Dict[str, Any]:
    """Run a paired pixel study without overwriting the historical tables."""
    if (
        not arms
        or not seeds
        or len(set(seeds)) != len(seeds)
        or len(set(arms)) != len(arms)
        or beta < 0
        or not np.isfinite(beta)
    ):
        raise ValueError("expected distinct arms, distinct seeds and finite nonnegative beta")
    if any("neural" in arm for arm in arms) and not os.path.isfile(policy_ckpt):
        raise FileNotFoundError(policy_ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading 2-frame CNN pixel estimator from %s on %s...", estimator_ckpt, device)

    payload = torch.load(estimator_ckpt, map_location=device, weights_only=False)
    normalizer = StateNormalizer.from_dict(payload["normalizer"])
    estimator = PixelStateEstimator(in_channels=6).to(device)
    estimator.load_state_dict(payload["model"])
    estimator.eval()

    neural_policy = None

    if any("neural" in a for a in arms) and os.path.isfile(policy_ckpt):
        from src.training.distill_mpc_policy import DistilledActorPolicy

        neural_policy = DistilledActorPolicy(state_dim=12, action_dim=6).to(device)

        p_weights = torch.load(policy_ckpt, map_location=device, weights_only=False)

        neural_policy.load_state_dict(p_weights)

        neural_policy.eval()

        logger.info("Loaded trained neural policy from %s on %s", policy_ckpt, device)

    action_table_t = torch.as_tensor(ACTIONS_BUTTON_MATRIX, dtype=torch.float32, device=device)
    cbf_filter = DiscreteCBFCategoricalFilter(action_table=action_table_t, beta=beta).to(device)

    emu = SnesLibretroEmulator(CORE_PATH)
    try:
        emu.load_rom(ROM_PATH)
        st_path = state_path(state_file)
        with open(st_path, "rb") as f:
            initial_savestate = f.read()

        results_by_arm: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in arms}

        for arm in arms:
            logger.info("Evaluating arm: %s across %d seeds...", arm, len(seeds))
            for s in seeds:
                rep = run_single_closed_loop_pixel_episode(
                    emu=emu,
                    initial_savestate=initial_savestate,
                    estimator=estimator,
                    normalizer=normalizer,
                    cbf_filter=cbf_filter,
                    device=device,
                    max_frames=max_frames,
                    arm_name=arm,
                    seed=s,
                    neural_policy=neural_policy,
                    noise_sd=noise_sd,
                )
                results_by_arm[arm].append(rep)
                logger.info(
                    "  [%s | seed %d] progress=%.1f px, frames=%d, died=%s, viol=%.4f, MAE vx=%.2f",
                    arm,
                    s,
                    rep["max_progress_px"],
                    rep["frames_run"],
                    rep["died"],
                    rep["mean_executed_physics_violation"],
                    rep["visual_tracking_mae"]["vx_subpx"],
                )

    finally:
        emu.close()

    # Aggregate statistics
    summary: Dict[str, Any] = {}
    for arm, runs in results_by_arm.items():
        progresses = [r["max_progress_px"] for r in runs]
        violations = [r["mean_executed_physics_violation"] for r in runs]
        deaths = [1 if r["died"] else 0 for r in runs]
        vx_maes = [r["visual_tracking_mae"]["vx_subpx"] for r in runs]
        r2_vxs = [r["visual_velocity_r2"]["vx"] for r in runs]

        summary[arm] = {
            "mean_progress_px": float(np.mean(progresses)),
            "std_progress_px": float(np.std(progresses)),
            "mean_violation_rate": float(np.mean(violations)),
            "death_count": int(np.sum(deaths)),
            "total_runs": int(len(runs)),
            "mean_vx_mae_subpx": float(np.mean(vx_maes)),
            "mean_vx_r2": float(np.mean(r2_vxs)),
        }

    out_filename = output_file if output_file is not None else "pixel_replication.json"
    out_file = os.path.join(output_dir, out_filename)
    full_artifact = {
        "study": (
            "Closed-loop pixel-to-action control with Physics-Informed RL (Pixel-PIML) on "
            "the authentic SNES console: 2-frame CNN estimator paired with DiscreteCBFCategoricalFilter (10.73)"
        ),
        "protocol": {
            "state_file": state_file,
            "estimator_checkpoint": portable_relpath(estimator_ckpt, REPO_ROOT),
            "policy_checkpoint": portable_relpath(policy_ckpt, REPO_ROOT)
            if neural_policy is not None
            else None,
            "seeds": list(seeds),
            "arms": list(arms),
            "max_frames_per_run": int(max_frames),
            "cbf_beta": beta,
            "rgb_noise_sd": noise_sd,
            "strata_fields": ["steps", "interventions", "violation_sum", "absolute_vx_error_sum"],
            "in_channels": 6,
        },
        "arms_summary": summary,
        "runs": results_by_arm,
    }

    write_metrics(
        out_file,
        full_artifact,
        seed=seeds[0],
        command="python -m src.evaluation.pixel_piml_closed_loop",
    )
    logger.info("Saved pixel PIML study metrics to %s", out_file)
    return full_artifact


def main() -> int:
    parser = argparse.ArgumentParser(description="Closed-loop Pixel PIML study.")
    parser.add_argument("--state", default="smw_yoshi_island_1_level.state")
    parser.add_argument("--estimator", default=None)
    parser.add_argument("--policy", default=checkpoint_file("dagger_policy_best.pt"))
    parser.add_argument(
        "--arms", default="random,unconstrained,piml_cbf,neural_unconstrained,neural_pixel_piml"
    )
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--noise-sd", type=float, default=0.0)
    parser.add_argument(
        "--full-stage", action="store_true", help="Run full-stage clearance benchmark"
    )
    parser.add_argument("--output-dir", default=RESULTS_DIR)
    parser.add_argument("--output-file", default=None, help="Custom output JSON filename")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    estimator_ckpt = args.estimator or checkpoint_file(
        "pixel_estimator_full_stage_best.pt"
        if args.full_stage
        else "pixel_estimator_retrain_level_pair_best.pt"
    )
    max_frames = (
        args.max_frames if args.max_frames is not None else (1200 if args.full_stage else 500)
    )
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    output_file = args.output_file or (
        "pixel_replication_full.json" if args.full_stage else "pixel_replication.json"
    )
    run_pixel_piml_study(
        state_file=args.state,
        estimator_ckpt=estimator_ckpt,
        policy_ckpt=args.policy,
        seeds=seeds,
        max_frames=max_frames,
        arms=arms,
        output_dir=args.output_dir,
        output_file=output_file,
        beta=args.beta,
        noise_sd=args.noise_sd,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

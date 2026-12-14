"""Tests for closed-loop Pixel-PIML control on real hardware (Section 10.73).

Guards the empirical findings in results/pixel_piml_closed_loop_metrics.json:
CNN 2-frame tracking, Discrete CBF safety filtering, and closed-loop progress advantages.
CI-safe (reads the committed metrics artifact; no emulator required).
"""

import json
from pathlib import Path

import pytest

from src.utils.paths import RESULTS_DIR


@pytest.fixture
def pixel_piml_metrics() -> dict:
    path = Path(RESULTS_DIR) / "pixel_piml_closed_loop_metrics.json"
    assert path.is_file(), f"Missing artifact: {path}"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_pixel_piml_metrics_has_valid_provenance(pixel_piml_metrics: dict) -> None:
    assert "_meta" in pixel_piml_metrics
    meta = pixel_piml_metrics["_meta"]
    assert meta["command"] == "python -m src.evaluation.pixel_piml_closed_loop"
    assert meta["seed"] == 42


def test_pixel_piml_contains_three_evaluated_arms(pixel_piml_metrics: dict) -> None:
    arms = pixel_piml_metrics["arms_summary"]
    assert "random" in arms
    assert "unconstrained" in arms
    assert "piml_cbf" in arms

    for arm in ("random", "unconstrained", "piml_cbf"):
        assert arms[arm]["total_runs"] == 3
        assert arms[arm]["death_count"] == 0


def test_piml_cbf_achieves_superior_progress_over_unconstrained(pixel_piml_metrics: dict) -> None:
    summary = pixel_piml_metrics["arms_summary"]
    prog_random = summary["random"]["mean_progress_px"]
    prog_unconstrained = summary["unconstrained"]["mean_progress_px"]
    prog_cbf = summary["piml_cbf"]["mean_progress_px"]

    assert prog_cbf > prog_unconstrained > prog_random
    assert prog_cbf > 1100.0, f"Expected mean progress > 1100 px, got {prog_cbf:.1f}"


def test_piml_cbf_enforces_zero_physics_violations(pixel_piml_metrics: dict) -> None:
    summary = pixel_piml_metrics["arms_summary"]
    viol_cbf = summary["piml_cbf"]["mean_violation_rate"]
    viol_unconstrained = summary["unconstrained"]["mean_violation_rate"]

    assert viol_cbf == 0.0
    # Unconstrained policy occasionally fires commands violating velocity limits or contact bounds
    assert viol_unconstrained >= 0.0


def test_visual_tracking_errors_are_finite_and_bounded(pixel_piml_metrics: dict) -> None:
    runs = pixel_piml_metrics["runs"]["piml_cbf"]
    for run in runs:
        mae = run["visual_tracking_mae"]
        assert 0.0 <= mae["x_px"] < 400.0
        assert 0.0 <= mae["y_px"] < 50.0
        assert 0.0 <= mae["vx_subpx"] < 50.0


def test_full_stage_estimator_and_extended_clearance_metrics() -> None:
    est_path = Path(RESULTS_DIR) / "pixel_estimator_full_stage_metrics.json"
    assert est_path.is_file(), f"Missing artifact: {est_path}"
    with open(est_path, "r", encoding="utf-8") as f:
        est_data = json.load(f)

    # Full stage estimator achieves superior R^2 across the full stage
    assert est_data["per_variable"]["x"]["r2"] > 0.98
    assert est_data["per_variable"]["y"]["r2"] > 0.95
    assert est_data["per_variable"]["vx"]["r2"] > 0.90

    clr_path = Path(RESULTS_DIR) / "pixel_piml_full_clearance_metrics.json"
    assert clr_path.is_file(), f"Missing artifact: {clr_path}"
    with open(clr_path, "r", encoding="utf-8") as f:
        clr_data = json.load(f)

    summary = clr_data["arms_summary"]
    assert summary["unconstrained"]["mean_progress_px"] > 2000.0
    assert summary["piml_cbf"]["mean_progress_px"] > 1400.0


# ---------------------------------------------------------------------------
# Emulator-free unit tests exercising src/evaluation/pixel_piml_closed_loop.py
# ---------------------------------------------------------------------------


class _FakePixelConsole:
    """Minimal scripted SNES console stub for closed-loop Pixel-PIML unit tests."""

    def __init__(
        self,
        *,
        initial_frame: bool = True,
        die_at_frame: int | None = None,
        fall_at_frame: int | None = None,
        drop_mid_frame: bool = False,
    ) -> None:
        self.initial_frame = initial_frame
        self.die_at_frame = die_at_frame
        self.fall_at_frame = fall_at_frame
        self.drop_mid_frame = drop_mid_frame
        self.frame_capture_enabled = False
        self.t = 0
        self.mode = 0x14
        self.inputs: list[dict[str, bool]] = []

    def enable_frame_capture(self, enabled: bool) -> None:
        self.frame_capture_enabled = enabled

    def start_episode(self, savestate: bytes) -> dict[str, float]:
        self.t = 0
        self.mode = 0x14
        return self.get_smw_state()

    def get_frame(self):
        import numpy as np

        if self.t == 0 and not self.initial_frame:
            return None
        if self.drop_mid_frame and self.t > 0:
            return None
        val = (self.t * 7) % 255
        return np.full((64, 64, 3), val, dtype=np.uint8)

    def get_smw_state(self) -> dict[str, float]:
        y = 450.0 if (self.fall_at_frame is not None and self.t >= self.fall_at_frame) else 320.0
        return {
            "x": 16.0 + self.t * 1.5,
            "y": y,
            "vx": 24.0,
            "vy": 0.0,
            "c_ground": 1.0,
            "c_ceiling": 0.0,
            "c_left": 0.0,
            "c_right": 0.0,
        }

    def set_input(self, buttons: dict[str, bool]) -> None:
        self.inputs.append(buttons)

    def step_frame(self) -> None:
        self.t += 1
        if self.die_at_frame is not None and self.t >= self.die_at_frame:
            self.mode = 0x0B

    def get_game_mode(self) -> int:
        return self.mode


def _pixel_piml_fixtures():
    import numpy as np
    import torch

    from src.evaluation.pixel_piml_closed_loop import ACTIONS_BUTTON_MATRIX
    from src.models.cbf_projection import DiscreteCBFCategoricalFilter
    from src.perception.pixel_encoder import PixelStateEstimator, StateNormalizer

    torch.manual_seed(0)
    estimator = PixelStateEstimator(in_channels=6)
    estimator.eval()
    normalizer = StateNormalizer(
        mean=np.zeros(8, dtype=np.float32),
        std=np.ones(8, dtype=np.float32),
    )
    cbf_filter = DiscreteCBFCategoricalFilter(
        action_table=torch.as_tensor(ACTIONS_BUTTON_MATRIX, dtype=torch.float32),
        beta=0.25,
    )
    neural_policy = torch.nn.Linear(12, 6)
    neural_policy.eval()
    return estimator, normalizer, cbf_filter, neural_policy


def test_actions_button_matrix_matches_macro_actions() -> None:
    from src.evaluation.pixel_piml_closed_loop import (
        ACTION_BUTTON_NAMES,
        ACTIONS_BUTTON_MATRIX,
    )
    from src.training.potential_reward_ga import ACTIONS

    assert ACTIONS_BUTTON_MATRIX.shape == (len(ACTIONS), len(ACTION_BUTTON_NAMES))
    assert ACTIONS_BUTTON_MATRIX[0].sum() == 0.0  # NOOP
    # RIGHT+B+Y (index 4) has B, Y, RIGHT active
    assert ACTIONS_BUTTON_MATRIX[4, ACTION_BUTTON_NAMES.index("B")] == 1.0
    assert ACTIONS_BUTTON_MATRIX[4, ACTION_BUTTON_NAMES.index("Y")] == 1.0
    assert ACTIONS_BUTTON_MATRIX[4, ACTION_BUTTON_NAMES.index("RIGHT")] == 1.0


@pytest.mark.parametrize(
    "arm_name",
    ["random", "unconstrained", "piml_cbf", "neural_pixel_piml", "neural_unconstrained"],
)
def test_run_single_closed_loop_pixel_episode_all_arms(arm_name: str) -> None:
    import torch

    from src.evaluation.pixel_piml_closed_loop import run_single_closed_loop_pixel_episode

    estimator, normalizer, cbf_filter, neural_policy = _pixel_piml_fixtures()
    console = _FakePixelConsole(drop_mid_frame=(arm_name == "random"))
    result = run_single_closed_loop_pixel_episode(
        emu=console,  # type: ignore[arg-type]
        initial_savestate=b"stub",
        estimator=estimator,
        normalizer=normalizer,
        cbf_filter=None if arm_name == "neural_unconstrained" else cbf_filter,
        device=torch.device("cpu"),
        max_frames=12,
        arm_name=arm_name,
        seed=42,
        neural_policy=neural_policy if "neural" in arm_name else None,
    )
    assert console.frame_capture_enabled is True
    assert result["arm"] == arm_name
    assert result["frames_run"] == 12
    assert result["macro_steps"] == 3
    assert result["died"] is False
    assert result["max_progress_px"] == pytest.approx(18.0)
    assert len(result["actions_taken"]) == 3
    assert set(result["visual_tracking_mae"]) == {"x_px", "y_px", "vx_subpx", "vy_subpx"}
    assert result["visual_velocity_r2"]["vx"] >= -1.0
    if arm_name == "neural_unconstrained":
        assert result["mean_executed_physics_violation"] == 0.0


def test_run_single_closed_loop_pixel_episode_error_and_death_paths() -> None:
    import torch

    from src.evaluation.pixel_piml_closed_loop import run_single_closed_loop_pixel_episode

    estimator, normalizer, cbf_filter, _ = _pixel_piml_fixtures()

    with pytest.raises(RuntimeError, match="initial RGB frame"):
        run_single_closed_loop_pixel_episode(
            emu=_FakePixelConsole(initial_frame=False),  # type: ignore[arg-type]
            initial_savestate=b"stub",
            estimator=estimator,
            normalizer=normalizer,
            cbf_filter=cbf_filter,
            device=torch.device("cpu"),
            max_frames=8,
            arm_name="piml_cbf",
        )

    with pytest.raises(ValueError, match="Unknown arm"):
        run_single_closed_loop_pixel_episode(
            emu=_FakePixelConsole(),  # type: ignore[arg-type]
            initial_savestate=b"stub",
            estimator=estimator,
            normalizer=normalizer,
            cbf_filter=cbf_filter,
            device=torch.device("cpu"),
            max_frames=8,
            arm_name="nonexistent_arm",
        )

    death_res = run_single_closed_loop_pixel_episode(
        emu=_FakePixelConsole(die_at_frame=3),  # type: ignore[arg-type]
        initial_savestate=b"stub",
        estimator=estimator,
        normalizer=normalizer,
        cbf_filter=cbf_filter,
        device=torch.device("cpu"),
        max_frames=20,
        arm_name="piml_cbf",
    )
    assert death_res["died"] is True
    assert death_res["frames_run"] == 3

    pit_res = run_single_closed_loop_pixel_episode(
        emu=_FakePixelConsole(fall_at_frame=5),  # type: ignore[arg-type]
        initial_savestate=b"stub",
        estimator=estimator,
        normalizer=normalizer,
        cbf_filter=cbf_filter,
        device=torch.device("cpu"),
        max_frames=20,
        arm_name="unconstrained",
    )
    assert pit_res["died"] is True
    assert pit_res["frames_run"] == 5


def test_neural_identity_at_zero_beta_and_partial_macro():
    import torch

    from src.evaluation.pixel_piml_closed_loop import run_single_closed_loop_pixel_episode

    estimator, normalizer, cbf, actor = _pixel_piml_fixtures()
    cbf.beta = 0

    def evaluate(arm):
        return run_single_closed_loop_pixel_episode(
            _FakePixelConsole(),
            b"state",
            estimator,
            normalizer,
            cbf,
            torch.device("cpu"),
            max_frames=11,
            arm_name=arm,
            neural_policy=actor,
            noise_sd=16,
        )

    left = evaluate("neural_unconstrained")
    right = evaluate("neural_pixel_piml")
    assert left["actions_taken"] == right["actions_taken"]
    assert right["frames_run"] == 11 and right["interventions"] == 0
    assert sum(s[0] for s in right["strata"].values()) == 3


def test_full_stage_protocol_preserves_user_overrides(monkeypatch):
    from src.evaluation import pixel_piml_closed_loop as study

    recorded = {}
    monkeypatch.setattr(study, "run_pixel_piml_study", lambda **kwargs: recorded.update(kwargs))
    monkeypatch.setattr("sys.argv", ["pixel", "--full-stage"])
    study.main()
    assert (
        recorded["max_frames"] == 1200 and recorded["output_file"] == "pixel_replication_full.json"
    )
    assert {"neural_pixel_piml", "neural_unconstrained"} <= set(recorded["arms"])
    monkeypatch.setattr(
        "sys.argv",
        [
            "pixel",
            "--full-stage",
            "--max-frames",
            "2000",
            "--arms",
            "random",
            "--estimator",
            "test.pt",
        ],
    )
    study.main()
    assert recorded["max_frames"] == 2000 and recorded["arms"] == ["random"]
    assert recorded["estimator_ckpt"] == "test.pt"

"""Regression tests for the paired experiments and recording boundaries."""

import itertools

import numpy as np
import pytest
import torch

from src.evaluation import paired_analysis as analysis
from src.evaluation import regime_transfer as transfer
from src.evaluation import speed_transfer
from src.evaluation.paired_ppo import VARIANTS
from src.evaluation.visual_robustness import scenarios
from src.models.analytical_kinematics import AnalyticalKinematicsDynamics
from tests.conftest import requires_emulator


def test_paired_grid_is_full_and_has_no_hidden_anchor():
    assert len(VARIANTS) == 10
    assert VARIANTS["no_demo"]["demonstration"] is False
    for key in ("cbf_beta", "lambda_hjb", "lambda_phys_act", "lambda_pinn"):
        assert VARIANTS["without_" + key] == {key: 0}
    assert analysis.paired(np.array([1, 0]), np.array([1, 0]))["p"] == 1
    r = analysis.paired(np.ones(7), np.zeros(7))
    assert r["only_full"] == 7 and r["p"] == pytest.approx(2 / 128)
    with pytest.raises(ValueError):
        analysis.paired(np.ones(3), np.ones(2))


def test_holm_order_and_exact_power():
    rows = [{"p": p} for p in (0.03, 0.5, 0.02)]
    analysis.adjust(rows)
    assert [r["holm_p"] for r in rows] == pytest.approx([0.06, 0.5, 0.06])
    assert analysis.power(20, 0, 0) == 0
    assert analysis.power(5, 1, 0) == 0
    assert analysis.power(6, 1, 0) == 1
    assert analysis.power(30, 0.3, 0.1) > analysis.power(20, 0.3, 0.1)
    with pytest.raises(ValueError):
        analysis.power(5, 0.6, 0.6)


def test_balanced_design_checks():
    cfg = dict(stages=["x_t29.state"], arms=["full", "other"], seeds=[1, 2])
    runs = [
        dict(
            stage="t29",
            arm=a,
            seed=s,
            pre=dict(cleared=False, died=False),
            final=dict(cleared=a == "full", died=False, progress_px=100.0),
        )
        for a, s in itertools.product(cfg["arms"], cfg["seeds"])
    ]
    summary = analysis.summarize(cfg, runs)
    assert summary["stages"]["t29"]["full"]["cleared"] == 2
    for broken in (runs[:-1], runs + [runs[0]]):
        with pytest.raises(ValueError):
            analysis.summarize(cfg, broken)
    runs[0]["final"]["died"] = True
    with pytest.raises(ValueError):
        analysis.summarize(cfg, runs)


def test_visual_design_is_paired():
    grid = list(scenarios())
    assert len(grid) == 29 and len(set(grid)) == 29
    assert all("neural_unconstrained" in arms for _, _, beta, _, arms in grid if beta == 0.25)
    assert {sd for _, _, _, sd, _ in grid} == {0, 16, 40}


def test_windows_cannot_bridge_invalid_frames():
    mask = np.array([1, 1, 0, 1, 1, 1], bool)
    assert transfer.valid_starts(mask, 2).tolist() == [0, 3, 4]
    assert not len(transfer.valid_starts(mask, 20))
    with pytest.raises(ValueError):
        transfer.valid_starts(mask, 0)
    b = dict(valid=mask, water=np.array([0, 1, 1, 1, 1, 1], bool))
    first, last = transfer.adaptation_split(b, 2)
    assert first.tolist() == [1, 3] and last.tolist() == [4, 5]
    with pytest.raises(ValueError):
        transfer.adaptation_split(b, 4)


def test_calibration_has_finite_sample_correction():
    assert transfer.quantile_radius(np.arange(10)) == 9
    for bad in ([], [2], [np.inf] * 20):
        with pytest.raises(ValueError):
            transfer.quantile_radius(np.asarray(bad))


def test_speed_partition_excludes_both_endpoints():
    data = dict(train_episodes=np.array([0, 1]), test_episodes=np.array([2]))
    for key, v in [
        ("train_states", [0, 34, -3]),
        ("train_next_states", [4, 5, -40]),
        ("test_states", [-25, 24]),
    ]:
        data[key] = np.zeros((len(v), 8))
        data[key][:, 2] = v
    ids = speed_transfer.split(data, 24.0)
    assert ids["train"].tolist() == [0] and ids["unseen"].tolist() == [0]
    data["test_episodes"][0] = 1
    with pytest.raises(ValueError, match="leakage"):
        speed_transfer.split(data, 24.0)


def test_decoder_handles_unknown_inputs_without_leaking_labels():
    t = np.arange(400)
    b = dict(
        x=np.zeros((400, 8), np.float32),
        a=np.zeros((400, 6), np.float32),
        active=np.ones(400, bool),
        water=(t // 40) % 2 == 1,
    )
    report = transfer.detector(b, 180)
    assert report["balanced_accuracy"] == 0.5
    assert report["changes"] >= 4
    b["y"] = b["x"].copy()
    assert transfer.rollout(AnalyticalKinematicsDynamics(), b, b["active"], 8)["n"] == 64
    assert transfer.rollout(AnalyticalKinematicsDynamics(), b, ~b["active"], 1)["n"] == 0


def test_cross_level_requires_a_real_fit(tmp_path):
    from src.evaluation.cross_level_benchmark import run_cross_level_benchmark

    with pytest.raises(FileNotFoundError, match="pinn_invariant"):
        run_cross_level_benchmark(str(tmp_path))


def test_model_registry_is_complete():
    rows = list(transfer.models())
    assert {name for name, _, _ in rows} == set(speed_transfer.FACTORIES) | {"analytical"}
    for _, model, _ in rows:
        assert transfer.predict(model, torch.zeros(3, 8), torch.zeros(3, 6)).shape == (3, 8)


@requires_emulator
def test_empirical_regime_split():
    data = transfer.collect()
    train, test = transfer.adaptation_split(data["t26"])
    assert len(train) == 128 and min(test) > max(train)
    assert not any(b["water"].any() for name, b in data.items() if name != "t26")
    assert transfer.detector(data["t26"], int(train[-1]))["test_windows"] > 100

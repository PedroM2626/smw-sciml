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


def test_fit_compares_all_speed_models_on_the_same_episodes():
    from src.environment.dataset_loader import load_and_preprocess_data

    data = load_and_preprocess_data(seed=42)
    result = speed_transfer.run(data, steps=1, seeds=(42,))
    assert result["protocol"]["counts"] == {"train": 3321, "seen": 935, "unseen": 421}
    assert {r["model"] for r in result["runs"]} == set(speed_transfer.FACTORIES)
    assert all(np.isfinite(r["unseen"]["vx_mae"]) for r in result["runs"])


def test_published_model_table_and_input_hashes():
    import hashlib

    from scripts.report_transfer import read, transfer_rows
    from src.utils.document import full_document
    from src.utils.paths import checkpoint_file

    data = read("regime_transfer")
    text = full_document()
    assert all(row in text for row in transfer_rows(data))
    for key, file, *_ in transfer.MODEL_REGISTRY:
        with open(checkpoint_file(file), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == data["models"][key]["sha256"]
    assert (
        data["protocol"]["water_training"] + data["protocol"]["water_test"]
        == data["recordings"]["t26"]["water"]
    )


def test_frozen_models_have_distinct_input_and_target_windows():
    from src.models.statistical_mlp import StatisticalMLPDynamics

    rng = np.random.default_rng(42)
    batch = {
        "x": rng.normal(size=(300, 8)).astype("f"),
        "a": np.zeros((300, 6), "f"),
        "y": rng.normal(size=(300, 8)).astype("f"),
        "valid": np.ones(300, bool),
        "water": np.arange(300) > 120,
    }
    model = StatisticalMLPDynamics(hidden_dims=[8])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    report = transfer.measure(
        model, {"t2a": dict(batch, water=np.zeros(300, bool)), "t26": batch}, 15
    )
    assert set(report["adaptation"]) == {"0", "16", "64", "128"}
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert report["domains"]["t26_water"]["drift"]["120"]["n"] == 60


def test_published_visual_replication():
    from scripts.report_transfer import read

    cases = read("visual_robustness")["cases"]
    assert len(cases) == len(list(scenarios()))
    for case, (stage, frames, beta, sd, arms) in zip(cases, scenarios()):
        protocol = case["protocol"]
        assert protocol["max_frames_per_run"] == frames and protocol["state_file"] == stage
        assert protocol["cbf_beta"] == beta and protocol["rgb_noise_sd"] == sd
        assert set(case["runs"]) == set(arms)
        for runs in case["runs"].values():
            assert [r["seed"] for r in runs] == [42, 43, 44]
            for r in runs:
                assert r["macro_steps"] == sum(v[0] for v in r["strata"].values())
                assert r["interventions"] == sum(v[1] for v in r["strata"].values())
    clean = cases[1]["runs"]
    assert [r["action_sha256"] for r in clean["neural_pixel_piml"]] == [
        r["action_sha256"] for r in clean["neural_unconstrained"]
    ]
    assert cases[1]["arms_summary"]["neural_pixel_piml"]["interventions"] == 0


def test_published_training_grid():
    from scripts.report_transfer import read
    from src.utils.document import full_document

    payload = read("paired_ppo")
    protocol = payload["protocol"]
    assert len(payload["runs"]) == 600 and protocol["arms"] == VARIANTS
    assert protocol["epochs"] == 25 and len(protocol["seeds"]) == 20
    stats = analysis.summarize(protocol, payload["runs"])
    assert len(stats["contrasts"]) == 27
    text = full_document()
    for key, value in stats.items():
        if key == "power_sensitivity":
            assert [r["power"] for r in value] == pytest.approx([r["power"] for r in payload[key]])
        elif key == "contrasts":
            for a, b in zip(payload[key], value):
                assert a["holm_p"] == pytest.approx(b["holm_p"])
                assert a["only_full"] == b["only_full"] and a["only_other"] == b["only_other"]
    for stage, arms in stats["stages"].items():
        for arm, row in arms.items():
            lo, hi = row["wilson95"]
            assert (
                f"| 0x{stage[1:]} | `{arm}` | {row['pre']} | {row['cleared']} | {lo:.1%}–{hi:.1%} |"
                in text
            )

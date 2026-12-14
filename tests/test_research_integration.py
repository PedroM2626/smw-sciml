"""Opt-in, reduced-budget pipelines. All outputs stay under pytest's temporary root."""

import importlib
import json
import os
import shutil
from pathlib import Path

import pytest

from tests.conftest import requires_emulator

pytestmark = pytest.mark.skipif(
    os.getenv("SMW_EXTENDED_SMOKE") != "1", reason="extended study suite"
)
SHORT = dict(
    epochs=1,
    batch_size=512,
    rollout_horizon=8,
    num_rollout_starts=2,
    seeds=[42],
    save_checkpoints=False,
)


@pytest.mark.parametrize(
    "module,entry,options",
    [
        ("neural_ode_integrator_benchmark", "run_neural_ode_integrator_benchmark", SHORT),
        ("corrected_physics_ablation", "run_corrected_physics_ablation", SHORT),
        ("effective_velocity_benchmark", "run_effective_velocity_benchmark", SHORT),
        (
            "gate_excitation_benchmark",
            "run_gate_excitation_benchmark",
            dict(
                gp_seeds=1,
                pysr_iterations=1,
                max_train=256,
                gp_population=60,
                gp_generations=2,
                only=["published_gameplay"],
            ),
        ),
        ("sindy_identification_benchmark", "run_sindy_identification_benchmark", {}),
        ("velocity_class_benchmark", "run_velocity_class_benchmark", {}),
        (
            "plateau_provenance_benchmark",
            "run_plateau_provenance_benchmark",
            dict(epochs=1, batch_size=512, probe_rows=33, seeds=[42], caps=[49.0, 24.0]),
        ),
        (
            "residue_process_study",
            "run_study",
            dict(recordings=["gameplay", "jump", "sprint"], samples=48, horizons=[1, 8, 32]),
        ),
        (
            "learned_structure_probe_benchmark",
            "run_study",
            dict(id_steps=2, rollout_len=4, probe_rows=33),
        ),
    ],
)
def test_study_round_trip(tmp_path, module, entry, options):
    study = importlib.import_module("src.evaluation." + module)
    measured = getattr(study, entry)(output_dir=str(tmp_path), **options)
    artifact = tmp_path / getattr(study, "ARTIFACT_NAME", "corrected_physics_ablation_metrics.json")
    archived = json.loads(artifact.read_text(encoding="utf8"))
    assert archived["_meta"]["command"] and measured
    assert archived.keys() & measured.keys() - {"_meta", "study", "protocol"}
    if module == "learned_structure_probe_benchmark":
        assert all(r["available"] for r in measured["structural_probes"].values())
    elif module == "residue_process_study":
        assert study.render_section(measured)


def test_core_comparison(tmp_path):
    from src.training.benchmark_experiment import run_comprehensive_benchmark

    metrics = run_comprehensive_benchmark(
        output_dir=str(tmp_path),
        epochs=1,
        batch_size=512,
        log_dir=str(tmp_path / "logs"),
        use_tensorboard=False,
        rollout_horizon=12,
        num_rollout_starts=2,
        analytical_baseline=True,
        matched_baseline=True,
    )
    assert len(metrics) >= 4
    assert (tmp_path / "benchmark_metrics.json").stat().st_size > 100


def test_tilemap_fit(tmp_path):
    from src.training.train_tilemap import train_tilemap_model

    output = tmp_path / "tilemap.json"
    train_tilemap_model(checkpoint_dir=str(tmp_path), metrics_path=str(output), epochs=1)
    assert json.loads(output.read_text(encoding="utf8"))
    assert list(tmp_path.glob("*.pt"))


@requires_emulator
@pytest.mark.parametrize(
    "module,entry",
    [
        ("mbrl_mpc_benchmark", "run_mbrl_mpc_benchmark"),
        ("evaluate_policy_snes", "run_zero_shot_model_to_real_benchmark"),
        ("cross_level_benchmark", "run_cross_level_benchmark"),
        ("evaluate_extended_navigation", "run_extended_navigation"),
        ("evaluate_cross_level_control", "run_cross_level_control_benchmark"),
        ("evaluate_full_level_clearance", "run_full_level_clearance"),
    ],
)
def test_real_controller_pipeline(tmp_path, module, entry):
    runner = getattr(importlib.import_module("src.evaluation." + module), entry)
    if module == "cross_level_benchmark":
        (tmp_path / "figures").mkdir()
        (tmp_path / "checkpoints").mkdir()
        for name in ("mlp_best.pt", "pinn_hard_best.pt", "pinn_invariant_best.pt"):
            src = Path("results/checkpoints") / name
            if src.exists():
                shutil.copyfile(src, tmp_path / "checkpoints" / name)
        runner(output_dir=str(tmp_path))
    elif module in ("evaluate_policy_snes", "mbrl_mpc_benchmark"):
        runner(output_dir=str(tmp_path), max_frames=12)
    else:
        kwargs = {}
        if module == "evaluate_full_level_clearance":
            kwargs["output_trajectory_log"] = str(tmp_path / "trajectory.json")
        if module == "evaluate_extended_navigation":
            kwargs.update(horizon=4, num_candidates=12)
        if module == "evaluate_cross_level_control":
            kwargs.update(repeats=1)
        runner(
            output_metrics=str(tmp_path / "trial.json"),
            output_figure=str(tmp_path / "trial.png"),
            max_frames=12,
            **kwargs,
        )
    assert all(json.loads(p.read_text(encoding="utf8")) for p in tmp_path.glob("*.json"))
    assert list(tmp_path.glob("*.json")) and list(tmp_path.rglob("*.png"))

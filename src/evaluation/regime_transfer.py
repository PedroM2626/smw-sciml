"""Frame-aligned cross-stage transfer and uncertainty on recorded console trajectories.

Labels are read before the action. The water flag is used only to train and
score the separate detector and to stratify the report, never by the dynamics.
"""

import argparse
import copy
import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from torch import nn

from src.environment.snes_emulator import SnesLibretroEmulator
from src.evaluation.learned_structure_probe_benchmark import MODEL_REGISTRY
from src.inverse.aquatic_physics_identification import ADDR_WATER
from src.models.analytical_kinematics import AnalyticalKinematicsDynamics
from src.models.pinn_invariant import TranslationInvariantPINNDynamics
from src.models.statistical_lstm import StatisticalLSTMDynamics
from src.planning.mpc_planner import ACTION_BUTTONS
from src.utils.logging import get_logger
from src.utils.paths import CORE_PATH, ROM_PATH, checkpoint_file, data_dir, state_path
from src.utils.provenance import build_provenance, write_metrics

STEMS = (
    "smw_map_node_152_136_t2a",
    "smw_map_node_68_135_t29",
    "smw_map_round_1_152_104_t27",
    "smw_map_round_2_184_72_t26",
)
HORIZONS = (1, 8, 32, 120)
Batch = dict[str, np.ndarray]


def replay(emu: SnesLibretroEmulator, stem: str) -> Batch:
    with np.load(data_dir() / f"smw_dashboard_run_{stem}.npz", allow_pickle=False) as z:
        states = z["states"][:, :8].astype(np.float32)
        actions = z["executed"].astype(np.float32)
        pulses = z["operator"]
        modes = z["mode"]
        live = z["live"].astype(bool)
    emu.start_episode(Path(state_path(stem + ".state")).read_bytes(), warmup_frames=0)
    n = int(np.flatnonzero(np.r_[modes != 0x14, True])[0])
    water = np.zeros(n, dtype=bool)
    for i in range(n):
        now = emu.get_smw_state()
        if not np.allclose([now["x"], now["y"]], states[i, :2], rtol=0, atol=1 / 128):
            raise ValueError(f"frame mismatch {stem} {i}")
        water[i] = bool(emu.read_wram_u8(ADDR_WATER))
        buttons = dict(zip(ACTION_BUTTONS, map(bool, actions[i])))
        emu.set_input({**buttons, "A": bool(pulses[i])})
        emu.step_frame()
    return dict(
        x=states[: n - 1],
        y=states[1:n],
        a=actions[: n - 1],
        water=water[:-1],
        active=live[: n - 1] & (pulses[: n - 1] == 0),
        valid=live[: n - 1] & (pulses[: n - 1] == 0) & (water[:-1] == water[1:]),
    )


def collect() -> dict[str, Batch]:
    emu = SnesLibretroEmulator(CORE_PATH)
    try:
        emu.load_rom(ROM_PATH)
        return {stem[-3:]: replay(emu, stem) for stem in STEMS}
    finally:
        emu.close()


def valid_starts(mask: np.ndarray, h: int) -> np.ndarray:
    """No gaps, resets, holds or regime switches inside any scored trajectory."""
    if h < 1:
        raise ValueError("horizon must be positive")
    counts = np.r_[0, np.cumsum(mask)]
    return np.flatnonzero(counts[h:] - counts[:-h] == h)


def report_inputs(data: dict[str, Batch]) -> dict[str, Any]:
    return {
        name: dict(
            rows=len(b["x"]),
            valid=int(b["valid"].sum()),
            water=int((b["valid"] & b["water"]).sum()),
            windows={str(h): len(valid_starts(b["valid"], h)) for h in HORIZONS},
            hash=hashlib.sha256(b"".join(a.tobytes() for a in b.values())).hexdigest(),
        )
        for name, b in data.items()
    }


def adaptation_split(b: Batch, budget: int = 128) -> tuple[np.ndarray, np.ndarray]:
    wet = np.flatnonzero(b["valid"] & b["water"])
    if budget < 1 or len(wet) <= budget:
        raise ValueError("need distinct water calibration and test data")
    return wet[:budget], wet[budget:]


def detector(b: Batch, cut: int, history: int = 8) -> dict[str, Any]:
    """Causal velocities, contacts and past inputs. No coordinates or water bit in features."""
    x = b["x"]
    past = np.c_[x[:, 2:4], x[:, 4], b["a"]]
    ends = valid_starts(b["active"], history) + history
    ends = ends[ends < len(x)]
    features = np.stack([past[t - history : t].reshape(-1) for t in ends])
    labels = b["water"][ends]
    train = ends <= cut
    test = ends > cut + history
    if not all(len(np.unique(labels[m])) == 2 for m in (train, test)):
        raise ValueError("both detector partitions must include both regimes")
    forest = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=1
    )
    forest.fit(features[train], labels[train])
    pred = forest.predict(features[test])
    changes = np.flatnonzero(labels[test][1:] != labels[test][:-1]) + 1
    # Score the first observed frame in a new regime separately.
    return dict(
        changes=len(changes),
        correct_at_change=int((pred[changes] == labels[test][changes]).sum()),
        history=history,
        training_windows=int(train.sum()),
        test_windows=int(test.sum()),
        balanced_accuracy=float(balanced_accuracy_score(labels[test], pred)),
        confusion_air_water=confusion_matrix(labels[test], pred, labels=[False, True]).tolist(),
    )


def quantile_radius(errors: np.ndarray, level: float = 0.9) -> float:
    """Order statistic for the absolute horizontal velocity error."""
    if not 0 < level < 1 or not len(errors) or not np.isfinite(errors).all():
        raise ValueError("invalid calibration data")
    k = int(np.ceil((len(errors) + 1) * level))
    if k > len(errors):
        raise ValueError("insufficient calibration data")
    return float(np.partition(errors, k - 1)[k - 1])


def predict(model: nn.Module, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    if isinstance(model, StatisticalLSTMDynamics):
        # No access to preceding frames for the single-step comparison.
        return model(x[:, None], a[:, None])[0][:, 0]
    return model(x, a)


def tensors(b: Batch, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(b["x"][idx]),
        torch.from_numpy(b["a"][idx]),
        torch.from_numpy(b["y"][idx]),
    )


@torch.no_grad()
def errors(model: nn.Module, b: Batch, idx: np.ndarray) -> np.ndarray:
    x, a, y = tensors(b, idx)
    err = (predict(model, x, a) - y).abs().numpy()
    if not np.isfinite(err).all():
        raise ValueError("nonfinite prediction")
    return err


@torch.no_grad()
def rollout(model: nn.Module, b: Batch, mask: np.ndarray, h: int) -> dict[str, Any]:
    starts = valid_starts(mask, h)
    if not len(starts):
        return dict(n=0, mean_px=None)
    idx = starts[np.linspace(0, len(starts) - 1, min(64, len(starts)), dtype=int)]
    state = torch.from_numpy(b["x"][idx])
    hidden = None
    for t in range(h):
        a = torch.from_numpy(b["a"][idx + t])
        if isinstance(model, StatisticalLSTMDynamics):
            seq, hidden = model(state[:, None], a[:, None], hidden)
            state = seq[:, 0]
        else:
            state = model(state, a)
    target = b["y"][idx + h - 1, :2]
    drift = np.linalg.norm(state[:, :2].numpy().astype(float) - target, axis=1)
    finite = np.isfinite(drift)
    return dict(
        n=len(idx),
        divergent=int((~finite).sum()),
        mean_px=float(drift.mean()) if finite.all() else None,
    )


def adaptation(model: nn.Module, b: Batch, train: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    results = {}
    for budget in (0, 16, 64, 128):
        clone = copy.deepcopy(model)
        start = time.perf_counter()
        if budget:
            clone.train()
            opt = torch.optim.Adam(clone.parameters(), lr=1e-4)
            x, a, y = tensors(b, train[:budget])
            for _ in range(30):
                loss = nn.functional.smooth_l1_loss(predict(clone, x, a)[:, :4], y[:, :4])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(clone.parameters(), 1.0)
                opt.step()
        elapsed = time.perf_counter() - start
        err = errors(clone.eval(), b, test)
        results[str(budget)] = dict(
            velocity_mae=float(err[:, 2:4].mean()),
            position_mae=float(err[:, :2].mean()),
            fit_seconds=elapsed,
        )
    return results


def models():
    for key, path, factory, *_ in (
        *MODEL_REGISTRY,
        ("invariant", "pinn_invariant_best.pt", TranslationInvariantPINNDynamics),
        ("lstm", "lstm_best.pt", StatisticalLSTMDynamics),
    ):
        model = factory()
        file = Path(checkpoint_file(path))
        model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        yield key, model.eval(), hashlib.sha256(file.read_bytes()).hexdigest()
    yield "analytical", AnalyticalKinematicsDynamics().eval(), None


def measure(model: nn.Module, data: dict[str, Batch], cap: float) -> dict[str, Any]:
    ref = data["t2a"]
    calibration = np.flatnonzero(ref["valid"])
    radius = quantile_radius(errors(model, ref, calibration)[:, 2])
    x, a, _ = tensors(ref, calibration[:256])
    with torch.no_grad():
        predict(model, x, a)
        times = []
        for _ in range(25):
            start = time.perf_counter_ns()
            predict(model, x, a)
            times.append((time.perf_counter_ns() - start) / len(x) / 1000)
    result: dict[str, Any] = dict(
        parameters=sum(p.numel() for p in model.parameters()),
        vx_radius=radius,
        cpu_us_per_row=float(np.median(times)),
        domains={},
    )
    for stage, b in data.items():
        for water in [True, False] if stage == "t26" else [False]:
            mask = b["valid"] & (b["water"] == water)
            idx = np.flatnonzero(mask)
            err = errors(model, b, idx)
            extreme = np.abs(b["x"][idx, 2]) > cap
            scores = dict(
                n=len(idx),
                vx_coverage=float((err[:, 2] <= radius).mean()),
                velocity_mae=float(err[:, 2:4].mean()),
                high_speed_n=int(extreme.sum()),
                high_speed_vx_mae=float(err[extreme, 2].mean()) if extreme.any() else None,
                drift={str(h): rollout(model, b, mask, h) for h in HORIZONS},
            )
            result["domains"][stage + ("_water" if water else "_air")] = scores
    if result["parameters"]:
        result["adaptation"] = adaptation(model, data["t26"], *adaptation_split(data["t26"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/transfer"))
    args = parser.parse_args()
    launch = build_provenance()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    data = collect()
    get_logger(__name__).info("Inputs %s", report_inputs(data))
    with np.load(data_dir() / "smw_gameplay_dataset.npz") as archive:
        cap = float(np.abs(archive["states"][:, 2]).max())
    train, test = adaptation_split(data["t26"])
    result: dict[str, Any] = dict(
        recordings=report_inputs(data),
        detector=detector(data["t26"], int(train[-1])),
        protocol=dict(
            high_speed_threshold=cap,
            water_training=len(train),
            water_test=len(test),
            calibration="t2a",
            calibration_target=0.90,
            adaptation_updates=30,
            threads=1,
        ),
        models={},
    )
    for name, model, digest in models():
        get_logger(__name__).info("Evaluating %s", name)
        result["models"][name] = dict(sha256=digest, **measure(model, data, cap))
    write_metrics(
        args.output_dir / "regime_transfer_metrics.json",
        result,
        seed=42,
        extra_meta={"launch": launch},
        command="python -m src.evaluation.regime_transfer",
    )


if __name__ == "__main__":
    main()

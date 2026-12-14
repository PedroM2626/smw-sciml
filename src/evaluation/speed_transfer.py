"""Controlled speed extrapolation on held-out trajectories with identical minibatches."""

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.environment.dataset_loader import load_and_preprocess_data
from src.evaluation.regime_transfer import MODEL_REGISTRY, errors, predict
from src.losses.physics_losses import CompositePINNLoss
from src.models.pinn_invariant import TranslationInvariantPINNDynamics
from src.models.statistical_lstm import StatisticalLSTMDynamics
from src.utils.kinematics import PUBLISHED_CONTACT_RULE
from src.utils.provenance import build_provenance, write_metrics

FACTORIES = {name: factory for name, _, factory, *_ in MODEL_REGISTRY}
FACTORIES.update(lstm=StatisticalLSTMDynamics, invariant=TranslationInvariantPINNDynamics)


def split(data: dict[str, np.ndarray], cap: float) -> dict[str, np.ndarray]:
    src = data["train_states"]
    target = data["test_states"]
    mask = (np.abs(src[:, 2]) <= cap) & (np.abs(data["train_next_states"][:, 2]) <= cap)
    high = np.abs(target[:, 2]) > cap
    if set(data["train_episodes"].ravel()) & set(data["test_episodes"].ravel()):
        raise ValueError("episode leakage")
    if not mask.any() or not high.any() or high.all():
        raise ValueError("empty speed stratum")
    return dict(train=np.flatnonzero(mask), seen=np.flatnonzero(~high), unseen=np.flatnonzero(high))


def run(
    data: dict[str, np.ndarray],
    cap: float = 24,
    steps: int = 120,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    ids = split(data, cap)
    test = dict(x=data["test_states"], a=data["test_actions"], y=data["test_next_states"])
    x, a, y = [
        torch.as_tensor(data["train_" + k], dtype=torch.float32)
        for k in ("states", "actions", "next_states")
    ]
    soft = CompositePINNLoss(
        lambda_kin=1.0, lambda_bound=0.5, lambda_contact=0.5, contact_rule=PUBLISHED_CONTACT_RULE
    )
    rows = []
    for seed in seeds:
        batches = np.random.default_rng(seed).choice(ids["train"], size=(steps, 128))
        for name, factory in FACTORIES.items():
            torch.manual_seed(seed)
            model = factory()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            start = time.perf_counter()
            for batch in batches:
                pred = predict(model, x[batch], a[batch])
                if name == "soft_pinn":
                    loss = soft(x[batch], a[batch], pred, y[batch])[0]
                else:
                    loss = torch.nn.functional.smooth_l1_loss(pred, y[batch])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            elapsed = time.perf_counter() - start
            model.eval()
            row = dict(model=name, seed=seed, seconds=elapsed)
            for key in ("seen", "unseen"):
                e = errors(model, test, ids[key])
                row[key] = dict(vx_mae=float(e[:, 2].mean()), position_mae=float(e[:, :2].mean()))
            rows.append(row)
    return dict(
        protocol=dict(
            cap=cap,
            steps=steps,
            seeds=list(seeds),
            batch_size=128,
            split_seed=42,
            counts={k: len(v) for k, v in ids.items()},
        ),
        runs=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/transfer"))
    args = parser.parse_args()
    launch = build_provenance()
    torch.set_num_threads(1)
    write_metrics(
        args.output_dir / "speed_transfer_metrics.json",
        run(load_and_preprocess_data(seed=42)),
        seed=42,
        extra_meta={"launch": launch},
        command="python -m src.evaluation.speed_transfer",
    )

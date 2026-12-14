"""Balanced, resumable CPU replication with one emulator per worker."""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

from src.evaluation.piml_sciml_ablation import ARMS, NO_SCIML, STAGES, stage_tag
from src.utils.logging import get_logger
from src.utils.provenance import build_provenance

VARIANTS: dict[str, dict[str, Any]] = {
    **ARMS,
    "no_demo": {"demonstration": False},
    "no_demo_no_sciml": {"demonstration": False, **NO_SCIML},
    **{f"without_{key}": {key: 0.0} for key in NO_SCIML},
}


def train(job: tuple[str, str, int, int]) -> dict[str, Any]:
    import torch

    from src.training.piml_stage_ppo import train_piml_stage_ppo_single

    torch.set_num_threads(1)
    stage, arm, seed, epochs = job
    start = time.monotonic()
    result = train_piml_stage_ppo_single(
        stage,
        epochs=epochs,
        seed=seed,
        device_str="cpu",
        save_checkpoint=False,
        require_clear=False,
        pre_polish_eval=True,
        **VARIANTS[arm],
    )
    diag = result["training_diagnostics"]
    keys = ("cleared", "died", "progress_px", "frames")
    return dict(
        stage=stage_tag(stage),
        arm=arm,
        seed=seed,
        seconds=round(time.monotonic() - start, 3),
        polish_steps=diag["polish_steps"],
        pre={k: diag["pre_polish_evaluation"][k] for k in keys},
        final={k: result["closed_loop_evaluation"][k] for k in keys},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--directory", type=Path, default=Path("runs/paired"))
    args = parser.parse_args()
    if min(args.workers, args.seeds, args.epochs) < 1:
        parser.error("all counts must be positive")
    root = args.directory
    root.mkdir(exist_ok=True, parents=True)
    protocol = dict(
        seeds=list(range(42, 42 + args.seeds)),
        stages=list(STAGES),
        arms=VARIANTS,
        epochs=args.epochs,
        device="cpu",
        threads=1,
    )
    header = root / "protocol.json"
    if header.exists():
        if json.loads(header.read_text())["protocol"] != protocol:
            raise ValueError("use a fresh directory for a different protocol")
    else:
        header.write_text(
            json.dumps(
                dict(
                    _meta=build_provenance(
                        seed=42,
                        command=f"python -m src.evaluation.paired_ppo --workers {args.workers} --seeds {args.seeds} --epochs {args.epochs}",
                    ),
                    protocol=protocol,
                )
            )
        )
    jobs = [
        (s, a, i, args.epochs)
        for i in range(42, 42 + args.seeds)
        for s in STAGES
        for a in VARIANTS
        if not (root / f"{stage_tag(s)}-{a}-{i}.json").exists()
    ]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, row in enumerate(pool.imap_unordered(train, jobs), 1):
            target = root / f"{row['stage']}-{row['arm']}-{row['seed']}.json"
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False))
            tmp.replace(target)
            get_logger(__name__).info("%s/%s %s in %.2f s", n, len(jobs), target, row["seconds"])


if __name__ == "__main__":
    main()

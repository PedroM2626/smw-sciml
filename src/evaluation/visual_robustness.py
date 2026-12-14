"""Replicate the historical budgets, then vary the filter strength and input noise."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from src.evaluation.pixel_piml_closed_loop import run_pixel_piml_study
from src.utils.logging import get_logger
from src.utils.paths import checkpoint_file, state_path
from src.utils.provenance import build_provenance, write_metrics

STATES = (
    "smw_yoshi_island_1_level.state",
    "smw_map_node_68_135_t29.state",
    "smw_map_round_1_152_104_t27.state",
)
PAIR = ("neural_unconstrained", "neural_pixel_piml")
ALL = ("random", "unconstrained", "piml_cbf", *PAIR)


def scenarios():
    for frames in (500, 1200, 2000):
        yield STATES[0], frames, 0.25, 0, ALL
    for state in STATES:
        for sd in (0, 16, 40):
            for beta in (0.25, 1.0, 8.0):
                if (state, sd, beta) == (STATES[0], 0, 0.25):
                    continue
                # The unfiltered reference at each noise level is shared across betas.
                yield state, 1200, beta, sd, PAIR if beta == 0.25 else PAIR[1:]


def digest(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(record: dict[str, Any]) -> dict[str, Any]:
    rows = record["runs"]
    for arm, runs in rows.items():
        stats = record["arms_summary"][arm]
        stats["max_progress_px"] = max(r["max_progress_px"] for r in runs)
        stats["interventions"] = sum(r["interventions"] for r in runs)
        stats["decisions"] = sum(r["macro_steps"] for r in runs)
        stats["mean_positive_fraction"] = float(
            np.mean([r["positive_violation_fraction"] for r in runs])
        )
        for r in runs:
            r["action_sha256"] = hashlib.sha256(bytes(r.pop("actions_taken"))).hexdigest()
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/visual"))
    args = parser.parse_args()
    launch = build_provenance()
    cases = []
    with TemporaryDirectory() as scratch:
        for state, frames, beta, sd, arms in scenarios():
            estimator = checkpoint_file(
                "pixel_estimator_retrain_level_pair_best.pt"
                if frames == 500
                else "pixel_estimator_full_stage_best.pt"
            )
            record = run_pixel_piml_study(
                state_file=state,
                estimator_ckpt=estimator,
                arms=arms,
                seeds=(42, 43, 44),
                beta=beta,
                noise_sd=sd,
                max_frames=frames,
                output_dir=scratch,
            )
            cases.append(summarize(record))
            get_logger(__name__).info(
                "Finished %d %s noise=%s beta=%s", len(cases), state, sd, beta
            )
    files = [state_path(s) for s in STATES] + [
        checkpoint_file(name)
        for name in (
            "pixel_estimator_retrain_level_pair_best.pt",
            "pixel_estimator_full_stage_best.pt",
            "dagger_policy_best.pt",
        )
    ]
    write_metrics(
        args.output_dir / "visual_robustness_metrics.json",
        dict(cases=cases, sha256={Path(f).name: digest(f) for f in files}),
        seed=42,
        extra_meta={"launch": launch},
        command="python -m src.evaluation.visual_robustness",
    )


if __name__ == "__main__":
    main()

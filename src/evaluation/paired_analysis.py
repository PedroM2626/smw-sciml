"""Analyse a complete paired training grid. Repeated stages are never pooled as seeds."""

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom, binomtest

from src.evaluation.piml_sciml_ablation import stage_tag
from src.utils.provenance import build_provenance, write_metrics


def power(n: int, win: float, loss: float) -> float:
    """Exact two-sided matched test power, summing over random discordant counts."""
    if n <= 0 or min(win, loss) < 0 or win + loss > 1:
        raise ValueError("invalid discordance probabilities")
    q = win + loss
    if not q:
        return 0.0
    total = 0.0
    for m in range(1, n + 1):
        x = np.arange(m + 1)
        rejection = 2 * binom.cdf(np.minimum(x, m - x), m, 0.5) <= 0.05
        total += binom.pmf(m, n, q) * binom.pmf(x, m, win / q)[rejection].sum()
    return float(total)


def paired(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    if left.shape != right.shape or left.ndim != 1 or not left.size:
        raise ValueError("need one observation per matched seed")
    delta = left.astype(int) - right.astype(int)
    wins = int((delta > 0).sum())
    losses = int((delta < 0).sum())
    return dict(
        delta=float(delta.mean()),
        only_full=wins,
        only_other=losses,
        p=float(binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0,
    )


def adjust(rows: list[dict[str, Any]]) -> None:
    """Holm step-down adjustment over the entire supplied family."""
    previous = 0.0
    for i, row in enumerate(sorted(rows, key=lambda item: item["p"])):
        previous = min(1.0, max(previous, (len(rows) - i) * row["p"]))
        row["holm_p"] = previous


def summarize(protocol: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    index = {(r["stage"], r["arm"], r["seed"]): r for r in runs}
    stages = [stage_tag(s) for s in protocol["stages"]]
    arms = protocol["arms"]
    seeds = protocol["seeds"]
    if (
        len(index) != len(runs)
        or set(index) != set(itertools.product(stages, arms, seeds))
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("incomplete or duplicated training grid")
    summary: dict[str, Any] = {}
    comparisons = []
    for stage in stages:
        cells = {}
        outcomes = {}
        for arm in arms:
            rows = [index[stage, arm, i] for i in seeds]
            if any(
                type(r[t]["cleared"]) is not bool or (r[t]["cleared"] and r[t]["died"])
                for r in rows
                for t in ("pre", "final")
            ):
                raise ValueError("inconsistent verdict")
            outcomes[arm] = np.asarray([r["final"]["cleared"] for r in rows])
            k = int(outcomes[arm].sum())
            interval = binomtest(k, len(rows)).proportion_ci(method="wilson")
            cells[arm] = dict(
                n=len(rows),
                pre=sum(r["pre"]["cleared"] for r in rows),
                cleared=k,
                wilson95=list(interval),
                mean_progress=float(np.mean([r["final"]["progress_px"] for r in rows])),
            )
        summary[stage] = cells
        for arm in arms:
            if arm != "full":
                comparisons.append(
                    dict(stage=stage, arm=arm, **paired(outcomes["full"], outcomes[arm]))
                )
    adjust(comparisons)
    return dict(
        stages=summary,
        contrasts=comparisons,
        power_sensitivity=[
            dict(n=n, win=w, loss=loss_rate, power=power(n, w, loss_rate))
            for n in (20, 30, 60, 120)
            for w, loss_rate in ((0.3, 0.1), (0.45, 0.05))
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/paired"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/analysis"))
    args = parser.parse_args()
    launch = build_provenance()
    header = json.loads((args.directory / "protocol.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted(args.directory.glob("t*.json"))]
    stats = summarize(header["protocol"], rows)
    write_metrics(
        args.output_dir / "paired_ppo_metrics.json",
        dict(training_meta=header["_meta"], protocol=header["protocol"], runs=rows, **stats),
        extra_meta={"launch": launch},
        command="python -m src.evaluation.paired_analysis",
    )


if __name__ == "__main__":
    main()

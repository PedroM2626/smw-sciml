"""Fit the missing invariant baseline on the same terrestrial split as the MLP."""

import argparse
from pathlib import Path

import torch

from src.environment.dataset_loader import create_dataloaders, load_and_preprocess_data
from src.models.pinn_invariant import TranslationInvariantPINNDynamics
from src.training.trainer import DynamicsTrainer
from src.utils.provenance import write_metrics


def fit(output: Path, epochs: int = 35) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    data = load_and_preprocess_data(seed=42)
    train, val, _ = create_dataloaders(data, seed=42, batch_size=128)
    trainer = DynamicsTrainer(
        TranslationInvariantPINNDynamics(),
        "pinn_invariant",
        torch.device("cpu"),
        save_dir=str(output / "checkpoints"),
    )
    history = trainer.fit(train, val, epochs=epochs, patience=8, verbose=False)
    write_metrics(
        output / "invariant_fit_metrics.json",
        dict(
            history=history,
            protocol=dict(max_epochs=epochs, batch_size=128, patience=8, device="cpu", threads=1),
        ),
        seed=42,
        command="python -m src.training.train_invariant",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/invariant"))
    fit(parser.parse_args().output_dir)

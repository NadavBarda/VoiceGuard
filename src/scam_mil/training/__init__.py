"""Training, evaluation orchestration, and pooling/LOTO sweep runners."""

from scam_mil.training.trainer import (
    evaluate_checkpoint_full,
    run_sweep,
    set_seed,
    train_mil_model,
)

__all__ = [
    "evaluate_checkpoint_full",
    "run_sweep",
    "set_seed",
    "train_mil_model",
]

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import TrainingConfig, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the CodeAlpha music generation LSTM.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--dataset-limit", type=int, default=50)
    parser.add_argument("--sequence-length", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        epochs=args.epochs,
        dataset_limit=args.dataset_limit,
        sequence_length=args.sequence_length,
    )
    result = train_model(config)
    print("Training complete")
    print(result)


if __name__ == "__main__":
    main()

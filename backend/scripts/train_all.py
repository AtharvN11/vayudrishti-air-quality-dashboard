"""CLI script to train and persist all 12 ML assignment models."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ml_pipeline import engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all 12 VayuDrishti ML assignments")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Training all 12 ML operations in '{args.mode}' mode...")
    engine.train_all(mode=args.mode, force_retrain=args.force)
    lb = engine.get_leaderboard(mode=args.mode)
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.2f}s!")
    print(f"Best Classifier: {lb['best_classification_model']} (F1={lb['best_classification_f1']:.4f}, Acc={lb['best_classification_accuracy']:.4f})")
    print(f"Best Regressor:  {lb['best_regression_model']} (R2={lb['best_regression_r2']:.4f})")


if __name__ == "__main__":
    main()

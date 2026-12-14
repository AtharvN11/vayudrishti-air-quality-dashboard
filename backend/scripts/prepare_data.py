"""CLI script to prepare and cache Sample or Full CPCB Air Quality dataset into SQLite."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.data_loader import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and cache CPCB dataset")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    df, meta = load_dataset(mode=args.mode, force_refresh=args.refresh)
    print(f"Prepared mode={args.mode} | rows={len(df)} | cities={df['City'].nunique()} | stations={df['Station'].nunique()}")
    print(f"Cache: {meta.get('cache_path')}")


if __name__ == "__main__":
    main()

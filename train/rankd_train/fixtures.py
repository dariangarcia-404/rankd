"""Regenerate the tiny artifact set committed for the Rust test suite.

    python -m rankd_train.fixtures --out ../crates/rankd/tests/fixtures/tiny

The models are trained for a few steps on CPU; their quality is irrelevant.
What matters is that the Rust forward passes reproduce PyTorch on them, and
that the whole serving pipeline can be exercised in CI without a training run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import SyntheticConfig, generate_synthetic
from .train import TrainConfig, run

TINY = SyntheticConfig(
    n_users=64, n_items=300, n_topics=4, n_segments=3, sessions_per_user=10, slate_size=10, seed=7
)


def build(out: Path) -> dict:
    torch.manual_seed(0)
    ds, truth = generate_synthetic(TINY)
    cfg = TrainConfig(tt_epochs=3, tt_batch=64, rk_epochs=2, rk_batch=256, device="cpu", seed=0)
    return run(ds, out, cfg, truth, log=lambda *_: None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    build(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

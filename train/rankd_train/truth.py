"""Export the synthetic generator's ground truth, for offline evaluation in Rust.

``truth.safetensors`` holds what the true relevance of any (user, item) pair is
computed from::

    logit(u, i) = affinity * <user_vec[u], item_vec[i]> + item_bias[i]
                  + activity * user_activity[u] + offset
    P(click | examined) = sigmoid(logit)

with the coefficients stored in the file's metadata. ``rankd``'s ``ablation``
binary reads it to score each pipeline stage against true relevance instead of
logged clicks.

Training writes the file next to the other artifacts. For artifacts trained
before that, regenerate it from the same synthetic configuration (the generator
is deterministic); the regenerated features are checked against the artifacts'
so a wrong configuration cannot go unnoticed::

    python -m rankd_train.truth --artifacts ../artifacts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from .data import (
    RELEVANCE_ACTIVITY,
    RELEVANCE_AFFINITY,
    RELEVANCE_OFFSET,
    Dataset,
    SyntheticConfig,
    generate_synthetic,
)

FILE = "truth.safetensors"


def export_truth(out: Path, truth: dict[str, np.ndarray]) -> Path:
    """Write the ground-truth factors to ``out / truth.safetensors``."""
    tensors = {
        name: np.ascontiguousarray(truth[name], dtype=np.float32)
        for name in ("user_vec", "item_vec", "item_bias", "user_activity")
    }
    meta = {
        "affinity": repr(RELEVANCE_AFFINITY),
        "activity": repr(RELEVANCE_ACTIVITY),
        "offset": repr(RELEVANCE_OFFSET),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / FILE
    save_file(tensors, str(path), metadata=meta)
    return path


def check_matches_artifacts(ds: Dataset, artifacts: Path) -> None:
    """Raise if the regenerated dataset is not the one the artifacts were trained on."""
    feats = load_file(str(artifacts / "features.safetensors"))
    for name, mine in (
        ("item_category", ds.item_category),
        ("user_segment", ds.user_segment),
        ("item_age", ds.item_age),
    ):
        theirs = feats[name]
        if theirs.shape != mine.shape or not np.array_equal(theirs.astype(mine.dtype), mine):
            raise SystemExit(f"regenerated {name} differs from {artifacts}: wrong --seed/--users/--items?")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--users", type=int)
    ap.add_argument("--items", type=int)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    syn = SyntheticConfig.small(args.seed) if args.small else SyntheticConfig(seed=args.seed)
    if args.users:
        syn.n_users = args.users
    if args.items:
        syn.n_items = args.items
    ds, truth = generate_synthetic(syn)
    check_matches_artifacts(ds, args.artifacts)
    print(f"wrote {export_truth(args.artifacts, truth)}")


if __name__ == "__main__":
    main()

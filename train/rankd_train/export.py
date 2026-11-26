"""Export trained models to the safetensors + JSON layout read by the Rust server.

Layout of an artifacts directory::

    manifest.json              shapes, feature order, file names, training metrics
    item_embeddings.safetensors  item_embeddings f32[n_items, dim] (L2-normalised)
    user_tower.safetensors     user tower weights (PyTorch state_dict names)
    ranker.safetensors         DLRM weights + dense standardisation buffers
    features.safetensors       per-user and per-item feature tables
    parity.safetensors         random inputs and PyTorch outputs for parity tests

Integer tensors are written as int32; floats as float32, little-endian, C order.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

from .data import DENSE_FEATURES, Dataset
from .models import DLRM, TwoTower

FORMAT_VERSION = 1


def _f32(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to("cpu", torch.float32).numpy())


def _state(module: torch.nn.Module) -> dict[str, np.ndarray]:
    return {k: _f32(v) for k, v in module.state_dict().items()}


@torch.no_grad()
def item_embeddings(model: TwoTower, ds: Dataset, batch: int = 65_536) -> np.ndarray:
    dev = next(model.parameters()).device
    out = []
    cats = torch.from_numpy(ds.item_category)
    content = torch.from_numpy(ds.item_content)
    for start in range(0, ds.n_items, batch):
        ids = torch.arange(start, min(start + batch, ds.n_items))
        out.append(model.item(ids.to(dev), cats[ids].to(dev), content[ids].to(dev)).cpu())
    return torch.cat(out).numpy().astype(np.float32)


@torch.no_grad()
def user_embeddings(model: TwoTower, ds: Dataset, batch: int = 65_536) -> np.ndarray:
    dev = next(model.parameters()).device
    out = []
    segs = torch.from_numpy(ds.user_segment)
    for start in range(0, ds.n_users, batch):
        ids = torch.arange(start, min(start + batch, ds.n_users))
        out.append(model.user(ids.to(dev), segs[ids].to(dev)).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def ranker_layer_dims(ranker: DLRM) -> dict[str, list[int]]:
    bottom = [ranker.bottom[0].in_features] + [lin.out_features for lin in ranker.bottom]
    top = [ranker.top[0].in_features] + [lin.out_features for lin in ranker.top]
    return {"bottom": bottom, "top": top}


@torch.no_grad()
def parity_fixture(
    two_tower: TwoTower, ranker: DLRM, ds: Dataset, n: int = 512, seed: int = 1234
) -> dict[str, np.ndarray]:
    """Random inputs and float32 CPU outputs for the Rust parity tests.

    Dense inputs are drawn around the training distribution, with a few rows
    pushed far out to exercise large activations.
    """
    tt = two_tower.to("cpu").float().eval()
    rk = ranker.to("cpu").float().eval()
    g = torch.Generator().manual_seed(seed)
    user = torch.randint(0, ds.n_users, (n,), generator=g)
    item = torch.randint(0, ds.n_items, (n,), generator=g)
    seg = torch.from_numpy(ds.user_segment)[user]
    cat = torch.from_numpy(ds.item_category)[item]
    dense = rk.dense_mean + rk.dense_std * torch.randn(n, len(DENSE_FEATURES), generator=g)
    dense[: n // 16] *= 8.0
    logits = rk(dense, user, item, seg, cat)
    u_emb = tt.user(user, seg)
    return {
        "user_id": user.numpy().astype(np.int32),
        "item_id": item.numpy().astype(np.int32),
        "user_segment": seg.numpy().astype(np.int32),
        "item_category": cat.numpy().astype(np.int32),
        "dense": _f32(dense),
        "ranker_logits": _f32(logits),
        "user_embeddings": _f32(u_emb),
    }


def export_artifacts(
    out_dir: Path,
    ds: Dataset,
    two_tower: TwoTower,
    ranker: DLRM,
    metrics: dict | None = None,
    item_emb: np.ndarray | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    two_tower = two_tower.to("cpu").float().eval()
    ranker = ranker.to("cpu").float().eval()
    if item_emb is None:
        item_emb = item_embeddings(two_tower, ds)

    save_file({"item_embeddings": np.ascontiguousarray(item_emb)}, out_dir / "item_embeddings.safetensors")
    user_state = {k[len("user.") :]: v for k, v in _state(two_tower).items() if k.startswith("user.")}
    save_file(user_state, out_dir / "user_tower.safetensors")
    save_file(_state(ranker), out_dir / "ranker.safetensors")
    save_file(
        {
            "user_segment": ds.user_segment.astype(np.int32),
            "user_log_activity": ds.user_log_activity.astype(np.float32),
            "item_category": ds.item_category.astype(np.int32),
            "item_log_popularity": ds.item_log_popularity.astype(np.float32),
            "item_age": ds.item_age.astype(np.float32),
        },
        out_dir / "features.safetensors",
    )
    save_file(parity_fixture(two_tower, ranker, ds), out_dir / "parity.safetensors")

    manifest = {
        "format_version": FORMAT_VERSION,
        "n_users": ds.n_users,
        "n_items": ds.n_items,
        "n_segments": ds.n_segments,
        "n_categories": ds.n_categories,
        "dense_features": list(DENSE_FEATURES),
        "item_embeddings": {"file": "item_embeddings.safetensors", "dim": int(item_emb.shape[1])},
        "user_tower": {
            "file": "user_tower.safetensors",
            "id_dim": two_tower.user.id_emb.embedding_dim,
            "cat_dim": two_tower.user.cat_emb.embedding_dim,
            "hidden": two_tower.user.fc1.out_features,
            "dim": two_tower.user.fc2.out_features,
            "temperature": two_tower.temperature,
        },
        "ranker": {"file": "ranker.safetensors", "emb_dim": ranker.emb_dim, **ranker_layer_dims(ranker)},
        "features": {"file": "features.safetensors"},
        "parity": {"file": "parity.safetensors"},
        "dataset": {k: v for k, v in ds.meta.items() if k != "config"} | {"n_impressions": ds.n_impressions},
        "metrics": metrics or {},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out_dir

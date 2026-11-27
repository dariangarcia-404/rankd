"""Train the two-tower retriever and the DLRM ranker, evaluate, and export.

python -m rankd_train.train --out artifacts             # synthetic, default size
python -m rankd_train.train --out /tmp/a --small        # tiny, for smoke tests
python -m rankd_train.train --movielens data/ml-1m --out artifacts-ml
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import DENSE_FEATURES, Dataset, SyntheticConfig, generate_synthetic, true_relevance
from .export import export_artifacts, item_embeddings, user_embeddings
from .models import DLRM, TwoTower
from .truth import export_truth


@dataclass
class TrainConfig:
    # Chosen on the default synthetic dataset: id embeddings start to memorise
    # the training clicks after ~2 epochs, and held-out metrics degrade.
    tt_epochs: int = 2
    tt_batch: int = 4096
    tt_lr: float = 3e-3
    tt_center_weight: float = 1.0
    tt_item_bias: bool = True
    rk_epochs: int = 2
    rk_batch: int = 8192
    rk_lr: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 0
    device: str = "auto"


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic, with average ranks for ties."""
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    # Average ranks over runs of equal scores.
    boundaries = np.flatnonzero(np.diff(sorted_scores)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(scores)]])
    avg = (starts + ends + 1) / 2.0
    ranks[order] = np.repeat(avg, ends - starts)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def train_two_tower(ds: Dataset, cfg: TrainConfig, dev: torch.device, log=print) -> TwoTower:
    torch.manual_seed(cfg.seed)
    users, items = ds.clicks(test=False)
    model = TwoTower(
        ds.n_users,
        ds.n_items,
        ds.n_segments,
        ds.n_categories,
        content_dim=ds.item_content.shape[1],
        center_weight=cfg.tt_center_weight,
        item_bias=cfg.tt_item_bias,
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.tt_lr, weight_decay=cfg.weight_decay)

    freq = np.bincount(items, minlength=ds.n_items).astype(np.float64) + 1.0
    log_q = torch.from_numpy(np.log(freq / freq.sum()).astype(np.float32)).to(dev)
    seg = torch.from_numpy(ds.user_segment).to(dev)
    cat = torch.from_numpy(ds.item_category).to(dev)
    content = torch.from_numpy(ds.item_content).to(dev)
    u_all = torch.from_numpy(users).to(dev)
    i_all = torch.from_numpy(items).to(dev)
    g = torch.Generator().manual_seed(cfg.seed)

    for epoch in range(cfg.tt_epochs):
        perm = torch.randperm(len(users), generator=g).to(dev)
        total, steps = 0.0, 0
        for start in range(0, len(users) - cfg.tt_batch + 1, cfg.tt_batch):
            idx = perm[start : start + cfg.tt_batch]
            u, i = u_all[idx], i_all[idx]
            loss = model.loss(u, seg[u], i, cat[i], content[i], log_q[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
        log(f"two-tower epoch {epoch + 1}/{cfg.tt_epochs}  loss {total / max(steps, 1):.4f}")
    return model.eval()


def retrieval_recall(
    ds: Dataset,
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    ks: tuple[int, ...] = (10, 100),
    max_queries: int = 20_000,
    seed: int = 0,
) -> dict[str, float]:
    """Recall@k of held-out clicks under exact top-k retrieval, plus a popularity baseline."""
    users, items = ds.clicks(test=True)
    if len(users) == 0:
        return {}
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(users), size=min(max_queries, len(users)), replace=False)
    users, items = users[sel], items[sel]
    kmax = max(ks)
    item_t = torch.from_numpy(item_emb)
    hits = {k: 0 for k in ks}
    for start in range(0, len(users), 2048):
        u = torch.from_numpy(user_emb[users[start : start + 2048]])
        top = torch.topk(u @ item_t.T, kmax, dim=1).indices.numpy()
        target = items[start : start + 2048, None]
        for k in ks:
            hits[k] += int((top[:, :k] == target).any(axis=1).sum())
    pop_rank = np.argsort(-ds.item_log_popularity, kind="stable")
    out = {}
    for k in ks:
        out[f"recall@{k}"] = hits[k] / len(users)
        out[f"popularity_recall@{k}"] = float(np.isin(items, pop_rank[:k]).mean())
    out["queries"] = len(users)
    return out


def relevance_recall(
    ds: Dataset,
    truth: dict[str, np.ndarray],
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    k: int = 100,
    n_users: int = 2_000,
    seed: int = 0,
) -> dict[str, float]:
    """Overlap between the model's top-k and the ground-truth top-k by true relevance.

    Only available for synthetic data. Unlike recall on logged clicks, this is
    not confounded by what the logging policy chose to show.
    """
    rng = np.random.default_rng(seed)
    users = rng.choice(ds.n_users, size=min(n_users, ds.n_users), replace=False)
    k = min(k, ds.n_items - 1)
    gt = np.argpartition(-true_relevance(truth, users), k, axis=1)[:, :k]
    model_top = np.argpartition(-(user_emb[users] @ item_emb.T), k, axis=1)[:, :k]
    pop_top = np.argsort(-ds.item_log_popularity, kind="stable")[:k]

    def overlap(a: np.ndarray, b: np.ndarray) -> float:
        return len(np.intersect1d(a, b, assume_unique=True)) / k

    return {
        f"relevance_recall@{k}": float(np.mean([overlap(m, g) for m, g in zip(model_top, gt, strict=True)])),
        f"popularity_relevance_recall@{k}": float(np.mean([overlap(pop_top, g) for g in gt])),
        "users": len(users),
    }


def dense_features(ds: Dataset, retrieval_score: np.ndarray, rows: np.ndarray) -> np.ndarray:
    u, i = ds.imp_user[rows], ds.imp_item[rows]
    cols = {
        "user_log_activity": ds.user_log_activity[u],
        "item_log_popularity": ds.item_log_popularity[i],
        "item_age": ds.item_age[i],
        "retrieval_score": retrieval_score[rows],
        "position": ds.imp_position[rows].astype(np.float32),
    }
    return np.stack([cols[name] for name in DENSE_FEATURES], axis=1).astype(np.float32)


def train_ranker(
    ds: Dataset, retrieval_score: np.ndarray, cfg: TrainConfig, dev: torch.device, log=print
) -> DLRM:
    torch.manual_seed(cfg.seed)
    train_rows = np.flatnonzero(~ds.imp_is_test)
    dense = dense_features(ds, retrieval_score, train_rows)
    model = DLRM(ds.n_users, ds.n_items, ds.n_segments, ds.n_categories, n_dense=len(DENSE_FEATURES))
    model.dense_mean.copy_(torch.from_numpy(dense.mean(axis=0)))
    model.dense_std.copy_(torch.from_numpy(dense.std(axis=0).clip(min=1e-6)))
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.rk_lr, weight_decay=cfg.weight_decay)

    t = {
        "dense": torch.from_numpy(dense).to(dev),
        "user": torch.from_numpy(ds.imp_user[train_rows]).to(dev),
        "item": torch.from_numpy(ds.imp_item[train_rows]).to(dev),
        "click": torch.from_numpy(ds.imp_click[train_rows]).to(dev),
    }
    seg = torch.from_numpy(ds.user_segment).to(dev)
    cat = torch.from_numpy(ds.item_category).to(dev)
    g = torch.Generator().manual_seed(cfg.seed + 1)
    n = len(train_rows)
    for epoch in range(cfg.rk_epochs):
        perm = torch.randperm(n, generator=g).to(dev)
        total, steps = 0.0, 0
        for start in range(0, n, cfg.rk_batch):
            idx = perm[start : start + cfg.rk_batch]
            u, i = t["user"][idx], t["item"][idx]
            logit = model(t["dense"][idx], u, i, seg[u], cat[i])
            loss = F.binary_cross_entropy_with_logits(logit, t["click"][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
        log(f"ranker epoch {epoch + 1}/{cfg.rk_epochs}  bce {total / max(steps, 1):.4f}")
    return model.eval()


@torch.no_grad()
def evaluate_ranker(ds: Dataset, model: DLRM, retrieval_score: np.ndarray) -> dict[str, float]:
    dev = next(model.parameters()).device
    rows = np.flatnonzero(ds.imp_is_test)
    dense = dense_features(ds, retrieval_score, rows)
    u = torch.from_numpy(ds.imp_user[rows])
    i = torch.from_numpy(ds.imp_item[rows])
    seg = torch.from_numpy(ds.user_segment)[u]
    cat = torch.from_numpy(ds.item_category)[i]
    scores = []
    for s in range(0, len(rows), 65_536):
        sl = slice(s, s + 65_536)
        scores.append(
            model(
                torch.from_numpy(dense[sl]).to(dev),
                u[sl].to(dev),
                i[sl].to(dev),
                seg[sl].to(dev),
                cat[sl].to(dev),
            ).cpu()
        )
    logits = torch.cat(scores).numpy()
    clicks = ds.imp_click[rows]
    p = 1.0 / (1.0 + np.exp(-logits))
    return {
        "auc": auc(clicks, logits),
        "auc_retrieval_score_only": auc(clicks, retrieval_score[rows]),
        "auc_popularity_only": auc(clicks, ds.item_log_popularity[ds.imp_item[rows]]),
        "logloss": float(-np.mean(clicks * np.log(p + 1e-7) + (1 - clicks) * np.log(1 - p + 1e-7))),
        "test_impressions": len(rows),
        "test_ctr": float(clicks.mean()),
    }


def run(ds: Dataset, out: Path, cfg: TrainConfig, truth: dict | None = None, log=print) -> dict:
    dev = pick_device(cfg.device)
    log(f"device {dev}; {ds.n_users} users, {ds.n_items} items, {ds.n_impressions} impressions")
    t0 = time.perf_counter()
    tt = train_two_tower(ds, cfg, dev, log)
    tt_time = time.perf_counter() - t0
    tt.to("cpu")
    item_emb = item_embeddings(tt, ds)
    user_emb = user_embeddings(tt, ds)
    retrieval = retrieval_recall(ds, user_emb, item_emb)
    if truth is not None:
        retrieval |= relevance_recall(ds, truth, user_emb, item_emb)
    log(f"retrieval {json.dumps(retrieval)}")

    score = np.einsum("ij,ij->i", user_emb[ds.imp_user], item_emb[ds.imp_item]).astype(np.float32)
    t0 = time.perf_counter()
    rk = train_ranker(ds, score, cfg, dev, log)
    rk_time = time.perf_counter() - t0
    ranking = evaluate_ranker(ds, rk, score)
    if truth is not None:
        test = ds.imp_is_test
        ranking["auc_oracle"] = auc(ds.imp_click[test], truth["imp_p_click"][test])
    log(f"ranking {json.dumps(ranking)}")

    metrics = {
        "retrieval": retrieval,
        "ranking": ranking,
        "train_seconds": {"two_tower": round(tt_time, 1), "ranker": round(rk_time, 1)},
        "device": str(dev),
    }
    export_artifacts(out, ds, tt, rk, metrics, item_emb=item_emb)
    if truth is not None:
        export_truth(out, truth)
    log(f"wrote {out}")
    return metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--small", action="store_true", help="tiny synthetic dataset (seconds)")
    ap.add_argument("--movielens", type=Path, help="directory with MovieLens ratings files")
    ap.add_argument("--users", type=int, help="override number of synthetic users")
    ap.add_argument("--items", type=int, help="override number of synthetic items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tt-epochs", type=int)
    ap.add_argument("--rk-epochs", type=int)
    ap.add_argument("--center-weight", type=float, help="two-tower item-mean penalty (0 disables)")
    ap.add_argument("--no-item-bias", action="store_true", help="two-tower without per-item bias")
    args = ap.parse_args(argv)

    cfg = TrainConfig(seed=args.seed, device=args.device)
    if args.small:
        cfg.tt_batch, cfg.rk_batch, cfg.tt_epochs, cfg.rk_epochs = 256, 1024, 8, 4
    if args.tt_epochs is not None:
        cfg.tt_epochs = args.tt_epochs
    if args.rk_epochs is not None:
        cfg.rk_epochs = args.rk_epochs
    if args.center_weight is not None:
        cfg.tt_center_weight = args.center_weight
    if args.no_item_bias:
        cfg.tt_item_bias = False

    truth = None
    if args.movielens:
        from .movielens import load_movielens

        ds = load_movielens(args.movielens)
    else:
        syn = SyntheticConfig.small(args.seed) if args.small else SyntheticConfig(seed=args.seed)
        if args.users:
            syn.n_users = args.users
        if args.items:
            syn.n_items = args.items
        ds, truth = generate_synthetic(syn)
    run(ds, args.out, cfg, truth)


if __name__ == "__main__":
    main()

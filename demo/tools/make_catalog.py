"""Pack trained artifacts into the compact catalogue the browser demo loads.

    python demo/tools/make_catalog.py --artifacts artifacts-demo --out demo/data/catalog.safetensors

The output is one safetensors file (so the wasm side parses it with the same
crate the server uses) holding:

* item retrieval embeddings as int8 with one scale per dimension;
* a 2-D t-SNE layout of those embeddings, as u16, for drawing only;
* item features (category, log popularity, age);
* the ranker's tensors, with its item-id table as int8 with one scale per row;
* per topic, the mean user-tower output of the users most drawn to it;
* the user tower and ranker rows of a few sample users, plus one "visitor"
  row (the mean of all users) for queries built from picked interests;
* JSON metadata: a manifest in the server's format and the demo's labels.

Requires numpy, safetensors and scikit-learn (for t-SNE).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

# Labels for the generator's 24 latent topics. The data is synthetic: these
# names are decoration, chosen so the demo reads like a media catalogue.
TOPIC_NAMES = [
    "Synthwave", "Jazz", "Sci-fi", "Cooking", "Hiking", "Chess",
    "Indie games", "Photography", "Astronomy", "Gardening", "Football", "Anime",
    "Woodworking", "Poetry", "Cycling", "Coffee", "Vinyl", "Travel",
    "Baking", "Climbing", "Film noir", "Robotics", "Yoga", "Board games",
]  # fmt: skip


USERS_PER_TOPIC = 200


def quantise_columns(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8, one scale per column."""
    scale = np.abs(x).max(axis=0) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def quantise_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8, one scale per row."""
    scale = np.abs(x).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(x / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def layout(emb: np.ndarray, seed: int) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    reduced = PCA(n_components=32, random_state=seed).fit_transform(emb)
    xy = TSNE(
        n_components=2, perplexity=40, init="pca", learning_rate="auto", random_state=seed, n_jobs=-1
    ).fit_transform(reduced)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    unit = (xy - lo) / (hi - lo)
    return np.rint(unit * 65535).astype(np.uint16)


def pick_users(feat: dict, user_vec: np.ndarray, centroids: np.ndarray, n: int) -> list[int]:
    """Active users whose strongest topics differ, so the samples look different."""
    activity = feat["user_log_activity"]
    topic = (user_vec @ centroids.T).argmax(axis=1)
    order = np.argsort(-activity)
    picked: list[int] = []
    used: set[int] = set()
    for u in order:
        if int(topic[u]) not in used:
            picked.append(int(u))
            used.add(int(topic[u]))
        if len(picked) == n:
            break
    return picked


def user_tower_np(ut: dict, ids: np.ndarray, segments: np.ndarray) -> np.ndarray:
    x = np.concatenate([ut["id_emb.weight"][ids], ut["cat_emb.weight"][segments]], axis=1)
    h = np.maximum(x @ ut["fc1.weight"].T + ut["fc1.bias"], 0)
    y = h @ ut["fc2.weight"].T + ut["fc2.bias"]
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--users", type=int, default=8, help="sample users to include")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    a = args.artifacts
    manifest = json.loads((a / "manifest.json").read_text())
    emb = load_file(a / "item_embeddings.safetensors")["item_embeddings"]
    rk = load_file(a / "ranker.safetensors")
    ut = load_file(a / "user_tower.safetensors")
    feat = load_file(a / "features.safetensors")
    n_items, dim = emb.shape
    n_topics = manifest["n_categories"]
    assert n_topics == len(TOPIC_NAMES), "topic labels assume the default 24-topic generator"

    category = feat["item_category"]
    centroids = np.stack([emb[category == t].mean(axis=0) for t in range(n_topics)])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    all_users = np.arange(manifest["n_users"])
    user_vec = user_tower_np(ut, all_users, feat["user_segment"])
    # Per topic, the mean user-tower output of the users most drawn to it:
    # the demo builds queries from picked topics in the user tower's space,
    # so the ranker sees retrieval scores like those of real users.
    affinity = user_vec @ centroids.T
    user_centroids = np.stack(
        [user_vec[np.argsort(-affinity[:, t])[:USERS_PER_TOPIC]].mean(axis=0) for t in range(n_topics)]
    )
    user_centroids /= np.linalg.norm(user_centroids, axis=1, keepdims=True)
    sample = pick_users(feat, user_vec, centroids, args.users)

    # Row 0 is the visitor: the mean user (its ranker row, the mean segment's
    # most common value, the median activity). Rows 1.. are sample users.
    rows = np.array([0, *sample])
    segment = feat["user_segment"][rows].astype(np.int32)
    segment[0] = np.bincount(feat["user_segment"]).argmax()
    activity = feat["user_log_activity"][rows].astype(np.float32)
    activity[0] = float(np.median(feat["user_log_activity"]))
    ranker_user = rk["user_id.weight"][rows].copy()
    ranker_user[0] = rk["user_id.weight"].mean(axis=0)
    tower_id = ut["id_emb.weight"][rows].copy()
    tower_id[0] = ut["id_emb.weight"].mean(axis=0)

    print(f"t-SNE layout of {n_items} items ...", flush=True)
    xy = layout(emb, args.seed)
    emb_q, emb_scale = quantise_columns(emb)
    item_q, item_scale = quantise_rows(rk["item_id.weight"])

    tensors: dict[str, np.ndarray] = {
        "items.embedding_q": emb_q,
        "items.embedding_scale": emb_scale,
        "items.xy": xy,
        "items.category": category.astype(np.uint8),
        "items.log_popularity": feat["item_log_popularity"].astype(np.float32),
        "items.age": feat["item_age"].astype(np.float32),
        "topics.user_centroid": user_centroids.astype(np.float32),
        "users.segment": segment,
        "users.log_activity": activity,
        "ranker.item_id.weight_q": item_q,
        "ranker.item_id.scale": item_scale,
        "ranker.user_id.weight": ranker_user.astype(np.float32),
        "user_tower.id_emb.weight": tower_id.astype(np.float32),
    }
    for k, v in rk.items():
        if k not in ("item_id.weight", "user_id.weight"):
            tensors[f"ranker.{k}"] = v
    for k, v in ut.items():
        if k != "id_emb.weight":
            tensors[f"user_tower.{k}"] = v

    small = dict(manifest)
    small["n_users"] = len(rows)
    small.pop("metrics", None)
    demo = {
        "topics": TOPIC_NAMES,
        "users": [
            {
                "row": i + 1,
                "trained_id": int(u),
                "top_topics": [int(t) for t in np.argsort(-(user_vec[u] @ centroids.T))[:3]],
            }
            for i, u in enumerate(sample)
        ],
        "source": manifest.get("dataset", {}),
        "metrics": manifest.get("metrics", {}),
        "layout": "t-SNE (perplexity 40) of the 64-d item embeddings after PCA to 32-d",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.out, metadata={"manifest": json.dumps(small), "demo": json.dumps(demo)})
    print(f"wrote {args.out}: {args.out.stat().st_size / 1e6:.2f} MB, {n_items} items, {len(rows)} users")


if __name__ == "__main__":
    main()

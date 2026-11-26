"""Optional loader for MovieLens rating files that you download yourself.

Nothing here downloads data. Supported layouts:

* ML-1M style:  ``ratings.dat`` (``UserID::MovieID::Rating::Timestamp``),
  optional ``movies.dat`` and ``users.dat``.
* ML-latest / ML-25M / ML-32M style: ``ratings.csv`` with a header
  ``userId,movieId,rating,timestamp`` and optional ``movies.csv``.

Ratings become impressions; a rating >= 4 counts as a click. MovieLens has no
slate positions, so every impression gets position 0 and the ranker cannot
learn a position effect from this data. The last 20% of each user's ratings
(by timestamp) form the test split.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .data import Dataset

CLICK_THRESHOLD = 4.0
TEST_FRACTION = 0.2
# ML-1M age buckets; used as the user segment when users.dat is present.
ML1M_AGE_BUCKETS = (1, 18, 25, 35, 45, 50, 56)


def _read_ratings(root: Path) -> np.ndarray:
    """Return float64 array [n, 4]: user, movie, rating, timestamp."""
    dat, csv_path = root / "ratings.dat", root / "ratings.csv"
    if dat.exists():
        text = dat.read_text(encoding="latin-1").replace("::", ",")
    elif csv_path.exists():
        text = csv_path.read_text(encoding="utf-8")
        text = text.split("\n", 1)[1] if text.startswith("userId") else text
    else:
        raise FileNotFoundError(f"no ratings.dat or ratings.csv in {root}")
    values = np.fromstring(text.replace("\n", ","), sep=",")
    if values.size % 4 != 0:
        raise ValueError(f"malformed ratings file in {root}")
    return values.reshape(-1, 4)


def _read_genres(root: Path) -> dict[int, list[str]]:
    """Map movie id -> listed genres, in file order."""
    out: dict[int, list[str]] = {}
    if (root / "movies.dat").exists():
        for line in (root / "movies.dat").read_text(encoding="latin-1").splitlines():
            parts = line.split("::")
            if len(parts) == 3:
                out[int(parts[0])] = parts[2].split("|")
    elif (root / "movies.csv").exists():
        with open(root / "movies.csv", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                out[int(row["movieId"])] = row["genres"].split("|")
    return out


def _read_age_segments(root: Path) -> dict[int, int]:
    out: dict[int, int] = {}
    if (root / "users.dat").exists():
        for line in (root / "users.dat").read_text(encoding="latin-1").splitlines():
            parts = line.split("::")
            if len(parts) >= 3 and int(parts[2]) in ML1M_AGE_BUCKETS:
                out[int(parts[0])] = ML1M_AGE_BUCKETS.index(int(parts[2]))
    return out


def load_movielens(root: str | Path) -> Dataset:
    root = Path(root)
    r = _read_ratings(root)
    raw_user = r[:, 0].astype(np.int64)
    raw_item = r[:, 1].astype(np.int64)
    rating = r[:, 2]
    ts = r[:, 3]

    user_ids, user = np.unique(raw_user, return_inverse=True)
    item_ids, item = np.unique(raw_item, return_inverse=True)
    n_users, n_items = len(user_ids), len(item_ids)

    # Temporal split per user: sort by (user, timestamp), mark the last 20% as test.
    order = np.lexsort((ts, user))
    user, item, rating, ts = user[order], item[order], rating[order], ts[order]
    counts = np.bincount(user, minlength=n_users)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rank_in_user = np.arange(len(user)) - starts[user]
    n_test = np.floor(counts * TEST_FRACTION).astype(np.int64)
    is_test = rank_in_user >= (counts - n_test)[user]

    genres = _read_genres(root)
    names = sorted({g[0] for g in genres.values()}) or ["unknown"]
    index = {g: k for k, g in enumerate(names)}
    item_category = np.array([index.get(genres.get(int(m), names)[0], 0) for m in item_ids], dtype=np.int64)
    # Content vector: multi-hot over all listed genres.
    all_genres = sorted({g for gs in genres.values() for g in gs}) or ["unknown"]
    gindex = {g: k for k, g in enumerate(all_genres)}
    item_content = np.zeros((n_items, len(all_genres)), dtype=np.float32)
    for row, m in enumerate(item_ids):
        for g in genres.get(int(m), []):
            item_content[row, gindex[g]] = 1.0

    ages = _read_age_segments(root)
    if ages:
        user_segment = np.array([ages.get(int(u), 0) for u in user_ids], dtype=np.int64)
        n_segments = len(ML1M_AGE_BUCKETS)
    else:
        user_segment = np.zeros(n_users, dtype=np.int64)
        n_segments = 1

    train = ~is_test
    item_log_pop = np.log1p(np.bincount(item[train], minlength=n_items)).astype(np.float32)
    user_log_act = np.log1p(np.bincount(user[train], minlength=n_users)).astype(np.float32)
    first_seen = np.full(n_items, np.inf)
    np.minimum.at(first_seen, item, ts)
    span = max(ts.max() - ts.min(), 1.0)
    item_age = ((ts.max() - first_seen) / span).astype(np.float32)

    ds = Dataset(
        n_users=n_users,
        n_items=n_items,
        n_segments=n_segments,
        n_categories=len(names),
        user_segment=user_segment,
        user_log_activity=user_log_act,
        item_category=item_category,
        item_log_popularity=item_log_pop,
        item_age=item_age,
        item_content=item_content,
        imp_user=user.astype(np.int64),
        imp_item=item.astype(np.int64),
        imp_position=np.zeros(len(user), dtype=np.int64),
        imp_click=(rating >= CLICK_THRESHOLD).astype(np.float32),
        imp_is_test=is_test,
        meta={"source": f"movielens:{root.name}", "genres": names},
    )
    ds.validate()
    return ds

"""Interaction datasets: a synthetic generator with known latent structure.

The generator is designed so that both models have real signal to learn and so
that the usual pitfalls of logged recommendation data are present:

* users and items live in a shared latent space organised around topics;
* item exposure follows a heavy-tailed popularity distribution;
* the logging policy is partly popularity-driven, partly personalised;
* clicks are subject to position bias (examination probability decays with
  slot), so a ranker trained naively on clicks confounds relevance and slot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Coefficients of the ground-truth relevance logit (see generate_synthetic).
RELEVANCE_AFFINITY = 6.0
RELEVANCE_POPULARITY = 0.5
RELEVANCE_AGE = 0.8
RELEVANCE_ACTIVITY = 0.6
RELEVANCE_OFFSET = -2.5

DENSE_FEATURES = (
    "user_log_activity",
    "item_log_popularity",
    "item_age",
    "retrieval_score",
    "position",
)


@dataclass
class Dataset:
    """Feature tables plus a log of impressions (one row per shown item)."""

    n_users: int
    n_items: int
    n_segments: int
    n_categories: int
    user_segment: np.ndarray  # int64 [n_users]
    user_log_activity: np.ndarray  # float32 [n_users]
    item_category: np.ndarray  # int64 [n_items]
    item_log_popularity: np.ndarray  # float32 [n_items]
    item_age: np.ndarray  # float32 [n_items], in [0, 1]
    item_content: np.ndarray  # float32 [n_items, content_dim], e.g. a text/image embedding
    imp_user: np.ndarray  # int64 [n_imp]
    imp_item: np.ndarray  # int64 [n_imp]
    imp_position: np.ndarray  # int64 [n_imp], 0 = top slot
    imp_click: np.ndarray  # float32 [n_imp]
    imp_is_test: np.ndarray  # bool [n_imp]
    meta: dict = field(default_factory=dict)

    @property
    def n_impressions(self) -> int:
        return int(self.imp_user.shape[0])

    def clicks(self, test: bool) -> tuple[np.ndarray, np.ndarray]:
        """(user, item) pairs of clicked impressions in the train or test split."""
        mask = (self.imp_click > 0) & (self.imp_is_test == test)
        return self.imp_user[mask], self.imp_item[mask]

    def validate(self) -> None:
        n = self.n_impressions
        for name in ("imp_item", "imp_position", "imp_click", "imp_is_test"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected ({n},)")
        if self.imp_user.min() < 0 or self.imp_user.max() >= self.n_users:
            raise ValueError("user id out of range")
        if self.imp_item.min() < 0 or self.imp_item.max() >= self.n_items:
            raise ValueError("item id out of range")
        if self.user_segment.max() >= self.n_segments:
            raise ValueError("segment id out of range")
        if self.item_category.max() >= self.n_categories:
            raise ValueError("category id out of range")
        if self.item_content.shape[0] != self.n_items:
            raise ValueError("item_content must have one row per item")


@dataclass
class SyntheticConfig:
    n_users: int = 50_000
    n_items: int = 100_000
    n_topics: int = 24
    n_segments: int = 8
    latent_dim: int = 32
    sessions_per_user: int = 20
    slate_size: int = 10
    personalised_fraction: float = 0.6
    item_noise: float = 0.7
    user_noise: float = 0.5
    popularity_sigma: float = 1.4
    position_decay: float = 0.8
    content_dim: int = 16
    content_noise: float = 1.0
    seed: int = 0

    @classmethod
    def small(cls, seed: int = 0) -> SyntheticConfig:
        """A tiny configuration for tests and CI."""
        return cls(n_users=400, n_items=1_000, n_topics=6, sessions_per_user=6, seed=seed)


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def _sample_rows(rng: np.random.Generator, probs: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Draw one categorical sample per entry of `rows` from `probs[rows]`."""
    cdf = np.cumsum(probs[rows], axis=1)
    u = rng.random(len(rows))[:, None] * cdf[:, -1:]
    return np.minimum((u > cdf).sum(axis=1), probs.shape[1] - 1)


def generate_synthetic(cfg: SyntheticConfig) -> tuple[Dataset, dict[str, np.ndarray]]:
    """Generate a dataset and return it with the ground-truth latent factors."""
    rng = np.random.default_rng(cfg.seed)
    t, d = cfg.n_topics, cfg.latent_dim

    centroids = _normalize(rng.standard_normal((t, d)))
    topic_share = rng.dirichlet(np.full(t, 2.0))

    # Items: one primary topic each, latent vector near its topic centroid.
    item_topic = rng.choice(t, size=cfg.n_items, p=topic_share)
    item_vec = _normalize(
        centroids[item_topic] + cfg.item_noise * rng.standard_normal((cfg.n_items, d)) / np.sqrt(d)
    )
    log_pop = rng.normal(0.0, cfg.popularity_sigma, size=cfg.n_items)
    item_age = rng.random(cfg.n_items)
    # A content embedding (think: a pretrained text or image encoder): a fixed
    # random projection of the true item vector plus noise. Informative, but
    # far from an oracle.
    projection = rng.standard_normal((d, cfg.content_dim)) / np.sqrt(d)
    content = item_vec @ projection * np.sqrt(d) / 2 + cfg.content_noise * rng.standard_normal(
        (cfg.n_items, cfg.content_dim)
    )

    # Users: a segment-level topic prior, a personal topic mixture, an activity level.
    segment_prior = rng.dirichlet(np.full(t, 0.5), size=cfg.n_segments)
    user_segment = rng.integers(0, cfg.n_segments, size=cfg.n_users)
    alpha = 0.3 * t * segment_prior[user_segment] + 0.02
    user_mix = np.stack([rng.dirichlet(a) for a in alpha])
    user_vec = _normalize(
        user_mix @ centroids + cfg.user_noise * rng.standard_normal((cfg.n_users, d)) / np.sqrt(d)
    )
    user_activity = rng.normal(0.0, 0.5, size=cfg.n_users)

    # Logging policy: each slot is either a popularity draw or a personalised draw
    # (topic from the user's mixture, then an item from that topic by popularity).
    n_sessions = cfg.n_users * cfg.sessions_per_user
    n_imp = n_sessions * cfg.slate_size
    imp_user = np.repeat(np.arange(cfg.n_users), cfg.sessions_per_user * cfg.slate_size)
    session_idx = np.tile(np.repeat(np.arange(cfg.sessions_per_user), cfg.slate_size), cfg.n_users)
    pop_w = np.exp(log_pop)
    global_p = pop_w / pop_w.sum()
    imp_item = rng.choice(cfg.n_items, size=n_imp, p=global_p)

    personalised = rng.random(n_imp) < cfg.personalised_fraction
    p_rows = np.flatnonzero(personalised)
    topics = _sample_rows(rng, user_mix, imp_user[p_rows])
    for k in range(t):
        members = np.flatnonzero(item_topic == k)
        sel = p_rows[topics == k]
        if len(members) == 0 or len(sel) == 0:
            continue
        w = pop_w[members]
        imp_item[sel] = rng.choice(members, size=len(sel), p=w / w.sum())

    # Positions: the logging policy shows slates in a random order, which makes
    # the position effect identifiable from the logs.
    imp_position = np.argsort(rng.random((n_sessions, cfg.slate_size)), axis=1).reshape(-1)

    log_pop_z = (log_pop - log_pop.mean()) / log_pop.std()
    item_bias = RELEVANCE_POPULARITY * log_pop_z - RELEVANCE_AGE * item_age
    affinity = np.einsum("ij,ij->i", user_vec[imp_user], item_vec[imp_item])
    rel_logit = (
        RELEVANCE_AFFINITY * affinity
        + item_bias[imp_item]
        + RELEVANCE_ACTIVITY * user_activity[imp_user]
        + RELEVANCE_OFFSET
    )
    p_relevant = 1.0 / (1.0 + np.exp(-rel_logit))
    p_examine = (1.0 + imp_position) ** (-cfg.position_decay)
    p_click = p_relevant * p_examine
    click = (rng.random(n_imp) < p_click).astype(np.float32)

    # Features as observed by the platform, computed from the train split only:
    # log click count per user, log impression count per item.
    is_test = session_idx == cfg.sessions_per_user - 1
    train_clicks = (click > 0) & ~is_test
    log_activity = np.log1p(np.bincount(imp_user[train_clicks], minlength=cfg.n_users))
    observed_pop = np.log1p(np.bincount(imp_item[~is_test], minlength=cfg.n_items))

    ds = Dataset(
        n_users=cfg.n_users,
        n_items=cfg.n_items,
        n_segments=cfg.n_segments,
        n_categories=t,
        user_segment=user_segment.astype(np.int64),
        user_log_activity=log_activity.astype(np.float32),
        item_category=item_topic.astype(np.int64),
        item_log_popularity=observed_pop.astype(np.float32),
        item_age=item_age.astype(np.float32),
        item_content=content.astype(np.float32),
        imp_user=imp_user.astype(np.int64),
        imp_item=imp_item.astype(np.int64),
        imp_position=imp_position.astype(np.int64),
        imp_click=click,
        imp_is_test=is_test,
        meta={"source": "synthetic", "config": cfg.__dict__.copy()},
    )
    ds.validate()
    truth = {
        "user_vec": user_vec,
        "item_vec": item_vec,
        "item_bias": item_bias,
        "user_activity": user_activity,
        "imp_p_click": p_click,
    }
    return ds, truth


def true_relevance(truth: dict[str, np.ndarray], users: np.ndarray) -> np.ndarray:
    """Ground-truth relevance logits [len(users), n_items], up to a per-user constant."""
    return RELEVANCE_AFFINITY * truth["user_vec"][users] @ truth["item_vec"].T + truth["item_bias"][None, :]


def true_relevance_logit(truth: dict[str, np.ndarray], users: np.ndarray, items: np.ndarray) -> np.ndarray:
    """The full ground-truth relevance logit of (user, item) pairs: its sigmoid is the
    probability that the user clicks the item when examined."""
    affinity = np.einsum("ij,ij->i", truth["user_vec"][users], truth["item_vec"][items])
    return (
        RELEVANCE_AFFINITY * affinity
        + truth["item_bias"][items]
        + RELEVANCE_ACTIVITY * truth["user_activity"][users]
        + RELEVANCE_OFFSET
    )

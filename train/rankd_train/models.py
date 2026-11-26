"""Model definitions. The Rust serving code mirrors these forward passes exactly.

Anything changed here must be changed in `crates/rankd/src/model/` too; the
parity fixtures exported by `rankd_train.export` keep the two in sync.
"""

from __future__ import annotations

from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn


class Tower(nn.Module):
    """id embedding + categorical embedding -> 2-layer MLP -> L2-normalised vector."""

    def __init__(self, n_ids: int, n_cats: int, id_dim: int, cat_dim: int, hidden: int, out: int):
        super().__init__()
        self.id_emb = nn.Embedding(n_ids, id_dim)
        self.cat_emb = nn.Embedding(n_cats, cat_dim)
        self.fc1 = nn.Linear(id_dim + cat_dim, hidden)
        self.fc2 = nn.Linear(hidden, out)
        nn.init.normal_(self.id_emb.weight, std=0.05)
        nn.init.normal_(self.cat_emb.weight, std=0.05)

    def forward(self, ids: torch.Tensor, cats: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.id_emb(ids), self.cat_emb(cats)], dim=-1)
        x = self.fc2(F.relu(self.fc1(x)))
        return F.normalize(x, dim=-1, eps=1e-12)


class TwoTower(nn.Module):
    """Retrieval model trained with in-batch sampled softmax and logQ correction."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_segments: int,
        n_categories: int,
        dim: int = 64,
        id_dim: int = 64,
        cat_dim: int = 16,
        hidden: int = 128,
        temperature: float = 0.05,
    ):
        super().__init__()
        self.user = Tower(n_users, n_segments, id_dim, cat_dim, hidden, dim)
        self.item = Tower(n_items, n_categories, id_dim, cat_dim, hidden, dim)
        self.temperature = temperature

    def loss(
        self,
        users: torch.Tensor,
        segments: torch.Tensor,
        items: torch.Tensor,
        categories: torch.Tensor,
        log_q: torch.Tensor,
    ) -> torch.Tensor:
        """Sampled softmax over in-batch negatives.

        In-batch negatives are drawn proportionally to item frequency in the
        click log, which over-penalises popular items. Subtracting log q(item)
        from the logits (Yi et al., 2019) corrects the sampling bias. Rows where
        the same item appears more than once in the batch are masked so an item
        is never used as its own negative.
        """
        u = self.user(users, segments)
        v = self.item(items, categories)
        logits = (u @ v.T) / self.temperature - log_q[None, :]
        same_item = items[:, None] == items[None, :]
        eye = torch.eye(len(items), dtype=torch.bool, device=items.device)
        logits = logits.masked_fill(same_item & ~eye, float("-inf"))
        target = torch.arange(len(items), device=items.device)
        return F.cross_entropy(logits, target)


class DLRM(nn.Module):
    """DLRM-style ranker (Naumov et al., 2019).

    dense features -> standardise -> bottom MLP -> x0 (dim D)
    sparse features -> embedding tables -> e1..e4 (dim D each)
    interaction: pairwise dot products of [x0, e1..e4], strict upper triangle
    top MLP over concat(x0, interactions) -> logit
    """

    SPARSE = ("user_id", "item_id", "user_segment", "item_category")

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_segments: int,
        n_categories: int,
        n_dense: int,
        emb_dim: int = 32,
        bottom: tuple[int, ...] = (64,),
        top: tuple[int, ...] = (128, 64),
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.register_buffer("dense_mean", torch.zeros(n_dense))
        self.register_buffer("dense_std", torch.ones(n_dense))
        self.user_id = nn.Embedding(n_users, emb_dim)
        self.item_id = nn.Embedding(n_items, emb_dim)
        self.user_segment = nn.Embedding(n_segments, emb_dim)
        self.item_category = nn.Embedding(n_categories, emb_dim)
        for emb in (self.user_id, self.item_id, self.user_segment, self.item_category):
            nn.init.normal_(emb.weight, std=0.05)

        dims = (n_dense, *bottom, emb_dim)
        self.bottom = nn.ModuleList(nn.Linear(a, b) for a, b in pairwise(dims))
        n_vec = 1 + len(self.SPARSE)
        n_inter = n_vec * (n_vec - 1) // 2
        dims = (emb_dim + n_inter, *top, 1)
        self.top = nn.ModuleList(nn.Linear(a, b) for a, b in pairwise(dims))
        iu = torch.triu_indices(n_vec, n_vec, offset=1)
        self.register_buffer("_tri_i", iu[0], persistent=False)
        self.register_buffer("_tri_j", iu[1], persistent=False)

    def forward(
        self,
        dense: torch.Tensor,
        user_id: torch.Tensor,
        item_id: torch.Tensor,
        user_segment: torch.Tensor,
        item_category: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits of shape [B]."""
        x = (dense - self.dense_mean) / self.dense_std
        for layer in self.bottom:
            x = F.relu(layer(x))
        z = torch.stack(
            [
                x,
                self.user_id(user_id),
                self.item_id(item_id),
                self.user_segment(user_segment),
                self.item_category(item_category),
            ],
            dim=1,
        )  # [B, 5, D]
        gram = z @ z.transpose(1, 2)  # [B, 5, 5]
        inter = gram[:, self._tri_i, self._tri_j]  # [B, 10], row-major upper triangle
        h = torch.cat([x, inter], dim=1)
        for layer in self.top[:-1]:
            h = F.relu(layer(h))
        return self.top[-1](h).squeeze(-1)

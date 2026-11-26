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
    """[id embedding; categorical embedding; optional dense content] -> 2-layer MLP
    -> L2-normalised vector."""

    def __init__(
        self, n_ids: int, n_cats: int, id_dim: int, cat_dim: int, hidden: int, out: int, content_dim: int = 0
    ):
        super().__init__()
        self.id_emb = nn.Embedding(n_ids, id_dim)
        self.cat_emb = nn.Embedding(n_cats, cat_dim)
        self.content_dim = content_dim
        self.fc1 = nn.Linear(id_dim + cat_dim + content_dim, hidden)
        self.fc2 = nn.Linear(hidden, out)
        nn.init.normal_(self.id_emb.weight, std=0.05)
        nn.init.normal_(self.cat_emb.weight, std=0.05)

    def forward(
        self, ids: torch.Tensor, cats: torch.Tensor, content: torch.Tensor | None = None
    ) -> torch.Tensor:
        parts = [self.id_emb(ids), self.cat_emb(cats)]
        if self.content_dim:
            parts.append(content)
        x = self.fc2(F.relu(self.fc1(torch.cat(parts, dim=-1))))
        return F.normalize(x, dim=-1, eps=1e-12)


class TwoTower(nn.Module):
    """Retrieval model trained with in-batch sampled softmax and logQ correction.

    Three choices here exist for the benefit of the ANN index, not the loss:

    * The item tower sees a dense content vector per item. With id and
      category alone, every cold item in a category collapses onto nearly the
      same point, and near-duplicate points fragment an HNSW graph.
    * An optional per-item bias absorbs global item appeal during training.
      It is not used for retrieval; popularity reaches the final ranking
      through the ranker's features instead.
    * `center_weight` penalises the batch mean of both towers' embeddings. See
      `loss` for why; on the default synthetic data it moves HNSW recall@10 at
      ef_search=64 from about 0.3 to above 0.99 (README, "Embedding geometry").
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_segments: int,
        n_categories: int,
        content_dim: int = 0,
        dim: int = 64,
        id_dim: int = 64,
        cat_dim: int = 16,
        hidden: int = 128,
        temperature: float = 0.05,
        center_weight: float = 0.0,
        item_bias: bool = False,
    ):
        super().__init__()
        self.center_weight = center_weight
        self.user = Tower(n_users, n_segments, id_dim, cat_dim, hidden, dim)
        self.item = Tower(n_items, n_categories, id_dim, cat_dim, hidden, dim, content_dim)
        self.temperature = temperature
        self.item_bias = nn.Embedding(n_items, 1) if item_bias else None
        if self.item_bias is not None:
            nn.init.zeros_(self.item_bias.weight)

    def loss(
        self,
        users: torch.Tensor,
        segments: torch.Tensor,
        items: torch.Tensor,
        categories: torch.Tensor,
        content: torch.Tensor | None,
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
        v = self.item(items, categories, content)
        logits = (u @ v.T) / self.temperature - log_q[None, :]
        if self.item_bias is not None:
            logits = logits + self.item_bias(items).squeeze(-1)[None, :]
        same_item = items[:, None] == items[None, :]
        eye = torch.eye(len(items), dtype=torch.bool, device=items.device)
        logits = logits.masked_fill(same_item & ~eye, float("-inf"))
        target = torch.arange(len(items), device=items.device)
        loss = F.cross_entropy(logits, target)
        if self.center_weight:
            # In-batch softmax is invariant to adding one vector to every item
            # embedding (each row's logits shift by a constant), so the mean
            # item direction is unconstrained and drifts. On the user side, a
            # shared direction is how the model encodes "globally good items".
            # Both leave queries far outside the item cloud, where the top
            # inner-product items are scattered across the item-item graph and
            # graph search needs a very wide beam. Penalising both batch means
            # removes the shared directions at little cost in model quality.
            loss = loss + self.center_weight * (v.mean(dim=0).pow(2).sum() + u.mean(dim=0).pow(2).sum())
        return loss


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

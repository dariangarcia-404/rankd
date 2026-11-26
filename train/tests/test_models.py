import numpy as np
import torch

from rankd_train.models import DLRM, TwoTower
from rankd_train.train import auc


def test_dlrm_interaction_matches_manual():
    torch.manual_seed(0)
    m = DLRM(10, 20, 3, 4, n_dense=5, emb_dim=8).eval()
    b = 6
    dense = torch.randn(b, 5)
    u, i = torch.randint(0, 10, (b,)), torch.randint(0, 20, (b,))
    s, c = torch.randint(0, 3, (b,)), torch.randint(0, 4, (b,))
    out = m(dense, u, i, s, c)
    assert out.shape == (b,)

    x = (dense - m.dense_mean) / m.dense_std
    for layer in m.bottom:
        x = torch.relu(layer(x))
    vecs = [x, m.user_id(u), m.item_id(i), m.user_segment(s), m.item_category(c)]
    inter = [(vecs[a] * vecs[bb]).sum(-1) for a in range(5) for bb in range(a + 1, 5)]
    h = torch.cat([x, torch.stack(inter, 1)], 1)
    for layer in m.top[:-1]:
        h = torch.relu(layer(h))
    torch.testing.assert_close(out, m.top[-1](h).squeeze(-1))


def test_towers_are_unit_norm_and_loss_is_finite():
    torch.manual_seed(0)
    tt = TwoTower(
        10, 30, 2, 3, content_dim=5, dim=16, id_dim=8, cat_dim=4, hidden=16, center_weight=1.0, item_bias=True
    )
    content = torch.randn(12, 5)
    users, items = torch.randint(0, 10, (12,)), torch.randint(0, 30, (12,))
    items[1] = items[0]  # duplicate in batch must be masked, not crash
    v = tt.item(items, torch.zeros_like(items), content)
    torch.testing.assert_close(v.norm(dim=-1), torch.ones(12))
    loss = tt.loss(users, torch.zeros_like(users), items, torch.zeros_like(items), content, torch.zeros(12))
    assert torch.isfinite(loss)
    loss.backward()


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    labels = rng.random(300) < 0.3
    scores = np.round(rng.random(300), 1)  # many ties
    pos, neg = scores[labels], scores[~labels]
    expected = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (
        len(pos) * len(neg)
    )
    assert abs(auc(labels, scores) - expected) < 1e-12

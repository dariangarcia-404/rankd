import json

import numpy as np
import torch
from safetensors.numpy import load_file

from rankd_train.data import DENSE_FEATURES, SyntheticConfig, generate_synthetic
from rankd_train.models import DLRM, Tower
from rankd_train.train import TrainConfig, run

SPARSE = ("user_id", "item_id", "user_segment", "item_category")


def _load_state(path):
    return {k: torch.from_numpy(v) for k, v in load_file(path).items()}


def test_end_to_end_export(tmp_path):
    ds, truth = generate_synthetic(SyntheticConfig.small(seed=5))
    cfg = TrainConfig(tt_epochs=2, tt_batch=256, rk_epochs=1, rk_batch=1024, device="cpu")
    metrics = run(ds, tmp_path, cfg, truth, log=lambda *_: None)
    assert 0.5 < metrics["ranking"]["auc"] <= 1.0

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["n_items"] == ds.n_items
    assert manifest["dense_features"] == list(DENSE_FEATURES)
    assert manifest["ranker"]["bottom"][0] == len(DENSE_FEATURES)
    assert manifest["ranker"]["top"][-1] == 1

    emb = load_file(tmp_path / "item_embeddings.safetensors")["item_embeddings"]
    assert emb.shape == (ds.n_items, manifest["item_embeddings"]["dim"])
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)

    feats = load_file(tmp_path / "features.safetensors")
    assert feats["item_category"].dtype == np.int32
    assert feats["user_segment"].shape == (ds.n_users,)

    # Reloading the exported weights reproduces the parity fixture.
    parity = load_file(tmp_path / "parity.safetensors")
    r = manifest["ranker"]
    ranker = DLRM(ds.n_users, ds.n_items, ds.n_segments, ds.n_categories, len(DENSE_FEATURES), r["emb_dim"])
    ranker.load_state_dict(_load_state(tmp_path / "ranker.safetensors"))
    ranker.eval()
    with torch.no_grad():
        logits = ranker(
            torch.from_numpy(parity["dense"]),
            *(torch.from_numpy(parity[k]).long() for k in SPARSE),
        )
    np.testing.assert_allclose(logits.numpy(), parity["ranker_logits"], rtol=1e-6, atol=1e-6)

    t = manifest["user_tower"]
    tower = Tower(ds.n_users, ds.n_segments, t["id_dim"], t["cat_dim"], t["hidden"], t["dim"])
    tower.load_state_dict(_load_state(tmp_path / "user_tower.safetensors"))
    with torch.no_grad():
        u = tower(torch.from_numpy(parity["user_id"]).long(), torch.from_numpy(parity["user_segment"]).long())
    np.testing.assert_allclose(u.numpy(), parity["user_embeddings"], rtol=1e-6, atol=1e-6)

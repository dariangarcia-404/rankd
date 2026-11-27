import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file

from rankd_train.data import true_relevance_logit
from rankd_train.truth import FILE, export_truth


def test_full_logit_reproduces_the_click_model(small):
    ds, truth = small
    # p_click = sigmoid(logit) * examination probability, as generated.
    cfg_decay = ds.meta["config"]["position_decay"]
    p_examine = (1.0 + ds.imp_position) ** (-cfg_decay)
    logit = true_relevance_logit(truth, ds.imp_user, ds.imp_item)
    np.testing.assert_allclose(1 / (1 + np.exp(-logit)) * p_examine, truth["imp_p_click"], rtol=1e-6)


def test_export_round_trips(small, tmp_path):
    _, truth = small
    path = export_truth(tmp_path, truth)
    assert path.name == FILE
    back = load_file(str(path))
    for name in ("user_vec", "item_vec", "item_bias", "user_activity"):
        assert back[name].dtype == np.float32
        np.testing.assert_allclose(back[name], truth[name], rtol=1e-6)
    with safe_open(str(path), "np") as f:
        meta = f.metadata()
    assert float(meta["affinity"]) > 0
    assert {"activity", "offset"} <= meta.keys()

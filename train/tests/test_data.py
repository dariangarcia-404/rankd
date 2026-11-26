import numpy as np

from rankd_train.data import SyntheticConfig, generate_synthetic, true_relevance


def test_shapes_and_ranges(small):
    ds, _ = small
    ds.validate()
    cfg = SyntheticConfig.small(seed=3)
    assert ds.n_impressions == cfg.n_users * cfg.sessions_per_user * cfg.slate_size
    assert set(np.unique(ds.imp_position)) == set(range(cfg.slate_size))
    assert ds.imp_click.dtype == np.float32
    assert ((ds.item_age >= 0) & (ds.item_age <= 1)).all()


def test_test_split_is_last_session(small):
    ds, _ = small
    cfg = SyntheticConfig.small(seed=3)
    assert np.isclose(ds.imp_is_test.mean(), 1 / cfg.sessions_per_user)


def test_generation_is_deterministic():
    a, _ = generate_synthetic(SyntheticConfig.small(seed=11))
    b, _ = generate_synthetic(SyntheticConfig.small(seed=11))
    np.testing.assert_array_equal(a.imp_item, b.imp_item)
    np.testing.assert_array_equal(a.imp_click, b.imp_click)


def test_position_bias_is_present():
    ds, _ = generate_synthetic(SyntheticConfig(n_users=2_000, n_items=2_000, n_topics=8, seed=1))
    ctr = np.array([ds.imp_click[ds.imp_position == p].mean() for p in range(10)])
    assert ctr[0] > 2 * ctr[-1]
    assert (np.diff(ctr) < 0.01).all()  # monotone up to noise


def test_popularity_is_skewed(small):
    ds, _ = small
    counts = np.sort(np.bincount(ds.imp_item, minlength=ds.n_items))[::-1]
    top_decile = counts[: ds.n_items // 10].sum() / counts.sum()
    assert top_decile > 0.3


def test_clicks_follow_true_relevance(small):
    ds, truth = small
    # Clicked impressions should have higher true click probability on average.
    p = truth["imp_p_click"]
    assert p[ds.imp_click > 0].mean() > 1.5 * p[ds.imp_click == 0].mean()
    rel = true_relevance(truth, np.arange(5))
    assert rel.shape == (5, ds.n_items)

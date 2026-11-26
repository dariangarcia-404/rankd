import numpy as np
import pytest

from rankd_train.movielens import load_movielens


def _write_ml1m(root):
    rows = []
    for u in range(1, 6):
        for k, m in enumerate([10, 20, 30, 40, 50, 60]):
            rows.append(f"{u}::{m + u % 2}::{(u + k) % 5 + 1}::{1000 + 10 * k + u}")
    (root / "ratings.dat").write_text("\n".join(rows) + "\n")
    movies = [f"{m}::Title {m} (1999)::{'Drama|Comedy' if m % 20 else 'Action'}" for m in range(10, 62)]
    (root / "movies.dat").write_text("\n".join(movies) + "\n", encoding="latin-1")
    users = [f"{u}::F::{[1, 18, 25, 35, 45][u - 1]}::0::00000" for u in range(1, 6)]
    (root / "users.dat").write_text("\n".join(users) + "\n")


def test_ml1m_layout(tmp_path):
    _write_ml1m(tmp_path)
    ds = load_movielens(tmp_path)
    assert ds.n_users == 5
    assert ds.n_impressions == 30
    assert ds.n_segments == 7
    assert set(ds.user_segment.tolist()) == {0, 1, 2, 3, 4}
    assert ds.n_categories == 2  # Action, Drama
    # 20% of 6 ratings per user -> 1 test rating each, the latest one.
    assert ds.imp_is_test.sum() == 5
    assert (ds.imp_position == 0).all()
    assert set(np.unique(ds.imp_click).tolist()) <= {0.0, 1.0}


def test_csv_layout(tmp_path):
    lines = ["userId,movieId,rating,timestamp"]
    for u in range(1, 4):
        for m in range(1, 11):
            lines.append(f"{u},{m * 7},{(u * m) % 5 + 0.5},{900 + m}")
    (tmp_path / "ratings.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "movies.csv").write_text(
        'movieId,title,genres\n7,"Heat, The (1995)",Crime|Drama\n14,Toy (1995),Animation\n'
    )
    ds = load_movielens(tmp_path)
    assert (ds.n_users, ds.n_items, ds.n_segments) == (3, 10, 1)
    assert ds.imp_is_test.sum() == 6
    # Popularity is computed on the train split only: the two movies every user
    # rated last appear only in the test split, so they must have zero count.
    assert (ds.item_log_popularity == 0).sum() == 2


def test_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_movielens(tmp_path)

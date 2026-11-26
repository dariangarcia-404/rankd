//! The Rust forward passes must reproduce PyTorch on the committed fixtures.

use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}

#[test]
fn ranker_and_user_tower_match_pytorch() {
    let report = rankd::parity::check(&fixtures()).unwrap();
    assert_eq!(report.ranker.n, 512);
    // float32 with a different summation order: expect ~1e-6, allow 1e-4.
    assert!(report.ranker.max_abs < 1e-4, "{report:?}");
    assert!(report.ranker_prob.max_abs < 1e-5, "{report:?}");
    assert!(report.user_tower.max_abs < 1e-5, "{report:?}");
}

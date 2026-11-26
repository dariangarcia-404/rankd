//! End-to-end pipeline tests on the committed tiny artifacts.

use std::collections::HashSet;
use std::path::PathBuf;

use rankd::model::{RankerBatch, RankerScratch};
use rankd::{Engine, EngineConfig, EngineError, Request, Scratch};

fn engine() -> Engine {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    Engine::load(&dir, EngineConfig::default()).expect("tiny artifacts load")
}

#[test]
fn returns_k_distinct_items() {
    let e = engine();
    let mut s = Scratch::default();
    for user in [0, 1, 17, 63] {
        let resp = e.recommend(&Request::for_user(user), &mut s).unwrap();
        assert_eq!(resp.items.len(), 10);
        let ids: HashSet<u32> = resp.items.iter().map(|r| r.item_id).collect();
        assert_eq!(ids.len(), 10);
        assert!(
            resp.items
                .iter()
                .all(|r| (r.item_id as usize) < e.n_items())
        );
        assert!(resp.items.iter().all(|r| (0.0..=1.0).contains(&r.score)));
        assert!(resp.timings.total_ns >= resp.timings.rank_ns);
    }
}

#[test]
fn without_diversity_items_are_sorted_by_score() {
    let e = engine();
    let mut req = Request::for_user(5);
    req.diversity = 0.0;
    let resp = e.recommend(&req, &mut Scratch::default()).unwrap();
    assert!(resp.items.windows(2).all(|w| w[0].score >= w[1].score));
}

#[test]
fn scores_match_a_direct_ranker_call() {
    let e = engine();
    let mut req = Request::for_user(9);
    req.diversity = 0.0;
    let resp = e.recommend(&req, &mut Scratch::default()).unwrap();
    let f = e.features();
    let user = 9u32;
    for item in &resp.items {
        let i = item.item_id as usize;
        let dense = [
            f.user_log_activity[user as usize],
            f.item_log_popularity[i],
            f.item_age[i],
            item.retrieval_score,
            0.0,
        ];
        let batch = RankerBatch {
            dense: &dense,
            user_id: &[user],
            item_id: &[item.item_id],
            user_segment: &[f.user_segment[user as usize]],
            item_category: &[f.item_category[i]],
        };
        let mut logits = Vec::new();
        e.ranker()
            .forward(&batch, &mut RankerScratch::default(), &mut logits)
            .unwrap();
        let p = 1.0 / (1.0 + (-logits[0]).exp());
        assert!((p - item.score).abs() < 1e-5, "{p} vs {}", item.score);
    }
}

#[test]
fn retrieval_matches_exact_search_on_a_small_index() {
    let e = engine();
    let user = 3;
    let q = e.user_embedding(user).unwrap();
    let exact = e.index().exact_search(&q, 50);
    let mut req = Request::for_user(user);
    req.candidates = 50;
    req.rerank_pool = 50;
    req.k = 50;
    req.ef_search = Some(300); // the whole tiny index
    req.diversity = 0.0;
    let resp = e.recommend(&req, &mut Scratch::default()).unwrap();
    let got: HashSet<u32> = resp.items.iter().map(|r| r.item_id).collect();
    let want: HashSet<u32> = exact.iter().map(|n| n.id).collect();
    assert_eq!(got, want);
}

#[test]
fn excluded_items_are_never_returned() {
    let e = engine();
    let mut s = Scratch::default();
    let first = e.recommend(&Request::for_user(11), &mut s).unwrap();
    let mut req = Request::for_user(11);
    req.exclude = first.items.iter().map(|r| r.item_id).collect();
    let second = e.recommend(&req, &mut s).unwrap();
    assert_eq!(second.items.len(), 10);
    assert!(
        second
            .items
            .iter()
            .all(|r| !req.exclude.contains(&r.item_id))
    );
}

#[test]
fn more_candidates_than_items_is_fine() {
    let e = engine();
    let mut req = Request::for_user(2);
    req.candidates = 2_000;
    let resp = e.recommend(&req, &mut Scratch::default()).unwrap();
    assert_eq!(resp.candidates, e.n_items());
}

#[test]
fn diversity_lowers_intra_list_similarity() {
    let e = engine();
    let mut s = Scratch::default();
    let mut sim = |diversity: f32| {
        let mut total = 0.0;
        for user in 0..e.n_users() as u32 {
            let mut req = Request::for_user(user);
            req.diversity = diversity;
            let items: Vec<u32> = e
                .recommend(&req, &mut s)
                .unwrap()
                .items
                .iter()
                .map(|r| r.item_id)
                .collect();
            for (a, &i) in items.iter().enumerate() {
                for &j in &items[a + 1..] {
                    total += rankd_hnsw::dot(e.index().vector(i), e.index().vector(j));
                }
            }
        }
        total
    };
    assert!(sim(0.5) < sim(0.0));
}

#[test]
fn rejects_bad_requests() {
    let e = engine();
    let mut s = Scratch::default();
    let unknown = Request::for_user(10_000);
    assert!(matches!(
        e.recommend(&unknown, &mut s),
        Err(EngineError::UnknownUser(10_000))
    ));
    let cases: [fn(&mut Request); 6] = [
        |r| r.k = 0,
        |r| r.candidates = 5,
        |r| r.diversity = 1.5,
        |r| r.ef_search = Some(0),
        |r| r.rerank_pool = 3,
        |r| r.k = 100_000,
    ];
    for mutate in cases {
        let mut req = Request::for_user(0);
        mutate(&mut req);
        assert!(
            matches!(
                e.recommend(&req, &mut s),
                Err(EngineError::InvalidRequest(_))
            ),
            "{req:?}"
        );
    }
}

#[test]
fn index_cache_round_trips() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let cache = std::env::temp_dir().join(format!("rankd-test-index-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&cache);
    let config = EngineConfig {
        index_cache: Some(cache.clone()),
        ..EngineConfig::default()
    };
    let built = Engine::load(&dir, config.clone()).unwrap();
    assert!(built.index_build_time().is_some());
    let loaded = Engine::load(&dir, config).unwrap();
    assert!(loaded.index_build_time().is_none());
    let mut s = Scratch::default();
    assert_eq!(
        built
            .recommend(&Request::for_user(4), &mut s)
            .unwrap()
            .items,
        loaded
            .recommend(&Request::for_user(4), &mut s)
            .unwrap()
            .items
    );
    std::fs::remove_file(&cache).unwrap();
}

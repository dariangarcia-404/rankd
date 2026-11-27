//! End-to-end pipeline tests on the committed tiny artifacts.

use std::collections::HashSet;
use std::path::PathBuf;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rankd::catalog::{InsertError, MergeConfig};
use rankd::model::{RankerBatch, RankerScratch};
use rankd::{Engine, EngineConfig, EngineError, NewItem, Request, Scratch};
use rankd_hnsw::Quantization;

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
    let exact = e.items().index().base().exact_search(&q, 50);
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
                    let items = e.items();
                    total += rankd_hnsw::dot(items.index().vector(i), items.index().vector(j));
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

/// With a beam as wide as the index, a quantised walk re-scored in f32
/// returns exactly what the f32 walk returns, end to end.
#[test]
fn quantized_retrieval_with_a_full_beam_matches_f32() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let reference = engine();
    for q in [Quantization::Sq8, Quantization::Pq { subspaces: 16 }] {
        let mut config = EngineConfig::default();
        config.hnsw.quantization = q;
        let e = Engine::load(&dir, config).unwrap();
        assert_eq!(e.items().index().base().quantization(), q);
        let mut req = Request::for_user(7);
        req.ef_search = Some(300);
        let mut s = Scratch::default();
        let got = e.recommend(&req, &mut s).unwrap();
        let want = reference.recommend(&req, &mut s).unwrap();
        assert_eq!(got.items, want.items, "{q:?}");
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

fn new_item(embedding: Vec<f32>, category: u32) -> NewItem {
    NewItem {
        embedding,
        category,
        log_popularity: 0.5,
        age: 0.1,
    }
}

/// An inserted item is retrieved by the very next request, and is scored
/// with its own features and the ranker's cold-start item embedding.
#[test]
fn inserted_items_are_retrieved_and_ranked() {
    let e = engine();
    let user = 5;
    let q = e.user_embedding(user).unwrap();
    // Twice the user vector: normalised on insert, so cosine similarity 1.
    let ids = e
        .insert_items(&[new_item(q.iter().map(|x| 2.0 * x).collect(), 2)])
        .unwrap();
    assert_eq!(ids, 300..301);
    assert_eq!(e.n_items(), 301);

    let mut req = Request::for_user(user);
    req.diversity = 0.0;
    req.candidates = 50;
    let resp = e.recommend(&req, &mut Scratch::default()).unwrap();
    assert!(resp.candidates == 50);
    let hits = e.items().index().search(&q, 1, 64);
    assert_eq!(hits[0].id, 300);
    assert!(hits[0].distance.abs() < 1e-5);

    // Score of the new item, from a direct ranker call.
    let mut req = Request::for_user(user);
    req.diversity = 0.0;
    req.k = 301;
    req.candidates = 301;
    req.rerank_pool = 301;
    req.ef_search = Some(301);
    let resp = e.recommend(&req, &mut Scratch::default()).unwrap();
    let item = resp.items.iter().find(|r| r.item_id == 300).unwrap();
    assert!((item.retrieval_score - 1.0).abs() < 1e-5);
    let f = e.features();
    let dense = [
        f.user_log_activity[user as usize],
        0.5,
        0.1,
        item.retrieval_score,
        0.0,
    ];
    let batch = RankerBatch {
        dense: &dense,
        user_id: &[user],
        item_id: &[e.ranker().cold_start_item()],
        user_segment: &[f.user_segment[user as usize]],
        item_category: &[2],
    };
    let mut logits = Vec::new();
    e.ranker()
        .forward(&batch, &mut RankerScratch::default(), &mut logits)
        .unwrap();
    let p = 1.0 / (1.0 + (-logits[0]).exp());
    assert!((p - item.score).abs() < 1e-5, "{p} vs {}", item.score);

    // Excluding the inserted id works like any other.
    let mut req = Request::for_user(user);
    req.exclude = vec![300];
    let resp = e.recommend(&req, &mut Scratch::default()).unwrap();
    assert!(resp.items.iter().all(|r| r.item_id != 300));
}

#[test]
fn inserts_are_validated() {
    let e = engine();
    let dim = e.user_embedding(0).unwrap().len();
    let bad = |item: NewItem| match e.insert_items(&[item]) {
        Err(InsertError::Invalid { index: 0, .. }) => {}
        other => panic!("{other:?}"),
    };
    bad(new_item(vec![1.0; dim - 1], 0));
    bad(new_item(vec![0.0; dim], 0));
    bad(new_item(vec![f32::NAN; dim], 0));
    bad(new_item(vec![1.0; dim], 4)); // tiny fixture has 4 categories
    assert!(matches!(e.insert_items(&[]), Err(InsertError::BadBatch(_))));
    assert_eq!(e.n_items(), 300);
}

fn engine_with(merge: MergeConfig) -> Engine {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let config = EngineConfig {
        merge,
        ..EngineConfig::default()
    };
    Engine::load(&dir, config).unwrap()
}

/// Pseudo-random unit-ish vectors for inserts.
fn embeddings(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect()
        })
        .collect()
}

#[test]
fn merge_moves_inserted_items_into_the_graph() {
    let e = engine_with(MergeConfig {
        threshold: usize::MAX, // merge by hand
        max_delta: 120,
        threads: 1,
    });
    let dim = e.user_embedding(0).unwrap().len();
    let vecs = embeddings(150, dim, 9);
    let items: Vec<NewItem> = vecs.iter().map(|v| new_item(v.clone(), 1)).collect();
    e.insert_items(&items[..100]).unwrap();
    // Over the limit: refused, nothing added.
    assert!(matches!(
        e.insert_items(&items[100..]),
        Err(InsertError::Backpressure {
            delta: 100,
            limit: 120
        })
    ));
    assert_eq!(e.items().index().delta_len(), 100);
    assert_eq!(e.catalog().merge_now().unwrap(), 100);
    let items_now = e.items();
    let index = items_now.index();
    assert_eq!((index.base_len(), index.delta_len()), (400, 0));
    index.base().check_invariants().unwrap();
    assert!(
        index
            .base()
            .connectivity()
            .iter()
            .all(|l| l.strongly_connected())
    );
    drop(items_now);
    // Room again; every inserted vector finds itself, merged or not.
    e.insert_items(&items[100..]).unwrap();
    let snapshot = e.items();
    for (i, v) in vecs.iter().enumerate() {
        let mut v = v.clone();
        rankd_hnsw::normalize(&mut v);
        let hit = snapshot.index().search(&v, 1, 64);
        assert_eq!(hit[0].id, 300 + i as u32, "item {i}");
    }
}

/// Requests keep succeeding, and only return ids that exist, while items
/// are inserted and merged in the background.
#[test]
fn recommend_during_inserts_and_background_merges() {
    let e = Arc::new(engine_with(MergeConfig {
        threshold: 32,
        max_delta: 10_000,
        threads: 2,
    }));
    let dim = e.user_embedding(0).unwrap().len();
    let done = Arc::new(AtomicBool::new(false));
    let readers: Vec<_> = (0..3)
        .map(|t| {
            let (e, done) = (Arc::clone(&e), Arc::clone(&done));
            std::thread::spawn(move || {
                let mut s = Scratch::default();
                let mut n = 0u32;
                while !done.load(Ordering::Relaxed) || n < 50 {
                    let resp = e
                        .recommend(&Request::for_user((n + t) % 64), &mut s)
                        .unwrap();
                    let len = e.n_items();
                    assert_eq!(resp.items.len(), 10);
                    assert!(resp.items.iter().all(|r| (r.item_id as usize) < len));
                    n += 1;
                }
                n
            })
        })
        .collect();
    for (b, chunk) in embeddings(600, dim, 3).chunks(20).enumerate() {
        let items: Vec<NewItem> = chunk
            .iter()
            .map(|v| new_item(v.clone(), (b % 4) as u32))
            .collect();
        e.insert_items(&items).unwrap();
    }
    done.store(true, Ordering::Relaxed);
    for r in readers {
        assert!(r.join().unwrap() >= 50);
    }
    while e.catalog().merging() {
        std::thread::yield_now();
    }
    e.catalog().merge_now().unwrap();
    let items = e.items();
    assert_eq!(items.len(), 900);
    assert_eq!(items.index().delta_len(), 0);
    assert!(e.catalog().stats.merges.load(Ordering::Relaxed) >= 1);
    items.index().base().check_invariants().unwrap();
}

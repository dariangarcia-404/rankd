//! HTTP layer tests, driving the axum router in-process.

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request as HttpRequest, StatusCode};
use http_body_util::BodyExt;
use rankd::server::{AppState, ComputePool, Executor, router};
use rankd::{Engine, EngineConfig, Response};
use tower::ServiceExt;

fn engine() -> Arc<Engine> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    Arc::new(Engine::load(&dir, EngineConfig::default()).unwrap())
}

fn states() -> Vec<Arc<AppState>> {
    let e = engine();
    vec![
        Arc::new(AppState::new(Arc::clone(&e), Executor::Inline)),
        Arc::new(AppState::new(
            Arc::clone(&e),
            Executor::Pool(ComputePool::new(e, 2, 16)),
        )),
    ]
}

async fn call(state: &Arc<AppState>, req: HttpRequest<Body>) -> (StatusCode, Vec<u8>) {
    let resp = router(Arc::clone(state)).oneshot(req).await.unwrap();
    let status = resp.status();
    (
        status,
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
}

fn post(body: &str) -> HttpRequest<Body> {
    HttpRequest::post("/recommend")
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap()
}

fn get(uri: &str) -> HttpRequest<Body> {
    HttpRequest::get(uri).body(Body::empty()).unwrap()
}

#[tokio::test]
async fn recommend_post_and_get() {
    for state in states() {
        let (status, body) = call(&state, post(r#"{"user_id": 3, "k": 5}"#)).await;
        assert_eq!(status, StatusCode::OK);
        let resp: Response = serde_json::from_slice(&body).unwrap();
        assert_eq!(resp.user_id, 3);
        assert_eq!(resp.items.len(), 5);

        let (status, body) = call(&state, get("/recommend?user_id=4&k=7&diversity=0")).await;
        assert_eq!(status, StatusCode::OK);
        let resp: Response = serde_json::from_slice(&body).unwrap();
        assert_eq!(resp.items.len(), 7);
    }
}

#[tokio::test]
async fn errors_map_to_status_codes() {
    for state in states() {
        assert_eq!(
            call(&state, post("{not json")).await.0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&state, post(r#"{"user_id": 1, "bogus": 1}"#)).await.0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&state, post(r#"{"user_id": 1, "k": 0}"#)).await.0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&state, post(r#"{"user_id": 99999}"#)).await.0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(&state, get("/recommend?k=3")).await.0,
            StatusCode::BAD_REQUEST
        );
        let (status, body) = call(&state, post(r#"{"user_id": 99999}"#)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(err["error"].as_str().unwrap().contains("99999"));
    }
}

#[tokio::test]
async fn health_and_metrics() {
    for state in states() {
        let (status, body) = call(&state, get("/health")).await;
        assert_eq!(status, StatusCode::OK);
        let h: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(h["status"], "ok");
        assert_eq!(h["items"], 300);

        call(&state, post(r#"{"user_id": 2}"#)).await;
        call(&state, post(r#"{"user_id": 99999}"#)).await;
        let (status, body) = call(&state, get("/metrics")).await;
        assert_eq!(status, StatusCode::OK);
        let text = String::from_utf8(body).unwrap();
        assert!(
            text.contains("rankd_stage_duration_seconds_count{stage=\"rank\"} 1"),
            "{text}"
        );
        assert!(text.contains("rankd_requests_total{outcome=\"ok\"} 1"));
        assert!(text.contains("rankd_requests_total{outcome=\"not_found\"} 1"));
        assert!(text.contains("rankd_request_duration_seconds_count 2"));
    }
}

fn post_items(body: &str) -> HttpRequest<Body> {
    HttpRequest::post("/items")
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap()
}

#[tokio::test]
async fn insert_items_over_http() {
    // Both states share one engine, so the second run continues the ids.
    for state in states() {
        let n = state.engine.n_items() as u64;
        let dim = state.engine.user_embedding(0).unwrap().len();
        let mut emb = vec![0.0f32; dim];
        emb[0] = 1.0;
        let item = serde_json::json!({"embedding": emb, "category": 1});
        let body = serde_json::json!({"items": [item.clone(), item]}).to_string();
        let (status, body) = call(&state, post_items(&body)).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["ids"], serde_json::json!([n, n + 1]));
        assert_eq!(v["items"], n + 2);

        let (_, body) = call(&state, get("/health")).await;
        let h: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(h["items"], n + 2);
        assert_eq!(h["inserted_items"], n + 2 - 300);

        // The new items are retrievable; recommend still answers.
        let (status, _) = call(
            &state,
            post(r#"{"user_id": 3, "candidates": 1000, "k": 300, "rerank_pool": 300}"#),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        for bad in [
            "{not json".to_owned(),
            r#"{"items": []}"#.to_owned(),
            r#"{"items": [{"embedding": [1.0], "category": 0}]}"#.to_owned(),
            serde_json::json!({"items": [{"embedding": vec![1.0; dim], "category": 99}]}).to_string(),
            serde_json::json!({"items": [{"embedding": vec![1.0; dim], "category": 0, "extra": 1}]}).to_string(),
        ] {
            let (status, body) = call(&state, post_items(&bad)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}: {}", String::from_utf8_lossy(&body));
        }
        let (_, body) = call(&state, get("/metrics")).await;
        let text = String::from_utf8(body).unwrap();
        assert!(text.contains(&format!("rankd_items {}", n + 2)), "{text}");
        assert!(
            text.contains(&format!("rankd_items_inserted_total {}", n + 2 - 300)),
            "{text}"
        );
    }
}

#[tokio::test]
async fn inserts_beyond_the_unmerged_limit_get_503() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let config = EngineConfig {
        merge: rankd::catalog::MergeConfig {
            threshold: usize::MAX,
            max_delta: 1,
            threads: 1,
        },
        ..EngineConfig::default()
    };
    let e = Arc::new(Engine::load(&dir, config).unwrap());
    let state = Arc::new(AppState::new(e, Executor::Inline));
    let dim = state.engine.user_embedding(0).unwrap().len();
    let body =
        serde_json::json!({"items": [{"embedding": vec![1.0; dim], "category": 0}]}).to_string();
    assert_eq!(call(&state, post_items(&body)).await.0, StatusCode::OK);
    let resp = router(Arc::clone(&state))
        .oneshot(post_items(&body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers()["retry-after"], "1");
}

#[tokio::test]
async fn snapshot_endpoint() {
    for state in states() {
        let (status, _) = call(
            &state,
            HttpRequest::post("/snapshot").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }
    let dir = std::env::temp_dir().join(format!("rankd-http-snap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("catalog.snap");
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let config = EngineConfig {
        snapshot: Some(path.clone()),
        ..EngineConfig::default()
    };
    let e = Arc::new(Engine::load(&fixture, config.clone()).unwrap());
    let state = Arc::new(AppState::new(e, Executor::Inline));
    let (status, body) = call(
        &state,
        HttpRequest::post("/snapshot").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["items"], 300);
    assert_eq!(v["bytes"], std::fs::metadata(&path).unwrap().len());
    let back = Engine::load(&fixture, config).unwrap();
    assert!(back.index_build_time().is_none());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn delete_items_over_http() {
    let state = Arc::new(AppState::new(engine(), Executor::Inline));
    let del = |uri: &str| HttpRequest::delete(uri).body(Body::empty()).unwrap();
    let (status, body) = call(&state, del("/items/12")).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["deleted"], 12);
    assert_eq!(v["items"], 299);
    assert_eq!(v["pending_deletes"], 1);
    for uri in ["/items/12", "/items/300", "/items/4294967295"] {
        assert_eq!(
            call(&state, del(uri)).await.0,
            StatusCode::NOT_FOUND,
            "{uri}"
        );
    }
    assert_eq!(
        call(&state, del("/items/abc")).await.0,
        StatusCode::BAD_REQUEST
    );
    let (_, body) = call(&state, get("/health")).await;
    let h: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(h["items"], 299);
    assert_eq!(h["deleted_items"], 1);
    let (_, body) = call(&state, get("/metrics")).await;
    let text = String::from_utf8(body).unwrap();
    assert!(text.contains("rankd_items_deleted_total 1"), "{text}");
    assert!(text.contains("rankd_items_pending_delete 1"), "{text}");
}

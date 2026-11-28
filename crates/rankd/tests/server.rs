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
            ..rankd::catalog::MergeConfig::default()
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

    // A batch larger than the limit could never be accepted, delta full or
    // empty: 400, not a 503 the client would retry forever.
    let two = serde_json::json!({"items": [
        {"embedding": vec![1.0; dim], "category": 0},
        {"embedding": vec![1.0; dim], "category": 0},
    ]})
    .to_string();
    let (status, body) = call(&state, post_items(&two)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(
        err["error"].as_str().unwrap().contains("at most 1 items"),
        "{err}"
    );

    let fresh = EngineConfig {
        merge: rankd::catalog::MergeConfig {
            threshold: usize::MAX,
            max_delta: 1,
            threads: 1,
            ..rankd::catalog::MergeConfig::default()
        },
        ..EngineConfig::default()
    };
    let e = Arc::new(Engine::load(&dir, fresh).unwrap());
    let state = Arc::new(AppState::new(e, Executor::Inline));
    assert_eq!(state.engine.items().index().delta_len(), 0);
    assert_eq!(
        call(&state, post_items(&two)).await.0,
        StatusCode::BAD_REQUEST
    );
}

/// Embeddings are normalised without overflow or underflow: vectors of
/// huge or subnormal values point the same way as `[1.0; dim]` and must
/// score the same. The f32 norm used to overflow (2e19, 1e38: the row
/// became all zeros) or underflow (1e-45: the row stayed unnormalised).
#[tokio::test]
async fn huge_and_subnormal_embeddings_are_normalised() {
    let state = &states()[0];
    let n = state.engine.n_items();
    let dim = state.engine.user_embedding(0).unwrap().len();
    let values = [1.0f32, 2e19, 1e38, 1e-45];
    let items: Vec<_> = values
        .iter()
        .map(|&v| serde_json::json!({"embedding": vec![v; dim], "category": 0}))
        .collect();
    let body = serde_json::json!({ "items": items }).to_string();
    let (status, body) = call(state, post_items(&body)).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));

    // Every item, so all four are scored whatever the user.
    let all = n + values.len();
    let req = format!(
        r#"{{"user_id": 3, "k": {all}, "candidates": {all}, "ef_search": 1000, "diversity": 0}}"#
    );
    let (status, body) = call(state, post(&req)).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let resp: Response = serde_json::from_slice(&body).unwrap();
    let score = |id: usize| {
        resp.items
            .iter()
            .find(|r| r.item_id as usize == id)
            .unwrap_or_else(|| panic!("item {id} not returned"))
            .retrieval_score
    };
    let reference = score(n);
    assert!(reference != 0.0);
    for (i, v) in values.iter().enumerate().skip(1) {
        let s = score(n + i);
        assert!((s - reference).abs() < 1e-5, "{v:e}: {s} vs {reference}");
    }

    // A zero row cannot be normalised: 400, naming the problem.
    let zero = serde_json::json!({"items": [{"embedding": vec![0.0; dim], "category": 0}]});
    let (status, body) = call(state, post_items(&zero.to_string())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(
        err["error"].as_str().unwrap().contains("zero norm"),
        "{err}"
    );
    // Values that overflow f32 are not finite once parsed: still refused.
    let inf = format!(
        r#"{{"items": [{{"embedding": [{}], "category": 0}}]}}"#,
        vec!["1e39"; dim].join(",")
    );
    assert_eq!(
        call(state, post_items(&inf)).await.0,
        StatusCode::BAD_REQUEST
    );
}

/// `k` above 100 works without setting `rerank_pool` (it defaults to
/// `max(100, k)`), on both forms; an explicit pool below `k` is still 400.
#[tokio::test]
async fn rerank_pool_defaults_to_at_least_k() {
    for state in states() {
        let (status, body) = call(&state, post(r#"{"user_id": 3, "k": 150}"#)).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let resp: Response = serde_json::from_slice(&body).unwrap();
        assert_eq!(resp.items.len(), 150);

        let (status, body) = call(&state, get("/recommend?user_id=3&k=150")).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let resp: Response = serde_json::from_slice(&body).unwrap();
        assert_eq!(resp.items.len(), 150);

        let (status, _) = call(
            &state,
            get("/recommend?user_id=3&k=150&candidates=300&rerank_pool=200"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        for bad in [
            post(r#"{"user_id": 3, "k": 150, "rerank_pool": 100}"#),
            get("/recommend?user_id=3&k=150&rerank_pool=100"),
        ] {
            let (status, body) = call(&state, bad).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert!(String::from_utf8_lossy(&body).contains("rerank_pool"));
        }
    }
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

fn authed(auth: rankd::auth::Auth) -> Arc<AppState> {
    Arc::new(AppState::new(engine(), Executor::Inline).with_auth(auth))
}

const TOKEN: &str = "server-test-token-0123456789";

fn with_token(mut req: HttpRequest<Body>, token: &str) -> HttpRequest<Body> {
    req.headers_mut()
        .insert("authorization", format!("Bearer {token}").parse().unwrap());
    req
}

fn writes() -> Vec<HttpRequest<Body>> {
    let item = format!(
        r#"{{"items": [{{"embedding": [{}], "category": 1}}]}}"#,
        vec!["0.1"; 64].join(",")
    );
    vec![
        HttpRequest::post("/items").body(Body::from(item)).unwrap(),
        HttpRequest::delete("/items/5").body(Body::empty()).unwrap(),
        HttpRequest::post("/snapshot").body(Body::empty()).unwrap(),
    ]
}

#[tokio::test]
async fn write_routes_need_the_token() {
    let token = rankd::auth::Token::new(TOKEN).unwrap();
    let state = authed(rankd::auth::Auth::token(token, false));
    let mut refused = 0;
    for bad in [None, Some("wrong-token-0123456789abc"), Some("")] {
        for req in writes() {
            let req = match bad {
                Some(t) => with_token(req, t),
                None => req,
            };
            let resp = router(Arc::clone(&state)).oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
            assert_eq!(resp.headers()["www-authenticate"], "Bearer");
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(&body[..], br#"{"error":"unauthorized"}"#);
            refused += 1;
        }
    }
    // Nothing was changed by the refused requests.
    assert_eq!(state.engine.n_items(), 300);
    let statuses: Vec<StatusCode> = {
        let mut v = Vec::new();
        for req in writes() {
            v.push(call(&state, with_token(req, TOKEN)).await.0);
        }
        v
    };
    // Insert and delete succeed; /snapshot passes auth and reports that no
    // snapshot path is configured.
    assert_eq!(
        statuses,
        [StatusCode::OK, StatusCode::OK, StatusCode::NOT_FOUND]
    );
    // Reads stay open.
    assert_eq!(
        call(&state, post(r#"{"user_id": 3}"#)).await.0,
        StatusCode::OK
    );
    let (status, body) = call(&state, get("/metrics")).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(body).unwrap();
    assert!(
        text.contains(&format!("rankd_auth_failures_total {refused}")),
        "{text}"
    );
}

#[tokio::test]
async fn read_routes_can_require_the_token() {
    let token = rankd::auth::Token::new(TOKEN).unwrap();
    let state = authed(rankd::auth::Auth::token(token, true));
    for uri in ["/health", "/metrics", "/recommend?user_id=1"] {
        assert_eq!(call(&state, get(uri)).await.0, StatusCode::UNAUTHORIZED);
        assert_eq!(
            call(&state, with_token(get(uri), TOKEN)).await.0,
            StatusCode::OK,
            "{uri}"
        );
    }
    assert_eq!(
        call(&state, post(r#"{"user_id": 3}"#)).await.0,
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn read_only_server_refuses_writes() {
    let state = authed(rankd::auth::Auth::ReadOnly);
    for req in writes() {
        let (status, body) = call(&state, with_token(req, TOKEN)).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(&body[..], br#"{"error":"forbidden"}"#);
    }
    assert_eq!(state.engine.n_items(), 300);
    assert_eq!(call(&state, get("/health")).await.0, StatusCode::OK);
}

fn from(mut req: HttpRequest<Body>, ip: [u8; 4]) -> HttpRequest<Body> {
    req.extensions_mut()
        .insert(axum::extract::ConnectInfo(std::net::SocketAddr::from((
            ip, 40000,
        ))));
    req
}

/// Repeated wrong tokens lock that address out (429, the token not even
/// compared, so the right one is refused too); other addresses and routes
/// that need no token are unaffected; the metrics count it.
#[tokio::test]
async fn failed_attempts_lock_the_address_out() {
    use rankd::auth::{FailureLimiter, LimiterConfig};
    let token = rankd::auth::Token::new(TOKEN).unwrap();
    let state = Arc::new(
        AppState::new(engine(), Executor::Inline)
            .with_auth(rankd::auth::Auth::token(token, false))
            .with_limiter(FailureLimiter::new(LimiterConfig {
                max_failures: 3,
                base_lockout: std::time::Duration::from_secs(60),
                ..LimiterConfig::default()
            })),
    );
    let attacker = [10, 0, 0, 1];
    let delete = |id: u32| {
        HttpRequest::delete(format!("/items/{id}"))
            .body(Body::empty())
            .unwrap()
    };
    for _ in 0..3 {
        let req = from(with_token(delete(1), "wrong-token-0123456789abc"), attacker);
        assert_eq!(call(&state, req).await.0, StatusCode::UNAUTHORIZED);
    }
    let resp = router(Arc::clone(&state))
        .oneshot(from(with_token(delete(1), TOKEN), attacker))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    let retry: u64 = resp.headers()["retry-after"]
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!((59..=60).contains(&retry), "{retry}");
    assert!(state.engine.items().contains(1));
    // Another address is not affected, and its success does not unlock the
    // first.
    let (status, _) = call(&state, from(with_token(delete(1), TOKEN), [10, 0, 0, 2])).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(&state, from(with_token(delete(2), TOKEN), attacker)).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    // Reads need no token here and stay open to the locked-out address.
    let (status, body) = call(&state, from(get("/metrics"), attacker)).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(body).unwrap();
    for line in [
        "rankd_auth_failures_total 3",
        "rankd_auth_lockouts_total 1",
        "rankd_auth_throttled_total 2",
        "rankd_auth_token_rotations_total 0",
    ] {
        assert!(text.contains(line), "{line}\n{text}");
    }
}

fn named_clients(limiter: rankd::auth::LimiterConfig) -> Arc<AppState> {
    use rankd::auth::{Auth, FailureLimiter, TokenFile, TokenSet};
    let file = TokenFile::parse(
        r#"{"tokens": [
            {"name": "ingest", "token": "ingest-token-0123456789", "scopes": ["write"]},
            {"name": "dash", "token": "dash-token-0123456789ab", "scopes": ["read"]},
            {"name": "ops", "token": "ops-token-0123456789abc", "scopes": ["read", "write", "admin"]}
        ]}"#,
    )
    .unwrap();
    Arc::new(
        AppState::new(engine(), Executor::Inline)
            .with_auth(Auth::Token {
                tokens: Arc::new(TokenSet::from_clients(file.clients)),
                reads: true,
            })
            .with_limiter(FailureLimiter::new(limiter)),
    )
}

const INGEST: &str = "ingest:ingest-token-0123456789";
const DASH: &str = "dash:dash-token-0123456789ab";
const OPS: &str = "ops:ops-token-0123456789abc";

/// Each named client reaches exactly the routes of its scopes; a valid
/// credential without the scope gets 403, not 401.
#[tokio::test]
async fn named_clients_reach_only_their_scopes() {
    let state = named_clients(rankd::auth::LimiterConfig::default());
    // writes(): insert, delete, snapshot (404: no snapshot path).
    let expect = [
        (
            INGEST,
            [StatusCode::OK, StatusCode::OK, StatusCode::FORBIDDEN],
        ),
        (DASH, [StatusCode::FORBIDDEN; 3]),
        (
            OPS,
            [StatusCode::OK, StatusCode::NOT_FOUND, StatusCode::NOT_FOUND],
        ),
    ];
    for (who, want) in expect {
        let mut got = Vec::new();
        for req in writes() {
            got.push(call(&state, with_token(req, who)).await.0);
        }
        // ops deletes item 5 after ingest did: 404 from the handler.
        assert_eq!(got, want, "{who}");
    }
    for (who, want) in [
        (INGEST, StatusCode::FORBIDDEN),
        (DASH, StatusCode::OK),
        (OPS, StatusCode::OK),
    ] {
        assert_eq!(call(&state, with_token(get("/health"), who)).await.0, want);
    }
    // The bare token of a named client is not a credential.
    assert_eq!(
        call(
            &state,
            with_token(get("/health"), "dash-token-0123456789ab")
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(state.engine.n_items(), 301);
}

/// Wrong secrets for a named client lock out that name from every
/// address, and only it; unnamed guesses lock out only their address.
#[tokio::test]
async fn failed_attempts_are_keyed_by_client_name() {
    let state = named_clients(rankd::auth::LimiterConfig {
        max_failures: 3,
        base_lockout: std::time::Duration::from_secs(60),
        ..rankd::auth::LimiterConfig::default()
    });
    let (a, b, c) = ([10, 0, 0, 1], [10, 0, 0, 2], [10, 0, 0, 3]);
    let health = |token: &str, ip| from(with_token(get("/health"), token), ip);
    for _ in 0..3 {
        let (status, _) = call(&state, health("ops:not-the-ops-token-xyz", a)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }
    // ops is locked out wherever it comes from, its right token included.
    assert_eq!(
        call(&state, health(OPS, b)).await.0,
        StatusCode::TOO_MANY_REQUESTS
    );
    // Other clients behind the attacker's address are not.
    assert_eq!(call(&state, health(DASH, a)).await.0, StatusCode::OK);
    // Guesses that name no client count against the address.
    for _ in 0..3 {
        let (status, _) = call(&state, health("nobody:guess-guess-guess", c)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }
    assert_eq!(
        call(&state, health(DASH, c)).await.0,
        StatusCode::OK,
        "a named credential is keyed by its name, not the address"
    );
    assert_eq!(
        call(&state, health("guess-guess-guess-guess", c)).await.0,
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        call(&state, health("guess-guess-guess-guess", b)).await.0,
        StatusCode::UNAUTHORIZED
    );
}

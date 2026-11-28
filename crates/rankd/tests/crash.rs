//! Kill -9 tests: the real `rankd serve` binary is started with a snapshot
//! and a write-ahead log, sent inserts and deletes over HTTP, killed with
//! SIGKILL (no shutdown snapshot), and started again. Every write it
//! acknowledged must be there after the restart.

#![cfg(unix)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TOKEN: &str = "crash-test-token-0123456789";
const TRAINED: u64 = 300;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rankd-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct Server {
    child: Child,
    addr: SocketAddr,
    log: Arc<Mutex<Vec<String>>>,
}

impl Server {
    fn start(dir: &Path, extra: &[&str]) -> Self {
        Self::start_with(dir, extra, true)
    }

    /// `env_token`: pass [`TOKEN`] in `RANKD_AUTH_TOKEN` (otherwise `extra`
    /// names a token file).
    fn start_with(dir: &Path, extra: &[&str], env_token: bool) -> Self {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_rankd"));
        cmd.args(["serve", "--artifacts"])
            .arg(fixture())
            .args(["--addr", "127.0.0.1:0", "--io-threads", "2", "--snapshot"])
            .arg(dir.join("catalog.snap"))
            .args(extra)
            .env_remove("RANKD_AUTH_TOKEN")
            .env_remove("RANKD_AUTH_TOKEN_FILE");
        if env_token {
            cmd.env("RANKD_AUTH_TOKEN", TOKEN);
        }
        let mut child = cmd
            .env("NO_COLOR", "1")
            .env("RUST_LOG", "info")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("starting rankd");
        let stderr = child.stderr.take().unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let log = Arc::clone(&log);
            // Keeps draining stderr for the server's lifetime.
            std::thread::spawn(move || {
                for line in BufReader::new(stderr).lines() {
                    let Ok(line) = line else { break };
                    if let Some(rest) = line.split("listening addr=").nth(1) {
                        let addr = rest.split_whitespace().next().unwrap().to_owned();
                        let _ = tx.send(addr);
                    }
                    log.lock().unwrap().push(line);
                }
            });
        }
        let addr = rx
            .recv_timeout(Duration::from_secs(60))
            .unwrap_or_else(|_| panic!("server did not start: {:?}", log.lock().unwrap()))
            .parse()
            .unwrap();
        Self { child, addr, log }
    }

    /// SIGKILL: no shutdown handler, no final snapshot.
    fn kill9(mut self) -> Vec<String> {
        self.child.kill().unwrap();
        self.child.wait().unwrap();
        std::mem::take(&mut *self.log.lock().unwrap())
    }

    fn log_contains(&self, needle: &str) -> bool {
        self.log.lock().unwrap().iter().any(|l| l.contains(needle))
    }
}

/// A test that panics (a failed assertion, a timeout) never reaches
/// `kill9`; without this the server it started would outlive the test run.
impl Drop for Server {
    fn drop(&mut self) {
        if let Ok(None) = self.child.try_wait() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// One HTTP/1.1 request on a fresh connection; returns status and body.
fn http(addr: SocketAddr, method: &str, path: &str, body: &str) -> std::io::Result<(u16, String)> {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
    s.set_read_timeout(Some(Duration::from_secs(30)))?;
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Authorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )?;
    let mut resp = String::new();
    s.read_to_string(&mut resp)?;
    let status = resp
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or_else(|| std::io::Error::other(format!("bad response {resp:?}")))?;
    let body = resp.split("\r\n\r\n").nth(1).unwrap_or("").to_owned();
    Ok((status, body))
}

fn insert_body(n: usize, seed: u64) -> String {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let items: Vec<String> = (0..n)
        .map(|i| {
            let e: Vec<String> = (0..64)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    format!("{:.4}", (s % 1000) as f32 / 500.0 - 1.0)
                })
                .collect();
            format!(r#"{{"embedding":[{}],"category":{}}}"#, e.join(","), i % 4)
        })
        .collect();
    format!(r#"{{"items":[{}]}}"#, items.join(","))
}

/// Ids from an acknowledged `POST /items` response.
fn ids(body: &str) -> Vec<u64> {
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    v["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect()
}

fn health(addr: SocketAddr) -> serde_json::Value {
    let (status, body) = http(addr, "GET", "/health", "").unwrap();
    assert_eq!(status, 200);
    serde_json::from_str(&body).unwrap()
}

/// Acknowledged inserts and deletes, checked against a restarted server.
#[derive(Default)]
struct Acked {
    inserted: Vec<u64>,
    deleted: Vec<u64>,
    /// Deletes sent but not acknowledged (the server may have applied them
    /// before it died).
    attempted: Vec<u64>,
}

impl Acked {
    /// Every acknowledged insert is present (deleting it succeeds, unless it
    /// was deleted) and every acknowledged delete is in effect. Consumes the
    /// check: it deletes items.
    fn verify(&self, addr: SocketAddr) {
        let h = health(addr);
        let inserted = h["inserted_items"].as_u64().unwrap();
        let max = self.inserted.iter().max().map_or(0, |&m| m + 1 - TRAINED);
        assert!(
            inserted >= max,
            "acknowledged ids up to {} but the restarted server has {inserted} inserted items",
            max + TRAINED - 1
        );
        for &id in &self.deleted {
            let (status, body) = http(addr, "DELETE", &format!("/items/{id}"), "").unwrap();
            assert_eq!(status, 404, "acknowledged delete of {id} lost");
            assert!(body.contains("already deleted"), "{id}: {body}");
        }
        for &id in self
            .inserted
            .iter()
            .filter(|id| !self.deleted.contains(id) && !self.attempted.contains(id))
        {
            let (status, body) = http(addr, "DELETE", &format!("/items/{id}"), "").unwrap();
            assert_eq!(status, 200, "acknowledged insert of {id} lost: {body}");
        }
    }
}

#[test]
fn kill9_loses_no_acknowledged_write() {
    let dir = temp_dir("crash-seq");
    let args = ["--snapshot-interval-s", "0", "--wal-fsync", "always"];
    let server = Server::start(&dir, &args);
    let mut acked = Acked::default();
    for batch in 0..20 {
        let (status, body) = http(server.addr, "POST", "/items", &insert_body(5, batch)).unwrap();
        assert_eq!(status, 200, "{body}");
        acked.inserted.extend(ids(&body));
        if batch % 2 == 1 {
            // Delete one inserted and one trained item.
            for id in [acked.inserted[batch as usize * 3], batch * 7] {
                let (status, _) = http(server.addr, "DELETE", &format!("/items/{id}"), "").unwrap();
                assert_eq!(status, 200);
                acked.deleted.push(id);
            }
        }
    }
    server.kill9();

    let server = Server::start(&dir, &args);
    let h = health(server.addr);
    assert_eq!(h["inserted_items"], 100);
    assert_eq!(h["deleted_items"], 20);
    assert_eq!(h["items"], TRAINED + 100 - 20);
    assert!(server.log_contains("applied=40"), "{:?}", server.log);
    acked.verify(server.addr);
    server.kill9();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Writers run concurrently with periodic snapshots (which cut the log
/// back) and the server is killed mid-stream, three times in a row.
#[test]
fn kill9_during_concurrent_writes_and_snapshots() {
    let dir = temp_dir("crash-conc");
    let args = [
        "--snapshot-interval-s",
        "1",
        "--wal-fsync",
        "always",
        "--merge-threshold",
        "64",
    ];
    let acked = Arc::new(Mutex::new(Acked::default()));
    for round in 0..3u64 {
        let server = Server::start(&dir, &args);
        let addr = server.addr;
        let stop = Arc::new(AtomicBool::new(false));
        let writers: Vec<_> = (0..4u64)
            .map(|w| {
                let (acked, stop) = (Arc::clone(&acked), Arc::clone(&stop));
                std::thread::spawn(move || {
                    let mut i = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        i += 1;
                        // Below merge throughput, so inserts are not
                        // refused for backpressure.
                        std::thread::sleep(Duration::from_millis(2));
                        let seed = round * 1_000_000 + w * 10_000 + i;
                        // Errors once the server is gone are expected; only
                        // acknowledged writes count.
                        let Ok((200, body)) = http(addr, "POST", "/items", &insert_body(3, seed))
                        else {
                            continue;
                        };
                        let new = ids(&body);
                        acked.lock().unwrap().inserted.extend(&new);
                        if i.is_multiple_of(3) {
                            let id = new[0];
                            if let Ok((200, _)) = http(addr, "DELETE", &format!("/items/{id}"), "")
                            {
                                acked.lock().unwrap().deleted.push(id);
                            } else {
                                acked.lock().unwrap().attempted.push(id);
                            }
                        }
                    }
                })
            })
            .collect();
        // Long enough for a periodic snapshot (and a log truncation) to
        // happen while writes continue.
        let start = Instant::now();
        while !server.log_contains("reason=\"periodic\"")
            && start.elapsed() < Duration::from_secs(10)
        {
            std::thread::sleep(Duration::from_millis(50));
        }
        std::thread::sleep(Duration::from_millis(300 + 137 * round));
        let log = server.kill9();
        stop.store(true, Ordering::Relaxed);
        for w in writers {
            w.join().unwrap();
        }
        assert!(
            log.iter().any(|l| l.contains("reason=\"periodic\"")),
            "no periodic snapshot during the run"
        );
        let n = acked.lock().unwrap().inserted.len();
        eprintln!("round {round}: {n} acknowledged inserts so far");
        assert!(n > 0, "no write was acknowledged");
    }
    let server = Server::start(&dir, &args);
    acked.lock().unwrap().verify(server.addr);
    server.kill9();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Without a token the write routes are refused; reads stay open.
#[test]
fn writes_need_the_token() {
    let dir = temp_dir("crash-auth");
    let server = Server::start(&dir, &["--snapshot-interval-s", "0"]);
    let addr = server.addr;
    let raw = |auth: &str| {
        let mut s = TcpStream::connect(addr).unwrap();
        let body = insert_body(1, 1);
        write!(
            s,
            "POST /items HTTP/1.1\r\nHost: t\r\nConnection: close\r\n{auth}\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };
    let missing = raw("");
    let wrong = raw("Authorization: Bearer crash-test-token-0123456780\r\n");
    for resp in [&missing, &wrong] {
        assert!(resp.starts_with("HTTP/1.1 401"), "{resp}");
        assert!(resp.contains(r#"{"error":"unauthorized"}"#), "{resp}");
    }
    // Identical bodies: nothing tells the two cases apart.
    assert_eq!(
        missing.split("\r\n\r\n").nth(1),
        wrong.split("\r\n\r\n").nth(1)
    );
    assert!(raw(&format!("Authorization: Bearer {TOKEN}\r\n")).starts_with("HTTP/1.1 200"));
    assert_eq!(health(addr)["inserted_items"], 1);
    // The token is not on the command line.
    let ps = Command::new("ps")
        .args(["-ww", "-o", "args=", "-p", &server.child.id().to_string()])
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&ps.stdout).contains(TOKEN));
    server.kill9();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Sends `DELETE /items/{id}` with `token`; returns the status.
fn delete_with(addr: SocketAddr, id: u64, token: &str) -> u16 {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "DELETE /items/{id} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\
         Authorization: Bearer {token}\r\nContent-Length: 0\r\n\r\n"
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    resp.split_whitespace().nth(1).unwrap().parse().unwrap()
}

fn wait_for(what: &str, mut f: impl FnMut() -> bool) {
    let start = Instant::now();
    while !f() {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "timed out: {what}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The token file is re-read on SIGHUP and when it changes on disk; the old
/// token keeps working for the grace period, then stops; a broken file is
/// ignored.
#[test]
fn token_rotation_without_restart() {
    const NEW: &str = "rotated-token-abcdefghijkl";
    const NEWER: &str = "rotated-again-mnopqrstuvwx";
    let dir = temp_dir("crash-rotate");
    let token_file = dir.join("token");
    let replace = |text: &str| {
        let tmp = dir.join("token.tmp");
        std::fs::write(&tmp, text).unwrap();
        std::fs::rename(&tmp, &token_file).unwrap();
    };
    replace(&format!("{TOKEN}\n"));
    let tf = token_file.to_str().unwrap().to_owned();
    // No polling: only SIGHUP reloads.
    let server = Server::start_with(
        &dir,
        &[
            "--snapshot-interval-s",
            "0",
            "--auth-token-file",
            &tf,
            "--auth-token-grace-s",
            "2",
            "--auth-token-poll-ms",
            "0",
        ],
        false,
    );
    let addr = server.addr;
    let pid = server.child.id().to_string();
    let hup = || {
        let ok = Command::new("kill").args(["-HUP", &pid]).status().unwrap();
        assert!(ok.success());
    };
    assert_eq!(delete_with(addr, 1, TOKEN), 200);
    replace(&format!("{NEW}\n"));
    // Not polled: the new token is unknown until the signal.
    assert_eq!(delete_with(addr, 2, NEW), 401);
    hup();
    wait_for("rotation on SIGHUP", || {
        server.log_contains("auth token rotated")
    });
    let rotated = Instant::now();
    assert_eq!(delete_with(addr, 2, NEW), 200);
    // The old token during the grace period, then not.
    assert_eq!(delete_with(addr, 3, TOKEN), 200);
    std::thread::sleep(
        Duration::from_secs(2).saturating_sub(rotated.elapsed()) + Duration::from_millis(200),
    );
    assert_eq!(delete_with(addr, 4, TOKEN), 401);
    assert_eq!(delete_with(addr, 4, NEW), 200);
    // A broken file is reported and ignored; the server keeps running.
    replace("short\n");
    hup();
    wait_for("failed reload", || {
        server.log_contains("auth token reload failed")
    });
    assert_eq!(delete_with(addr, 5, NEW), 200);
    server.kill9();

    // With polling, a changed file is picked up without a signal.
    replace(&format!("{NEW}\n"));
    let server = Server::start_with(
        &dir,
        &[
            "--snapshot-interval-s",
            "0",
            "--auth-token-file",
            &tf,
            "--auth-token-grace-s",
            "0",
            "--auth-token-poll-ms",
            "50",
        ],
        false,
    );
    let addr = server.addr;
    assert_eq!(delete_with(addr, 6, NEW), 200);
    replace(&format!("{NEWER}\n"));
    wait_for("rotation by polling", || {
        server.log_contains("auth token rotated")
    });
    assert_eq!(delete_with(addr, 7, NEWER), 200);
    // No grace period: the old token is refused at once.
    assert_eq!(delete_with(addr, 8, NEW), 401);
    let (_, metrics) = http(addr, "GET", "/metrics", "").unwrap();
    assert!(
        metrics.contains("rankd_auth_token_rotations_total 1"),
        "{metrics}"
    );
    server.kill9();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Repeated wrong tokens from one address lock it out with 429, the right
/// token included, over the real server.
#[test]
fn failed_attempts_are_rate_limited() {
    let dir = temp_dir("crash-ratelimit");
    let server = Server::start(
        &dir,
        &["--snapshot-interval-s", "0", "--auth-max-failures", "5"],
    );
    let addr = server.addr;
    for _ in 0..5 {
        assert_eq!(delete_with(addr, 1, "wrong-token-0123456789abc"), 401);
    }
    assert_eq!(delete_with(addr, 1, TOKEN), 429);
    // Reads are open on this server and not affected.
    assert_eq!(health(addr)["deleted_items"], 0);
    std::thread::sleep(Duration::from_millis(1100));
    assert_eq!(delete_with(addr, 1, TOKEN), 200);
    server.kill9();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A test that fails while its server runs does not leave the server
/// behind: `Server` kills its child on drop.
#[test]
fn a_failing_test_does_not_leak_its_server() {
    let dir = temp_dir("crash-leak");
    let pid = Arc::new(Mutex::new(0u32));
    let seen = Arc::clone(&pid);
    let d = dir.clone();
    let result = std::panic::catch_unwind(move || {
        let server = Server::start(&d, &["--snapshot-interval-s", "0"]);
        *seen.lock().unwrap() = server.child.id();
        panic!("a failed assertion");
    });
    assert!(result.is_err());
    let pid = pid.lock().unwrap().to_string();
    assert_ne!(pid, "0");
    let alive = Command::new("kill").args(["-0", &pid]).status().unwrap();
    assert!(!alive.success(), "server {pid} still running");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With the f32 vectors in a file (`--vectors on-disk`), merges run during
/// the writes, and a kill -9 still loses nothing; the restart rebuilds the
/// vector file from the snapshot.
#[test]
fn kill9_with_vectors_on_disk() {
    let dir = temp_dir("crash-ondisk");
    let vdir = dir.join("vectors");
    std::fs::create_dir_all(&vdir).unwrap();
    let vdir_arg = vdir.to_str().unwrap();
    let args = [
        "--snapshot-interval-s",
        "0",
        "--quantization",
        "sq8",
        "--vectors",
        "on-disk",
        "--vector-dir",
        vdir_arg,
        "--merge-threshold",
        "16",
    ];
    let server = Server::start(&dir, &args);
    let h = health(server.addr);
    assert_eq!(h["index"]["vectors"]["storage"], "on-disk", "{h}");
    let mut acked = Acked::default();
    for batch in 0..12 {
        let (status, body) = http(server.addr, "POST", "/items", &insert_body(5, batch)).unwrap();
        assert_eq!(status, 200, "{body}");
        acked.inserted.extend(ids(&body));
        let id = batch * 11;
        let (status, _) = http(server.addr, "DELETE", &format!("/items/{id}"), "").unwrap();
        assert_eq!(status, 200);
        acked.deleted.push(id);
    }
    let (status, body) = http(server.addr, "GET", "/recommend?user_id=3&k=5", "").unwrap();
    assert_eq!(status, 200, "{body}");
    server.kill9();
    // A kill -9 between a vector file's creation and its unlinking leaves
    // it behind; start-up removes such files (here, one planted for a
    // process id that cannot be running).
    let stale = vdir.join(format!(".rankd-vectors-{}-0", i32::MAX));
    std::fs::write(&stale, b"left by a killed process").unwrap();
    let server = Server::start(&dir, &args);
    assert!(!stale.exists(), "start-up kept a stale vector file");
    let h = health(server.addr);
    assert_eq!(h["inserted_items"], 60);
    assert_eq!(h["index"]["vectors"]["storage"], "on-disk");
    acked.verify(server.addr);
    let (status, _) = http(server.addr, "POST", "/snapshot", "").unwrap();
    assert_eq!(status, 200);
    server.kill9();
    // Vector files are unlinked once open, and a start-up removes any that
    // a kill landing in between left behind: once the next server is up,
    // the directory is empty.
    let server = Server::start(&dir, &args);
    assert_eq!(std::fs::read_dir(&vdir).unwrap().count(), 0);
    server.kill9();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--vectors on-disk` without codes to walk on is refused at start-up
/// with a message naming the missing flag.
#[test]
fn vectors_on_disk_without_quantization_is_refused() {
    let out = Command::new(env!("CARGO_BIN_EXE_rankd"))
        .args(["serve", "--artifacts"])
        .arg(fixture())
        .args(["--addr", "127.0.0.1:0", "--vectors", "on-disk"])
        .env_remove("RANKD_AUTH_TOKEN")
        .env_remove("RANKD_AUTH_TOKEN_FILE")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--quantization"), "{err}");
    let out = Command::new(env!("CARGO_BIN_EXE_rankd"))
        .args(["serve", "--artifacts"])
        .arg(fixture())
        .args(["--addr", "127.0.0.1:0", "--vector-dir", "/nonexistent"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--vectors on-disk"));
}

/// A JSON token file of named clients on the real binary: writes are
/// logged with the client's name, two rotations within one grace period
/// keep both earlier credentials working, and a file rewritten in place
/// is not taken while it is half-written.
#[test]
fn named_tokens_rotation_and_half_written_files() {
    let file = |ingest: &str| {
        format!(
            r#"{{"tokens": [
  {{"name": "ingest", "token": "{ingest}", "scopes": ["write"]}},
  {{"name": "ops", "token": "ops-token-0123456789abc", "scopes": ["write", "admin"]}}
]}}
"#
        )
    };
    let dir = temp_dir("crash-named");
    let token_file = dir.join("tokens.json");
    let replace = |text: &str| {
        let tmp = dir.join("tokens.tmp");
        std::fs::write(&tmp, text).unwrap();
        std::fs::rename(&tmp, &token_file).unwrap();
    };
    replace(&file("ingest-token-generation-1"));
    let tf = token_file.to_str().unwrap().to_owned();
    let server = Server::start_with(
        &dir,
        &[
            "--snapshot-interval-s",
            "0",
            "--auth-token-file",
            &tf,
            "--auth-token-grace-s",
            "30",
            "--auth-token-poll-ms",
            "0",
        ],
        false,
    );
    let addr = server.addr;
    let pid = server.child.id().to_string();
    let hup = || {
        let ok = Command::new("kill").args(["-HUP", &pid]).status().unwrap();
        assert!(ok.success());
    };
    let rotations = |n: usize| {
        let log = server.log.lock().unwrap();
        log.iter()
            .filter(|l| l.contains("auth token rotated"))
            .count()
            >= n
    };
    assert_eq!(
        delete_with(addr, 1, "ingest:ingest-token-generation-1"),
        200
    );
    assert_eq!(delete_with(addr, 2, "ingest-token-generation-1"), 401);
    wait_for("client name in the write log", || {
        let log = server.log.lock().unwrap();
        log.iter()
            .any(|l| l.contains("item deleted") && l.contains("ingest") && l.contains("id=1"))
    });
    // Two rotations in a row: generations 1 and 2 both stay valid.
    replace(&file("ingest-token-generation-2"));
    hup();
    wait_for("first rotation", || rotations(1));
    replace(&file("ingest-token-generation-3"));
    hup();
    wait_for("second rotation", || rotations(2));
    for (id, generation) in [(3, 1), (4, 2), (5, 3)] {
        let token = format!("ingest:ingest-token-generation-{generation}");
        assert_eq!(
            delete_with(addr, id, &token),
            200,
            "generation {generation}"
        );
    }
    // Rewritten in place, and left half-written for longer than the
    // retries: ignored, the current credentials stay.
    let next = file("ingest-token-generation-4");
    std::fs::write(&token_file, &next[..next.len() / 2]).unwrap();
    hup();
    wait_for("refused half-written file", || {
        server.log_contains("auth token reload failed")
    });
    assert!(server.log_contains("incomplete"), "{:?}", server.log);
    assert_eq!(
        delete_with(addr, 6, "ingest:ingest-token-generation-3"),
        200
    );
    // Rewritten in place and completed while the server waits: taken.
    std::fs::write(&token_file, &next[..next.len() / 2]).unwrap();
    hup();
    std::thread::sleep(Duration::from_millis(150));
    std::fs::write(&token_file, &next).unwrap();
    wait_for("third rotation", || rotations(3));
    assert_eq!(
        delete_with(addr, 7, "ingest:ingest-token-generation-4"),
        200
    );
    // ops can save a snapshot; ingest cannot.
    let snapshot = |token: &str| {
        let mut s = TcpStream::connect(addr).unwrap();
        write!(
            s,
            "POST /snapshot HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\
             Authorization: Bearer {token}\r\nContent-Length: 0\r\n\r\n"
        )
        .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp.split_whitespace().nth(1).unwrap().to_owned()
    };
    assert_eq!(snapshot("ingest:ingest-token-generation-4"), "403");
    assert_eq!(snapshot("ops:ops-token-0123456789abc"), "200");
    assert!(server.log_contains("snapshot requested"));
    server.kill9();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--auth-token-grace-s` at its maximum: the reload used to overflow
/// `Instant` and panic inside the blocking task, so the new token was never
/// installed (and nothing was logged). Now the old one simply never expires.
#[test]
fn a_huge_token_grace_period_still_rotates() {
    const NEW: &str = "rotated-token-abcdefghijkl";
    let dir = temp_dir("crash-huge-grace");
    let token_file = dir.join("token");
    std::fs::write(&token_file, format!("{TOKEN}\n")).unwrap();
    let tf = token_file.to_str().unwrap().to_owned();
    let max = u64::MAX.to_string();
    let server = Server::start_with(
        &dir,
        &[
            "--snapshot-interval-s",
            "0",
            "--auth-token-file",
            &tf,
            "--auth-token-grace-s",
            &max,
            "--auth-token-poll-ms",
            "50",
        ],
        false,
    );
    let addr = server.addr;
    let tmp = dir.join("token.tmp");
    std::fs::write(&tmp, format!("{NEW}\n")).unwrap();
    std::fs::rename(&tmp, &token_file).unwrap();
    wait_for("rotation by polling", || {
        server.log_contains("auth token rotated")
    });
    assert_eq!(delete_with(addr, 1, NEW), 200);
    assert_eq!(delete_with(addr, 2, TOKEN), 200);
    assert!(!server.log_contains("panicked"));
    server.kill9();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A merge threshold above `--max-unmerged` would refuse every insert
/// forever (503) without ever starting a merge: refused at start-up.
#[test]
fn serve_refuses_a_merge_threshold_above_max_unmerged() {
    let out = Command::new(env!("CARGO_BIN_EXE_rankd"))
        .args(["serve", "--artifacts"])
        .arg(fixture())
        .args(["--addr", "127.0.0.1:0", "--insecure-open-writes"])
        .args(["--merge-threshold", "5000", "--max-unmerged", "4096"])
        .env_remove("RANKD_AUTH_TOKEN")
        .env_remove("RANKD_AUTH_TOKEN_FILE")
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("merge threshold (5000) is above the limit on unmerged items (4096)"),
        "{stderr}"
    );
}

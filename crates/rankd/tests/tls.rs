//! HTTPS: a self-signed certificate generated at test time, the server's
//! TLS listener in-process and on the real binary, clients that trust the
//! certificate, one that does not, and one that speaks plain HTTP;
//! replacing the certificate while serving (and refusing bad pairs); and
//! `rankd health --tls`.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use rankd::auth::{Auth, ReloadRetry, Token};
use rankd::server::{AppState, Executor};
use rankd::tls::{CertReload, CertResolver};
use rankd::{Engine, EngineConfig};
use rustls::pki_types::{CertificateDer, ServerName};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const TOKEN: &str = "tls-test-token-0123456789";

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rankd-tls-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A self-signed certificate for localhost and 127.0.0.1, written as PEM;
/// returns the certificate's DER for the client's trust store.
fn self_signed(dir: &Path) -> (PathBuf, PathBuf, CertificateDer<'static>) {
    let ck =
        rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
    let (cert, key) = (dir.join("cert.pem"), dir.join("key.pem"));
    std::fs::write(&cert, ck.cert.pem()).unwrap();
    std::fs::write(&key, ck.signing_key.serialize_pem()).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    (cert, key, ck.cert.der().clone())
}

fn client(trusted: Option<&CertificateDer<'static>>) -> tokio_rustls::TlsConnector {
    let mut roots = rustls::RootCertStore::empty();
    if let Some(c) = trusted {
        roots.add(c.clone()).unwrap();
    }
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    tokio_rustls::TlsConnector::from(Arc::new(config))
}

/// One HTTPS request on a fresh connection; returns the raw response.
async fn https(
    addr: SocketAddr,
    connector: &tokio_rustls::TlsConnector,
    request: &str,
) -> std::io::Result<String> {
    let tcp = TcpStream::connect(addr).await?;
    let name = ServerName::try_from("localhost").unwrap();
    let mut tls = connector.connect(name, tcp).await?;
    tls.write_all(request.as_bytes()).await?;
    let mut out = Vec::new();
    // The server may close without a close_notify after the response.
    let _ = tokio::time::timeout(Duration::from_secs(10), tls.read_to_end(&mut out)).await;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn get(path: &str, token: Option<&str>) -> String {
    let auth = token.map_or(String::new(), |t| format!("Authorization: Bearer {t}\r\n"));
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{auth}\r\n")
}

fn delete(id: u32, token: &str) -> String {
    format!(
        "DELETE /items/{id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Authorization: Bearer {token}\r\nContent-Length: 0\r\n\r\n"
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn https_in_process() {
    let dir = temp_dir("inproc");
    let (cert, key, der) = self_signed(&dir);
    let config = rankd::tls::server_config(&cert, &key).unwrap();
    let engine = Arc::new(Engine::load(&fixture(), EngineConfig::default()).unwrap());
    let state = Arc::new(
        AppState::new(Arc::clone(&engine), Executor::Inline)
            .with_auth(Auth::token(Token::new(TOKEN).unwrap(), false)),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(rankd::server::serve_tls(
        listener,
        config,
        state,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let trusted = client(Some(&der));
    let resp = https(addr, &trusted, &get("/health", None)).await.unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    let resp = https(addr, &trusted, &get("/recommend?user_id=2&k=3", None))
        .await
        .unwrap();
    assert!(
        resp.starts_with("HTTP/1.1 200") && resp.contains("\"items\""),
        "{resp}"
    );
    // The token works over TLS (and its absence is still refused).
    let resp = https(addr, &trusted, &delete(4, "wrong-token-0123456789x"))
        .await
        .unwrap();
    assert!(resp.starts_with("HTTP/1.1 401"), "{resp}");
    let resp = https(addr, &trusted, &delete(4, TOKEN)).await.unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    assert!(!engine.items().contains(4));

    // A client that does not trust the certificate fails the handshake.
    let err = https(addr, &client(None), &get("/health", None)).await;
    assert!(err.is_err(), "{err:?}");
    // Plain HTTP to the TLS port gets no HTTP response.
    let mut plain = TcpStream::connect(addr).await.unwrap();
    plain
        .write_all(get("/health", None).as_bytes())
        .await
        .unwrap();
    let mut out = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(5), plain.read_to_end(&mut out)).await;
    assert!(!String::from_utf8_lossy(&out).contains("HTTP/1.1 200"));
    // A client that connects and never shakes hands does not stop others.
    let _silent = TcpStream::connect(addr).await.unwrap();
    let resp = https(addr, &trusted, &get("/health", None)).await.unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");

    stop_tx.send(()).unwrap();
    drop(_silent);
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .expect("server did not shut down")
        .unwrap()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bad_certificates_are_refused() {
    let dir = temp_dir("bad");
    let (cert, key, _) = self_signed(&dir);
    let other = temp_dir("bad-other");
    let (_, other_key, _) = self_signed(&other);
    assert!(rankd::tls::server_config(&cert, &other_key).is_err());
    assert!(rankd::tls::server_config(&key, &key).is_err());
    assert!(rankd::tls::server_config(&cert, &cert).is_err());
    assert!(rankd::tls::server_config(&dir.join("missing"), &key).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::remove_dir_all(&other).unwrap();
}

/// Kills the child on drop, so a failing test leaves no server behind.
struct Child(std::process::Child);

impl Drop for Child {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn the_binary_serves_https() {
    use std::io::BufRead;
    let dir = temp_dir("bin");
    let (cert, key, der) = self_signed(&dir);
    // --tls-cert without --tls-key is a usage error.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rankd"))
        .args(["serve", "--artifacts"])
        .arg(fixture())
        .arg("--tls-cert")
        .arg(&cert)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--tls-key"));

    let mut child = Child(
        std::process::Command::new(env!("CARGO_BIN_EXE_rankd"))
            .args(["serve", "--artifacts"])
            .arg(fixture())
            .args(["--addr", "127.0.0.1:0", "--io-threads", "2", "--tls-cert"])
            .arg(&cert)
            .arg("--tls-key")
            .arg(&key)
            .env_remove("RANKD_AUTH_TOKEN")
            .env_remove("RANKD_AUTH_TOKEN_FILE")
            .env("NO_COLOR", "1")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stderr = child.0.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(stderr).lines() {
            let Ok(line) = line else { break };
            if let Some(rest) = line.split("listening addr=").nth(1) {
                let _ = tx.send((rest.to_owned(), line.contains("tls=true")));
            }
        }
    });
    let (rest, tls) = rx.recv_timeout(Duration::from_secs(60)).unwrap();
    assert!(tls, "{rest}");
    let addr: SocketAddr = rest.split_whitespace().next().unwrap().parse().unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let resp = rt
        .block_on(https(addr, &client(Some(&der)), &get("/health", None)))
        .unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    drop(child);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A further self-signed certificate (a different key) in `dir`, under
/// other file names; returns (cert, key, DER).
fn another(dir: &Path, tag: &str) -> (PathBuf, PathBuf, CertificateDer<'static>) {
    let sub = dir.join(tag);
    std::fs::create_dir_all(&sub).unwrap();
    self_signed(&sub)
}

/// Replaces `dst` with `src`'s contents through a rename, as renewal tools
/// do.
fn install(src: &Path, dst: &Path) {
    let tmp = dst.with_extension("tmp");
    std::fs::copy(src, &tmp).unwrap();
    std::fs::rename(&tmp, dst).unwrap();
}

/// Sends `request` on an open connection and reads one response (headers
/// and a `Content-Length` body), leaving the connection open.
async fn exchange<S>(tls: &mut S, request: &str) -> String
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    tls.write_all(request.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = tokio::time::timeout(Duration::from_secs(10), tls.read(&mut chunk))
            .await
            .unwrap()
            .unwrap();
        assert!(
            n > 0,
            "connection closed: {}",
            String::from_utf8_lossy(&buf)
        );
        buf.extend_from_slice(&chunk[..n]);
        let text = String::from_utf8_lossy(&buf);
        if let Some(end) = text.find("\r\n\r\n") {
            let len: usize = text[..end]
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse().unwrap())
                })
                .unwrap_or(0);
            if buf.len() >= end + 4 + len {
                return text.into_owned();
            }
        }
    }
}

fn quick() -> ReloadRetry {
    ReloadRetry {
        attempts: 3,
        delay: Duration::from_millis(10),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn certificate_reload_in_process() {
    let dir = temp_dir("reload");
    let (cert, key, old) = self_signed(&dir);
    let (new_cert, new_key, new) = another(&dir, "new");
    let (stray_cert, _, _) = another(&dir, "stray");
    let resolver = Arc::new(
        CertResolver::from_files(&cert, &key)
            .unwrap()
            .with_retry(quick()),
    );
    let config = rankd::tls::config_with(Arc::clone(&resolver)).unwrap();
    let engine = Arc::new(Engine::load(&fixture(), EngineConfig::default()).unwrap());
    let state = Arc::new(
        AppState::new(Arc::clone(&engine), Executor::Inline).with_tls(Arc::clone(&resolver)),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(rankd::server::serve_tls(
        listener,
        config,
        state,
        async move {
            let _ = stop_rx.await;
        },
    ));
    let (trusts_old, trusts_new) = (client(Some(&old)), client(Some(&new)));
    let keep_alive = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";

    // A connection made with the old certificate, kept open.
    let tcp = TcpStream::connect(addr).await.unwrap();
    let mut open = trusts_old
        .connect(ServerName::try_from("localhost").unwrap(), tcp)
        .await
        .unwrap();
    let resp = exchange(&mut open, keep_alive).await;
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    assert!(
        https(addr, &trusts_new, &get("/health", None))
            .await
            .is_err()
    );

    // A certificate whose key is still the old one: refused, old one kept.
    install(&new_cert, &cert);
    let r = Arc::clone(&resolver);
    let err = tokio::task::spawn_blocking(move || r.reload())
        .await
        .unwrap()
        .unwrap_err();
    assert!(format!("{err:#}").contains("valid pair"), "{err:#}");
    let resp = https(addr, &trusts_old, &get("/health", None))
        .await
        .unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");

    // A truncated certificate: refused, old one kept.
    let pem = std::fs::read_to_string(&new_cert).unwrap();
    std::fs::write(&cert, &pem[..pem.len() * 2 / 3]).unwrap();
    install(&new_key, &key);
    let r = Arc::clone(&resolver);
    assert!(
        tokio::task::spawn_blocking(move || r.reload())
            .await
            .unwrap()
            .is_err()
    );
    let resp = https(addr, &trusts_old, &get("/health", None))
        .await
        .unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    // A key file that holds a certificate: refused.
    install(&new_cert, &cert);
    install(&stray_cert, &key);
    let r = Arc::clone(&resolver);
    assert!(
        tokio::task::spawn_blocking(move || r.reload())
            .await
            .unwrap()
            .is_err()
    );
    assert_eq!(resolver.chain()[0], old);

    // The complete new pair, picked up because the files changed.
    install(&new_key, &key);
    let r = Arc::clone(&resolver);
    let done = tokio::task::spawn_blocking(move || r.reload_if_changed())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(done, Some(CertReload::Replaced));
    let resp = https(addr, &trusts_new, &get("/health", None))
        .await
        .unwrap();
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    // The same client config, which holds tickets from earlier
    // connections: the swap emptied the server's session cache, so it
    // cannot resume and the full handshake shows it the new certificate.
    let err = https(addr, &trusts_old, &get("/health", None)).await;
    assert!(err.is_err(), "{err:?}");
    // The connection made before the swap still works.
    let resp = exchange(&mut open, keep_alive).await;
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    // Counted in /metrics.
    let resp = https(addr, &trusts_new, &get("/metrics", None))
        .await
        .unwrap();
    assert!(resp.contains("rankd_tls_cert_reloads_total 1\n"), "{resp}");
    assert!(
        resp.contains("rankd_tls_cert_reload_failures_total 3\n"),
        "{resp}"
    );

    drop(open);
    stop_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .expect("server did not shut down")
        .unwrap()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Starts `rankd serve` over TLS with `extra` flags; returns the child and
/// its address, and a channel of its later log lines.
fn spawn_tls_server(
    cert: &Path,
    key: &Path,
    extra: &[&str],
) -> (Child, SocketAddr, std::sync::mpsc::Receiver<String>) {
    use std::io::BufRead;
    let mut child = Child(
        std::process::Command::new(env!("CARGO_BIN_EXE_rankd"))
            .args(["serve", "--artifacts"])
            .arg(fixture())
            .args(["--addr", "127.0.0.1:0", "--io-threads", "2", "--tls-cert"])
            .arg(cert)
            .arg("--tls-key")
            .arg(key)
            .args(extra)
            .env_remove("RANKD_AUTH_TOKEN")
            .env_remove("RANKD_AUTH_TOKEN_FILE")
            .env("NO_COLOR", "1")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stderr = child.0.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(stderr).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let addr = loop {
        let line = rx.recv_timeout(Duration::from_secs(60)).unwrap();
        if let Some(rest) = line.split("listening addr=").nth(1) {
            break rest.split_whitespace().next().unwrap().parse().unwrap();
        }
    };
    (child, addr, rx)
}

/// Runs `rankd health` with `args`; returns whether it exited 0, and its
/// stderr.
fn health(addr: SocketAddr, args: &[&std::ffi::OsStr]) -> (bool, String) {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rankd"))
        .args(["health", "--addr", &addr.to_string()])
        .args(args)
        .env_remove("RANKD_AUTH_TOKEN")
        .env_remove("RANKD_AUTH_TOKEN_FILE")
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn health_check_over_tls() {
    let dir = temp_dir("health");
    let (cert, key, _) = self_signed(&dir);
    let (stray_cert, _, _) = another(&dir, "stray");
    let (_child, addr, _logs) = spawn_tls_server(&cert, &key, &[]);
    let os = |s: &'static str| std::ffi::OsStr::new(s);

    // Trusting the server's certificate (valid for 127.0.0.1 and localhost).
    let (ok, err) = health(addr, &[os("--tls"), os("--ca-cert"), cert.as_os_str()]);
    assert!(ok, "{err}");
    let (ok, err) = health(
        addr,
        &[
            os("--tls"),
            os("--ca-cert"),
            cert.as_os_str(),
            os("--tls-server-name"),
            os("localhost"),
        ],
    );
    assert!(ok, "{err}");
    // A name the certificate is not for.
    let (ok, _) = health(
        addr,
        &[
            os("--tls"),
            os("--ca-cert"),
            cert.as_os_str(),
            os("--tls-server-name"),
            os("example.com"),
        ],
    );
    assert!(!ok);
    // Trusting some other certificate.
    let (ok, err) = health(
        addr,
        &[os("--tls"), os("--ca-cert"), stray_cert.as_os_str()],
    );
    assert!(!ok);
    assert!(err.contains("unhealthy"), "{err}");
    // --tls with no trust configured is refused.
    let (ok, err) = health(addr, &[os("--tls")]);
    assert!(!ok);
    assert!(err.contains("--ca-cert"), "{err}");
    // Plain HTTP (the default) to the TLS port.
    let (ok, _) = health(addr, &[]);
    assert!(!ok);
    // Skipping verification works on loopback ...
    let (ok, err) = health(addr, &[os("--tls"), os("--insecure-skip-verify")]);
    assert!(ok, "{err}");
    // ... and nowhere else (checked before connecting).
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rankd"))
        .args([
            "health",
            "--addr",
            "192.0.2.1:8443",
            "--tls",
            "--insecure-skip-verify",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("loopback"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// SIGHUP makes the real binary present a new certificate to new
/// connections; a bad pair is logged and the old certificate kept.
#[cfg(unix)]
#[test]
fn the_binary_reloads_its_certificate_on_sighup() {
    let dir = temp_dir("sighup");
    let (cert, key, old) = self_signed(&dir);
    let (new_cert, new_key, new) = another(&dir, "new");
    // Polling off: only SIGHUP reloads.
    let (child, addr, logs) = spawn_tls_server(&cert, &key, &["--tls-poll-ms", "0"]);
    let hup = || {
        let ok = std::process::Command::new("kill")
            .args(["-HUP", &child.0.id().to_string()])
            .status()
            .unwrap()
            .success();
        assert!(ok);
    };
    let wait_for = |what: &str| loop {
        let line = logs.recv_timeout(Duration::from_secs(30)).unwrap();
        if line.contains(what) {
            return line;
        }
    };
    let rt = tokio::runtime::Runtime::new().unwrap();
    let ok = |trusted: &CertificateDer<'static>| {
        rt.block_on(https(addr, &client(Some(trusted)), &get("/health", None)))
            .is_ok_and(|r| r.starts_with("HTTP/1.1 200"))
    };
    let os = |s: &'static str| std::ffi::OsStr::new(s);
    assert!(ok(&old) && !ok(&new));
    let old_pem = dir.join("old.pem");
    std::fs::copy(&cert, &old_pem).unwrap();

    // Half a rotation (new certificate, old key): refused.
    install(&new_cert, &cert);
    hup();
    let line = wait_for("TLS certificate reload failed");
    assert!(line.contains("SIGHUP"), "{line}");
    assert!(ok(&old) && !ok(&new));

    // The whole rotation.
    install(&new_key, &key);
    hup();
    wait_for("TLS certificate reloaded");
    assert!(ok(&new) && !ok(&old));
    let (healthy, err) = health(addr, &[os("--tls"), os("--ca-cert"), new_cert.as_os_str()]);
    assert!(healthy, "{err}");
    let (healthy, _) = health(addr, &[os("--tls"), os("--ca-cert"), old_pem.as_os_str()]);
    assert!(!healthy);
    drop(child);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `rankd health` reads a JSON token file the way the server does and
/// presents the first client with the `read` scope (`--auth-reads`).
#[test]
fn health_check_with_named_clients() {
    let dir = temp_dir("health-named");
    let (cert, key, _) = self_signed(&dir);
    let tokens = dir.join("tokens.json");
    std::fs::write(
        &tokens,
        r#"{"tokens": [
            {"name": "deployer", "token": "deployer-secret-0123456789abcdef", "scopes": ["write"]},
            {"name": "monitor", "token": "monitor-secret-0123456789abcdef", "scopes": ["read"]}
        ]}"#,
    )
    .unwrap();
    let writers_only = dir.join("writers.json");
    std::fs::write(
        &writers_only,
        r#"{"tokens": [{"name": "deployer", "token": "deployer-secret-0123456789abcdef", "scopes": ["write"]}]}"#,
    )
    .unwrap();
    let tokens_arg = tokens.to_str().unwrap().to_owned();
    let (_child, addr, _logs) = spawn_tls_server(
        &cert,
        &key,
        &["--auth-token-file", &tokens_arg, "--auth-reads"],
    );
    let run = |token_file: Option<&Path>| {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_rankd"));
        cmd.args(["health", "--addr", &addr.to_string(), "--tls", "--ca-cert"])
            .arg(&cert)
            .env_remove("RANKD_AUTH_TOKEN")
            .env_remove("RANKD_AUTH_TOKEN_FILE");
        if let Some(f) = token_file {
            cmd.env("RANKD_AUTH_TOKEN_FILE", f);
        }
        let out = cmd.output().unwrap();
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let (ok, err) = run(Some(&tokens));
    assert!(ok, "{err}");
    // No credential: /health needs one with --auth-reads.
    let (ok, _) = run(None);
    assert!(!ok);
    // A file with no read-scoped client is refused before connecting.
    let (ok, err) = run(Some(&writers_only));
    assert!(!ok);
    assert!(err.contains("read scope"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

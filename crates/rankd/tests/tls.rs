//! HTTPS: a self-signed certificate generated at test time, the server's
//! TLS listener in-process and on the real binary, clients that trust the
//! certificate, one that does not, and one that speaks plain HTTP.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use rankd::auth::{Auth, Token};
use rankd::server::{AppState, Executor};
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

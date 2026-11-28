//! Optional TLS for the HTTP server, with rustls (ring as the crypto
//! provider; no OpenSSL).
//!
//! [`CertResolver`] holds the certificate chain and private key the server
//! presents and can replace them while it serves; [`server_config`] builds
//! a rustls configuration around one. [`TlsListener`] accepts TCP
//! connections and runs each TLS handshake on its own task (with a timeout
//! and a cap on concurrent handshakes), so a slow or silent client never
//! holds up the accept loop, and hands the finished streams to axum. Only
//! HTTP/1.1 is offered (ALPN `http/1.1`), like the plain server.
//!
//! # Certificate reload
//!
//! The server reads the certificate and key again on `SIGHUP` and when
//! either file's modification time, size or inode changes (polled every few
//! seconds), like the token file (see [`crate::auth`]). A new pair is only
//! taken if both files parse, the key matches the certificate's public key,
//! and neither file changes while they are read; otherwise both are read
//! again a few times (a renewal tool may be half-way through writing them,
//! or have written the certificate but not yet the key) and, if the pair
//! stays bad, the reload fails, is logged and counted, and the current
//! certificate keeps serving. A new pair is used for handshakes that start
//! after the swap; connections already established keep the session they
//! negotiated. Installing a new pair also empties the server's session
//! cache, so a client cannot resume a session made under the old
//! certificate (resumption skips the certificate) and its next connection
//! is a full handshake that checks the new one.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::Context;
use arc_swap::ArcSwap;
use rustls::ServerConfig;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::{
    ClientHello, ResolvesServerCert, ServerSessionMemoryCache, StoresServerSessions,
};
use rustls::sign::CertifiedKey;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc};
use tokio_rustls::TlsAcceptor;
use tokio_rustls::server::TlsStream;

use crate::auth::{FileStamp, ReloadRetry};

/// How long a client may take to complete its handshake.
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Handshakes in progress at once; further connections wait in the
/// accept queue.
pub const MAX_HANDSHAKES: usize = 1024;

/// The crypto provider for the server and the health check.
#[must_use]
pub fn provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// PEM certificates in `path` (at least one).
pub fn read_certs(path: &Path) -> anyhow::Result<Vec<CertificateDer<'static>>> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(path)
        .with_context(|| format!("reading the TLS certificate {}", path.display()))?
        .collect::<Result<_, _>>()
        .with_context(|| format!("parsing the TLS certificate {}", path.display()))?;
    anyhow::ensure!(
        !certs.is_empty(),
        "no certificate in {} (expected PEM)",
        path.display()
    );
    Ok(certs)
}

/// A certificate chain (leaf first) and a PEM private key (PKCS#8, PKCS#1
/// or SEC1) that matches the leaf's public key. On Unix, warns if the key
/// is readable by other users.
pub fn load_pair(cert: &Path, key: &Path) -> anyhow::Result<CertifiedKey> {
    let certs = read_certs(cert)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(m) = std::fs::metadata(key)
            && m.permissions().mode() & 0o077 != 0
        {
            tracing::warn!(
                path = %key.display(),
                "the TLS key file is readable by other users; chmod 600 it"
            );
        }
    }
    let der = PrivateKeyDer::from_pem_file(key)
        .with_context(|| format!("reading the TLS private key {}", key.display()))?;
    // Checks that the key's public half is the leaf certificate's.
    CertifiedKey::from_der(certs, der, &provider()).with_context(|| {
        format!(
            "the TLS certificate {} and key {} do not form a valid pair",
            cert.display(),
            key.display()
        )
    })
}

/// What [`CertResolver::reload`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CertReload {
    /// A different certificate chain is now presented to new handshakes.
    Replaced,
    /// The files hold the certificate already in use.
    Unchanged,
}

/// The certificate the server presents, replaceable while it serves (see
/// the module docs). Implements rustls' [`ResolvesServerCert`]: every
/// handshake takes the pair current when it starts.
#[derive(Debug)]
pub struct CertResolver {
    current: ArcSwap<CertifiedKey>,
    cert: PathBuf,
    key: PathBuf,
    retry: ReloadRetry,
    stamps: Mutex<Option<(FileStamp, FileStamp)>>,
    sessions: Arc<SessionCache>,
    /// Reloads that installed a different certificate.
    pub reloads: AtomicU64,
    /// Reloads that found no valid pair (the current one was kept).
    pub reload_failures: AtomicU64,
}

fn stamps(cert: &Path, key: &Path) -> Option<(FileStamp, FileStamp)> {
    Some((FileStamp::of(cert).ok()?, FileStamp::of(key).ok()?))
}

impl CertResolver {
    /// The pair in `cert` and `key`, which [`reload`](Self::reload) reads
    /// again.
    pub fn from_files(cert: &Path, key: &Path) -> anyhow::Result<Self> {
        let before = stamps(cert, key);
        let pair = load_pair(cert, key)?;
        Ok(Self {
            current: ArcSwap::from_pointee(pair),
            cert: cert.to_owned(),
            key: key.to_owned(),
            retry: ReloadRetry::default(),
            stamps: Mutex::new(before),
            sessions: Arc::new(SessionCache::default()),
            reloads: AtomicU64::new(0),
            reload_failures: AtomicU64::new(0),
        })
    }

    /// This resolver retrying bad pairs as `retry` says.
    #[must_use]
    pub fn with_retry(self, retry: ReloadRetry) -> Self {
        Self { retry, ..self }
    }

    /// The certificate chain new handshakes get (leaf first).
    #[must_use]
    pub fn chain(&self) -> Vec<CertificateDer<'static>> {
        self.current.load().cert.clone()
    }

    /// Reads both files again and, if they hold a valid pair that differs
    /// from the current one, presents it to new handshakes. A pair that
    /// does not load (unreadable, unparseable, key not matching the
    /// certificate) or that changes while it is read is retried as the
    /// retry policy says, then the current pair is kept and this is an
    /// error. Blocks for up to `attempts * delay`.
    pub fn reload(&self) -> anyhow::Result<CertReload> {
        let mut attempt = 0;
        let (pair, stamp) = loop {
            attempt += 1;
            let before = stamps(&self.cert, &self.key);
            let result = load_pair(&self.cert, &self.key);
            let after = stamps(&self.cert, &self.key);
            let result = match result {
                Ok(_) if before != after => Err(anyhow::anyhow!(
                    "the TLS certificate or key changed while it was read"
                )),
                r => r,
            };
            match result {
                Ok(pair) => break (pair, after),
                Err(e) if attempt < self.retry.attempts.max(1) => {
                    tracing::debug!(
                        attempt,
                        error = format!("{e:#}"),
                        "TLS pair not usable yet; reading it again"
                    );
                    std::thread::sleep(self.retry.delay);
                }
                Err(e) => {
                    self.reload_failures.fetch_add(1, Ordering::Relaxed);
                    // Remember the stamps so a broken pair is not re-read
                    // (and logged) at every poll; fixing it changes them.
                    *self.stamps.lock().unwrap_or_else(PoisonError::into_inner) = after;
                    return Err(e);
                }
            }
        };
        *self.stamps.lock().unwrap_or_else(PoisonError::into_inner) = stamp;
        if self.current.load().cert == pair.cert {
            return Ok(CertReload::Unchanged);
        }
        self.current.store(Arc::new(pair));
        self.sessions.clear();
        self.reloads.fetch_add(1, Ordering::Relaxed);
        Ok(CertReload::Replaced)
    }

    /// [`reload`](Self::reload) if either file's modification time, size
    /// or inode changed since they were last read; `Ok(None)` if not.
    pub fn reload_if_changed(&self) -> anyhow::Result<Option<CertReload>> {
        let now = stamps(&self.cert, &self.key);
        if *self.stamps.lock().unwrap_or_else(PoisonError::into_inner) == now {
            return Ok(None);
        }
        self.reload().map(Some)
    }
}

impl ResolvesServerCert for CertResolver {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.current.load_full())
    }
}

/// Sessions clients may resume (rustls' default in-memory cache), emptied
/// when the certificate changes.
#[derive(Debug)]
struct SessionCache(ArcSwap<ServerSessionMemoryCache>);

/// Sessions kept, as in rustls' default configuration.
const SESSIONS: usize = 256;

impl Default for SessionCache {
    fn default() -> Self {
        Self(ArcSwap::new(ServerSessionMemoryCache::new(SESSIONS)))
    }
}

impl SessionCache {
    fn clear(&self) {
        self.0.store(ServerSessionMemoryCache::new(SESSIONS));
    }
}

impl StoresServerSessions for SessionCache {
    fn put(&self, key: Vec<u8>, value: Vec<u8>) -> bool {
        self.0.load().put(key, value)
    }

    fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        self.0.load().get(key)
    }

    fn take(&self, key: &[u8]) -> Option<Vec<u8>> {
        self.0.load().take(key)
    }

    fn can_cache(&self) -> bool {
        true
    }
}

/// A server configuration presenting `resolver`'s current pair.
pub fn config_with(resolver: Arc<CertResolver>) -> anyhow::Result<Arc<ServerConfig>> {
    let mut config = ServerConfig::builder_with_provider(provider())
        .with_safe_default_protocol_versions()
        .context("TLS protocol versions")?
        .with_no_client_auth()
        .with_cert_resolver(Arc::clone(&resolver) as Arc<dyn ResolvesServerCert>);
    config.session_storage = Arc::clone(&resolver.sessions) as Arc<dyn StoresServerSessions>;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

/// A server configuration from a PEM certificate chain and private key
/// (see [`load_pair`]) that is never reloaded.
pub fn server_config(cert: &Path, key: &Path) -> anyhow::Result<Arc<ServerConfig>> {
    config_with(Arc::new(CertResolver::from_files(cert, key)?))
}

/// Accepts TLS connections; see the module docs.
#[derive(Debug)]
pub struct TlsListener {
    rx: mpsc::Receiver<(TlsStream<TcpStream>, SocketAddr)>,
    local: SocketAddr,
    acceptor: tokio::task::JoinHandle<()>,
}

impl TlsListener {
    /// Starts accepting on `tcp` (needs a tokio runtime). Accepted sockets
    /// get `TCP_NODELAY`; failed or timed-out handshakes are logged at
    /// debug level and dropped.
    pub fn new(tcp: TcpListener, config: Arc<ServerConfig>) -> std::io::Result<Self> {
        let local = tcp.local_addr()?;
        let (tx, rx) = mpsc::channel(256);
        let acceptor = TlsAcceptor::from(config);
        let permits = Arc::new(Semaphore::new(MAX_HANDSHAKES));
        let task = tokio::spawn(async move {
            loop {
                let Ok(permit) = Arc::clone(&permits).acquire_owned().await else {
                    return;
                };
                let (stream, peer) = match tcp.accept().await {
                    Ok(s) => s,
                    Err(e) => {
                        // Out of file descriptors and the like: back off.
                        tracing::warn!(error = %e, "accept failed");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    }
                };
                if let Err(e) = stream.set_nodelay(true) {
                    tracing::warn!(error = %e, "failed to set TCP_NODELAY");
                }
                let (acceptor, tx) = (acceptor.clone(), tx.clone());
                tokio::spawn(async move {
                    let shake = tokio::time::timeout(HANDSHAKE_TIMEOUT, acceptor.accept(stream));
                    match shake.await {
                        Ok(Ok(tls)) => {
                            drop(permit);
                            let _ = tx.send((tls, peer)).await;
                        }
                        Ok(Err(e)) => tracing::debug!(%peer, error = %e, "TLS handshake failed"),
                        Err(_) => tracing::debug!(%peer, "TLS handshake timed out"),
                    }
                });
            }
        });
        Ok(Self {
            rx,
            local,
            acceptor: task,
        })
    }
}

impl Drop for TlsListener {
    fn drop(&mut self) {
        self.acceptor.abort();
    }
}

impl axum::serve::Listener for TlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.rx.recv().await {
            Some(conn) => conn,
            // The accept task ended (it only does when aborted).
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Ok(self.local)
    }
}

/// Client side of `rankd health --tls`: whom to trust.
#[derive(Debug)]
pub enum HealthTrust {
    /// Certificates (a CA, or the server's self-signed certificate) read
    /// from a PEM file.
    Roots(rustls::RootCertStore),
    /// Any certificate: the handshake's signatures are still checked, but
    /// not who the certificate belongs to. Only for health checks over
    /// loopback, where nobody else can answer.
    AnyCertificate,
}

impl HealthTrust {
    /// The certificates in the PEM file `path`.
    pub fn from_pem(path: &Path) -> anyhow::Result<Self> {
        let mut roots = rustls::RootCertStore::empty();
        for c in read_certs(path)? {
            roots
                .add(c)
                .with_context(|| format!("using {} as a trust anchor", path.display()))?;
        }
        Ok(Self::Roots(roots))
    }

    /// A client configuration (HTTP/1.1, no client certificate).
    pub fn client_config(self) -> anyhow::Result<Arc<rustls::ClientConfig>> {
        let builder = rustls::ClientConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .context("TLS protocol versions")?;
        let mut config = match self {
            Self::Roots(roots) => builder.with_root_certificates(roots).with_no_client_auth(),
            Self::AnyCertificate => builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(AnyCertificate(provider())))
                .with_no_client_auth(),
        };
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Ok(Arc::new(config))
    }
}

/// Accepts any server certificate but checks the handshake signatures.
#[derive(Debug)]
struct AnyCertificate(Arc<rustls::crypto::CryptoProvider>);

impl rustls::client::danger::ServerCertVerifier for AnyCertificate {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_pair(dir: &Path, names: &[&str]) -> (PathBuf, PathBuf, CertificateDer<'static>) {
        let ck = rcgen::generate_simple_self_signed(
            names.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>(),
        )
        .unwrap();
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

    fn quick() -> ReloadRetry {
        ReloadRetry {
            attempts: 3,
            delay: Duration::from_millis(5),
        }
    }

    #[test]
    fn reload_replaces_only_valid_pairs() {
        let dir = std::env::temp_dir().join(format!("rankd-tls-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let spare = dir.join("spare");
        std::fs::create_dir_all(&spare).unwrap();
        let (cert, key, first) = write_pair(&dir, &["localhost"]);
        let r = CertResolver::from_files(&cert, &key)
            .unwrap()
            .with_retry(quick());
        assert_eq!(r.reload_if_changed().unwrap(), None);
        assert_eq!(r.reload().unwrap(), CertReload::Unchanged);
        assert_eq!(r.chain()[0], first);

        // A certificate whose key is not the one in the key file.
        let (other_cert, other_key, second) = write_pair(&spare, &["localhost"]);
        std::fs::copy(&other_cert, &cert).unwrap();
        assert!(r.reload_if_changed().is_err());
        assert_eq!(r.reload_failures.load(Ordering::Relaxed), 1);
        assert_eq!(r.chain()[0], first);
        // Not re-read until a file changes again.
        assert_eq!(r.reload_if_changed().unwrap(), None);

        // A truncated certificate.
        let pem = std::fs::read_to_string(&other_cert).unwrap();
        std::fs::write(&cert, &pem[..pem.len() / 2]).unwrap();
        std::fs::copy(&other_key, &key).unwrap();
        assert!(r.reload().is_err());
        assert_eq!(r.chain()[0], first);

        // The complete pair.
        std::fs::copy(&other_cert, &cert).unwrap();
        assert_eq!(r.reload_if_changed().unwrap(), Some(CertReload::Replaced));
        assert_eq!(r.chain()[0], second);
        assert_eq!(r.reloads.load(Ordering::Relaxed), 1);
        assert_eq!(r.reload_failures.load(Ordering::Relaxed), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

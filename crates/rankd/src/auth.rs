//! Bearer-token authentication for the HTTP routes.
//!
//! Routes fall into three classes ([`Route`]): **reads** (`/recommend`,
//! `/health`, `/metrics`) do not change anything; **writes**
//! (`POST /items`, `DELETE /items/{id}`) change the catalog; **admin**
//! (`POST /snapshot`) operates the server. [`Auth`] decides what each class
//! needs:
//!
//! * [`Auth::Token`]: writes and admin need `Authorization: Bearer
//!   <credential>` for a client with that route's [`Scope`]; reads too if
//!   `reads` is set.
//! * [`Auth::ReadOnly`]: writes and admin are refused (no token was
//!   configured).
//! * [`Auth::Open`]: nothing is checked (the library default, and the
//!   server's only with an explicit flag).
//!
//! A missing, malformed or wrong credential gets the same `401` with
//! `WWW-Authenticate: Bearer` and the body `{"error": "unauthorized"}`, so a
//! client learns nothing about why; a valid credential without the route's
//! scope, or a write to a read-only server, gets `403 {"error":
//! "forbidden"}`. Credentials are compared in constant time (the time
//! depends only on the configured credentials, never on the presented one).
//!
//! # Token files
//!
//! The server reads its tokens from the `RANKD_AUTH_TOKEN` environment
//! variable or from a file (`--auth-token-file` or `RANKD_AUTH_TOKEN_FILE`),
//! never from a command-line value, which any local user could read with
//! `ps`. A file holds either
//!
//! * one token (the whole file, surrounding whitespace removed): a client
//!   named `default` with every scope, presented as `Bearer <token>`; or
//! * a JSON object naming several clients, each presented as
//!   `Bearer <name>:<token>`:
//!
//!   ```json
//!   {"tokens": [
//!     {"name": "ingest", "token": "...", "scopes": ["write"]},
//!     {"name": "ops", "token": "...", "scopes": ["read", "write", "admin"]}
//!   ]}
//!   ```
//!
//! Scopes do not imply each other: `write` alone does not open the read
//! routes when `--auth-reads` protects them.
//!
//! # Rotation
//!
//! A token file can be replaced without a restart: the server reads it again
//! on `SIGHUP` and whenever its modification time, size or inode changes
//! (polled every few seconds). See [`TokenSet`]: new and changed credentials
//! take effect at once, and every credential that disappears stays valid for
//! the grace period counted from the reload that removed it, so any number
//! of rotations within one grace period keeps every recent credential
//! working until its own deadline. A file is only taken once it is complete:
//! it must parse (a JSON object cut short does not), a single-token file
//! must end with a newline, and neither may change while it is read; an
//! incomplete file is read again a few times and, if it stays incomplete or
//! invalid, ignored (the current credentials stay) and logged.
//!
//! # Failed attempts
//!
//! [`FailureLimiter`] counts refused credentials per [`ClientKey`]: the
//! client name when the credential names a configured client
//! (`<name>:...`), otherwise the peer address. After `max_failures` within
//! the window, that key is locked out of the routes that need a token for a
//! time that doubles with every further failure, up to a cap; while locked
//! out its requests get `429` with `Retry-After` and the credential is not
//! even compared, so guessing makes no progress. A valid credential clears
//! the key's count.

use std::collections::HashMap;
use std::fmt;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use arc_swap::ArcSwap;
use serde::Deserialize;

/// A token that is never printed.
#[derive(Clone, PartialEq, Eq)]
pub struct Token(Box<[u8]>);

impl fmt::Debug for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Token(<redacted>)")
    }
}

/// Shortest token accepted (bytes).
pub const MIN_TOKEN_LEN: usize = 16;

/// Longest client name accepted (bytes).
pub const MAX_NAME_LEN: usize = 64;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TokenError {
    #[error("the token is shorter than {MIN_TOKEN_LEN} bytes")]
    TooShort,
    #[error("the token must be printable ASCII without spaces")]
    BadCharacters,
}

impl Token {
    /// A token from its text; surrounding whitespace (a trailing newline in
    /// a file) is removed.
    pub fn new(text: &str) -> Result<Self, TokenError> {
        let t = text.trim();
        if t.len() < MIN_TOKEN_LEN {
            return Err(TokenError::TooShort);
        }
        if !t.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(TokenError::BadCharacters);
        }
        Ok(Self(t.as_bytes().into()))
    }

    /// Reads a single token from a file (see [`TokenFile::read`] for the
    /// other forms). On Unix, warns if the file is readable by other users.
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        use anyhow::Context;
        let text = read_token_text(path)?;
        Self::new(&text).with_context(|| format!("auth token file {}", path.display()))
    }

    /// Whether `presented` equals this token, in time that does not depend
    /// on where they differ.
    #[must_use]
    pub fn matches(&self, presented: &[u8]) -> bool {
        constant_time_eq(&self.0, presented)
    }
}

fn read_token_text(path: &Path) -> anyhow::Result<String> {
    use anyhow::Context;
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading the auth token file {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(m) = std::fs::metadata(path)
            && m.permissions().mode() & 0o077 != 0
        {
            tracing::warn!(
                path = %path.display(),
                "the auth token file is readable by other users; chmod 600 it"
            );
        }
    }
    Ok(text)
}

/// Compares `expected` with `presented`, touching every byte of `expected`
/// whatever `presented` holds, with no data-dependent branch.
#[must_use]
pub fn constant_time_eq(expected: &[u8], presented: &[u8]) -> bool {
    let mut diff = u64::from(expected.len() != presented.len());
    for (i, &e) in expected.iter().enumerate() {
        let p = presented.get(i).copied().unwrap_or(0);
        diff |= u64::from(e ^ p);
    }
    std::hint::black_box(diff) == 0
}

/// What a credential may do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    /// `/recommend`, `/health`, `/metrics` (when `--auth-reads` protects
    /// them).
    Read,
    /// `POST /items`, `DELETE /items/{id}`.
    Write,
    /// `POST /snapshot`.
    Admin,
}

/// A set of [`Scope`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Scopes(u8);

impl Scopes {
    pub const ALL: Self = Self(0b111);

    fn bit(s: Scope) -> u8 {
        match s {
            Scope::Read => 1,
            Scope::Write => 2,
            Scope::Admin => 4,
        }
    }

    #[must_use]
    pub fn of(scopes: &[Scope]) -> Self {
        Self(scopes.iter().fold(0, |a, &s| a | Self::bit(s)))
    }

    #[must_use]
    pub fn contains(self, s: Scope) -> bool {
        self.0 & Self::bit(s) != 0
    }
}

/// One accepted credential: who presents it and what it may do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Client {
    pub name: Arc<str>,
    pub scopes: Scopes,
    /// The exact bytes after `Bearer `: the token, or `name:token` for a
    /// client from a JSON token file.
    credential: Token,
}

impl Client {
    /// The single-token form: client `default`, every scope, presented as
    /// the bare token.
    #[must_use]
    pub fn single(token: Token) -> Self {
        Self {
            name: Arc::from("default"),
            scopes: Scopes::ALL,
            credential: token,
        }
    }

    /// The exact bytes a client sends after `Bearer `.
    #[must_use]
    pub fn credential(&self) -> &[u8] {
        &self.credential.0
    }

    /// A named client, presented as `name:token`.
    pub fn named(name: &str, token: &Token, scopes: Scopes) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !name.is_empty()
                && name.len() <= MAX_NAME_LEN
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
            "client name {name:?}: use 1 to {MAX_NAME_LEN} letters, digits, '.', '_' or '-'"
        );
        anyhow::ensure!(scopes != Scopes::default(), "client {name:?} has no scopes");
        let mut credential = Vec::with_capacity(name.len() + 1 + token.0.len());
        credential.extend_from_slice(name.as_bytes());
        credential.push(b':');
        credential.extend_from_slice(&token.0);
        Ok(Self {
            name: Arc::from(name),
            scopes,
            credential: Token(credential.into()),
        })
    }
}

/// The clients a token file names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenFile {
    pub clients: Vec<Client>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonFile {
    tokens: Vec<JsonClient>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonClient {
    name: String,
    token: String,
    scopes: Vec<Scope>,
}

impl TokenFile {
    /// Parses a token file's text: a JSON object if it starts with `{`
    /// (after whitespace), otherwise a single token.
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        use anyhow::Context;
        if !text.trim_start().starts_with('{') {
            return Ok(Self {
                clients: vec![Client::single(Token::new(text)?)],
            });
        }
        let file: JsonFile = serde_json::from_str(text).context("token file JSON")?;
        anyhow::ensure!(!file.tokens.is_empty(), "the token file names no client");
        let mut clients: Vec<Client> = Vec::with_capacity(file.tokens.len());
        let mut seen: Vec<&str> = Vec::with_capacity(file.tokens.len());
        for c in &file.tokens {
            let token = Token::new(&c.token).with_context(|| format!("client {:?}", c.name))?;
            anyhow::ensure!(
                c.token.trim() == c.token,
                "client {:?}: the token has surrounding whitespace",
                c.name
            );
            let client = Client::named(&c.name, &token, Scopes::of(&c.scopes))?;
            anyhow::ensure!(
                !clients.iter().any(|o| o.name == client.name),
                "client {:?} appears twice",
                c.name
            );
            anyhow::ensure!(
                !seen.contains(&c.token.as_str()),
                "client {:?} reuses another client's token",
                c.name
            );
            seen.push(&c.token);
            clients.push(client);
        }
        Ok(Self { clients })
    }

    /// Reads and parses `path`. `strict`: a single-token file must also end
    /// with a newline (one that does not may still be being written; a
    /// JSON file cut short does not parse).
    pub fn read(path: &Path, strict: bool) -> Result<Self, ReadError> {
        let text = read_token_text(path).map_err(ReadError::Invalid)?;
        let json = text.trim_start().starts_with('{');
        if strict && !json && !text.ends_with('\n') {
            return Err(ReadError::Incomplete(
                "it does not end with a newline".into(),
            ));
        }
        Self::parse(&text).map_err(|e| {
            // A JSON object cut short cannot parse; it may be half-written.
            if json
                && e.downcast_ref::<serde_json::Error>()
                    .is_some_and(|j| j.classify() == serde_json::error::Category::Eof)
            {
                ReadError::Incomplete(format!("{e:#}"))
            } else {
                ReadError::Invalid(e.context(format!("auth token file {}", path.display())))
            }
        })
    }
}

/// Why a token file was not taken.
#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    /// It may still be being written: read it again shortly.
    #[error("the token file looks incomplete: {0}")]
    Incomplete(String),
    #[error("{0:#}")]
    Invalid(anyhow::Error),
}

/// The accepted credentials: the file's current clients, and clients the
/// file no longer holds, each until its own grace period ends.
#[derive(Debug)]
struct Tokens {
    current: Vec<Client>,
    retired: Vec<(Client, Instant)>,
}

/// What identifies a version of the token file without reading it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    ino: u64,
}

impl FileStamp {
    pub(crate) fn of(path: &Path) -> std::io::Result<Self> {
        let m = std::fs::metadata(path)?;
        Ok(Self {
            modified: m.modified().ok(),
            len: m.len(),
            #[cfg(unix)]
            ino: std::os::unix::fs::MetadataExt::ino(&m),
        })
    }
}

/// How hard [`TokenSet::reload`] tries to get a complete file.
#[derive(Debug, Clone, Copy)]
pub struct ReloadRetry {
    /// Reads of a file that looks incomplete or changes while it is read,
    /// before giving up on this version of it.
    pub attempts: u32,
    pub delay: Duration,
}

impl Default for ReloadRetry {
    fn default() -> Self {
        Self {
            attempts: 10,
            delay: Duration::from_millis(100),
        }
    }
}

/// The credentials a server accepts, replaceable while it serves.
#[derive(Debug)]
pub struct TokenSet {
    tokens: ArcSwap<Tokens>,
    /// The file the tokens came from, if it can be read again.
    source: Option<PathBuf>,
    /// How long a credential stays valid after a reload removed it.
    grace: Duration,
    retry: ReloadRetry,
    stamp: Mutex<Option<FileStamp>>,
    /// Reloads that changed the accepted credentials.
    pub rotations: AtomicU64,
    /// Re-reads that found no complete, valid file (the current credentials
    /// were kept).
    pub reload_failures: AtomicU64,
}

/// What [`TokenSet::reload`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reload {
    /// The file holds new or changed credentials, now current; `retired`
    /// credentials it no longer holds stay valid for the grace period.
    Rotated { clients: usize, retired: usize },
    /// The file holds the current credentials.
    Unchanged,
    /// The tokens are not from a file.
    NotReloadable,
}

impl TokenSet {
    /// One token that is never replaced (client `default`, every scope).
    #[must_use]
    pub fn fixed(token: Token) -> Self {
        Self::new(vec![Client::single(token)], None, Duration::ZERO)
    }

    /// Fixed clients, never replaced.
    #[must_use]
    pub fn from_clients(clients: Vec<Client>) -> Self {
        Self::new(clients, None, Duration::ZERO)
    }

    /// The clients in `path`, which [`reload`](Self::reload) reads again; a
    /// credential a reload removes stays valid for `grace`. At start-up the
    /// file need not end with a newline.
    pub fn from_file(path: &Path, grace: Duration) -> anyhow::Result<Self> {
        let stamp = FileStamp::of(path).ok();
        let file = TokenFile::read(path, false).map_err(|e| match e {
            ReadError::Invalid(e) => e,
            e @ ReadError::Incomplete(_) => {
                anyhow::anyhow!("auth token file {}: {e}", path.display())
            }
        })?;
        let set = Self::new(file.clients, Some(path.to_owned()), grace);
        *set.stamp.lock().unwrap_or_else(PoisonError::into_inner) = stamp;
        Ok(set)
    }

    /// This set retrying incomplete files as `retry` says.
    #[must_use]
    pub fn with_retry(self, retry: ReloadRetry) -> Self {
        Self { retry, ..self }
    }

    fn new(clients: Vec<Client>, source: Option<PathBuf>, grace: Duration) -> Self {
        Self {
            tokens: ArcSwap::from_pointee(Tokens {
                current: clients,
                retired: Vec::new(),
            }),
            source,
            grace,
            retry: ReloadRetry::default(),
            stamp: Mutex::new(None),
            rotations: AtomicU64::new(0),
            reload_failures: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// The client whose credential `presented` is (a current one, or a
    /// retired one before its deadline). Every credential is compared,
    /// whichever matches.
    #[must_use]
    pub fn matches(&self, presented: &[u8], now: Instant) -> Option<Client> {
        let t = self.tokens.load();
        let mut found = None;
        for c in &t.current {
            if c.credential.matches(presented) & found.is_none() {
                found = Some(c);
            }
        }
        for (c, until) in &t.retired {
            if c.credential.matches(presented) & (now < *until) & found.is_none() {
                found = Some(c);
            }
        }
        found.cloned()
    }

    /// The configured client that `presented` claims to be (`<name>:...`),
    /// whether or not the rest is right; `None` for a bare token or an
    /// unknown name.
    #[must_use]
    pub fn claimed_name(&self, presented: &[u8]) -> Option<Arc<str>> {
        let colon = presented.iter().position(|&b| b == b':')?;
        let name = &presented[..colon];
        let t = self.tokens.load();
        t.current
            .iter()
            .chain(t.retired.iter().map(|(c, _)| c))
            .find(|c| c.name.as_bytes() == name && c.credential.0.get(colon) == Some(&b':'))
            .map(|c| Arc::clone(&c.name))
    }

    /// Credentials accepted at `now` (current plus retired in their grace
    /// period).
    #[must_use]
    pub fn accepted(&self, now: Instant) -> usize {
        let t = self.tokens.load();
        t.current.len() + t.retired.iter().filter(|(_, u)| now < *u).count()
    }

    /// Reads the token file again, waiting for it to be complete (see the
    /// module docs). New and changed credentials become current at once;
    /// credentials it no longer holds are accepted until `now + grace`
    /// (those already retired keep their deadline). An unreadable, invalid
    /// or still incomplete file leaves everything as it was and is an
    /// error. Blocks for up to `attempts * delay` of the retry policy.
    pub fn reload(&self, now: Instant) -> anyhow::Result<Reload> {
        let Some(path) = &self.source else {
            return Ok(Reload::NotReloadable);
        };
        let mut attempt = 0;
        let (file, stamp) = loop {
            attempt += 1;
            let before = FileStamp::of(path).ok();
            let result = TokenFile::read(path, true);
            let after = FileStamp::of(path).ok();
            let result = match result {
                Ok(_) if before != after => {
                    Err(ReadError::Incomplete("it changed while it was read".into()))
                }
                r => r,
            };
            match result {
                Ok(file) => break (file, after),
                Err(ReadError::Incomplete(why)) if attempt < self.retry.attempts.max(1) => {
                    tracing::debug!(attempt, why, "token file incomplete; reading it again");
                    std::thread::sleep(self.retry.delay);
                }
                Err(e) => {
                    self.reload_failures.fetch_add(1, Ordering::Relaxed);
                    // Remember the stamp so a broken file is not re-read
                    // (and logged) at every poll; fixing it changes it.
                    *self.stamp.lock().unwrap_or_else(PoisonError::into_inner) = after;
                    return Err(anyhow::Error::new(e));
                }
            }
        };
        *self.stamp.lock().unwrap_or_else(PoisonError::into_inner) = stamp;
        let old = self.tokens.load();
        if old.current == file.clients {
            return Ok(Reload::Unchanged);
        }
        let keeps = |c: &Client| file.clients.iter().any(|n| n.credential == c.credential);
        let mut retired: Vec<(Client, Instant)> = old
            .retired
            .iter()
            .filter(|(c, until)| now < *until && !keeps(c))
            .cloned()
            .collect();
        if !self.grace.is_zero() {
            retired.extend(
                old.current
                    .iter()
                    .filter(|c| !keeps(c))
                    .map(|c| (c.clone(), deadline(now, self.grace))),
            );
        }
        let report = Reload::Rotated {
            clients: file.clients.len(),
            retired: retired.len(),
        };
        self.tokens.store(Arc::new(Tokens {
            current: file.clients,
            retired,
        }));
        self.rotations.fetch_add(1, Ordering::Relaxed);
        Ok(report)
    }

    /// [`reload`](Self::reload) if the file's modification time, size or
    /// inode changed since it was last read; `Ok(None)` if not.
    pub fn reload_if_changed(&self, now: Instant) -> anyhow::Result<Option<Reload>> {
        let Some(path) = &self.source else {
            return Ok(None);
        };
        let stamp = FileStamp::of(path).ok();
        if *self.stamp.lock().unwrap_or_else(PoisonError::into_inner) == stamp {
            return Ok(None);
        }
        self.reload(now).map(Some)
    }
}

/// `now + d`, or the latest instant this platform can represent within
/// `d` of `now` if that overflows (`Instant + Duration` panics): a grace
/// period or lockout of, say, `u64::MAX` seconds simply never ends.
fn deadline(now: Instant, d: Duration) -> Instant {
    let mut d = d;
    loop {
        if let Some(t) = now.checked_add(d) {
            return t;
        }
        d /= 2;
    }
}

/// When repeated failed attempts lock a client out.
#[derive(Debug, Clone, Copy)]
pub struct LimiterConfig {
    /// Failures within `window` that trigger a lockout; 0 disables the
    /// limiter.
    pub max_failures: u32,
    /// Failures older than this (counted from the last failure or the end
    /// of the last lockout) are forgotten.
    pub window: Duration,
    /// The first lockout; each further failure doubles it.
    pub base_lockout: Duration,
    pub max_lockout: Duration,
    /// Most keys tracked at once (the least recently failing is forgotten
    /// first).
    pub max_tracked: usize,
}

impl Default for LimiterConfig {
    fn default() -> Self {
        Self {
            max_failures: 10,
            window: Duration::from_secs(60),
            base_lockout: Duration::from_secs(1),
            max_lockout: Duration::from_secs(300),
            max_tracked: 10_000,
        }
    }
}

/// Whose failed attempts are counted together.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ClientKey {
    /// A configured client the credential claims to be (`<name>:...`),
    /// from whatever address.
    Name(Arc<str>),
    /// The peer address, for credentials that name no configured client
    /// (`None`: unknown).
    Addr(Option<IpAddr>),
}

#[derive(Debug, Clone, Copy)]
struct Strikes {
    failures: u32,
    last: Instant,
    locked_until: Option<Instant>,
}

impl Strikes {
    /// When the window for this entry started counting down.
    fn quiet_since(&self) -> Instant {
        self.locked_until.map_or(self.last, |u| u.max(self.last))
    }
}

/// Failed authentication attempts per [`ClientKey`].
#[derive(Debug)]
pub struct FailureLimiter {
    config: LimiterConfig,
    clients: Mutex<HashMap<ClientKey, Strikes>>,
    /// `clients.len()`, read without the lock so that a server nobody
    /// attacks never takes it.
    tracked: AtomicUsize,
    /// Requests refused because their key was locked out.
    pub throttled: AtomicU64,
    /// Lockouts started.
    pub lockouts: AtomicU64,
}

impl FailureLimiter {
    #[must_use]
    pub fn new(config: LimiterConfig) -> Self {
        Self {
            config,
            clients: Mutex::new(HashMap::new()),
            tracked: AtomicUsize::new(0),
            throttled: AtomicU64::new(0),
            lockouts: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<ClientKey, Strikes>> {
        self.clients.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `Err(retry_after)` if `key` is locked out at `now`.
    pub fn check(&self, key: &ClientKey, now: Instant) -> Result<(), Duration> {
        if self.config.max_failures == 0 || self.tracked.load(Ordering::Relaxed) == 0 {
            return Ok(());
        }
        match self.lock().get(key).and_then(|s| s.locked_until) {
            Some(until) if until > now => {
                self.throttled.fetch_add(1, Ordering::Relaxed);
                Err(until - now)
            }
            _ => Ok(()),
        }
    }

    /// Counts a refused credential from `key`; returns the lockout it
    /// started, if any.
    pub fn record_failure(&self, key: &ClientKey, now: Instant) -> Option<Duration> {
        let c = self.config;
        if c.max_failures == 0 {
            return None;
        }
        let mut map = self.lock();
        if !map.contains_key(key) && map.len() >= c.max_tracked {
            map.retain(|_, s| now.saturating_duration_since(s.quiet_since()) <= c.window);
            if map.len() >= c.max_tracked
                && let Some(oldest) = map
                    .iter()
                    .min_by_key(|(_, s)| s.quiet_since())
                    .map(|(k, _)| k.clone())
            {
                map.remove(&oldest);
            }
        }
        let s = map.entry(key.clone()).or_insert(Strikes {
            failures: 0,
            last: now,
            locked_until: None,
        });
        if now.saturating_duration_since(s.quiet_since()) > c.window {
            s.failures = 0;
            s.locked_until = None;
        }
        s.failures = s.failures.saturating_add(1);
        s.last = now;
        let lockout = (s.failures >= c.max_failures).then(|| {
            let doublings = (s.failures - c.max_failures).min(30);
            c.base_lockout
                .saturating_mul(1 << doublings)
                .min(c.max_lockout)
        });
        if let Some(d) = lockout {
            s.locked_until = Some(deadline(now, d));
            self.lockouts.fetch_add(1, Ordering::Relaxed);
        }
        self.tracked.store(map.len(), Ordering::Relaxed);
        lockout
    }

    /// Forgets `key`'s failures (it presented a valid credential).
    pub fn record_success(&self, key: &ClientKey) {
        if self.tracked.load(Ordering::Relaxed) == 0 {
            return;
        }
        let mut map = self.lock();
        map.remove(key);
        self.tracked.store(map.len(), Ordering::Relaxed);
    }
}

impl Default for FailureLimiter {
    fn default() -> Self {
        Self::new(LimiterConfig::default())
    }
}

/// A class of HTTP routes, by what it needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    Read,
    Write,
    Admin,
}

impl Route {
    #[must_use]
    pub fn scope(self) -> Scope {
        match self {
            Self::Read => Scope::Read,
            Self::Write => Scope::Write,
            Self::Admin => Scope::Admin,
        }
    }
}

/// What the HTTP routes require.
#[derive(Debug, Clone, Default)]
pub enum Auth {
    /// Nothing is checked.
    #[default]
    Open,
    /// Writes and admin routes are refused with 403.
    ReadOnly,
    /// Writes and admin routes need a credential from `tokens` with their
    /// scope; reads too if `reads`.
    Token { tokens: Arc<TokenSet>, reads: bool },
}

impl Auth {
    /// [`Auth::Token`] with one fixed token (every scope).
    #[must_use]
    pub fn token(token: Token, reads: bool) -> Self {
        Self::Token {
            tokens: Arc::new(TokenSet::fixed(token)),
            reads,
        }
    }

    /// Whether a request to this route class needs a credential at all.
    #[must_use]
    pub fn needs_token(&self, route: Route) -> bool {
        matches!(self, Self::Token { reads, .. } if route != Route::Read || *reads)
    }

    /// The key a request's failed attempts count against.
    #[must_use]
    pub fn client_key(&self, authorization: Option<&[u8]>, addr: Option<IpAddr>) -> ClientKey {
        let named = match self {
            Self::Token { tokens, .. } => authorization
                .and_then(bearer)
                .and_then(|p| tokens.claimed_name(p)),
            _ => None,
        };
        named.map_or(ClientKey::Addr(addr), ClientKey::Name)
    }
}

/// Outcome of checking a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Go ahead; `client` names who presented a credential (`None` if the
    /// route needs none).
    Allow { client: Option<Arc<str>> },
    /// 401: no valid credential.
    Unauthorized,
    /// 403: the route is disabled, or the client lacks its scope
    /// (`client` is then who it was).
    Forbidden { client: Option<Arc<str>> },
}

impl Auth {
    /// Whether a request to `route`, with this `Authorization` header
    /// value, may proceed.
    #[must_use]
    pub fn check(&self, route: Route, authorization: Option<&[u8]>) -> Verdict {
        self.check_at(route, authorization, Instant::now())
    }

    /// [`check`](Self::check) at `now` (which decides whether a retired
    /// credential's grace period is over).
    #[must_use]
    pub fn check_at(&self, route: Route, authorization: Option<&[u8]>, now: Instant) -> Verdict {
        match self {
            Self::Open => Verdict::Allow { client: None },
            Self::ReadOnly if route != Route::Read => Verdict::Forbidden { client: None },
            Self::ReadOnly => Verdict::Allow { client: None },
            Self::Token { reads: false, .. } if route == Route::Read => {
                Verdict::Allow { client: None }
            }
            Self::Token { tokens, .. } => {
                let presented = authorization.and_then(bearer).unwrap_or(&[]);
                // An empty credential never matches (tokens have 16+
                // bytes), and the comparisons run either way.
                match tokens.matches(presented, now) {
                    Some(c) if c.scopes.contains(route.scope()) => Verdict::Allow {
                        client: Some(c.name),
                    },
                    Some(c) => Verdict::Forbidden {
                        client: Some(c.name),
                    },
                    None => Verdict::Unauthorized,
                }
            }
        }
    }
}

/// The credentials of a `Bearer` authorization header value.
fn bearer(value: &[u8]) -> Option<&[u8]> {
    let (scheme, rest) = value.split_at_checked(7)?;
    if !scheme.eq_ignore_ascii_case(b"bearer ") {
        return None;
    }
    Some(rest.trim_ascii())
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: &str = "0123456789abcdef-token";

    fn allowed(name: &str) -> Verdict {
        Verdict::Allow {
            client: Some(Arc::from(name)),
        }
    }

    #[test]
    fn tokens_are_validated_and_redacted() {
        assert_eq!(Token::new("short").unwrap_err(), TokenError::TooShort);
        assert_eq!(
            Token::new("0123456789 abcdef").unwrap_err(),
            TokenError::BadCharacters
        );
        let t = Token::new(&format!("  {T}\n")).unwrap();
        assert!(t.matches(T.as_bytes()));
        assert!(!format!("{t:?}").contains("0123"));
        let c = Client::named("ingest", &t, Scopes::ALL).unwrap();
        assert!(!format!("{c:?}").contains("0123"));
    }

    #[test]
    fn constant_time_eq_is_equality() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
        assert!(!constant_time_eq(b"abc", b"abcd"));
        assert!(!constant_time_eq(b"abc", b""));
        // A presented value that is the token padded with zero bytes.
        assert!(!constant_time_eq(b"abc", b"abc\0"));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn verdicts() {
        let token = Token::new(T).unwrap();
        let good = format!("Bearer {T}");
        let auth = Auth::token(token.clone(), false);
        assert_eq!(
            auth.check(Route::Write, Some(good.as_bytes())),
            allowed("default")
        );
        assert_eq!(
            auth.check(Route::Admin, Some(format!("bearer  {T} ").as_bytes())),
            allowed("default")
        );
        for bad in [
            None,
            Some(&b"Bearer"[..]),
            Some(b"Bearer "),
            Some(b"Basic MDEyMzQ1Njc4OWFiY2RlZi10b2tlbg=="),
            Some(T.as_bytes()),
            Some(b"Bearer 0123456789abcdef-tokeN"),
        ] {
            assert_eq!(
                auth.check(Route::Write, bad),
                Verdict::Unauthorized,
                "{bad:?}"
            );
            assert_eq!(
                auth.check(Route::Read, bad),
                Verdict::Allow { client: None }
            );
        }
        let reads = Auth::token(token, true);
        assert_eq!(reads.check(Route::Read, None), Verdict::Unauthorized);
        assert_eq!(
            reads.check(Route::Read, Some(good.as_bytes())),
            allowed("default")
        );
        assert_eq!(
            Auth::ReadOnly.check(Route::Admin, Some(good.as_bytes())),
            Verdict::Forbidden { client: None }
        );
        assert_eq!(
            Auth::ReadOnly.check(Route::Read, None),
            Verdict::Allow { client: None }
        );
        assert_eq!(
            Auth::Open.check(Route::Write, None),
            Verdict::Allow { client: None }
        );
    }

    const FILE: &str = r#"{"tokens": [
        {"name": "ingest", "token": "ingest-token-0123456789", "scopes": ["write"]},
        {"name": "dash", "token": "dash-token-0123456789ab", "scopes": ["read"]},
        {"name": "ops", "token": "ops-token-0123456789abc", "scopes": ["read", "write", "admin"]}
    ]}
"#;

    #[test]
    fn named_clients_have_scopes() {
        let file = TokenFile::parse(FILE).unwrap();
        let auth = Auth::Token {
            tokens: Arc::new(TokenSet::from_clients(file.clients)),
            reads: true,
        };
        let b = |s: &str| format!("Bearer {s}");
        let ingest = b("ingest:ingest-token-0123456789");
        let dash = b("dash:dash-token-0123456789ab");
        let ops = b("ops:ops-token-0123456789abc");
        let check = |r, h: &str| auth.check(r, Some(h.as_bytes()));
        assert_eq!(check(Route::Write, &ingest), allowed("ingest"));
        let forbidden = |n: &str| Verdict::Forbidden {
            client: Some(Arc::from(n)),
        };
        assert_eq!(check(Route::Read, &ingest), forbidden("ingest"));
        assert_eq!(check(Route::Admin, &ingest), forbidden("ingest"));
        assert_eq!(check(Route::Read, &dash), allowed("dash"));
        assert_eq!(check(Route::Write, &dash), forbidden("dash"));
        for r in [Route::Read, Route::Write, Route::Admin] {
            assert_eq!(check(r, &ops), allowed("ops"));
        }
        // The bare token, another client's name, and an unknown name are
        // all just wrong.
        for bad in [
            b("ingest-token-0123456789"),
            b("ops:ingest-token-0123456789"),
            b("nobody:ingest-token-0123456789"),
        ] {
            assert_eq!(check(Route::Write, &bad), Verdict::Unauthorized, "{bad}");
        }
        // Failures are keyed by the claimed name when it is a client's.
        let ip = Some(IpAddr::from([10, 0, 0, 9]));
        assert_eq!(
            auth.client_key(Some(b("ops:guess-guess-guess").as_bytes()), ip),
            ClientKey::Name(Arc::from("ops"))
        );
        for unnamed in [b("nobody:guess-guess-guess"), b("guess-guess-guess")] {
            assert_eq!(
                auth.client_key(Some(unnamed.as_bytes()), ip),
                ClientKey::Addr(ip)
            );
        }
        assert_eq!(auth.client_key(None, None), ClientKey::Addr(None));
    }

    #[test]
    fn bad_token_files_are_refused() {
        let bad = [
            r#"{"tokens": []}"#,
            r#"{"tokens": [{"name": "a", "token": "short", "scopes": ["read"]}]}"#,
            r#"{"tokens": [{"name": "a b", "token": "long-enough-token-123", "scopes": ["read"]}]}"#,
            r#"{"tokens": [{"name": "a", "token": "long-enough-token-123", "scopes": []}]}"#,
            r#"{"tokens": [{"name": "a", "token": "long-enough-token-123", "scopes": ["root"]}]}"#,
            r#"{"tokens": [{"name": "a", "token": "long-enough-token-123", "scopes": ["read"], "x": 1}]}"#,
            r#"{"tokens": [{"name": "a", "token": "long-enough-token-123", "scopes": ["read"]},
                           {"name": "a", "token": "other-enough-token-123", "scopes": ["read"]}]}"#,
            r#"{"tokens": [{"name": "a", "token": "long-enough-token-123", "scopes": ["read"]},
                           {"name": "b", "token": "long-enough-token-123", "scopes": ["read"]}]}"#,
            r#"{"tokens": [{"name": "a", "token": " long-enough-token-123", "scopes": ["read"]}]}"#,
            "{",
        ];
        for text in bad {
            assert!(TokenFile::parse(text).is_err(), "{text}");
        }
        assert_eq!(TokenFile::parse(FILE).unwrap().clients.len(), 3);
        assert_eq!(
            TokenFile::parse(&format!("{T}\n")).unwrap().clients,
            vec![Client::single(Token::new(T).unwrap())]
        );
    }

    fn temp_token_file(name: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rankd-auth-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("token");
        std::fs::write(&path, text).unwrap();
        path
    }

    /// Replaces the file the way an operator should: write aside, rename.
    fn replace(path: &Path, text: &str) {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text).unwrap();
        std::fs::rename(&tmp, path).unwrap();
    }

    fn quick() -> ReloadRetry {
        ReloadRetry {
            attempts: 3,
            delay: Duration::from_millis(1),
        }
    }

    #[test]
    fn rotation_accepts_old_and_new_during_the_grace_period() {
        const NEW: &str = "fedcba9876543210-rotated";
        let path = temp_token_file("rotate", &format!("{T}\n"));
        let set = TokenSet::from_file(&path, Duration::from_secs(60))
            .unwrap()
            .with_retry(quick());
        let t0 = Instant::now();
        assert!(set.matches(T.as_bytes(), t0).is_some());
        assert_eq!(set.reload_if_changed(t0).unwrap(), None);
        assert_eq!(set.reload(t0).unwrap(), Reload::Unchanged);

        replace(&path, &format!("{NEW}\n"));
        assert_eq!(
            set.reload_if_changed(t0).unwrap(),
            Some(Reload::Rotated {
                clients: 1,
                retired: 1
            })
        );
        assert_eq!(set.rotations.load(Ordering::Relaxed), 1);
        assert!(set.matches(NEW.as_bytes(), t0).is_some());
        assert!(
            set.matches(T.as_bytes(), t0 + Duration::from_secs(59))
                .is_some()
        );
        assert!(
            set.matches(T.as_bytes(), t0 + Duration::from_secs(60))
                .is_none()
        );
        assert!(
            set.matches(NEW.as_bytes(), t0 + Duration::from_secs(3600))
                .is_some()
        );
        assert!(set.matches(b"something-else-entirely", t0).is_none());

        // A broken file keeps the current token and is not re-read until it
        // changes again.
        replace(&path, "short\n");
        assert!(set.reload_if_changed(t0).is_err());
        assert_eq!(set.reload_failures.load(Ordering::Relaxed), 1);
        assert_eq!(set.reload_if_changed(t0).unwrap(), None);
        assert!(set.matches(NEW.as_bytes(), t0).is_some());
        std::fs::remove_file(&path).unwrap();
        assert!(set.reload(t0).is_err());
        assert!(set.matches(NEW.as_bytes(), t0).is_some());

        // Without a grace period the old token stops at once.
        let path = temp_token_file("rotate0", &format!("{T}\n"));
        let set = TokenSet::from_file(&path, Duration::ZERO).unwrap();
        replace(&path, &format!("{NEW}\n"));
        assert!(matches!(set.reload(t0).unwrap(), Reload::Rotated { .. }));
        assert!(set.matches(T.as_bytes(), t0).is_none());
        assert!(set.matches(NEW.as_bytes(), t0).is_some());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();

        let fixed = TokenSet::fixed(Token::new(T).unwrap());
        assert_eq!(fixed.reload(t0).unwrap(), Reload::NotReloadable);
        assert_eq!(fixed.reload_if_changed(t0).unwrap(), None);
    }

    /// A grace period too long for `Instant` (here `u64::MAX` seconds, the
    /// most `--auth-token-grace-s` takes) used to panic in the reload, so
    /// the new file was never installed; now it never ends.
    #[test]
    fn a_huge_grace_period_does_not_overflow() {
        const NEW: &str = "fedcba9876543210-rotated";
        let path = temp_token_file("huge-grace", &format!("{T}\n"));
        let set = TokenSet::from_file(&path, Duration::from_secs(u64::MAX))
            .unwrap()
            .with_retry(quick());
        let t0 = Instant::now();
        replace(&path, &format!("{NEW}\n"));
        assert_eq!(
            set.reload(t0).unwrap(),
            Reload::Rotated {
                clients: 1,
                retired: 1
            }
        );
        assert!(set.matches(NEW.as_bytes(), t0).is_some());
        let later = t0
            .checked_add(Duration::from_secs(100 * 365 * 86_400))
            .unwrap();
        assert!(set.matches(T.as_bytes(), later).is_some());
        assert_eq!(set.accepted(later), 2);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();

        assert!(deadline(t0, Duration::MAX) > later);
        assert_eq!(
            deadline(t0, Duration::from_secs(5)),
            t0 + Duration::from_secs(5)
        );
    }

    /// Several rotations within one grace period: every token stays valid
    /// until its own deadline, counted from the reload that removed it.
    #[test]
    fn every_rotated_token_keeps_its_own_grace_period() {
        let tokens = [
            "first-token-0123456789",
            "second-token-0123456789",
            "third-token-0123456789",
        ];
        let path = temp_token_file("multi", &format!("{}\n", tokens[0]));
        let grace = Duration::from_secs(60);
        let set = TokenSet::from_file(&path, grace)
            .unwrap()
            .with_retry(quick());
        let t0 = Instant::now();
        let s = Duration::from_secs;
        replace(&path, &format!("{}\n", tokens[1]));
        set.reload(t0).unwrap();
        replace(&path, &format!("{}\n", tokens[2]));
        assert_eq!(
            set.reload(t0 + s(10)).unwrap(),
            Reload::Rotated {
                clients: 1,
                retired: 2
            }
        );
        let ok = |t: &str, at| set.matches(t.as_bytes(), at).is_some();
        assert!(
            ok(tokens[0], t0 + s(59)),
            "the first token was cut off early"
        );
        assert!(ok(tokens[1], t0 + s(59)));
        assert!(!ok(tokens[0], t0 + s(60)));
        assert!(ok(tokens[1], t0 + s(69)));
        assert!(!ok(tokens[1], t0 + s(70)));
        assert!(ok(tokens[2], t0 + s(1000)));
        assert_eq!(set.accepted(t0 + s(65)), 2);
        // Putting a retired token back makes it current again, without a
        // deadline.
        replace(&path, &format!("{}\n", tokens[0]));
        set.reload(t0 + s(20)).unwrap();
        assert!(ok(tokens[0], t0 + s(1000)));
        assert!(ok(tokens[2], t0 + s(79)));
        // Named clients: one rotated, one removed, one unchanged.
        replace(&path, FILE);
        set.reload(t0 + s(30)).unwrap();
        let next = FILE.replace("ingest-token-0123456789", "ingest-token-rotated-01");
        let next = next.replace(
            r#",
        {"name": "dash", "token": "dash-token-0123456789ab", "scopes": ["read"]}"#,
            "",
        );
        replace(&path, &next);
        set.reload(t0 + s(40)).unwrap();
        let at = t0 + s(50);
        assert!(ok("ingest:ingest-token-rotated-01", at));
        assert!(ok("ingest:ingest-token-0123456789", at));
        assert!(ok("dash:dash-token-0123456789ab", at));
        assert!(ok("ops:ops-token-0123456789abc", t0 + s(1000)));
        assert!(!ok("dash:dash-token-0123456789ab", t0 + s(100)));
        // A retired client's name still keys its failures.
        assert_eq!(
            set.claimed_name(b"dash:wrong-wrong-wrong"),
            Some(Arc::from("dash"))
        );
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// A file rewritten in place can be read half-written. Only a complete
    /// file (ending with a newline, parsing, unchanged while read) is
    /// taken; an incomplete one is retried and then ignored.
    #[test]
    fn half_written_files_are_not_taken() {
        let path = temp_token_file("half", &format!("{T}\n"));
        let set = TokenSet::from_file(&path, Duration::from_secs(60))
            .unwrap()
            .with_retry(quick());
        let t0 = Instant::now();
        // A prefix of a new single token, itself long enough to be one.
        std::fs::write(&path, "fedcba9876543210-rot").unwrap();
        let err = set.reload(t0).unwrap_err();
        assert!(format!("{err:#}").contains("incomplete"), "{err:#}");
        assert!(set.matches(b"fedcba9876543210-rot", t0).is_none());
        assert!(set.matches(T.as_bytes(), t0).is_some());
        // A JSON file cut anywhere before its end.
        for cut in [1, FILE.len() / 3, FILE.len() - 3] {
            std::fs::write(&path, &FILE[..cut]).unwrap();
            assert!(set.reload(t0).is_err(), "cut at {cut}");
            assert!(set.matches(T.as_bytes(), t0).is_some());
        }
        // JSON needs no trailing newline: parsing is its completeness check.
        std::fs::write(&path, FILE.trim_end()).unwrap();
        assert!(matches!(
            set.reload(t0).unwrap(),
            Reload::Rotated { clients: 3, .. }
        ));
        // The writer finishes during the retries: the complete file is
        // taken.
        let set = TokenSet::from_file(&path, Duration::ZERO)
            .unwrap()
            .with_retry(ReloadRetry {
                attempts: 50,
                delay: Duration::from_millis(10),
            });
        let next = FILE.replace("ops-token-0123456789abc", "ops-token-rotated-0123");
        std::fs::write(&path, &next[..next.len() / 2]).unwrap();
        let writer = {
            let path = path.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                std::fs::write(&path, next).unwrap();
            })
        };
        assert!(matches!(
            set.reload(t0).unwrap(),
            Reload::Rotated { clients: 3, .. }
        ));
        writer.join().unwrap();
        assert!(set.matches(b"ops:ops-token-rotated-0123", t0).is_some());
        assert!(set.matches(b"ops:ops-token-0123456789abc", t0).is_none());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn limiter_locks_out_with_doubling_backoff() {
        let cfg = LimiterConfig {
            max_failures: 3,
            window: Duration::from_secs(60),
            base_lockout: Duration::from_secs(1),
            max_lockout: Duration::from_secs(8),
            max_tracked: 2,
        };
        let l = FailureLimiter::new(cfg);
        let addr = |x: u8| ClientKey::Addr(Some(IpAddr::from([10, 0, 0, x])));
        let (a, b) = (addr(1), addr(2));
        let t = Instant::now();
        let s = Duration::from_secs;
        assert_eq!(l.record_failure(&a, t), None);
        assert_eq!(l.record_failure(&a, t), None);
        assert!(l.check(&a, t).is_ok());
        assert_eq!(l.record_failure(&a, t), Some(s(1)));
        assert_eq!(l.check(&a, t), Err(s(1)));
        assert!(l.check(&b, t).is_ok());
        // A client name is a key of its own.
        assert!(l.check(&ClientKey::Name(Arc::from("ops")), t).is_ok());
        // After the lockout, each further failure doubles it, up to the cap.
        let mut now = t + s(1);
        assert!(l.check(&a, now).is_ok());
        for expect in [2, 4, 8, 8] {
            assert_eq!(l.record_failure(&a, now), Some(s(expect)));
            now += s(expect);
        }
        // A correct token clears the count.
        l.record_success(&a);
        assert_eq!(l.record_failure(&a, now), None);
        // Failures older than the window are forgotten.
        l.record_failure(&a, now);
        assert_eq!(l.record_failure(&a, now + s(61)), None);
        // At most `max_tracked` keys; quiet ones are dropped first.
        let c = ClientKey::Name(Arc::from("ingest"));
        l.record_failure(&b, now + s(62));
        l.record_failure(&c, now + s(63));
        assert_eq!(l.tracked.load(Ordering::Relaxed), 2);
        assert!(l.lock().contains_key(&c));
        assert_eq!(l.lockouts.load(Ordering::Relaxed), 5);
        assert_eq!(l.throttled.load(Ordering::Relaxed), 1);
        // Disabled.
        let off = FailureLimiter::new(LimiterConfig {
            max_failures: 0,
            ..cfg
        });
        for _ in 0..100 {
            assert_eq!(off.record_failure(&a, t), None);
        }
        assert!(off.check(&a, t).is_ok());
    }
}

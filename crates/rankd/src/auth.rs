//! Bearer-token authentication for the HTTP routes.
//!
//! Routes fall into two classes: **writes** (`POST /items`,
//! `DELETE /items/{id}`, `POST /snapshot`) change or persist the catalog;
//! **reads** (`/recommend`, `/health`, `/metrics`) do not. [`Auth`] decides
//! what each class needs:
//!
//! * [`Auth::Token`]: writes need `Authorization: Bearer <token>`; reads
//!   too if `reads` is set.
//! * [`Auth::ReadOnly`]: writes are refused (no token was configured).
//! * [`Auth::Open`]: nothing is checked (the library default, and the
//!   server's only with an explicit flag).
//!
//! A missing, malformed or wrong token gets the same `401` with
//! `WWW-Authenticate: Bearer` and the body `{"error": "unauthorized"}`, so a
//! client learns nothing about why; a write to a read-only server gets
//! `403 {"error": "forbidden"}`. The token is compared in constant time
//! (the time depends only on the configured token's length).
//!
//! The server reads the token from the `RANKD_AUTH_TOKEN` environment
//! variable or from a file (`--auth-token-file` or `RANKD_AUTH_TOKEN_FILE`),
//! never from a command-line value, which any local user could read with
//! `ps`.
//!
//! # Rotation
//!
//! A token read from a file can be replaced without a restart: the server
//! reads the file again on `SIGHUP` and whenever its modification time,
//! size or inode changes (polled every few seconds). See [`TokenSet`]: the
//! new token takes effect at once, and the old one stays valid for a grace
//! period so that clients can switch over. A file that no longer holds a
//! valid token is ignored (the current token stays) and logged.
//!
//! # Failed attempts
//!
//! [`FailureLimiter`] counts refused tokens per client address. After
//! `max_failures` within the window, the address is locked out of the
//! routes that need a token for a time that doubles with every further
//! failure, up to a cap; while locked out its requests get `429` with
//! `Retry-After` and the token is not even compared, so guessing makes no
//! progress. A correct token clears the address's count.

use std::collections::HashMap;
use std::fmt;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use arc_swap::ArcSwap;

/// A token that is never printed.
#[derive(Clone)]
pub struct Token(Box<[u8]>);

impl fmt::Debug for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Token(<redacted>)")
    }
}

/// Shortest token accepted (bytes).
pub const MIN_TOKEN_LEN: usize = 16;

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

    /// Reads a token from a file. On Unix, warns if the file is readable by
    /// other users.
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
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
        Self::new(&text).with_context(|| format!("auth token file {}", path.display()))
    }

    /// Whether `presented` equals this token, in time that does not depend
    /// on where they differ.
    #[must_use]
    pub fn matches(&self, presented: &[u8]) -> bool {
        constant_time_eq(&self.0, presented)
    }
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

/// The accepted tokens: the current one, and during a grace period after a
/// rotation the previous one.
#[derive(Debug)]
struct Tokens {
    current: Token,
    previous: Option<(Token, Instant)>,
}

/// What identifies a version of the token file without reading it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    ino: u64,
}

impl FileStamp {
    fn of(path: &Path) -> std::io::Result<Self> {
        let m = std::fs::metadata(path)?;
        Ok(Self {
            modified: m.modified().ok(),
            len: m.len(),
            #[cfg(unix)]
            ino: std::os::unix::fs::MetadataExt::ino(&m),
        })
    }
}

/// The token(s) a server accepts, replaceable while it serves.
#[derive(Debug)]
pub struct TokenSet {
    tokens: ArcSwap<Tokens>,
    /// The file the token came from, if it can be read again.
    source: Option<PathBuf>,
    /// How long the previous token stays valid after a rotation.
    grace: Duration,
    stamp: Mutex<Option<FileStamp>>,
    /// Rotations to a new token.
    pub rotations: AtomicU64,
    /// Re-reads that found no valid token (the current one was kept).
    pub reload_failures: AtomicU64,
}

/// What [`TokenSet::reload`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reload {
    /// The file holds a new token, now current.
    Rotated,
    /// The file holds the current token.
    Unchanged,
    /// The token is not from a file.
    NotReloadable,
}

impl TokenSet {
    /// A token that is never replaced.
    #[must_use]
    pub fn fixed(token: Token) -> Self {
        Self::new(token, None, Duration::ZERO)
    }

    /// The token in `path`, which [`reload`](Self::reload) reads again; the
    /// previous token stays valid for `grace` after a rotation.
    pub fn from_file(path: &Path, grace: Duration) -> anyhow::Result<Self> {
        let stamp = FileStamp::of(path).ok();
        let token = Token::from_file(path)?;
        let set = Self::new(token, Some(path.to_owned()), grace);
        *set.stamp.lock().unwrap_or_else(PoisonError::into_inner) = stamp;
        Ok(set)
    }

    fn new(token: Token, source: Option<PathBuf>, grace: Duration) -> Self {
        Self {
            tokens: ArcSwap::from_pointee(Tokens {
                current: token,
                previous: None,
            }),
            source,
            grace,
            stamp: Mutex::new(None),
            rotations: AtomicU64::new(0),
            reload_failures: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// Whether `presented` is the current token, or the previous one while
    /// its grace period lasts. Both comparisons run whichever matches.
    #[must_use]
    pub fn matches(&self, presented: &[u8], now: Instant) -> bool {
        let t = self.tokens.load();
        let current = t.current.matches(presented);
        let previous = t
            .previous
            .as_ref()
            .is_some_and(|(p, until)| p.matches(presented) & (now < *until));
        current | previous
    }

    /// Reads the token file again. A new valid token becomes current and
    /// the old one is accepted until `now + grace`; an unreadable file or
    /// an invalid token leaves everything as it was and is an error.
    pub fn reload(&self, now: Instant) -> anyhow::Result<Reload> {
        let Some(path) = &self.source else {
            return Ok(Reload::NotReloadable);
        };
        let stamp = FileStamp::of(path).ok();
        let token = match Token::from_file(path) {
            Ok(t) => t,
            Err(e) => {
                self.reload_failures.fetch_add(1, Ordering::Relaxed);
                // Remember the stamp so a broken file is not re-read (and
                // logged) at every poll; fixing it changes the stamp.
                *self.stamp.lock().unwrap_or_else(PoisonError::into_inner) = stamp;
                return Err(e);
            }
        };
        *self.stamp.lock().unwrap_or_else(PoisonError::into_inner) = stamp;
        let old = self.tokens.load();
        if old.current.0 == token.0 {
            return Ok(Reload::Unchanged);
        }
        let previous = (!self.grace.is_zero()).then(|| (old.current.clone(), now + self.grace));
        self.tokens.store(Arc::new(Tokens {
            current: token,
            previous,
        }));
        self.rotations.fetch_add(1, Ordering::Relaxed);
        Ok(Reload::Rotated)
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
    /// Most client addresses tracked at once (the least recently failing
    /// is forgotten first).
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

/// Failed authentication attempts per client address (`None`: unknown).
#[derive(Debug)]
pub struct FailureLimiter {
    config: LimiterConfig,
    clients: Mutex<HashMap<Option<IpAddr>, Strikes>>,
    /// `clients.len()`, read without the lock so that a server nobody
    /// attacks never takes it.
    tracked: AtomicUsize,
    /// Requests refused because their address was locked out.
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

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<Option<IpAddr>, Strikes>> {
        self.clients.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `Err(retry_after)` if `client` is locked out at `now`.
    pub fn check(&self, client: Option<IpAddr>, now: Instant) -> Result<(), Duration> {
        if self.config.max_failures == 0 || self.tracked.load(Ordering::Relaxed) == 0 {
            return Ok(());
        }
        match self.lock().get(&client).and_then(|s| s.locked_until) {
            Some(until) if until > now => {
                self.throttled.fetch_add(1, Ordering::Relaxed);
                Err(until - now)
            }
            _ => Ok(()),
        }
    }

    /// Counts a refused token from `client`; returns the lockout it
    /// started, if any.
    pub fn record_failure(&self, client: Option<IpAddr>, now: Instant) -> Option<Duration> {
        let c = self.config;
        if c.max_failures == 0 {
            return None;
        }
        let mut map = self.lock();
        if !map.contains_key(&client) && map.len() >= c.max_tracked {
            map.retain(|_, s| now.saturating_duration_since(s.quiet_since()) <= c.window);
            if map.len() >= c.max_tracked
                && let Some(oldest) = map
                    .iter()
                    .min_by_key(|(_, s)| s.quiet_since())
                    .map(|(k, _)| *k)
            {
                map.remove(&oldest);
            }
        }
        let s = map.entry(client).or_insert(Strikes {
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
            s.locked_until = Some(now + d);
            self.lockouts.fetch_add(1, Ordering::Relaxed);
        }
        self.tracked.store(map.len(), Ordering::Relaxed);
        lockout
    }

    /// Forgets `client`'s failures (it presented a valid token).
    pub fn record_success(&self, client: Option<IpAddr>) {
        if self.tracked.load(Ordering::Relaxed) == 0 {
            return;
        }
        let mut map = self.lock();
        map.remove(&client);
        self.tracked.store(map.len(), Ordering::Relaxed);
    }
}

impl Default for FailureLimiter {
    fn default() -> Self {
        Self::new(LimiterConfig::default())
    }
}

/// What the HTTP routes require.
#[derive(Debug, Clone, Default)]
pub enum Auth {
    /// Nothing is checked.
    #[default]
    Open,
    /// Writes are refused with 403.
    ReadOnly,
    /// Writes need a token from `tokens`; reads too if `reads`.
    Token { tokens: Arc<TokenSet>, reads: bool },
}

impl Auth {
    /// [`Auth::Token`] with one fixed token.
    #[must_use]
    pub fn token(token: Token, reads: bool) -> Self {
        Self::Token {
            tokens: Arc::new(TokenSet::fixed(token)),
            reads,
        }
    }

    /// Whether a request to this route class needs a token at all.
    #[must_use]
    pub fn needs_token(&self, write: bool) -> bool {
        matches!(self, Self::Token { reads, .. } if write || *reads)
    }
}

/// Outcome of checking a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Allow,
    /// 401: no valid token.
    Unauthorized,
    /// 403: the route is disabled.
    Forbidden,
}

impl Auth {
    /// Whether a request to a write route (`write`) or a read route, with
    /// this `Authorization` header value, may proceed.
    #[must_use]
    pub fn check(&self, write: bool, authorization: Option<&[u8]>) -> Verdict {
        self.check_at(write, authorization, Instant::now())
    }

    /// [`check`](Self::check) at `now` (which decides whether a previous
    /// token's grace period is over).
    #[must_use]
    pub fn check_at(&self, write: bool, authorization: Option<&[u8]>, now: Instant) -> Verdict {
        match self {
            Self::Open => Verdict::Allow,
            Self::ReadOnly if write => Verdict::Forbidden,
            Self::ReadOnly => Verdict::Allow,
            Self::Token { reads: false, .. } if !write => Verdict::Allow,
            Self::Token { tokens, .. } => {
                let presented = authorization.and_then(bearer).unwrap_or(&[]);
                // An empty token never matches (tokens have 16+ bytes), and
                // the comparison runs either way.
                if tokens.matches(presented, now) {
                    Verdict::Allow
                } else {
                    Verdict::Unauthorized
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
        assert_eq!(auth.check(true, Some(good.as_bytes())), Verdict::Allow);
        assert_eq!(
            auth.check(true, Some(format!("bearer  {T} ").as_bytes())),
            Verdict::Allow
        );
        for bad in [
            None,
            Some(&b"Bearer"[..]),
            Some(b"Bearer "),
            Some(b"Basic MDEyMzQ1Njc4OWFiY2RlZi10b2tlbg=="),
            Some(T.as_bytes()),
            Some(b"Bearer 0123456789abcdef-tokeN"),
        ] {
            assert_eq!(auth.check(true, bad), Verdict::Unauthorized, "{bad:?}");
            assert_eq!(auth.check(false, bad), Verdict::Allow);
        }
        let reads = Auth::token(token, true);
        assert_eq!(reads.check(false, None), Verdict::Unauthorized);
        assert_eq!(reads.check(false, Some(good.as_bytes())), Verdict::Allow);
        assert_eq!(
            Auth::ReadOnly.check(true, Some(good.as_bytes())),
            Verdict::Forbidden
        );
        assert_eq!(Auth::ReadOnly.check(false, None), Verdict::Allow);
        assert_eq!(Auth::Open.check(true, None), Verdict::Allow);
    }

    fn temp_token_file(name: &str, token: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rankd-auth-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("token");
        std::fs::write(&path, format!("{token}\n")).unwrap();
        path
    }

    /// Replaces the file the way an operator should: write aside, rename.
    fn replace(path: &Path, text: &str) {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text).unwrap();
        std::fs::rename(&tmp, path).unwrap();
    }

    #[test]
    fn rotation_accepts_old_and_new_during_the_grace_period() {
        const NEW: &str = "fedcba9876543210-rotated";
        let path = temp_token_file("rotate", T);
        let set = TokenSet::from_file(&path, Duration::from_secs(60)).unwrap();
        let t0 = Instant::now();
        assert!(set.matches(T.as_bytes(), t0));
        assert_eq!(set.reload_if_changed(t0).unwrap(), None);
        assert_eq!(set.reload(t0).unwrap(), Reload::Unchanged);

        replace(&path, &format!("{NEW}\n"));
        assert_eq!(set.reload_if_changed(t0).unwrap(), Some(Reload::Rotated));
        assert_eq!(set.rotations.load(Ordering::Relaxed), 1);
        assert!(set.matches(NEW.as_bytes(), t0));
        assert!(set.matches(T.as_bytes(), t0 + Duration::from_secs(59)));
        assert!(!set.matches(T.as_bytes(), t0 + Duration::from_secs(60)));
        assert!(set.matches(NEW.as_bytes(), t0 + Duration::from_secs(3600)));
        assert!(!set.matches(b"something-else-entirely", t0));

        // A broken file keeps the current token and is not re-read until it
        // changes again.
        replace(&path, "short\n");
        assert!(set.reload_if_changed(t0).is_err());
        assert_eq!(set.reload_failures.load(Ordering::Relaxed), 1);
        assert_eq!(set.reload_if_changed(t0).unwrap(), None);
        assert!(set.matches(NEW.as_bytes(), t0));
        std::fs::remove_file(&path).unwrap();
        assert!(set.reload(t0).is_err());
        assert!(set.matches(NEW.as_bytes(), t0));

        // Without a grace period the old token stops at once; a second
        // rotation forgets the first token entirely.
        let path = temp_token_file("rotate0", T);
        let set = TokenSet::from_file(&path, Duration::ZERO).unwrap();
        replace(&path, NEW);
        assert_eq!(set.reload(t0).unwrap(), Reload::Rotated);
        assert!(!set.matches(T.as_bytes(), t0));
        assert!(set.matches(NEW.as_bytes(), t0));
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();

        let fixed = TokenSet::fixed(Token::new(T).unwrap());
        assert_eq!(fixed.reload(t0).unwrap(), Reload::NotReloadable);
        assert_eq!(fixed.reload_if_changed(t0).unwrap(), None);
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
        let a = Some(IpAddr::from([10, 0, 0, 1]));
        let b = Some(IpAddr::from([10, 0, 0, 2]));
        let t = Instant::now();
        let s = Duration::from_secs;
        assert_eq!(l.record_failure(a, t), None);
        assert_eq!(l.record_failure(a, t), None);
        assert!(l.check(a, t).is_ok());
        assert_eq!(l.record_failure(a, t), Some(s(1)));
        assert_eq!(l.check(a, t), Err(s(1)));
        assert!(l.check(b, t).is_ok());
        // After the lockout, each further failure doubles it, up to the cap.
        let mut now = t + s(1);
        assert!(l.check(a, now).is_ok());
        for expect in [2, 4, 8, 8] {
            assert_eq!(l.record_failure(a, now), Some(s(expect)));
            now += s(expect);
        }
        // A correct token clears the count.
        l.record_success(a);
        assert_eq!(l.record_failure(a, now), None);
        // Failures older than the window are forgotten.
        l.record_failure(a, now);
        assert_eq!(l.record_failure(a, now + s(61)), None);
        // At most `max_tracked` addresses; quiet ones are dropped first.
        let c = Some(IpAddr::from([10, 0, 0, 3]));
        l.record_failure(b, now + s(62));
        l.record_failure(c, now + s(63));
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
            assert_eq!(off.record_failure(a, t), None);
        }
        assert!(off.check(a, t).is_ok());
    }
}

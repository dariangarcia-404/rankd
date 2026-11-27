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

use std::fmt;
use std::path::Path;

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

/// What the HTTP routes require.
#[derive(Debug, Clone, Default)]
pub enum Auth {
    /// Nothing is checked.
    #[default]
    Open,
    /// Writes are refused with 403.
    ReadOnly,
    /// Writes need the token; reads too if `reads`.
    Token { token: Token, reads: bool },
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
        match self {
            Self::Open => Verdict::Allow,
            Self::ReadOnly if write => Verdict::Forbidden,
            Self::ReadOnly => Verdict::Allow,
            Self::Token { reads: false, .. } if !write => Verdict::Allow,
            Self::Token { token, .. } => {
                let presented = authorization.and_then(bearer).unwrap_or(&[]);
                // An empty token never matches (tokens have 16+ bytes), and
                // the comparison runs either way.
                if token.matches(presented) {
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
        let auth = Auth::Token {
            token: token.clone(),
            reads: false,
        };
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
        let reads = Auth::Token { token, reads: true };
        assert_eq!(reads.check(false, None), Verdict::Unauthorized);
        assert_eq!(reads.check(false, Some(good.as_bytes())), Verdict::Allow);
        assert_eq!(
            Auth::ReadOnly.check(true, Some(good.as_bytes())),
            Verdict::Forbidden
        );
        assert_eq!(Auth::ReadOnly.check(false, None), Verdict::Allow);
        assert_eq!(Auth::Open.check(true, None), Verdict::Allow);
    }
}

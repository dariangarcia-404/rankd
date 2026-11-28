# Security policy

## Reporting a vulnerability

Please report security problems privately, through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
("Report a vulnerability" on this repository's Security tab), not in a
public issue. Include the version or commit, how to reproduce, and what an
attacker gains. You should get an answer within a week.

This is a personal project maintained in spare time: there is no bug
bounty, and fixes land on `main` (and in the next tagged release) rather
than as backports.

## Supported versions

Only the latest release and `main` get fixes.

## What the server defends against, and what it does not

`rankd serve` is meant to run behind a trusted network boundary. What is
in place, all covered by tests (see the README's Testing section):

* Write and admin routes (`POST /items`, `DELETE /items/{id}`,
  `POST /snapshot`) need a bearer token; without a configured token they
  answer 403. `--auth-reads` protects the read routes too. A JSON token
  file can name several clients with `read`, `write` and `admin` scopes
  (`POST /snapshot` is admin-only), and writes are logged with the
  client's name.
* Tokens come from a file or the environment, never the command line
  (visible in `ps`); comparison is constant-time; every failure gets the
  same 401; repeated failures lock the client out with a doubling backoff.
* Optional TLS (`--tls-cert`, `--tls-key`, rustls), with a handshake
  timeout and a cap on handshakes in progress; a server with tokens on a
  non-loopback address without TLS logs a warning. The certificate and key
  are re-read on `SIGHUP` and when they change; a pair that does not parse
  or whose key does not match the certificate is refused, logged and
  counted, and the current certificate keeps serving. A new certificate
  empties the TLS session cache, so no client resumes a session made under
  the old one (relevant when rotating a compromised key).
* `rankd health --tls` checks the server's certificate against
  `--ca-cert`; `--insecure-skip-verify` (no certificate check) is refused
  for any address that is not loopback.
* Request bodies are parsed strictly (unknown fields rejected), insert
  batches are bounded (by 1,000 items and by `--max-unmerged`; larger
  ones get 400), and inserts are refused with 503 when merges fall
  behind. Embeddings with a non-finite value or a zero norm are refused;
  any finite non-zero row normalises to unit length (no f32 overflow or
  underflow in the norm), so no inserted row can be all zeros or NaN.
* A background merge that keeps failing is retried with exponential
  backoff (1 s doubling to 60 s), so a persistent fault such as an
  unwritable `--vector-dir` cannot pin a core or flood the log.
* Deadlines derived from `--auth-token-grace-s` and the lockout are
  computed without overflow: a huge value means "never expires" rather
  than a panic that would silently stop token reloads.
* Snapshots and the write-ahead log are checksummed and validated before
  use; corrupt files stop start-up instead of being half-loaded.
* No `unsafe` code in the engine crates (`unsafe_code = "forbid"`; the
  wasm demo crate denies it and allows only the glue `wasm-bindgen`
  generates).
* The container image runs as a non-root user on distroless, and the
  compose file drops all capabilities and mounts the root filesystem
  read-only.

Known limits (also in the README's Known gaps): no general request-rate
limiting (only failed authentication is limited); per-address lockouts
can be triggered by a neighbour behind the same NAT or proxy; the
`/health` and `/metrics` routes are open unless `--auth-reads` is set and
reveal catalog sizes; TLS has no client-certificate authentication, no
OCSP stapling and no SNI-based certificate selection, and a reload does not
check the new certificate's chain or expiry (it only checks that the key
matches); connections opened before a certificate rotation keep the old
session until they close.

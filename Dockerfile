# syntax=docker/dockerfile:1.7
#
# rankd server image: a static-ish release binary on distroless, non-root.
#
#   docker build -t rankd .
#   docker run --rm -p 8080:8080 rankd            # the 300-item test model
#   docker run --rm -p 8080:8080 -v "$PWD/artifacts:/artifacts:ro" rankd \
#     serve --artifacts /artifacts --addr 0.0.0.0:8080 --snapshot /data/catalog.snap
#
# The image ships the tiny model the test suite uses (crates/rankd/tests/
# fixtures/tiny) so that it starts anywhere; mount real artifacts (trained
# with train/, see README) for real numbers.

ARG RUST_VERSION=1

FROM rust:${RUST_VERSION}-slim-bookworm AS build
WORKDIR /src
# Manifests first, so dependency builds are cached across source changes.
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    CARGO_PROFILE_RELEASE_STRIP=debuginfo \
    cargo build --locked --release -p rankd --bin rankd \
 && install -D -m 0755 target/release/rankd /out/rankd \
 && mkdir -p /out/data

# gcr.io/distroless/cc: glibc and libgcc only; no shell, no package manager.
FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=build /out/rankd /usr/local/bin/rankd
COPY crates/rankd/tests/fixtures/tiny /models/tiny
# Snapshot and write-ahead log location, writable by the non-root user.
COPY --from=build --chown=65532:65532 /out/data /data
USER 65532:65532
EXPOSE 8080
VOLUME ["/data"]
# SIGTERM: stop accepting, drain for up to --shutdown-timeout-s, then write
# the final snapshot. Give it longer than that before SIGKILL
# (docker stop -t 30, or stop_grace_period in compose).
STOPSIGNAL SIGTERM
# Plain HTTP. With --tls-cert/--tls-key, override it with the TLS form, e.g.
#   CMD ["/usr/local/bin/rankd", "health", "--addr", "127.0.0.1:8080",
#        "--tls", "--ca-cert", "/certs/ca.pem", "--tls-server-name", "rankd.example.com"]
# or, trusting whatever answers on loopback inside the container,
#   ... "--tls", "--insecure-skip-verify"]
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
  CMD ["/usr/local/bin/rankd", "health", "--addr", "127.0.0.1:8080"]
ENTRYPOINT ["/usr/local/bin/rankd"]
CMD ["serve", "--artifacts", "/models/tiny", "--addr", "0.0.0.0:8080", \
     "--snapshot", "/data/catalog.snap", "--shutdown-timeout-s", "20"]

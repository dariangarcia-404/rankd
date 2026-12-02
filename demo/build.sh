#!/usr/bin/env bash
# Builds the browser demo into demo/dist/: the rankd-wasm crate compiled to
# wasm32 (wasm-bindgen glue), the TypeScript bundled with esbuild, the page,
# and the packed catalogue. The output is static; serve it with any file
# server, e.g. `python3 -m http.server -d demo/dist 8000`.
#
# Needs: rustup with the wasm32-unknown-unknown target (Homebrew's rustc has
# no wasm32 standard library, so this script uses rustup's toolchain only,
# leaving whatever `cargo` is first on PATH alone), wasm-bindgen-cli at the
# version pinned in crates/rankd-wasm/Cargo.toml, and Node.js with npm.
#
# Environment: RANKD_REPO_URL (optional) adds a "Source" link to the page;
# RUST_TOOLCHAIN (default: stable) picks the rustup toolchain.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/.." && pwd)"
toolchain="${RUST_TOOLCHAIN:-stable}"

# rustup from Homebrew is keg-only; look there and in ~/.cargo/bin.
for dir in /opt/homebrew/opt/rustup/bin /usr/local/opt/rustup/bin "$HOME/.cargo/bin"; do
  [[ -d "$dir" ]] && PATH="$PATH:$dir"
done
command -v rustup >/dev/null || { echo "build.sh: rustup not found (brew install rustup, or https://rustup.rs)" >&2; exit 1; }
if ! rustup run "$toolchain" rustc --print target-libdir --target wasm32-unknown-unknown >/dev/null 2>&1 \
  || [[ ! -d "$(rustup run "$toolchain" rustc --print target-libdir --target wasm32-unknown-unknown)" ]]; then
  echo "build.sh: run: rustup target add wasm32-unknown-unknown --toolchain $toolchain" >&2
  exit 1
fi

want="$(sed -n 's/^wasm-bindgen = "=\(.*\)"/\1/p' "$root/crates/rankd-wasm/Cargo.toml")"
have="$(wasm-bindgen --version 2>/dev/null | awk '{print $2}' || true)"
if [[ "$have" != "$want" ]]; then
  echo "build.sh: need wasm-bindgen-cli $want (found: ${have:-none}):" >&2
  echo "  cargo install wasm-bindgen-cli --version $want --locked" >&2
  exit 1
fi

# Name the toolchain's binaries explicitly: `rustup run` alone does not stop
# cargo from picking up a different rustc earlier on PATH.
cargo_bin="$(rustup which --toolchain "$toolchain" cargo)"
rustc_bin="$(rustup which --toolchain "$toolchain" rustc)"

echo "==> rankd-wasm (wasm32, release, SIMD128)"
# The workspace release profile keeps line tables for profiling; the demo
# drops them (they triple the module) and links with fat LTO.
(
  cd "$root"
  CARGO_PROFILE_RELEASE_DEBUG=false \
  CARGO_PROFILE_RELEASE_LTO=fat \
  CARGO_PROFILE_RELEASE_PANIC=abort \
  # Panic locations embed source paths: map the home directory (cargo's
  # registry lives under it) and the checkout to neutral prefixes so the
  # published module carries no local paths.
  RUSTFLAGS="-C target-feature=+simd128 --remap-path-prefix=$HOME=~ --remap-path-prefix=$root=rankd" \
  RUSTC="$rustc_bin" \
    "$cargo_bin" build --locked -p rankd-wasm --release \
      --target wasm32-unknown-unknown --target-dir target/wasm
)
rm -rf "$here/src/pkg"
wasm-bindgen --target web --out-dir "$here/src/pkg" \
  "$root/target/wasm/wasm32-unknown-unknown/release/rankd_wasm.wasm"

echo "==> TypeScript"
cd "$here"
[[ -d node_modules/esbuild && -d node_modules/typescript ]] || npm ci --no-audit --no-fund
npx --no-install tsc --noEmit

rm -rf dist
mkdir -p dist
npx --no-install esbuild src/main.ts src/worker.ts --bundle --format=esm --target=es2022 \
  --minify --sourcemap --outdir=dist --log-level=warning \
  --define:__REPO_URL__="\"${RANKD_REPO_URL:-}\""
cp src/pkg/rankd_wasm_bg.wasm dist/
cp index.html style.css dist/
gzip -9 -n -c data/catalog.safetensors > dist/catalog.bin.gz

echo "==> demo/dist"
(cd dist && for f in *; do printf '  %-22s %8.1f KB\n' "$f" "$(($(wc -c < "$f")))e-3"; done)
total=$(cat dist/*.wasm dist/*.js dist/*.css dist/*.html dist/catalog.bin.gz | wc -c)
printf '  download, uncompressed wasm/js: %.2f MB\n' "$(echo "$total / 1000000" | bc -l)"

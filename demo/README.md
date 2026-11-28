# rankd in the browser

The rankd engine compiled to WebAssembly, with a page that animates the
HNSW search. Everything runs client-side: a static `dist/` folder.

## Build

Needs rustup (Homebrew's `rustc` has no wasm32 standard library; the
script uses rustup's toolchain explicitly and leaves the rest of your PATH
alone), `wasm-bindgen-cli` at the version pinned in
`crates/rankd-wasm/Cargo.toml`, and Node.js 20+.

```sh
brew install rustup                      # or https://rustup.rs
rustup toolchain install stable --target wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
demo/build.sh                            # -> demo/dist/
python3 -m http.server -d demo/dist 8000 # any static file server works
```

`RANKD_REPO_URL=https://... demo/build.sh` adds a "Source" link to the
page. `dist/` is about 3.9 MB: the catalogue (3.2 MB gzipped, inflated in
the worker with `DecompressionStream`), the wasm module (0.6 MB) and
under 50 KB of JS, CSS and HTML.

## How it fits together

* `crates/rankd-wasm`: `Engine` decodes the catalogue, builds the HNSW
  index and an SQ8 copy of it, and runs the server's five stages with the
  `rankd-hnsw` and `rankd` (`default-features = false`) code; `Demo` is
  its `wasm-bindgen` face. `cargo test -p rankd-wasm` runs the same code
  natively on the shipped catalogue.
* `src/worker.ts`: loads the module and the catalogue, builds the index,
  warms the browser's optimising compiler up, answers requests.
* `src/main.ts`, `src/map.ts`: the page and the canvas renderer (the
  30,000-point scatter is cached offscreen; each frame draws only the walk).
* `data/catalog.safetensors`: the packed catalogue, made by
  `tools/make_catalog.py` from artifacts trained with this repository's
  code:

  ```sh
  cd train && python -m rankd_train.train --items 30000 --users 20000 --out ../artifacts-demo && cd ..
  pip install scikit-learn   # for the t-SNE layout
  python demo/tools/make_catalog.py --artifacts artifacts-demo --out demo/data/catalog.safetensors
  ```

* `tools/screenshots.mjs` and `tools/make_gif.py`: the images in `docs/`
  (headless Chrome over the DevTools protocol; `?at=0.6` holds the replay
  at 60%, `?theme=light` forces a theme).

What the demo does not show, and where it differs from the benchmarked
server, is listed under Known gaps in the top-level README.

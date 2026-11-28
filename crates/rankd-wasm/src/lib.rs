//! The rankd engine in the browser: a `wasm-bindgen` wrapper around
//! [`engine::Engine`], which runs the serving pipeline on the real
//! `rankd-hnsw` index and `rankd` models. The page in `demo/` drives it from
//! a Web Worker; see `demo/README.md`.

pub mod clock;
pub mod engine;

use wasm_bindgen::prelude::*;

pub use engine::{BuildReport, Engine, Request, Response};

fn js_err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

/// The engine as JavaScript sees it.
#[wasm_bindgen]
#[derive(Debug)]
pub struct Demo {
    engine: Engine,
}

#[wasm_bindgen]
impl Demo {
    /// Decodes the packed catalogue (`catalog.safetensors`).
    #[wasm_bindgen(constructor)]
    pub fn new(bundle: &[u8]) -> Result<Demo, JsError> {
        Ok(Self {
            engine: Engine::from_bundle(bundle, None).map_err(js_err)?,
        })
    }

    /// Builds the HNSW index (and its SQ8 copy); returns a JSON report.
    #[wasm_bindgen(js_name = buildIndex)]
    pub fn build_index(&mut self, m: usize, ef_construction: usize) -> Result<String, JsError> {
        let report = self
            .engine
            .build_index(m, ef_construction)
            .map_err(js_err)?;
        serde_json::to_string(&report).map_err(js_err)
    }

    /// Runs one request (JSON, see [`Request`]); returns a JSON [`Response`].
    pub fn recommend(&mut self, request: &str) -> Result<String, JsError> {
        let req: Request = serde_json::from_str(request).map_err(js_err)?;
        let resp = self.engine.recommend(&req).map_err(js_err)?;
        serde_json::to_string(&resp).map_err(js_err)
    }

    /// The last request's graph walk (see [`Engine::trace`]).
    pub fn trace(&self) -> Vec<u32> {
        self.engine.trace().to_vec()
    }

    /// The t-SNE layout, `[x0, y0, x1, y1, ..]` in 0..=65535.
    pub fn xy(&self) -> Vec<u16> {
        self.engine.xy.clone()
    }

    pub fn categories(&self) -> Vec<u32> {
        self.engine.category.clone()
    }

    /// Each node's top layer.
    pub fn levels(&self) -> Vec<u8> {
        self.engine.levels()
    }

    /// The catalogue's labels and training metrics (JSON).
    pub fn meta(&self) -> String {
        self.engine.demo_json.clone()
    }

    pub fn len(&self) -> usize {
        self.engine.n
    }

    #[wasm_bindgen(js_name = isEmpty)]
    pub fn is_empty(&self) -> bool {
        self.engine.n == 0
    }
}

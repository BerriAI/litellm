//! The console's assets, read from the directory `xtask console-build` produced (plan P10 Task 35,
//! D1): `[console] dist_dir`. Embedding the build into the binary is not done: it needs a crate
//! this workspace does not carry yet.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use axum::Router;
use litellm_api_http::console::{Asset, AssetSource, ConsoleConfig, router};
use litellm_api_http::session::CookieConfig;
use sha2::{Digest, Sha256};

use crate::config::ConsoleSection;

/// Serves files below one directory; a path that leaves it, or is not a plain file, is unknown.
pub(crate) struct DirAssets {
    root: Option<PathBuf>,
}

impl DirAssets {
    pub(crate) fn new(dir: Option<&Path>) -> DirAssets {
        DirAssets {
            root: dir.and_then(|dir| fs::canonicalize(dir).ok()),
        }
    }
}

fn content_type(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or_default() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

impl AssetSource for DirAssets {
    fn get(&self, path: &str) -> Option<Asset> {
        let root = self.root.as_ref()?;
        let relative = Path::new(path);
        if relative
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
        {
            return None;
        }
        let full = fs::canonicalize(root.join(relative)).ok()?;
        if !full.starts_with(root) || !full.is_file() {
            return None;
        }
        let bytes = fs::read(&full).ok()?;
        let etag = format!("\"{}\"", hex::encode(Sha256::digest(&bytes)));
        Some(Asset {
            bytes,
            content_type: content_type(path).to_owned(),
            etag,
        })
    }
}

/// The console routes of this configuration.
pub(crate) fn routes(console: &ConsoleSection, cookies: &CookieConfig) -> Router {
    router(
        Arc::new(DirAssets::new(console.dist_dir.as_deref())),
        ConsoleConfig {
            enabled: console.enabled,
            root_redirect: console.root_redirect.clone(),
            frame_origins: console.frame_origins.clone(),
            data_plane_url: console.data_plane_url.clone(),
            secure: cookies.secure,
            default_language: "en".to_owned(),
        },
    )
}

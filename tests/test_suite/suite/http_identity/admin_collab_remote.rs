//! The remote documents the sample rig (`AdminRig::for_samples`) gives the routes that fetch a
//! catalog on demand: two loopback servers that serve real documents derived from the embedded
//! ones, each different from the version the rig has active, so a refresh or a reload activates
//! a new version and writes its audit row.
//!
//! The servers live as long as the `Remote`; the rig keeps it for its whole lifetime.

use std::time::Duration;

use litellm_infra_catalog::embedded::EMBEDDED_BETA_HEADERS;
use litellm_infra_catalog::remote::{RefreshSourceConfig, RemoteCatalogSource, RetryPolicy};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_test_suite::catalog_fixture::{Server, embedded_entries};
use serde_json::{Value, json};

/// The input price of `gpt-4o` in the served price catalog: not the embedded one, and not the
/// one of `catalog_with_changed_price` (the second version the rig seeds).
const REMOTE_INPUT_PRICE: f64 = 0.000321;

/// A Bedrock beta name of the embedded beta header document, and the name the served document
/// gives it.
const BEDROCK_BETA: &str = "advanced-tool-use-2025-11-20";
const REMOTE_BEDROCK_NAME: &str = "remote-renamed-for-bedrock-1";

/// The loopback servers of the remote catalog sources.
pub(super) struct Remote {
    catalog: Server,
    beta_headers: Server,
}

/// The embedded price catalog with the input price of `gpt-4o` changed to `REMOTE_INPUT_PRICE`.
fn remote_price_catalog() -> Vec<u8> {
    let mut entries = embedded_entries().expect("the embedded price catalog is a JSON object");
    let entry = entries
        .get_mut("gpt-4o")
        .and_then(Value::as_object_mut)
        .expect("the embedded price catalog has a gpt-4o object");
    entry.insert("input_cost_per_token".to_owned(), json!(REMOTE_INPUT_PRICE));
    serde_json::to_vec(&entries).expect("a JSON object serializes")
}

/// The embedded beta header document with the Bedrock name of `BEDROCK_BETA` changed.
fn remote_beta_headers() -> Vec<u8> {
    let mut document: Value = serde_json::from_slice(EMBEDDED_BETA_HEADERS)
        .expect("the embedded beta header document is JSON");
    document["bedrock"][BEDROCK_BETA] = json!(REMOTE_BEDROCK_NAME);
    serde_json::to_vec(&document).expect("a JSON value serializes")
}

/// Starts the servers: the price catalog and the beta header document.
pub(super) async fn start() -> Remote {
    Remote {
        catalog: Server::start(&remote_price_catalog(), 0)
            .await
            .expect("the price catalog server starts on loopback"),
        beta_headers: Server::start(&remote_beta_headers(), 0)
            .await
            .expect("the beta header server starts on loopback"),
    }
}

fn source(server: &Server) -> RemoteCatalogSource {
    RemoteCatalogSource::new(
        &HttpClients::new(HttpConfig::default()).unwrap(),
        RefreshSourceConfig {
            url: server.url(),
            expected_sha256: None,
            pinned_commit: None,
            allow_private: vec!["127.0.0.0/8".parse().unwrap()],
            max_bytes: 64 * 1024 * 1024,
            retry: RetryPolicy {
                max_attempts: 1,
                backoff_base_seconds: 0.01,
                jitter_max_seconds: 0.0,
                max_wait: Duration::from_millis(100),
                ..RetryPolicy::default()
            },
        },
    )
    .unwrap()
}

impl Remote {
    /// A source of the served price catalog.
    pub(super) fn catalog_source(&self) -> RemoteCatalogSource {
        source(&self.catalog)
    }

    /// A source of the served beta header document.
    pub(super) fn beta_header_source(&self) -> RemoteCatalogSource {
        source(&self.beta_headers)
    }
}

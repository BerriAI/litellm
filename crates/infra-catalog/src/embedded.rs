//! The price catalog compiled into the binary; activated only when the database has no active
//! version (design §8.8, plan D9).

use litellm_domain::catalog::beta_headers::{self, Catalog, CatalogIssue};
use litellm_domain::cost::catalog::{CatalogDocument, CatalogError, parse_document};

/// Raw bytes of the embedded `model_prices_and_context_window.json`.
pub const EMBEDDED_PRICE_CATALOG: &[u8] =
    include_bytes!("../data/model_prices_and_context_window.json");

/// Parses the embedded snapshot.
pub fn document() -> Result<CatalogDocument, CatalogError> {
    parse_document(EMBEDDED_PRICE_CATALOG)
}

/// Raw bytes of the embedded `anthropic_beta_headers_config.json`, the document a gateway without
/// a remote source (or in local-only mode) runs on.
pub const EMBEDDED_BETA_HEADERS: &[u8] =
    include_bytes!("../data/anthropic_beta_headers_config.json");

/// Parses the embedded beta header catalog.
pub fn beta_headers_document() -> Result<Catalog, CatalogIssue> {
    beta_headers::parse(EMBEDDED_BETA_HEADERS)
}

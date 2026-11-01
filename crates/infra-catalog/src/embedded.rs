//! The price catalog compiled into the binary; activated only when the database has no active
//! version (design §8.8, plan D9).

use litellm_domain::cost::catalog::{CatalogDocument, CatalogError, parse_document};

/// Raw bytes of the embedded `model_prices_and_context_window.json`.
pub const EMBEDDED_PRICE_CATALOG: &[u8] =
    include_bytes!("../data/model_prices_and_context_window.json");

/// Parses the embedded snapshot.
pub fn document() -> Result<CatalogDocument, CatalogError> {
    parse_document(EMBEDDED_PRICE_CATALOG)
}

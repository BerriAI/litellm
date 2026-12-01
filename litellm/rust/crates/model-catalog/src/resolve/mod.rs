mod catalog_reads;
mod image;
mod lookup;
mod names;
#[cfg(test)]
mod tests;

pub use catalog_reads::{AZURE_RENAMES, CatalogReads};
pub use image::*;
pub use lookup::{
    CatalogSource, Found, InferredProvider, ModelInfoOf, Row, filled_fields, model_info_of,
};
pub use names::{MODEL_INFO_ORDER, REGISTRATION_KEYS, Spelling, Spellings, Through};

/// Port of Python's `_check_provider_match`: a row without a `litellm_provider` matches every provider
fn provider_matches(entry_provider: Option<&str>, provider: &str) -> bool {
    let Some(entry_provider) = entry_provider else {
        return true;
    };
    provider.is_empty()
        || entry_provider == provider
        || matches!(provider, "vertex_ai" | "fireworks_ai") && entry_provider.starts_with(provider)
        || provider.starts_with("bedrock") && entry_provider.starts_with("bedrock")
        || matches!(provider, "litellm_proxy" | "github" | "nadir")
        || provider == "azure_ai" && matches!(entry_provider, "azure" | "openai")
}

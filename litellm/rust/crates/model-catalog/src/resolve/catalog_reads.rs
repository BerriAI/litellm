//! The catalog lookup's reads over a table whose rows are JSON: the Rust host's `Catalog`, and pricing's view of
//! Python's table. The renames are Python's data, `litellm.azure_llms` and the Vertex model lists

use std::convert::Infallible;
use std::sync::Arc;

use serde_json::Value;

use super::lookup::{
    CatalogSource, InferredProvider, ModelInfoOf, Row, filled_fields, model_info_of,
};
use crate::fallback::CapabilityRules;
use crate::view::CatalogView;
use crate::wire::Fields;

/// `litellm.azure_llms` and `litellm.azure_embedding_models`: Azure deployment names `get_model_info` reads as
/// another model
pub const AZURE_RENAMES: [(&str, &str); 6] = [
    ("gpt-35-turbo", "azure/gpt-35-turbo"),
    ("gpt-35-turbo-instruct", "azure/gpt-35-turbo-instruct"),
    ("azure/gpt-41", "gpt-4.1"),
    ("azure/gpt-41-mini", "gpt-4.1-mini"),
    ("azure/gpt-41-nano", "gpt-4.1-nano"),
    ("ada", "azure/ada"),
];

/// The Vertex model lists a bare Vertex name is read through, as the prefix and suffix that spell it and the
/// `litellm_provider` of the rows Python builds the list from: `litellm.vertex_llama3_models` under `meta/`, and the
/// Mistral and AI21 lists by their `@latest` names
const VERTEX_LISTINGS: [(&str, &str, &str); 3] = [
    ("meta/", "", "vertex_ai-llama_models"),
    ("", "@latest", "vertex_ai-mistral_models"),
    ("", "@latest", "vertex_ai-ai21_models"),
];

impl Row<Value> for Arc<Fields> {
    fn field(&self, name: &str) -> Option<&Value> {
        self.get(name)
    }

    fn fields<'a>(&'a self) -> impl Iterator<Item = (&'a str, &'a Value)>
    where
        Value: 'a,
    {
        self.iter().map(|(name, value)| (name.as_str(), value))
    }
}

/// A table and its capability rules as the catalog lookup reads them. Its callers name the provider, so it infers
/// none
pub struct CatalogReads<'a, V: ?Sized> {
    table: &'a V,
    rules: &'a CapabilityRules,
}

impl<'a, V: CatalogView + ?Sized> CatalogReads<'a, V> {
    pub fn new(table: &'a V, rules: &'a CapabilityRules) -> Self {
        Self { table, rules }
    }

    /// `get_model_info_helper(model, provider, catalog_only=True)` over this table
    pub fn model_info_of(&self, model: &str, provider: Option<&str>) -> ModelInfoOf<Arc<Fields>> {
        match model_info_of(model, provider, self) {
            Ok(found) => found,
            Err(never) => match never {},
        }
    }

    /// The fields of what `model_info_of` found, with what the rules flagged for a row's provider filled in
    pub fn fields_of(&self, found: &ModelInfoOf<Arc<Fields>>) -> Option<Fields> {
        match filled_fields(found, self) {
            Ok(fields) => fields.map(|fields| fields.into_iter().collect()),
            Err(never) => match never {},
        }
    }

    /// `name` is a model `listing` holds: a row under it, or under `vertex_ai/` and it, whose provider is `listing`
    fn lists(&self, listing: &str, name: &str) -> bool {
        [format!("vertex_ai/{name}"), name.to_owned()]
            .iter()
            .filter_map(|key| self.table.fields(key))
            .any(|row| row.get("litellm_provider").and_then(Value::as_str) == Some(listing))
    }
}

impl<V: CatalogView + ?Sized> CatalogSource<Value> for CatalogReads<'_, V> {
    type Error = Infallible;
    type Row = Arc<Fields>;

    fn find_key(&self, name: &str) -> Result<Option<String>, Infallible> {
        Ok(self.table.find_key(name))
    }

    fn row(&self, key: &str) -> Result<Option<Arc<Fields>>, Infallible> {
        Ok(self.table.fields(key))
    }

    fn capability_fields(&self, name: &str) -> Result<Option<Arc<Fields>>, Infallible> {
        Ok(self.rules.matching(name).map(Arc::new))
    }

    fn filling_fields(&self, key: &str, provider: &str) -> Result<Option<Arc<Fields>>, Infallible> {
        Ok(Some(Arc::new(self.rules.filling(key, provider))))
    }

    fn inferred_provider(&self, _: &str) -> Result<Option<InferredProvider>, Infallible> {
        Ok(None)
    }

    fn renamed_model(
        &self,
        model: &str,
        provider: Option<&str>,
    ) -> Result<Option<String>, Infallible> {
        let azure = AZURE_RENAMES
            .iter()
            .find(|(name, _)| *name == model)
            .map(|(_, renamed)| *renamed);
        let named = azure.unwrap_or(model);
        let vertex = (provider == Some("vertex_ai"))
            .then(|| {
                VERTEX_LISTINGS
                    .iter()
                    .map(|(prefix, suffix, listing)| (format!("{prefix}{named}{suffix}"), listing))
                    .find(|(name, listing)| self.lists(listing, name))
                    .map(|(name, _)| name)
            })
            .flatten();
        Ok(vertex.or(azure.map(str::to_owned)))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::test_support::{bundled_rules, json_table};

    /// Azure deployment names read as the model they stand for, and a bare Vertex name as the `meta/` or `@latest`
    /// name a Vertex listing holds, under `vertex_ai/` or not
    #[rstest]
    #[case::an_azure_deployment_name("gpt-35-turbo", None, Some("azure/gpt-35-turbo"))]
    #[case::a_llama_name("llama-9", Some("vertex_ai"), Some("meta/llama-9"))]
    #[case::a_mistral_name("codestral-9", Some("vertex_ai"), Some("codestral-9@latest"))]
    #[case::an_ai21_name_without_the_vertex_prefix(
        "jamba-9",
        Some("vertex_ai"),
        Some("jamba-9@latest")
    )]
    #[case::a_llama_name_through_another_provider("llama-9", Some("openai"), None)]
    #[case::a_name_under_another_listing("gemma-9", Some("vertex_ai"), None)]
    #[case::a_name_no_listing_holds("gemini-9", Some("vertex_ai"), None)]
    fn the_rust_host_renames_what_pythons_lists_rename(
        #[case] model: &str,
        #[case] provider: Option<&str>,
        #[case] expected: Option<&str>,
    ) {
        let table = json_table(&[
            (
                "vertex_ai/meta/llama-9",
                json!({"litellm_provider": "vertex_ai-llama_models"}),
            ),
            (
                "vertex_ai/codestral-9@latest",
                json!({"litellm_provider": "vertex_ai-mistral_models"}),
            ),
            (
                "jamba-9@latest",
                json!({"litellm_provider": "vertex_ai-ai21_models"}),
            ),
            (
                "vertex_ai/meta/gemma-9",
                json!({"litellm_provider": "vertex_ai-gemma_models"}),
            ),
        ]);
        let rules = CapabilityRules::default();

        let renamed = CatalogReads::new(&table, &rules).renamed_model(model, provider);

        assert_eq!(renamed, Ok(expected.map(str::to_owned)));
    }

    /// A row the Rust host finds takes what the capability rules flagged for its provider fill in, and keeps its own
    #[rstest]
    fn the_rust_host_fills_a_row_from_its_flagged_rules() {
        let table = json_table(&[(
            "claude-test-9",
            json!({"litellm_provider": "anthropic", "mode": "chat", "max_input_tokens": 1}),
        )]);
        let rules = bundled_rules();
        let reads = CatalogReads::new(&table, &rules);

        let fields = reads
            .fields_of(&reads.model_info_of("claude-test-9", Some("anthropic")))
            .expect("the row is found");

        assert_eq!(
            (
                fields.contains_key("supports_tool_search"),
                fields.get("max_input_tokens")
            ),
            (true, Some(&json!(1)))
        );
    }
}

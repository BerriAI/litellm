//! The catalog-only `get_model_info` lookup: `_look_up_model_info` with `catalog_only=True` in `litellm/utils.py`, up
//! to the row it found, and `mapped_model_fill_missing` for a caller that reads that row's fields

use super::{MODEL_INFO_ORDER, Spellings, Through, provider_matches};
use crate::FieldValue;
use indexmap::IndexMap;

/// `_BACKFILL_MODES`
const BACKFILL_MODES: [&str; 2] = ["chat", "responses"];
/// `PROVIDERS_THAT_AUTHENTICATE_ON_PROVIDER_INFO`, whose `get_llm_provider` runs an OAuth device flow
const AUTHENTICATING_PROVIDERS: [&str; 2] = ["github_copilot", "chatgpt"];
const MODE: &str = "mode";
const PROVIDER: &str = "litellm_provider";

/// `get_llm_provider(model)` for a model named without a provider
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferredProvider {
    pub split_model: String,
    pub provider: String,
}

/// A row or a capability rule's fields, in the host's own form, read without copying it
pub trait Row<V> {
    fn field(&self, name: &str) -> Option<&V>;
    fn fields<'a>(&'a self) -> impl Iterator<Item = (&'a str, &'a V)>
    where
        V: 'a;
}

impl<V> Row<V> for IndexMap<String, V> {
    fn field(&self, name: &str) -> Option<&V> {
        self.get(name)
    }

    fn fields<'a>(&'a self) -> impl Iterator<Item = (&'a str, &'a V)>
    where
        V: 'a,
    {
        self.iter().map(|(name, value)| (name.as_str(), value))
    }
}

/// What the lookup reads from a host's table, in the host's own value type
pub trait CatalogSource<V> {
    type Error;
    type Row: Row<V>;
    /// `get_model_cost_key`: `name` when the table has it, else the key that differs from it only in case
    fn find_key(&self, name: &str) -> Result<Option<String>, Self::Error>;
    /// The row under exactly `key`
    fn row(&self, key: &str) -> Result<Option<Self::Row>, Self::Error>;
    /// `match_capability_generalizations(name)`
    fn capability_fields(&self, name: &str) -> Result<Option<Self::Row>, Self::Error>;
    /// `match_fill_missing_generalizations(key, provider)`
    fn filling_fields(&self, key: &str, provider: &str) -> Result<Option<Self::Row>, Self::Error>;
    /// `get_llm_provider(model)`, `None` when it raises
    fn inferred_provider(&self, model: &str) -> Result<Option<InferredProvider>, Self::Error>;
    /// The name the lookup reads `model` as before it starts: an Azure deployment name as its model, and a Vertex
    /// model by its `meta/` or `@latest` spelling when `provider` is `vertex_ai`. `None` when it keeps `model`
    fn renamed_model(
        &self,
        model: &str,
        provider: Option<&str>,
    ) -> Result<Option<String>, Self::Error>;
}

/// The row a lookup found
#[derive(Clone, Debug, PartialEq)]
pub struct Found<R> {
    /// The key it matched, or the name a capability rule matched
    pub key: String,
    /// The provider the lookup read the names through, which `ModelInfoBase` falls back to
    pub provider: Option<String>,
    pub row: R,
}

/// What `get_model_info_helper(model, provider, catalog_only=True)` finds
#[derive(Clone, Debug, PartialEq)]
pub enum ModelInfoOf<R> {
    /// A row under one of the seven names whose provider matches
    Row(Found<R>),
    /// No name is a key and a capability rule matches, which carries no prices
    Rule(Found<R>),
    /// `ModelNotMappedError`
    Unmapped,
}

/// The catalog-only `get_model_info` lookup of `model` through `custom_llm_provider`
pub fn model_info_of<V: FieldValue, S: CatalogSource<V>>(
    model: &str,
    custom_llm_provider: Option<&str>,
    source: &S,
) -> Result<ModelInfoOf<S::Row>, S::Error> {
    let provider = custom_llm_provider.map(|provider| match provider {
        "vertex_ai_beta" => "vertex_ai",
        provider => provider,
    });
    let renamed = source.renamed_model(model, provider)?;
    let model = renamed.as_deref().unwrap_or(model);
    let (names, provider) = potential_names(
        model,
        provider.or_else(|| authenticating_provider(model)),
        source,
    )?;
    let order = names.in_order(&MODEL_INFO_ORDER);
    if let Some((key, row)) = first_registered_match(&order, provider.as_deref(), source)? {
        return Ok(ModelInfoOf::Row(Found { key, provider, row }));
    }
    let Some((key, row)) = generalization(&order, source)? else {
        return Ok(ModelInfoOf::Unmapped);
    };
    Ok(ModelInfoOf::Rule(Found { key, provider, row }))
}

/// The fields of what the lookup found: a row with what `mapped_model_fill_missing` fills, or a rule's fields. `None`
/// for a model it did not map
pub fn filled_fields<V: FieldValue, S: CatalogSource<V>>(
    found: &ModelInfoOf<S::Row>,
    source: &S,
) -> Result<Option<IndexMap<String, V>>, S::Error> {
    let owned = |row: &S::Row| -> IndexMap<String, V> {
        row.fields()
            .map(|(name, value)| (name.to_owned(), value.clone()))
            .collect()
    };
    match found {
        ModelInfoOf::Row(found) => {
            let missing = missing_fields(&found.key, &found.row, source)?;
            Ok(Some(missing.into_iter().chain(owned(&found.row)).collect()))
        }
        ModelInfoOf::Rule(found) => Ok(Some(owned(&found.row))),
        ModelInfoOf::Unmapped => Ok(None),
    }
}

/// `declared_authenticating_provider(model)`: the provider prefix of a model one of them authenticates
fn authenticating_provider(model: &str) -> Option<&str> {
    let (prefix, _) = model.split_once('/')?;
    AUTHENTICATING_PROVIDERS.contains(&prefix).then_some(prefix)
}

/// `get_potential_model_names`, with the provider it read the names through
fn potential_names<V, S: CatalogSource<V>>(
    model: &str,
    provider: Option<&str>,
    source: &S,
) -> Result<(Spellings, Option<String>), S::Error> {
    if let Some(provider) = provider {
        return Ok((
            Spellings::of(model, Through::Named(provider)),
            Some(provider.to_owned()),
        ));
    }
    let inferred = source.inferred_provider(model)?;
    Ok((
        Spellings::of(model, Through::Inferred(inferred.as_ref())),
        inferred.map(|inferred| inferred.provider),
    ))
}

/// `_first_registered_match`: the first name that is a key whose row's provider matches
fn first_registered_match<V: FieldValue, S: CatalogSource<V>>(
    order: &[&str],
    provider: Option<&str>,
    source: &S,
) -> Result<Option<(String, S::Row)>, S::Error> {
    for name in order {
        let Some(key) = source.find_key(name)? else {
            continue;
        };
        let Some(row) = source.row(&key)? else {
            continue;
        };
        let entry_provider = row.field(PROVIDER).and_then(FieldValue::text);
        if provider_matches(entry_provider.as_deref(), provider.unwrap_or_default()) {
            return Ok(Some((key, row)));
        }
    }
    Ok(None)
}

/// `mapped_model_fill_missing`: what the capability rules flagged for the row's provider fill in that the row leaves
/// out, for a row whose mode backfills
fn missing_fields<V: FieldValue, S: CatalogSource<V>>(
    key: &str,
    row: &S::Row,
    source: &S,
) -> Result<Vec<(String, V)>, S::Error> {
    let mode = match row.field(MODE) {
        Some(mode) => mode.text(),
        None => Some("chat".to_owned()),
    };
    let provider = match row.field(PROVIDER) {
        Some(provider) => provider.text(),
        None => Some(String::new()),
    };
    let (Some(mode), Some(provider)) = (mode, provider) else {
        return Ok(Vec::new());
    };
    if !BACKFILL_MODES.contains(&mode.as_str()) {
        return Ok(Vec::new());
    }
    let Some(filling) = source.filling_fields(key, &provider)? else {
        return Ok(Vec::new());
    };
    Ok(filling
        .fields()
        .filter(|(name, _)| row.field(name).is_none())
        .map(|(name, value)| (name.to_owned(), value.clone()))
        .collect())
}

/// `_get_model_info_from_generalization`: rules lose to any name that is a key, whatever its provider
fn generalization<V, S: CatalogSource<V>>(
    order: &[&str],
    source: &S,
) -> Result<Option<(String, S::Row)>, S::Error> {
    for name in order {
        if source.find_key(name)?.is_some() {
            return Ok(None);
        }
    }
    for name in order {
        if let Some(fields) = source.capability_fields(name)? {
            return Ok(Some(((*name).to_owned(), fields)));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::convert::Infallible;

    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;

    /// A host's table, with the answers only the host knows set per test
    #[derive(Default)]
    struct Table {
        rows: BTreeMap<&'static str, Value>,
        rules: BTreeMap<&'static str, Value>,
        filling: BTreeMap<&'static str, Value>,
        inferred: BTreeMap<&'static str, (&'static str, &'static str)>,
        renamed: BTreeMap<&'static str, &'static str>,
    }

    fn fields(value: Value) -> IndexMap<String, Value> {
        serde_json::from_value(value).expect("an object")
    }

    impl Table {
        fn with_rows(rows: impl IntoIterator<Item = (&'static str, Value)>) -> Self {
            Self {
                rows: rows.into_iter().collect(),
                ..Self::default()
            }
        }
    }

    impl CatalogSource<Value> for Table {
        type Error = Infallible;
        type Row = IndexMap<String, Value>;

        fn find_key(&self, name: &str) -> Result<Option<String>, Infallible> {
            Ok(self
                .rows
                .keys()
                .find(|key| key.eq_ignore_ascii_case(name))
                .map(|key| (*key).to_owned()))
        }

        fn row(&self, key: &str) -> Result<Option<IndexMap<String, Value>>, Infallible> {
            Ok(self.rows.get(key).cloned().map(fields))
        }

        fn capability_fields(
            &self,
            name: &str,
        ) -> Result<Option<IndexMap<String, Value>>, Infallible> {
            Ok(self.rules.get(name).cloned().map(fields))
        }

        fn filling_fields(
            &self,
            key: &str,
            _: &str,
        ) -> Result<Option<IndexMap<String, Value>>, Infallible> {
            Ok(self.filling.get(key).cloned().map(fields))
        }

        fn inferred_provider(&self, model: &str) -> Result<Option<InferredProvider>, Infallible> {
            Ok(self
                .inferred
                .get(model)
                .map(|(split_model, provider)| InferredProvider {
                    split_model: (*split_model).to_owned(),
                    provider: (*provider).to_owned(),
                }))
        }

        fn renamed_model(
            &self,
            model: &str,
            _: Option<&str>,
        ) -> Result<Option<String>, Infallible> {
            Ok(self.renamed.get(model).map(|name| (*name).to_owned()))
        }
    }

    fn claude() -> Value {
        json!({"litellm_provider": "anthropic", "mode": "chat", "input_cost_per_token": 3e-6})
    }

    fn lookup(
        table: &Table,
        model: &str,
        provider: Option<&str>,
    ) -> ModelInfoOf<IndexMap<String, Value>> {
        match model_info_of(model, provider, table) {
            Ok(found) => found,
            Err(never) => match never {},
        }
    }

    /// What a lookup found: its outcome, key and the provider it read the names through
    fn found(
        lookup: &ModelInfoOf<IndexMap<String, Value>>,
    ) -> (&'static str, Option<&str>, Option<&str>) {
        match lookup {
            ModelInfoOf::Row(found) => ("row", Some(found.key.as_str()), found.provider.as_deref()),
            ModelInfoOf::Rule(found) => {
                ("rule", Some(found.key.as_str()), found.provider.as_deref())
            }
            ModelInfoOf::Unmapped => ("unmapped", None, None),
        }
    }

    #[rstest]
    #[case::its_own_key(Some("anthropic"), "claude-test-1", ("row", Some("claude-test-1"), Some("anthropic")))]
    #[case::behind_its_provider_prefix(None, "anthropic/claude-test-1", ("row", Some("claude-test-1"), Some("anthropic")))]
    #[case::case_folded(Some("anthropic"), "Claude-Test-1", ("row", Some("claude-test-1"), Some("anthropic")))]
    #[case::a_row_of_another_provider(Some("openai"), "claude-test-1", ("unmapped", None, None))]
    #[case::an_authenticating_providers_prefix(None, "github_copilot/gpt-9", ("row", Some("gpt-9"), Some("github_copilot")))]
    #[case::vertex_beta_read_as_vertex(Some("vertex_ai_beta"), "claude-vertex-1", ("row", Some("vertex_ai/claude-vertex-1"), Some("vertex_ai")))]
    #[case::a_fireworks_name_under_its_resource_path(Some("fireworks_ai"), "glm-9", ("row", Some("fireworks_ai/accounts/fireworks/models/glm-9"), Some("fireworks_ai")))]
    #[case::a_renamed_model(Some("openai"), "gpt-35-turbo", ("row", Some("gpt-3.5-turbo"), Some("openai")))]
    #[case::a_name_no_row_or_rule_has(Some("anthropic"), "claude-unlisted-9", ("unmapped", None, None))]
    fn a_lookup_finds_the_first_name_whose_row_has_its_provider(
        #[case] provider: Option<&str>,
        #[case] model: &str,
        #[case] expected: (&str, Option<&str>, Option<&str>),
    ) {
        let table = Table {
            inferred: [("anthropic/claude-test-1", ("claude-test-1", "anthropic"))].into(),
            renamed: [("gpt-35-turbo", "gpt-3.5-turbo")].into(),
            ..Table::with_rows([
                ("claude-test-1", claude()),
                ("gpt-9", json!({"litellm_provider": "github_copilot"})),
                ("gpt-3.5-turbo", json!({"litellm_provider": "openai"})),
                (
                    "vertex_ai/claude-vertex-1",
                    json!({"litellm_provider": "vertex_ai"}),
                ),
                (
                    "fireworks_ai/accounts/fireworks/models/glm-9",
                    json!({"litellm_provider": "fireworks_ai"}),
                ),
            ])
        };

        assert_eq!(found(&lookup(&table, model, provider)), expected);
    }

    /// A capability rule answers only when no name is a key, whatever that key's provider
    #[rstest]
    #[case::no_name_is_a_key("claude-newfamily-9", "anthropic", ("rule", Some("anthropic/claude-newfamily-9"), Some("anthropic")))]
    #[case::a_key_of_another_provider_wins("claude-test-1", "openai", ("unmapped", None, None))]
    fn a_capability_rule_answers_a_name_no_row_has(
        #[case] model: &str,
        #[case] provider: &str,
        #[case] expected: (&str, Option<&str>, Option<&str>),
    ) {
        let rule = json!({"supports_vision": true});
        let table = Table {
            rules: [
                ("anthropic/claude-newfamily-9", rule.clone()),
                ("openai/claude-test-1", rule),
            ]
            .into(),
            ..Table::with_rows([("claude-test-1", claude())])
        };

        let answer = lookup(&table, model, Some(provider));

        assert_eq!(found(&answer), expected);
    }

    /// The rules flagged for a row's provider fill only what a chat or responses row leaves out
    #[rstest]
    #[case::a_chat_row(json!({"mode": "chat"}), Some(json!(true)), json!(1))]
    #[case::a_row_without_a_mode(json!({}), Some(json!(true)), json!(1))]
    #[case::a_responses_row(json!({"mode": "responses"}), Some(json!(true)), json!(1))]
    #[case::an_embedding_row(json!({"mode": "embedding"}), None, json!(1))]
    #[case::a_mode_that_is_not_text(json!({"mode": 1}), None, json!(1))]
    fn missing_fields_are_filled_for_a_row_that_backfills(
        #[case] mode: Value,
        #[case] vision: Option<Value>,
        #[case] max_input: Value,
    ) {
        let row: serde_json::Map<String, Value> = fields(json!({"max_input_tokens": 1}))
            .into_iter()
            .chain(fields(mode))
            .collect();
        let table = Table {
            filling: [(
                "claude-test-1",
                json!({"supports_vision": true, "max_input_tokens": 9}),
            )]
            .into(),
            ..Table::with_rows([("claude-test-1", Value::Object(row))])
        };

        let found = lookup(&table, "claude-test-1", Some("anthropic"));
        let Ok(Some(filled)) = filled_fields(&found, &table) else {
            panic!("the row is found")
        };

        assert_eq!(
            (
                filled.get("supports_vision").cloned(),
                filled.get("max_input_tokens").cloned()
            ),
            (vision, Some(max_input))
        );
    }

    /// A capability rule's fields are its own: nothing fills them, and a model the lookup did not map has none
    #[rstest]
    fn only_a_row_is_filled() {
        let table = Table {
            rules: [(
                "anthropic/claude-newfamily-9",
                json!({"supports_vision": true}),
            )]
            .into(),
            filling: [(
                "anthropic/claude-newfamily-9",
                json!({"max_input_tokens": 9}),
            )]
            .into(),
            ..Table::default()
        };

        assert_eq!(
            (
                filled_fields(
                    &lookup(&table, "claude-newfamily-9", Some("anthropic")),
                    &table
                ),
                filled_fields(
                    &lookup(&table, "claude-unlisted-9", Some("anthropic")),
                    &table
                ),
            ),
            (Ok(Some(fields(json!({"supports_vision": true})))), Ok(None))
        );
    }
}

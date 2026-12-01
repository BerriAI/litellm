//! The shared backend rows a router writes a deployment's metadata to beside the row under its id, and what it
//! takes back from them when the deployment goes. Python's router calls it from `register_deployment_in_model_cost`
//! and `withdraw_shared_capabilities` (`litellm/router_rust/surface/registry.py`)

use std::collections::BTreeSet;

use indexmap::IndexMap;
use serde_json::Value;

use crate::{Candidates, CatalogSource, HostValue, registration_base};

/// The `ModelInfoBase` fields that are neither a `CustomPricingLiteLLMParams` price nor a fact about one deployment.
/// `tests/unit/test_router_model_cost_isolation.py` fails when Python's schema drifts from it
const SHARED_FIELDS: [&str; 62] = [
    "bedrock_converse_supports_strict_tools",
    "bedrock_output_config_effort_ceiling",
    "default_reasoning_effort",
    "key",
    "litellm_provider",
    "max_input_tokens",
    "max_output_tokens",
    "max_tokens",
    "mode",
    "prompt_cache_min_tokens",
    "provider_specific_entry",
    "reasoning_effort_levels",
    "rpm",
    "search_free_requests",
    "supported_audio_formats",
    "supported_endpoints",
    "supports_adaptive_thinking",
    "supports_anthropic_compaction",
    "supports_anthropic_thinking_payload",
    "supports_audio_input",
    "supports_audio_output",
    "supports_bedrock_converse_cache_point",
    "supports_box_questions",
    "supports_computer_use",
    "supports_embedding_image_input",
    "supports_function_calling",
    "supports_image_size",
    "supports_legacy_thinking",
    "supports_low_reasoning_effort",
    "supports_max_reasoning_effort",
    "supports_media_in_tool_response",
    "supports_mid_conversation_system",
    "supports_minimal_reasoning_effort",
    "supports_native_streaming",
    "supports_native_structured_output",
    "supports_none_reasoning_effort",
    "supports_openai_prompt_cache_breakpoint",
    "supports_output_config",
    "supports_parallel_function_calling",
    "supports_part_media_resolution",
    "supports_prompt_cache_breakpoint",
    "supports_prompt_caching",
    "supports_reasoning",
    "supports_response_schema",
    "supports_sampling_params",
    "supports_system_messages",
    "supports_thinking_cache_preservation",
    "supports_tool_choice",
    "supports_tool_search",
    "supports_url_context",
    "supports_video_input",
    "supports_vision",
    "supports_web_search",
    "supports_xhigh_reasoning_effort",
    "thinking_always_on",
    "thinking_on_by_default",
    "token_count_tokenizer",
    "tpm",
    "use_openai_responses_path",
    "uses_embed_content",
    "vertex_ai_audio_api",
    "web_search_billing_unit",
];

/// Its reader checks the deployment's own flag first, so on the shared row only `true` adds anything
pub const SHARED_ONLY_WHEN_TRUE: [&str; 1] = ["supports_box_questions"];

/// Reach a shared row only where the catalog sets none
const TOKEN_LIMITS: [&str; 3] = ["max_input_tokens", "max_output_tokens", "max_tokens"];

const ROUTABLE_MODES: [&str; 2] = ["chat", "responses"];
/// `RESPONSES_ONLY_PROVIDERS`, which read a row's mode by name to pick their endpoint
const RESPONSES_ONLY_PROVIDERS: [&str; 2] = ["chatgpt", "github_copilot"];
const RESPONSES: &str = "responses";
const MODE: &str = "mode";
const PROVIDER: &str = "litellm_provider";
const RESPONSES_SEGMENT: &str = "responses/";

/// A host's value in a deployment's metadata, read only where placement branches on it
pub trait FieldValue: Clone {
    /// Python's `value is True`
    fn is_true(&self) -> bool;
    /// Python's `isinstance(value, str)`
    fn text(&self) -> Option<String>;
}

impl FieldValue for Value {
    fn is_true(&self) -> bool {
        *self == Value::Bool(true)
    }

    fn text(&self) -> Option<String> {
        self.as_str().map(str::to_owned)
    }
}

/// What placement reads from the host's table besides what the catalog lookup reads
pub trait PlacementSource<V>: CatalogSource<V> {
    /// `field` of the row under `key` in `catalog_with_runtime_registrations()`, the table without the rows routers
    /// register: `None` when there is no row there, `Some(None)` when the row leaves the field out or holds `None`
    fn catalog_field(&self, key: &str, field: &str) -> Result<Option<Option<V>>, Self::Error>;
}

/// `model_cost_registration_key`: the row a `register_model` write of `key` lands on
fn registration_key<V: HostValue, S: PlacementSource<V>>(
    key: &str,
    source: &S,
) -> Result<String, S::Error> {
    Ok(registration_base(key, &IndexMap::new(), None, source)?.key)
}

/// `model_cost_registration_row(key, provider).get("mode")`, `None` when it is missing or `None`
fn registered_mode<V: HostValue, S: PlacementSource<V>>(
    key: &str,
    provider: Option<&V>,
    source: &S,
) -> Result<Option<V>, S::Error> {
    let provider = provider.cloned().unwrap_or_else(|| source.new_text(""));
    let landing = registration_base(
        key,
        &IndexMap::from([(PROVIDER.to_owned(), provider)]),
        None,
        source,
    )?;
    let row = source
        .row(&landing.key)?
        .filter(|row| !row.is_empty())
        .unwrap_or(landing.base);
    Ok(row.get(MODE).filter(|mode| !mode.is_none()).cloned())
}

type Placed<V> = Vec<(String, IndexMap<String, V>)>;
/// An entry's backend keys and the flags it sets `true`, which make two withdrawals the same
type Withdrawing = (BTreeSet<String>, BTreeSet<&'static str>);

/// The model a deployment calls and the provider it declares, from its `litellm_params`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Backend {
    pub model: String,
    pub custom_llm_provider: Option<String>,
}

/// A router entry as withdrawal reads it: its backend, `None` when its `model` is not text, and its `model_info`
#[derive(Clone, Debug)]
pub struct Entry<V> {
    pub backend: Option<Backend>,
    pub model_info: IndexMap<String, V>,
}

impl<V: HostValue> Entry<V> {
    fn backend_keys(&self) -> BTreeSet<String> {
        self.backend
            .as_ref()
            .map(|backend| backend_keys(&backend.model, backend.custom_llm_provider.as_deref()))
            .into_iter()
            .flatten()
            .collect()
    }

    /// The shared-only-when-true flags this entry sets `true`
    fn set_true(&self) -> BTreeSet<&'static str> {
        SHARED_ONLY_WHEN_TRUE
            .into_iter()
            .filter(|field| self.model_info.get(*field).is_some_and(FieldValue::is_true))
            .collect()
    }

    fn row_keys<S: PlacementSource<V>>(&self, source: &S) -> Result<BTreeSet<String>, S::Error> {
        self.backend_keys()
            .iter()
            .map(|key| registration_key(key, source))
            .collect()
    }
}

/// The rows a deployment of `model` through `custom_llm_provider` shares with every deployment of the same backend,
/// each with the part of `registered` it writes there, in the order Python registers them
pub fn shared_registrations<V: HostValue, S: PlacementSource<V>>(
    model: &str,
    custom_llm_provider: Option<&str>,
    registered: &IndexMap<String, V>,
    source: &S,
) -> Result<Placed<V>, S::Error> {
    let backend_keys = backend_keys(model, custom_llm_provider);
    let catalog_keys = catalog_keys(model, custom_llm_provider, &backend_keys, source)?;
    let shared = without_catalog_token_limits(shared_fields(registered), &catalog_keys, source)?;
    backend_keys
        .into_iter()
        .map(|key| {
            let fields = with_registered_mode(&key, shared.clone(), source)?;
            Ok((key, fields))
        })
        .collect()
}

/// The entries to withdraw one at a time, one per backend and set of flags, each the last entry with them at the
/// place the first one stood
pub fn distinct_withdrawals<V: HostValue>(entries: &[Entry<V>]) -> Vec<usize> {
    let by_withdrawal: IndexMap<Withdrawing, usize> = entries
        .iter()
        .enumerate()
        .map(|(index, entry)| ((entry.backend_keys(), entry.set_true()), index))
        .collect();
    by_withdrawal.into_values().collect()
}

/// For each flag `removed` set `true`, the shared rows it registered onto that still hold it `true`, reading the
/// `served` deployments only when one does, each set to whether `replacement`, a `served` deployment registering onto one of those rows or the
/// catalog still sets it `true`. Empty when there is nothing to write
pub fn withdrawal<V: HostValue, S: PlacementSource<V>>(
    removed: &Entry<V>,
    replacement: Option<&Entry<V>>,
    served: impl FnOnce() -> Result<Vec<Entry<V>>, S::Error>,
    source: &S,
) -> Result<Placed<bool>, S::Error> {
    let set_true = removed.set_true();
    let Some(backend) = removed.backend.as_ref().filter(|_| !set_true.is_empty()) else {
        return Ok(Vec::new());
    };
    let row_keys = removed.row_keys(source)?;
    let kept = match replacement {
        Some(replacement) if replacement.row_keys(source)? == row_keys => replacement.set_true(),
        _ => BTreeSet::new(),
    };
    let withdrawn: BTreeSet<&str> = set_true.difference(&kept).copied().collect();
    let held = removed
        .backend_keys()
        .into_iter()
        .map(|key| {
            let row_key = registration_key(&key, source)?;
            let holds = withdrawn
                .iter()
                .map(|field| published_sets_true(&row_key, field, source))
                .find(|holds| !matches!(holds, Ok(false)))
                .unwrap_or(Ok(false))?;
            Ok(holds.then_some(key))
        })
        .collect::<Result<Vec<_>, S::Error>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<String>>();
    if held.is_empty() {
        return Ok(Vec::new());
    }
    let siblings = served()?
        .iter()
        .filter(|entry| !entry.set_true().is_disjoint(&withdrawn))
        .map(|entry| Ok((entry.set_true(), entry.row_keys(source)?)))
        .collect::<Result<Vec<_>, S::Error>>()?;
    let siblings_set_true: BTreeSet<&str> = siblings
        .iter()
        .filter(|(_, rows)| !rows.is_disjoint(&row_keys))
        .flat_map(|(set_true, _)| set_true.intersection(&withdrawn).copied())
        .collect();
    let backend_keys = backend_keys(&backend.model, backend.custom_llm_provider.as_deref());
    let catalog_keys = catalog_keys(
        &backend.model,
        backend.custom_llm_provider.as_deref(),
        &backend_keys,
        source,
    )?;
    let restored = withdrawn
        .iter()
        .map(|field| {
            let restored = siblings_set_true.contains(field)
                || catalog_sets_true(&catalog_keys, field, source)?;
            Ok((field.to_string(), restored))
        })
        .collect::<Result<IndexMap<String, bool>, S::Error>>()?;
    Ok(held
        .into_iter()
        .map(|key| (key, restored.clone()))
        .collect())
}

/// Whether the published row under `row_key` holds `field` as `true`
fn published_sets_true<V: HostValue, S: PlacementSource<V>>(
    row_key: &str,
    field: &str,
    source: &S,
) -> Result<bool, S::Error> {
    Ok(source
        .row(row_key)?
        .is_some_and(|row| row.get(field).is_some_and(FieldValue::is_true)))
}

/// The first catalog name with a row decides
fn catalog_sets_true<V: HostValue, S: PlacementSource<V>>(
    catalog_keys: &[String],
    field: &str,
    source: &S,
) -> Result<bool, S::Error> {
    for key in catalog_keys {
        if let Some(value) = source.catalog_field(key, field)? {
            return Ok(value.is_some_and(|value| value.is_true()));
        }
    }
    Ok(false)
}

fn backend_keys(model: &str, custom_llm_provider: Option<&str>) -> Vec<String> {
    let key = match custom_llm_provider {
        Some(provider) => format!("{provider}/{model}"),
        None => model.to_owned(),
    };
    match key.contains(RESPONSES_SEGMENT) {
        true => {
            let alias = key.replace(RESPONSES_SEGMENT, "");
            vec![key, alias]
        }
        false => vec![key],
    }
}

/// Every name the catalog may list the backend model under, with the declared provider
fn catalog_keys<V: HostValue, S: PlacementSource<V>>(
    model: &str,
    custom_llm_provider: Option<&str>,
    backend_keys: &[String],
    source: &S,
) -> Result<Vec<String>, S::Error> {
    let prefix = model.split_once('/').map_or(model, |(prefix, _)| prefix);
    let provider = match custom_llm_provider {
        Some(provider) => Some(provider),
        None => source.is_provider(prefix)?.then_some(prefix),
    };
    let declared = backend_keys.iter().cloned().chain([model.to_owned()]);
    let Some(provider) = provider else {
        return Ok(declared.collect());
    };
    let names = Candidates::potential(model, provider);
    let cost_key = match names.split_model.as_deref() {
        Some(split) => source.provider_cost_key(split, provider)?,
        None => None,
    };
    let provider_prefixed = cost_key
        .filter(|key| !key.is_empty())
        .or(names.provider_prefixed_model_name);
    Ok(declared
        .chain(
            [
                names.split_model,
                names.stripped_model_name,
                names.combined_model_name,
                names.combined_stripped_model_name,
                provider_prefixed,
                names.region_free_combined_model_name,
            ]
            .into_iter()
            .flatten(),
        )
        .collect())
}

fn shared_fields<V: FieldValue>(registered: &IndexMap<String, V>) -> IndexMap<String, V> {
    registered
        .iter()
        .filter(
            |(field, value)| match SHARED_ONLY_WHEN_TRUE.contains(&field.as_str()) {
                true => value.is_true(),
                false => SHARED_FIELDS.contains(&field.as_str()),
            },
        )
        .map(|(field, value)| (field.clone(), value.clone()))
        .collect()
}

/// A deployment's token limit stays off the shared rows when the catalog sets it on any name of the backend model,
/// so one deployment's window never overrides the published one
fn without_catalog_token_limits<V: HostValue, S: PlacementSource<V>>(
    shared: IndexMap<String, V>,
    catalog_keys: &[String],
    source: &S,
) -> Result<IndexMap<String, V>, S::Error> {
    let catalog_sets = |key: &str, field: &str| {
        Ok::<bool, S::Error>(matches!(source.catalog_field(key, field)?, Some(Some(_))))
    };
    let sets_on = |key: &str, field: &str| -> Result<bool, S::Error> {
        Ok(catalog_sets(key, field)?
            || (field == "max_tokens" && catalog_sets(key, "max_output_tokens")?))
    };
    let catalog_limits = TOKEN_LIMITS
        .into_iter()
        .map(|field| {
            let set = catalog_keys
                .iter()
                .map(|key| sets_on(key, field))
                .find(|set| !matches!(set, Ok(false)))
                .unwrap_or(Ok(false))?;
            Ok(set.then_some(field))
        })
        .collect::<Result<Vec<_>, S::Error>>()?;
    Ok(shared
        .into_iter()
        .filter(|(field, _)| !catalog_limits.contains(&Some(field.as_str())))
        .collect())
}

/// A deployment's `chat` or `responses` routes only that deployment, so it never replaces
/// the mode registered for its shared row, and no mode replaces a registered `responses`. A `responses` still marks a
/// row with no mode, since that is how a model missing from the cost map opts into the Responses API. A `chatgpt` or
/// `github_copilot` row takes any mode until it is `responses`. Any other mode is written as the deployment declared
/// it
fn with_registered_mode<V: HostValue, S: PlacementSource<V>>(
    key: &str,
    shared: IndexMap<String, V>,
    source: &S,
) -> Result<IndexMap<String, V>, S::Error> {
    let Some(deployment_mode) = shared.get(MODE).and_then(FieldValue::text) else {
        return Ok(without_mode(shared));
    };
    let registered = registered_mode(key, shared.get(PROVIDER), source)?;
    let registered_responses = registered
        .as_ref()
        .and_then(FieldValue::text)
        .is_some_and(|mode| mode == RESPONSES);
    let responses_only = key.split_once('/').map_or(key, |(provider, _)| provider);
    if !registered_responses
        && (!ROUTABLE_MODES.contains(&deployment_mode.as_str())
            || RESPONSES_ONLY_PROVIDERS.contains(&responses_only))
    {
        return Ok(shared);
    }
    Ok(match registered {
        None if deployment_mode == "chat" => without_mode(shared),
        None => shared,
        Some(registered) => shared
            .into_iter()
            .map(|(field, value)| match field == MODE {
                true => (field, registered.clone()),
                false => (field, value),
            })
            .collect(),
    })
}

fn without_mode<V>(shared: IndexMap<String, V>) -> IndexMap<String, V> {
    shared
        .into_iter()
        .filter(|(field, _)| field != MODE)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;
    use crate::{InferredProvider, Refusal};

    /// `catalog` is the table without router rows and `published` the live one, where a key lands
    #[derive(Default)]
    struct Table {
        catalog: BTreeMap<&'static str, Value>,
        published: BTreeMap<&'static str, Value>,
    }

    impl CatalogSource<Value> for Table {
        type Error = Refusal;

        fn find_key(&self, name: &str) -> Result<Option<String>, Refusal> {
            Ok(self.published.contains_key(name).then(|| name.to_owned()))
        }

        fn row(&self, key: &str) -> Result<Option<IndexMap<String, Value>>, Refusal> {
            Ok(self.published.get(key).and_then(HostValue::as_map))
        }

        fn capability_fields(
            &self,
            _name: &str,
        ) -> Result<Option<IndexMap<String, Value>>, Refusal> {
            Ok(None)
        }

        fn filling_fields(
            &self,
            _key: &str,
            _provider: &str,
        ) -> Result<IndexMap<String, Value>, Refusal> {
            Ok(IndexMap::new())
        }

        fn is_provider(&self, name: &str) -> Result<bool, Refusal> {
            Ok(["openai", "bedrock", "anthropic"].contains(&name))
        }

        fn provider_cost_key(
            &self,
            model: &str,
            provider: &str,
        ) -> Result<Option<String>, Refusal> {
            Ok((provider == "fireworks_ai")
                .then(|| format!("fireworks_ai/accounts/fireworks/models/{model}")))
        }

        fn inferred_provider(&self, model: &str) -> Result<Option<InferredProvider>, Refusal> {
            Ok(model
                .split_once('/')
                .filter(|(provider, _)| ["openai", "bedrock", "anthropic"].contains(provider))
                .map(|(provider, split_model)| InferredProvider {
                    split_model: split_model.to_owned(),
                    provider: provider.to_owned(),
                }))
        }

        fn renamed_model(
            &self,
            _model: &str,
            _provider: Option<&str>,
        ) -> Result<Option<String>, Refusal> {
            Ok(None)
        }

        fn refused(&self, refusal: Refusal) -> Refusal {
            refusal
        }

        fn text_of(&self, value: &Value) -> Result<String, Refusal> {
            Ok(value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_owned))
        }

        fn new_none(&self) -> Value {
            Value::Null
        }

        fn new_text(&self, text: &str) -> Value {
            json!(text)
        }

        fn new_bool(&self, flag: bool) -> Value {
            json!(flag)
        }

        fn new_int(&self, number: i64) -> Value {
            json!(number)
        }

        fn new_map(&self, fields: IndexMap<String, Value>) -> Value {
            Value::Object(fields.into_iter().collect())
        }

        fn new_list(&self, items: Vec<Value>) -> Value {
            Value::Array(items)
        }
    }

    impl PlacementSource<Value> for Table {
        fn catalog_field(&self, key: &str, field: &str) -> Result<Option<Option<Value>>, Refusal> {
            Ok(self
                .catalog
                .get(key)
                .map(|row| row.get(field).filter(|value| !value.is_null()).cloned()))
        }
    }

    fn with_modes(modes: impl IntoIterator<Item = (&'static str, Value)>) -> Table {
        Table {
            published: modes
                .into_iter()
                .map(|(key, mode)| (key, json!({"mode": mode})))
                .collect(),
            ..Table::default()
        }
    }

    fn fields(value: Value) -> IndexMap<String, Value> {
        serde_json::from_value(value).unwrap()
    }

    fn placed(
        model: &str,
        provider: Option<&str>,
        registered: Value,
        table: &Table,
    ) -> Vec<(String, Value)> {
        let placed = shared_registrations(model, provider, &fields(registered), table)
            .expect("nothing is refused");
        placed
            .into_iter()
            .map(|(key, fields)| (key, serde_json::to_value(fields).unwrap()))
            .collect()
    }

    #[rstest]
    #[case::provider_declared("gpt-5", Some("openai"), &["openai/gpt-5"])]
    #[case::no_provider("openai/gpt-5", None, &["openai/gpt-5"])]
    #[case::a_responses_bridge_gets_its_alias("openai/responses/gpt-5", None, &["openai/responses/gpt-5", "openai/gpt-5"])]
    fn a_deployment_writes_every_backend_key(
        #[case] model: &str,
        #[case] provider: Option<&str>,
        #[case] keys: &[&str],
    ) {
        let written: Vec<String> = placed(model, provider, json!({}), &Table::default())
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        assert_eq!(written, keys);
    }

    #[test]
    fn only_shared_schema_fields_reach_the_shared_row() {
        let written = placed(
            "gpt-5",
            Some("openai"),
            json!({
                "id": "deployment-1",
                "input_cost_per_token": 0.5,
                "off_peak_pricing": {},
                "supports_assistant_prefill": true,
                "supports_vision": true,
                "custom_note": "kept under the id",
            }),
            &Table::default(),
        );
        assert_eq!(
            written,
            [("openai/gpt-5".to_owned(), json!({"supports_vision": true}))]
        );
    }

    #[rstest]
    #[case::true_is_shared(json!(true), json!({"supports_box_questions": true}))]
    #[case::false_stays_with_the_deployment(json!(false), json!({}))]
    #[case::text_stays_with_the_deployment(json!("true"), json!({}))]
    fn the_box_questions_flag_is_shared_only_as_true(#[case] flag: Value, #[case] shared: Value) {
        let written = placed(
            "gpt-5",
            Some("openai"),
            json!({"supports_box_questions": flag}),
            &Table::default(),
        );
        assert_eq!(written[0].1, shared);
    }

    #[rstest]
    #[case::the_backend_key_sets_it("gpt-5", "openai/gpt-5", "max_input_tokens", json!({"max_output_tokens": 8, "max_tokens": 9}))]
    #[case::a_bare_name_sets_it("gpt-5", "gpt-5", "max_input_tokens", json!({"max_output_tokens": 8, "max_tokens": 9}))]
    #[case::max_output_tokens_also_counts_as_max_tokens("gpt-5", "gpt-5", "max_output_tokens", json!({"max_input_tokens": 1}))]
    #[case::the_provider_cost_key_sets_it(
        "glm",
        "fireworks_ai/accounts/fireworks/models/glm",
        "max_input_tokens",
        json!({"max_output_tokens": 8, "max_tokens": 9})
    )]
    fn a_token_limit_the_catalog_sets_stays_off_the_shared_row(
        #[case] model: &str,
        #[case] catalog_key: &'static str,
        #[case] catalog_field: &'static str,
        #[case] shared: Value,
    ) {
        let provider = match model {
            "glm" => "fireworks_ai",
            _ => "openai",
        };
        let table = Table {
            catalog: BTreeMap::from([(catalog_key, json!({catalog_field: 1}))]),
            ..Table::default()
        };
        let limits = json!({"max_input_tokens": 1, "max_output_tokens": 8, "max_tokens": 9});
        assert_eq!(placed(model, Some(provider), limits, &table)[0].1, shared);
    }

    #[test]
    fn a_provider_prefix_names_the_catalog_provider_when_none_is_declared() {
        let table = Table {
            catalog: BTreeMap::from([("gpt-5", json!({"max_input_tokens": 1}))]),
            ..Table::default()
        };
        let known = placed("openai/gpt-5", None, json!({"max_input_tokens": 1}), &table);
        let unknown = placed("acme/gpt-5", None, json!({"max_input_tokens": 1}), &table);
        assert_eq!(known[0].1, json!({}));
        assert_eq!(unknown[0].1, json!({"max_input_tokens": 1}));
    }

    #[rstest]
    #[case::no_mode(None, json!({}), json!({}))]
    #[case::a_mode_that_is_not_text(None, json!({"mode": 1}), json!({}))]
    #[case::completion_is_written(None, json!({"mode": "completion"}), json!({"mode": "completion"}))]
    #[case::completion_replaces_a_registered_chat(Some(json!("chat")), json!({"mode": "completion"}), json!({"mode": "completion"}))]
    #[case::completion_keeps_a_registered_responses(Some(json!("responses")), json!({"mode": "completion"}), json!({"mode": "responses"}))]
    #[case::chat_never_marks_a_row(None, json!({"mode": "chat"}), json!({}))]
    #[case::chat_keeps_the_registered_mode(Some(json!("completion")), json!({"mode": "chat"}), json!({"mode": "completion"}))]
    #[case::responses_marks_a_row_with_none(None, json!({"mode": "responses"}), json!({"mode": "responses"}))]
    #[case::responses_keeps_the_registered_mode(Some(json!("chat")), json!({"mode": "responses"}), json!({"mode": "chat"}))]
    fn the_shared_mode_follows_the_registered_one(
        #[case] registered: Option<Value>,
        #[case] deployment: Value,
        #[case] shared: Value,
    ) {
        let table = with_modes(registered.into_iter().map(|mode| ("openai/gpt-5", mode)));
        assert_eq!(
            placed("gpt-5", Some("openai"), deployment, &table)[0].1,
            shared
        );
    }

    #[rstest]
    #[case::chat_replaces_a_registered_chat(Some(json!("chat")), json!({"mode": "chat"}), json!({"mode": "chat"}))]
    #[case::chat_marks_a_row_with_none(None, json!({"mode": "chat"}), json!({"mode": "chat"}))]
    #[case::a_registered_responses_still_wins(Some(json!("responses")), json!({"mode": "chat"}), json!({"mode": "responses"}))]
    fn a_responses_only_provider_row_takes_any_mode(
        #[case] registered: Option<Value>,
        #[case] deployment: Value,
        #[case] shared: Value,
    ) {
        let table = with_modes(registered.into_iter().map(|mode| ("chatgpt/gpt-5", mode)));
        assert_eq!(
            placed("gpt-5", Some("chatgpt"), deployment, &table)[0].1,
            shared
        );
    }

    fn entry(model: &str, model_info: Value) -> Entry<Value> {
        Entry {
            backend: Some(Backend {
                model: model.to_owned(),
                custom_llm_provider: None,
            }),
            model_info: fields(model_info),
        }
    }

    fn box_true(model: &str) -> Entry<Value> {
        entry(model, json!({"supports_box_questions": true}))
    }

    fn holding_box(keys: &[&'static str]) -> Table {
        Table {
            published: keys
                .iter()
                .map(|key| (*key, json!({"supports_box_questions": true})))
                .collect(),
            ..Table::default()
        }
    }

    fn withdrawn(
        removed: &Entry<Value>,
        replacement: Option<&Entry<Value>>,
        served: &[Entry<Value>],
        table: &Table,
    ) -> Vec<(String, Value)> {
        let written = withdrawal(removed, replacement, || Ok(served.to_vec()), table)
            .expect("nothing is refused");
        written
            .into_iter()
            .map(|(key, fields)| (key, serde_json::to_value(fields).unwrap()))
            .collect()
    }

    #[test]
    fn a_removed_flag_no_one_else_sets_is_taken_back() {
        let written = withdrawn(
            &box_true("openai/gpt-5"),
            None,
            &[],
            &holding_box(&["openai/gpt-5"]),
        );
        assert_eq!(
            written,
            [(
                "openai/gpt-5".to_owned(),
                json!({"supports_box_questions": false})
            )]
        );
    }

    #[rstest]
    #[case::the_flag_was_never_true(entry("openai/gpt-5", json!({"supports_box_questions": false})), holding_box(&["openai/gpt-5"]))]
    #[case::no_backend(Entry { backend: None, model_info: fields(json!({"supports_box_questions": true})) }, holding_box(&["openai/gpt-5"]))]
    #[case::the_row_no_longer_holds_it(box_true("openai/gpt-5"), Table::default())]
    fn nothing_is_written_when_no_shared_row_holds_a_removed_flag(
        #[case] removed: Entry<Value>,
        #[case] table: Table,
    ) {
        assert_eq!(withdrawn(&removed, None, &[], &table), []);
    }

    #[test]
    fn only_the_shared_rows_still_holding_the_flag_are_written() {
        let written = withdrawn(
            &box_true("openai/responses/gpt-5"),
            None,
            &[],
            &holding_box(&["openai/gpt-5"]),
        );
        assert_eq!(
            written,
            [(
                "openai/gpt-5".to_owned(),
                json!({"supports_box_questions": false})
            )]
        );
    }

    #[test]
    fn a_replacement_on_the_same_rows_keeps_its_flag() {
        let table = holding_box(&["openai/gpt-5"]);
        assert_eq!(
            withdrawn(
                &box_true("openai/gpt-5"),
                Some(&box_true("openai/gpt-5")),
                &[],
                &table
            ),
            []
        );
        let moved = withdrawn(
            &box_true("openai/gpt-5"),
            Some(&box_true("openai/gpt-6")),
            &[],
            &table,
        );
        assert_eq!(
            moved,
            [(
                "openai/gpt-5".to_owned(),
                json!({"supports_box_questions": false})
            )]
        );
    }

    #[test]
    fn a_served_sibling_landing_on_the_same_row_keeps_the_flag_true() {
        let table = holding_box(&["gpt-5"]);
        let elsewhere = withdrawn(
            &box_true("openai/gpt-5"),
            None,
            &[box_true("openai/gpt-6")],
            &table,
        );
        let sibling = withdrawn(
            &box_true("openai/gpt-5"),
            None,
            &[box_true("gpt-5")],
            &table,
        );
        assert_eq!(
            elsewhere,
            [(
                "openai/gpt-5".to_owned(),
                json!({"supports_box_questions": false})
            )]
        );
        assert_eq!(
            sibling,
            [(
                "openai/gpt-5".to_owned(),
                json!({"supports_box_questions": true})
            )]
        );
    }

    #[rstest]
    #[case::the_first_catalog_row_sets_it(json!({"supports_box_questions": true}), true)]
    #[case::the_first_catalog_row_leaves_it_out(json!({}), false)]
    fn the_first_catalog_row_decides_a_flag_no_sibling_sets(
        #[case] backend_row: Value,
        #[case] restored: bool,
    ) {
        let table = Table {
            catalog: BTreeMap::from([
                ("openai/gpt-5", backend_row),
                ("gpt-5", json!({"supports_box_questions": true})),
            ]),
            ..holding_box(&["openai/gpt-5"])
        };
        let written = withdrawn(&box_true("openai/gpt-5"), None, &[], &table);
        assert_eq!(
            written,
            [(
                "openai/gpt-5".to_owned(),
                json!({"supports_box_questions": restored})
            )]
        );
    }

    #[test]
    fn duplicate_withdrawals_keep_the_last_entry_where_the_first_stood() {
        let entries = [
            box_true("openai/gpt-5"),
            box_true("openai/gpt-6"),
            box_true("openai/gpt-5"),
        ];
        assert_eq!(distinct_withdrawals(&entries), [2, 1]);
    }
}

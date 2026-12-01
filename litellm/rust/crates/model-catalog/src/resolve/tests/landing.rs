//! The catalog lookup and registration landing over a small table, one case per rule of
//! `get_model_info_helper(catalog_only=True)` and `registration_base` in `litellm/utils.py`

use std::collections::BTreeMap;

use indexmap::IndexMap;
use rstest::rstest;
use serde_json::{Value, json};

use crate::resolve::{
    CatalogSource, HostValue, InferredProvider, ModelInfoOf, Refusal, model_info_of,
    registration_base, without_overridden_price_variants,
};

/// A host's table with the answers only Python knows set per test
#[derive(Default)]
struct Table {
    rows: BTreeMap<&'static str, Value>,
    rules: BTreeMap<&'static str, Value>,
    filling: BTreeMap<&'static str, Value>,
    inferred: BTreeMap<&'static str, (&'static str, &'static str)>,
    cost_keys: BTreeMap<&'static str, &'static str>,
    renamed: BTreeMap<&'static str, &'static str>,
}

const PROVIDERS: [&str; 6] = [
    "anthropic",
    "openai",
    "bedrock",
    "vertex_ai",
    "github_copilot",
    "fireworks_ai",
];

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
    type Error = Refusal;

    fn find_key(&self, name: &str) -> Result<Option<String>, Refusal> {
        Ok(self
            .rows
            .keys()
            .find(|key| key.eq_ignore_ascii_case(name))
            .map(|key| (*key).to_owned()))
    }

    fn row(&self, key: &str) -> Result<Option<IndexMap<String, Value>>, Refusal> {
        Ok(self.rows.get(key).cloned().map(fields))
    }

    fn capability_fields(&self, name: &str) -> Result<Option<IndexMap<String, Value>>, Refusal> {
        Ok(self.rules.get(name).cloned().map(fields))
    }

    fn filling_fields(&self, key: &str, _: &str) -> Result<IndexMap<String, Value>, Refusal> {
        Ok(self
            .filling
            .get(key)
            .cloned()
            .map(fields)
            .unwrap_or_default())
    }

    fn is_provider(&self, name: &str) -> Result<bool, Refusal> {
        Ok(PROVIDERS.contains(&name))
    }

    fn provider_cost_key(&self, model: &str, _: &str) -> Result<Option<String>, Refusal> {
        Ok(self.cost_keys.get(model).map(|key| (*key).to_owned()))
    }

    fn inferred_provider(&self, model: &str) -> Result<Option<InferredProvider>, Refusal> {
        Ok(self
            .inferred
            .get(model)
            .map(|(split_model, provider)| InferredProvider {
                split_model: (*split_model).to_owned(),
                provider: (*provider).to_owned(),
            }))
    }

    fn renamed_model(&self, model: &str, _: Option<&str>) -> Result<Option<String>, Refusal> {
        Ok(self.renamed.get(model).map(|name| (*name).to_owned()))
    }

    fn text_of(&self, value: &Value) -> Result<String, Refusal> {
        Ok(value
            .as_str()
            .map_or_else(|| value.to_string(), str::to_owned))
    }

    fn refused(&self, refusal: Refusal) -> Refusal {
        refusal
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

fn claude() -> Value {
    json!({"litellm_provider": "anthropic", "mode": "chat", "input_cost_per_token": 3e-6, "output_cost_per_token": 1.5e-5})
}

/// What a lookup found: its outcome and key
fn found(lookup: &ModelInfoOf<Value>) -> (&'static str, Option<&str>) {
    match lookup {
        ModelInfoOf::Row(info) => ("row", Some(info.key.as_str())),
        ModelInfoOf::Generalized(info) => ("generalized", Some(info.key.as_str())),
        ModelInfoOf::Unmapped => ("unmapped", None),
    }
}

fn lookup(table: &Table, model: &str, provider: Option<&str>) -> ModelInfoOf<Value> {
    model_info_of(model, provider, table).expect("the lookup refuses nothing")
}

fn info_fields(lookup: ModelInfoOf<Value>) -> IndexMap<String, Value> {
    match lookup {
        ModelInfoOf::Row(info) | ModelInfoOf::Generalized(info) => info.fields,
        ModelInfoOf::Unmapped => panic!("the model is mapped"),
    }
}

#[rstest]
#[case::its_own_key(Some("anthropic"), "claude-test-1", ("row", Some("claude-test-1")))]
#[case::behind_its_provider_prefix(None, "anthropic/claude-test-1", ("row", Some("claude-test-1")))]
#[case::case_folded(Some("anthropic"), "Claude-Test-1", ("row", Some("claude-test-1")))]
#[case::a_row_of_another_provider(Some("openai"), "claude-test-1", ("unmapped", None))]
#[case::through_an_authenticating_providers_prefix(None, "github_copilot/gpt-9", ("row", Some("gpt-9")))]
#[case::a_name_no_row_or_rule_has(Some("anthropic"), "claude-unlisted-9", ("unmapped", None))]
fn a_lookup_finds_the_first_name_whose_row_has_its_provider(
    #[case] provider: Option<&str>,
    #[case] model: &str,
    #[case] expected: (&str, Option<&str>),
) {
    let table = Table {
        inferred: [("anthropic/claude-test-1", ("claude-test-1", "anthropic"))].into(),
        ..Table::with_rows([
            ("claude-test-1", claude()),
            ("gpt-9", json!({"litellm_provider": "github_copilot"})),
        ])
    };

    assert_eq!(found(&lookup(&table, model, provider)), expected);
}

/// A name `get_llm_provider` reads a provider from is looked up through it, and `vertex_ai_beta` is read as
/// `vertex_ai`
#[rstest]
#[case::inferred("claude-test-1", None)]
#[case::vertex_beta("claude-vertex-1", Some("vertex_ai_beta"))]
fn the_lookup_reads_the_provider_python_reads(#[case] model: &str, #[case] provider: Option<&str>) {
    let table = Table {
        inferred: [("claude-test-1", ("claude-test-1", "anthropic"))].into(),
        ..Table::with_rows([
            ("claude-test-1", claude()),
            (
                "vertex_ai/claude-vertex-1",
                json!({"litellm_provider": "vertex_ai", "input_cost_per_token": 1e-6}),
            ),
        ])
    };

    assert_eq!(
        found(&lookup(&table, model, provider)).0,
        "row",
        "{model} through {provider:?}"
    );
}

/// A provider's own cost key is the last name tried, and an Azure deployment name is read as its model first
#[rstest]
fn a_provider_cost_key_and_a_renamed_model_reach_their_rows() {
    let table = Table {
        cost_keys: [("glm-9", "fireworks_ai/accounts/fireworks/models/glm-9")].into(),
        renamed: [("gpt-35-turbo", "gpt-3.5-turbo")].into(),
        ..Table::with_rows([
            (
                "fireworks_ai/accounts/fireworks/models/glm-9",
                json!({"litellm_provider": "fireworks_ai", "input_cost_per_token": 1e-6}),
            ),
            (
                "gpt-3.5-turbo",
                json!({"litellm_provider": "openai", "input_cost_per_token": 1e-6}),
            ),
        ])
    };

    assert_eq!(
        (
            found(&lookup(&table, "glm-9", Some("fireworks_ai"))),
            found(&lookup(&table, "gpt-35-turbo", Some("openai"))),
        ),
        (
            ("row", Some("fireworks_ai/accounts/fireworks/models/glm-9")),
            ("row", Some("gpt-3.5-turbo"))
        )
    );
}

/// A capability rule answers only when no name is a key, and carries the provider it was looked up through
#[rstest]
#[case::no_name_is_a_key("claude-newfamily-9", "anthropic", ("generalized", Some("anthropic/claude-newfamily-9")))]
#[case::a_key_of_another_provider_wins("claude-test-1", "openai", ("unmapped", None))]
fn a_capability_rule_answers_a_name_no_row_has(
    #[case] model: &str,
    #[case] provider: &str,
    #[case] expected: (&str, Option<&str>),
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
    if let ModelInfoOf::Generalized(info) = answer {
        assert_eq!(
            (
                info.fields.get("supports_vision"),
                info.fields.get("litellm_provider")
            ),
            (Some(&json!(true)), Some(&json!(provider)))
        );
    }
}

/// `ModelInfoBase` as `_look_up_model_info` builds it: token prices the row leaves out read `0`, `max_tokens` falls
/// back to the input window, the provider comes from the lookup when the row has none, and a capability rule flagged
/// for the provider fills only what a chat row leaves out
#[rstest]
fn the_lookup_builds_the_fields_python_builds() {
    let table = Table {
        filling: [(
            "claude-test-1",
            json!({"supports_vision": true, "max_input_tokens": 1}),
        )]
        .into(),
        ..Table::with_rows([(
            "claude-test-1",
            json!({"mode": "chat", "max_input_tokens": 200000, "input_cost_per_token_above_300k_tokens": 6e-6}),
        )])
    };

    let built = info_fields(lookup(&table, "claude-test-1", Some("anthropic")));

    assert_eq!(
        [
            "key",
            "max_tokens",
            "max_input_tokens",
            "input_cost_per_token",
            "output_cost_per_token",
            "litellm_provider",
            "supports_vision",
            "input_cost_per_token_above_300k_tokens",
        ]
        .map(|field| built.get(field).cloned()),
        [
            Some(json!("claude-test-1")),
            Some(json!(200000)),
            Some(json!(200000)),
            Some(json!(0)),
            Some(json!(0)),
            Some(json!("anthropic")),
            Some(json!(true)),
            Some(json!(6e-6)),
        ]
    );
    assert_eq!(
        built.keys().last().map(String::as_str),
        Some("input_cost_per_token_above_300k_tokens")
    );
}

/// A row field outside `ModelInfoBase` reaches the built fields only when it names a price above a token threshold
#[rstest]
#[case::above_a_threshold("input_cost_per_token_above_300k_tokens", true)]
#[case::above_a_threshold_in_batches("output_cost_per_token_above_300_tokens_batches", true)]
#[case::no_threshold_digits("input_cost_per_token_above_k_tokens", false)]
#[case::no_above("input_cost_per_token_300k_tokens", false)]
#[case::not_a_price("deployment_notes", false)]
fn a_row_field_outside_the_schema_is_kept_only_above_a_threshold(
    #[case] field: &str,
    #[case] kept: bool,
) {
    let table = Table {
        rows: [("claude-test-1", json!({ field: 1e-6 }))].into(),
        ..Table::default()
    };

    let built = info_fields(lookup(&table, "claude-test-1", Some("anthropic")));

    assert_eq!(built.contains_key(field), kept);
}

/// How a JSON value reads where the lookup branches on it, as Python reads it
#[rstest]
#[case::none(Value::Null, false, true, None)]
#[case::false_flag(json!(false), false, false, Some(false))]
#[case::true_flag(json!(true), true, false, Some(true))]
#[case::zero(json!(0), false, false, None)]
#[case::a_number(json!(1.5), true, false, None)]
#[case::empty_text(json!(""), false, false, None)]
#[case::text(json!("x"), true, false, None)]
#[case::empty_list(json!([]), false, false, None)]
#[case::a_list(json!([1]), true, false, None)]
#[case::empty_map(json!({}), false, false, None)]
#[case::a_map(json!({"a": 1}), true, false, None)]
fn a_json_value_reads_as_python_reads_it(
    #[case] value: Value,
    #[case] truthy: bool,
    #[case] none: bool,
    #[case] flag: Option<bool>,
) {
    assert_eq!(
        (
            value.truthy(),
            HostValue::is_none(&value),
            HostValue::as_bool(&value)
        ),
        (truthy, none, flag)
    );
}

/// `native_structured_output_support`: a Bedrock row that supports it by default does unless it turns it off
#[rstest]
#[case::by_default(json!({"supports_bedrock_native_structured_output_by_default": true}), json!(true))]
#[case::turned_off(json!({"supports_bedrock_native_structured_output_by_default": true, "supports_bedrock_native_structured_output": false}), json!(false))]
#[case::declared(json!({"supports_native_structured_output": false}), json!(false))]
#[case::declared_as_text(json!({"supports_native_structured_output": "yes"}), Value::Null)]
#[case::unset(json!({}), Value::Null)]
fn native_structured_output_follows_the_bedrock_default(
    #[case] row: Value,
    #[case] expected: Value,
) {
    let table = Table::with_rows([("claude-test-1", row)]);

    let built = info_fields(lookup(&table, "claude-test-1", Some("bedrock")));

    assert_eq!(
        built.get("supports_native_structured_output"),
        Some(&expected)
    );
}

fn land(
    table: &Table,
    key: &str,
    registration: Value,
    provider: Option<&str>,
) -> (String, bool, IndexMap<String, Value>) {
    let landing = registration_base(key, &fields(registration), provider, table)
        .expect("the landing refuses no key");
    (landing.key, landing.matched_builtin, landing.base)
}

/// A key the lookup resolves lands on the row it found. A token price the lookup filled in as `0` stays only where
/// the row or the registration sets it, so a registration never makes a priced row free
#[rstest]
#[case::registering_neither_price(json!({}), None)]
#[case::registering_its_output_price(json!({"output_cost_per_token": 2e-5}), Some(json!(0)))]
fn a_key_the_lookup_resolves_lands_on_its_row(
    #[case] registration: Value,
    #[case] output: Option<Value>,
) {
    let table = Table::with_rows([(
        "claude-test-1",
        json!({"litellm_provider": "anthropic", "input_cost_per_token": 3e-6}),
    )]);

    let (key, matched, base) = land(
        &table,
        "anthropic/claude-test-1",
        registration,
        Some("anthropic"),
    );

    assert_eq!(
        (
            key.as_str(),
            matched,
            base.get("input_cost_per_token"),
            base.get("output_cost_per_token")
        ),
        ("claude-test-1", true, Some(&json!(3e-6)), output.as_ref())
    );
}

/// A key the lookup cannot resolve lands on itself, seeded from the built-in row its shape names: behind its provider
/// prefixes and Bedrock route, its cross-region profile prefix, or a region prefix on another provider's model
#[rstest]
#[case::behind_a_provider_prefix("openai/gpt-test-1")]
#[case::behind_a_bedrock_route("bedrock/converse/claude-test-1")]
#[case::a_cross_region_profile("bedrock/us.claude-test-1")]
#[case::a_region_prefix("openai/us.gpt-test-1")]
fn a_key_the_lookup_misses_lands_on_itself_from_its_builtin_row(#[case] key: &str) {
    let (landed, matched, base) = land(&fallback_rows(), key, json!({}), None);

    assert_eq!(
        (
            landed.as_str(),
            matched,
            base.get("mode"),
            base.get("litellm_provider")
        ),
        (key, true, Some(&json!("chat")), None)
    );
}

fn fallback_rows() -> Table {
    let row = |provider: &str| {
        json!({
            "litellm_provider": provider,
            "mode": "chat",
            "output_cost_per_token": 1.5e-5,
            "output_cost_per_reasoning_token": 1e-4,
            "cache_read_input_token_cost": 3e-7,
        })
    };
    Table::with_rows([
        ("gpt-test-1", row("openai")),
        ("claude-test-1", row("bedrock")),
    ])
}

/// A key no built-in row matches lands on itself with only what a capability rule says of it
#[rstest]
fn a_key_nothing_matches_lands_on_itself_unmatched() {
    let table = Table {
        rules: [("claude-unlisted-9", json!({"supports_vision": true}))].into(),
        ..Table::default()
    };

    assert_eq!(
        land(&table, "claude-unlisted-9", json!({}), None),
        (
            "claude-unlisted-9".to_owned(),
            false,
            fields(json!({"supports_vision": true}))
        )
    );
}

/// A provider whose lookup runs an OAuth flow is never looked up: its key lands on itself
#[rstest]
#[case::by_its_key_prefix("github_copilot/gpt-9", json!({}))]
#[case::by_its_registered_provider("gpt-9", json!({"litellm_provider": "github_copilot"}))]
fn an_authenticating_provider_lands_on_its_own_key(#[case] key: &str, #[case] registration: Value) {
    let table = Table::with_rows([(
        "gpt-9",
        json!({"litellm_provider": "github_copilot", "input_cost_per_token": 1e-6}),
    )]);

    let (landed, matched, _) = land(&table, key, registration, None);

    assert_eq!((landed.as_str(), matched), (key, true));
}

/// A flat price registered over a built-in row the key does not name replaces every variant of that direction's
/// price, its reasoning rate included, and keeps its cache rates. A row the key names keeps its own
#[rstest]
#[case::a_row_the_key_does_not_name("openai/us.gpt-test-1", None)]
#[case::the_row_the_key_names("openai/gpt-test-1", Some(json!(1e-4)))]
fn a_flat_price_replaces_the_variants_it_stands_for(
    #[case] key: &str,
    #[case] kept_reasoning: Option<Value>,
) {
    let (_, _, base) = land(
        &fallback_rows(),
        key,
        json!({"output_cost_per_token": 2e-5}),
        None,
    );

    assert_eq!(
        (
            base.get("output_cost_per_reasoning_token").cloned(),
            base.contains_key("cache_read_input_token_cost")
        ),
        (kept_reasoning, true)
    );
}

#[rstest]
fn each_tier_and_off_peak_window_takes_the_flat_price() {
    let entry = fields(json!({
        "input_cost_per_token": 1e-6,
        "input_cost_per_token_priority": 2e-6,
        "cache_creation_input_token_cost_above_1hr": 4e-6,
        "tiered_pricing": [{"range": [0, 1000], "input_cost_per_token": 5e-7, "output_cost_per_token": 1e-6}],
        "off_peak_pricing": {"hours_utc": [0, 6], "input_cost_per_token": 4e-7},
    }));

    let replaced = without_overridden_price_variants(
        entry,
        &fields(json!({"input_cost_per_token": 9e-6})),
        &Table::default(),
    );

    assert_eq!(
        Value::Object(replaced.into_iter().collect()),
        json!({
            "cache_creation_input_token_cost_above_1hr": 4e-6,
            "tiered_pricing": [{"range": [0, 1000], "output_cost_per_token": 1e-6, "input_cost_per_token": 9e-6}],
            "off_peak_pricing": {"hours_utc": [0, 6]},
        })
    );
}

#[rstest]
#[case::bare("bedrock/us")]
#[case::global("bedrock/global")]
#[case::converse_routed("bedrock/converse/eu")]
fn a_bedrock_key_naming_only_a_cross_region_prefix_is_refused(#[case] key: &str) {
    let refused = registration_base(key, &IndexMap::new(), Some("bedrock"), &Table::default());
    assert_eq!(
        refused,
        Err(Refusal::RegionOnlyBedrockModel {
            model: key.to_owned()
        })
    );
}

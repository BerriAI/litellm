//! The semantic tool filter as an attached operation of the request (design §8.10.11, §8.18.8).
//!
//! D2 exception (same ruling as the attached-operation suite): the embedding model, the tool
//! source and the settings are typed drivers whose answers the test supplies, and the vectors are
//! fixed by the test (a text mentioning "weather" points one way, "calendar" the other). They
//! imitate no provider; they serve only to check this repository's ranking, billing, fallback and
//! permission arithmetic. The request runs through the real pipeline, admission and ledger.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_app::inference::{AttachedCall, NoAttached, PricedAs};
use litellm_app::mcp::catalog::CatalogTool;
use litellm_app::mcp::semantic_filter::{
    EmbedFailure, Embedded, FilterAlerts, FilterLimits, FilterSettings, McpToolSource,
    SemanticFilterAttached, ToolCandidate, ToolEmbedder, classify, filter_headers, last_user_query,
};
use litellm_app::mcp::settings::SettingsError;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::controls::rules::Capability;
use litellm_domain::ids::{DeploymentId, McpServerId, ModelGroupId, OrgId};
use litellm_domain::mcp::semantic::{SemanticFilterSettings, cosine};
use litellm_ports::mcp::{EmbeddingIndex, EmbeddingIndexError};
use serde_json::{Value, json};
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::attached::{call, ops};
use crate::app::inference::rig::{Rig, STUB, STUB_EMBED, chat, closed_base};
use crate::support::bounded;

const EMBED_MODEL: &str = "text-embedding-3-small";
const UNPRICED_MODEL: &str = "embedding-model-without-a-price";
const LIMITS: FilterLimits = FilterLimits {
    fetch_limit: 100,
    tools_header_max: 150,
};

struct FixedSettings(SemanticFilterSettings);

impl FilterSettings for FixedSettings {
    fn effective(&self, _: OrgId) -> BoxFuture<'_, Result<SemanticFilterSettings, SettingsError>> {
        Box::pin(std::future::ready(Ok(self.0.clone())))
    }
}

/// The MCP tools of a request are its function tools named `mcp_*`.
struct PrefixedTools;

impl McpToolSource for PrefixedTools {
    fn candidates<'a>(
        &'a self,
        _: &'a AttachedCall<'a>,
        tools: &'a [Value],
    ) -> BoxFuture<'a, Vec<ToolCandidate>> {
        let found = tools
            .iter()
            .enumerate()
            .filter_map(|(index, tool)| {
                let function = tool.get("function")?;
                let name = function.get("name")?.as_str()?;
                name.starts_with("mcp_").then(|| ToolCandidate {
                    index,
                    name: name.to_owned(),
                    description: function
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                })
            })
            .collect();
        Box::pin(std::future::ready(found))
    }
}

fn vector_of(text: &str) -> Vec<f32> {
    if text.contains("weather") {
        vec![1.0, 0.0]
    } else if text.contains("calendar") {
        vec![0.0, 1.0]
    } else if text.contains("unrelated") {
        // Parallel to no tool vector, so no cosine reaches 1.0, the strictest threshold a setting may hold.
        vec![0.6, 0.8]
    } else {
        vec![0.1, 0.1]
    }
}

struct Embedder {
    deployment: DeploymentId,
    model: &'static str,
    overflow: bool,
    calls: Mutex<Vec<Vec<String>>>,
}

impl Embedder {
    fn calls(&self) -> Vec<Vec<String>> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ToolEmbedder for Embedder {
    fn embed<'a>(
        &'a self,
        _: &'a AttachedCall<'a>,
        _: ModelGroupId,
        texts: Vec<String>,
    ) -> BoxFuture<'a, Result<Embedded, EmbedFailure>> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(texts.clone());
        let answer = if self.overflow {
            Err(EmbedFailure::ContextOverflow)
        } else {
            Ok(Embedded {
                tokens: texts.iter().map(|text| text.len() as u64).sum(),
                vectors: texts.iter().map(|text| vector_of(text)).collect(),
                deployment: self.deployment,
                priced_as: PricedAs {
                    provider: STUB_EMBED.to_owned(),
                    model: self.model.to_owned(),
                    unit_prices: Default::default(),
                },
            })
        };
        Box::pin(std::future::ready(answer))
    }
}

#[derive(Default)]
struct MemoryIndex(Mutex<BTreeMap<String, Vec<f32>>>);

impl MemoryIndex {
    fn keys(&self) -> Vec<String> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .keys()
            .cloned()
            .collect()
    }
}

struct SharedIndex(Arc<MemoryIndex>);

impl EmbeddingIndex for SharedIndex {
    async fn upsert(&self, key: &str, vector: &[f32]) -> Result<(), EmbeddingIndexError> {
        self.0
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key.to_owned(), vector.to_vec());
        Ok(())
    }

    async fn top_k(
        &self,
        query: &[f32],
        k: usize,
        scope: &str,
    ) -> Result<Vec<(String, f32)>, EmbeddingIndexError> {
        let prefix = format!("{scope}/");
        let mut scored: Vec<(String, f32)> = self
            .0
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|(key, _)| key.starts_with(&prefix))
            .filter_map(|(key, vector)| Some((key.clone(), cosine(query, vector)?)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }
}

#[derive(Default)]
struct Alerts(Mutex<Vec<(OrgId, ModelGroupId)>>);

impl FilterAlerts for Alerts {
    fn context_overflow(&self, org: OrgId, group: ModelGroupId) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((org, group));
    }
}

struct Mounted {
    rig: Rig,
    embedder: Arc<Embedder>,
    index: Arc<MemoryIndex>,
    alerts: Arc<Alerts>,
}

fn settings(enabled: bool) -> SemanticFilterSettings {
    SemanticFilterSettings {
        enabled,
        embedding_model_group: Some("embedder".to_owned()),
        top_k: 2,
        similarity_threshold: 0.5,
        min_tools: 3,
    }
}

async fn mount(
    case: &str,
    setting: SemanticFilterSettings,
    model: &'static str,
    overflow: bool,
) -> Mounted {
    let mut rig = Rig::open(case, Setup::default()).await;
    let main = rig
        .group("main", ModelGroupKind::Exact, Default::default())
        .await;
    rig.deployment(main, STUB, closed_base(), "gpt-4o").await;
    let group = rig
        .group("embedder", ModelGroupKind::Exact, Default::default())
        .await;
    let deployment = rig
        .deployment(group, STUB_EMBED, closed_base(), model)
        .await;
    rig.publish().await;
    let embedder = Arc::new(Embedder {
        deployment,
        model,
        overflow,
        calls: Mutex::default(),
    });
    let index = Arc::new(MemoryIndex::default());
    let alerts = Arc::new(Alerts::default());
    rig.attached.delegate(Arc::new(SemanticFilterAttached::new(
        (
            Arc::new(NoAttached),
            Arc::new(FixedSettings(setting)),
            Arc::new(PrefixedTools),
            Arc::clone(&embedder) as Arc<dyn ToolEmbedder>,
            Arc::clone(&alerts) as Arc<dyn FilterAlerts>,
        ),
        SharedIndex(Arc::clone(&index)),
        LIMITS,
    )));
    Mounted {
        rig,
        embedder,
        index,
        alerts,
    }
}

fn function(name: &str, description: &str) -> Value {
    json!({
        "type": "function",
        "function": { "name": name, "description": description, "parameters": { "type": "object" } }
    })
}

fn request(tools: Vec<Value>, query: &str) -> Value {
    let mut body = chat("main");
    body["messages"] = json!([{ "role": "user", "content": query }]);
    body["tools"] = Value::Array(tools);
    body
}

fn five_mcp_tools() -> Vec<Value> {
    vec![
        function("native_clock", "the time"),
        function("mcp_weather_a", "weather in a city"),
        function("mcp_weather_b", "weather forecast"),
        function("mcp_weather_c", "weather alerts"),
        function("mcp_calendar_a", "calendar events"),
        function("mcp_mail_a", "send mail"),
    ]
}

fn sent_tool_names(rig: &Rig) -> Vec<String> {
    rig.stub.seen.lock().unwrap_or_else(PoisonError::into_inner)[0]
        .tools
        .iter()
        .flatten()
        .filter_map(|tool| tool.function.as_ref().map(|f| f.name.clone()))
        .collect()
}

#[test]
fn last_user_query_reads_chat_and_responses_shapes() {
    let chat = json!({ "messages": [
        { "role": "user", "content": "first" },
        { "role": "assistant", "content": "answer" },
        { "role": "user", "content": [{ "type": "text", "text": "second" }, { "type": "image_url" }] },
    ]});
    assert_eq!(last_user_query(&chat).as_deref(), Some("second"));
    assert_eq!(
        last_user_query(&json!({ "input": "plain" })).as_deref(),
        Some("plain")
    );
    let responses = json!({ "input": [
        { "role": "user", "content": [{ "type": "input_text", "text": "asked" }] },
        { "role": "assistant", "content": "x" },
    ]});
    assert_eq!(last_user_query(&responses).as_deref(), Some("asked"));
    assert_eq!(last_user_query(&json!({ "messages": [] })), None);
    assert_eq!(
        last_user_query(&json!({ "messages": [{ "role": "user", "content": "  " }] })),
        None
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn semantic_filter_keeps_top_k_above_threshold_and_only_over_min_tools() {
    bounded(async {
        let m = mount("sf_top_k", settings(true), EMBED_MODEL, false).await;
        let (_, outcome) = call(&m.rig, request(five_mcp_tools(), "weather today")).await;
        let response = outcome.unwrap();
        assert_eq!(
            response.headers.extra,
            vec![
                ("x-litellm-semantic-filter".to_owned(), "5->2".to_owned()),
                (
                    "x-litellm-semantic-filter-tools".to_owned(),
                    "mcp_weather_a,mcp_weather_b".to_owned()
                ),
            ],
            "the response says how many MCP tools were kept and which"
        );
        assert_eq!(
            sent_tool_names(&m.rig),
            vec!["native_clock", "mcp_weather_a", "mcp_weather_b"],
            "the native tool stays, the two best MCP tools above the threshold are kept"
        );
        assert_eq!(
            m.embedder.calls().len(),
            2,
            "the query, then the descriptions the index did not hold"
        );
        assert_eq!(m.index.keys().len(), 5, "every description is indexed");

        let (_, outcome) = call(&m.rig, request(five_mcp_tools(), "weather today")).await;
        outcome.unwrap();
        assert_eq!(
            m.embedder.calls().len(),
            3,
            "the second request embeds its query only, the vectors are in the index"
        );

        let few: Vec<Value> = five_mcp_tools().into_iter().take(4).collect();
        let before = m.embedder.calls().len();
        let (_, outcome) = call(&m.rig, request(few, "weather today")).await;
        outcome.unwrap();
        assert_eq!(
            m.embedder.calls().len(),
            before,
            "three MCP tools are not over `min_tools`, nothing is embedded"
        );
        let sent = m
            .rig
            .stub
            .seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)[2]
            .tools
            .as_ref()
            .map(Vec::len);
        assert_eq!(sent, Some(4));
        m.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn semantic_filter_sends_everything_when_no_tool_reaches_the_threshold() {
    bounded(async {
        let strict = SemanticFilterSettings {
            similarity_threshold: 1.0,
            ..settings(true)
        };
        let m = mount("sf_strict", strict, EMBED_MODEL, false).await;
        let (_, outcome) = call(&m.rig, request(five_mcp_tools(), "an unrelated question")).await;
        outcome.unwrap();
        assert_eq!(sent_tool_names(&m.rig).len(), 6, "nothing narrowed");
        m.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn semantic_filter_embedding_is_an_attached_operation_billed_to_embedding_group() {
    bounded(async {
        let m = mount("sf_billed", settings(true), EMBED_MODEL, false).await;
        let (request_id, outcome) = call(&m.rig, request(five_mcp_tools(), "weather today")).await;
        outcome.unwrap();
        let rows = ops(&m.rig, request_id).await;
        assert_eq!(rows.len(), 2, "the main operation and the embedding");
        assert_eq!(rows[1].1, "attached");
        assert_eq!(rows[1].2.as_deref(), Some("tool_filter_embedding"));
        assert_eq!(rows[1].8, "model_group");
        assert_eq!(rows[1].4, "settled");
        assert_eq!(rows[1].5.as_deref(), Some("authoritative"));
        assert!(
            rows[1]
                .10
                .is_some_and(|amount| amount > rust_decimal::Decimal::ZERO),
            "the embedding is charged what the embedding model's catalog price says"
        );
        m.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn semantic_filter_embedding_group_without_a_price_refuses_the_request() {
    bounded(async {
        let m = mount("sf_unpriced", settings(true), UNPRICED_MODEL, false).await;
        let (_, outcome) = call(&m.rig, request(five_mcp_tools(), "weather today")).await;
        assert!(matches!(
            outcome.err(),
            Some(AppError::Admission(AdmissionFailure::Unboundable(_)))
        ));
        assert!(m.embedder.calls().is_empty(), "nothing was embedded");
        assert_eq!(
            m.rig.stub.calls.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        m.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn semantic_filter_context_overflow_falls_back_to_no_filter_with_alert() {
    bounded(async {
        let m = mount("sf_overflow", settings(true), EMBED_MODEL, true).await;
        let (request_id, outcome) = call(&m.rig, request(five_mcp_tools(), "weather today")).await;
        outcome.unwrap();
        assert_eq!(sent_tool_names(&m.rig).len(), 6, "every tool is sent");
        assert_eq!(
            m.alerts
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len(),
            1
        );
        let rows = ops(&m.rig, request_id).await;
        assert_eq!(rows[1].2.as_deref(), Some("tool_filter_embedding"));
        assert_eq!(rows[1].4, "settled");
        assert_eq!(
            rows[1].5.as_deref(),
            Some("proven_zero"),
            "a rejected input is not billed"
        );
        m.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn semantic_filter_disabled_or_missing_query_does_nothing() {
    bounded(async {
        let m = mount("sf_disabled", settings(false), EMBED_MODEL, false).await;
        let (request_id, outcome) = call(&m.rig, request(five_mcp_tools(), "weather today")).await;
        outcome.unwrap();
        assert!(m.embedder.calls().is_empty());
        assert_eq!(sent_tool_names(&m.rig).len(), 6);
        assert_eq!(ops(&m.rig, request_id).await.len(), 1);
        m.rig.close().await;
    })
    .await;
    bounded(async {
        let m = mount("sf_no_query", settings(true), EMBED_MODEL, false).await;
        let (_, outcome) = call(&m.rig, request(five_mcp_tools(), "  ")).await;
        outcome.unwrap();
        assert!(m.embedder.calls().is_empty());
        m.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn semantic_filter_header_off_requires_permission() {
    bounded(async {
        let m = mount("sf_off", settings(true), EMBED_MODEL, false).await;
        let off = [("x-litellm-semantic-filter", "off")];
        let inbound = m
            .rig
            .inbound(request(five_mcp_tools(), "weather today"), &off);
        let refused = m.rig.pipe.run(inbound).await;
        assert!(
            refused.is_err(),
            "a client without the capability cannot switch the filter off"
        );
        assert!(m.embedder.calls().is_empty());
        assert_eq!(
            m.rig.stub.calls.load(std::sync::atomic::Ordering::SeqCst),
            0
        );

        m.rig
            .caps
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(Capability::SemanticFilterOptOut);
        let inbound = m
            .rig
            .inbound(request(five_mcp_tools(), "weather today"), &off);
        let request_id = inbound.request_id;
        m.rig.pipe.run(inbound).await.unwrap();
        assert_eq!(sent_tool_names(&m.rig).len(), 6, "the filter did not run");
        assert!(m.embedder.calls().is_empty());
        assert_eq!(
            ops(&m.rig, request_id).await.len(),
            1,
            "no embedding was booked"
        );

        let other = [("x-litellm-semantic-filter", "on")];
        let inbound = m
            .rig
            .inbound(request(five_mcp_tools(), "weather today"), &other);
        m.rig.pipe.run(inbound).await.unwrap();
        assert!(
            !m.embedder.calls().is_empty(),
            "any other value leaves the filter on"
        );
        m.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn semantic_filter_index_keys_are_scoped_to_the_organization_and_embedding_group() {
    bounded(async {
        let m = mount("sf_scope", settings(true), EMBED_MODEL, false).await;
        let (_, outcome) = call(&m.rig, request(five_mcp_tools(), "weather today")).await;
        outcome.unwrap();
        let keys = m.index.keys();
        assert!(!keys.is_empty());
        assert!(
            keys.iter().all(|key| {
                let mut parts = key.splitn(3, ':');
                parts.next() == Some("tool_filter")
                    && parts.next().is_some_and(|org| !org.is_empty())
                    && parts.next().is_some_and(|rest| rest.contains('/'))
            }),
            "{keys:?}"
        );
        m.rig.close().await;
    })
    .await;
}

fn candidate(index: usize, name: &str) -> ToolCandidate {
    ToolCandidate {
        index,
        name: name.to_owned(),
        description: String::new(),
    }
}

#[test]
fn filter_headers_cut_the_tool_list_at_a_name_boundary() {
    let tools = [
        candidate(1, "alpha"),
        candidate(2, "beta"),
        candidate(3, "gamma"),
    ];
    let kept = BTreeSet::from([1, 2, 3]);
    let tools_header = |max| {
        filter_headers(&tools, &kept, max)
            .into_iter()
            .find(|(name, _)| name == "x-litellm-semantic-filter-tools")
            .map(|(_, value)| value)
    };
    assert_eq!(tools_header(150).as_deref(), Some("alpha,beta,gamma"));
    assert_eq!(tools_header(10).as_deref(), Some("alpha,beta"));
    assert_eq!(tools_header(9).as_deref(), Some("alpha"));
    assert_eq!(
        tools_header(4),
        None,
        "a first name that does not fit leaves the header out"
    );
    assert_eq!(
        filter_headers(&tools, &BTreeSet::from([2]), 150)[0],
        ("x-litellm-semantic-filter".to_owned(), "3->1".to_owned())
    );
}

fn visible(name: &str, description: &str) -> CatalogTool {
    CatalogTool {
        server: McpServerId::new(Ulid::new()),
        name: name.to_owned(),
        description: Some(description.to_owned()),
        input_schema: json!({ "type": "object" }),
    }
}

#[test]
fn catalog_classification_only_names_tools_the_caller_sees() {
    let tools = vec![
        function("hub-search", "client copy"),
        function("hub-unseen", "not in the catalog of this caller"),
        function("native_clock", "a client function"),
        json!({ "type": "mcp", "server_url": "litellm_proxy" }),
        function("dup_tool", "x"),
    ];
    let catalog = vec![
        visible("hub-search", "search the hub"),
        visible("dup.tool", "first"),
        visible("dup_tool", "second"),
    ];
    let found = classify(&tools, catalog);
    assert_eq!(
        found,
        vec![ToolCandidate {
            index: 0,
            name: "hub-search".to_owned(),
            description: "search the hub".to_owned(),
        }],
        "the description is the catalog's, an unseen name, a client function, an mcp entry and an ambiguous name are left alone"
    );
}

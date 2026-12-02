//! Tool search virtual tools and the proxy mode (plan P7 Task 24b, design §8.10.11) against fake
//! catalog and invoker ports: what is listed, how tools rank, which ids resolve, and that a call
//! always reaches the one pipeline.

use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::future::BoxFuture;
use http::HeaderMap;
use litellm_app::auth::{KeyAdmission, KeyNetwork, Principal};
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::call::{McpCallError, ToolCallOutcome, ToolCallRequest, ToolUsage};
use litellm_app::mcp::catalog::CatalogTool;
use litellm_app::mcp::features::{
    ArgumentError, CALL_TOOL, FeatureError, PROXY_CALL_TOOL, ProxyIds, SEARCH_TOOL, ToolCatalog,
    ToolInvoker, ToolSearch, VirtualCall, check_argument_limits, keyword_rank, tool_search_enabled,
    validate_arguments,
};
use litellm_domain::admission::scopes::{AllowedModels, EntityFacts, PrincipalFacts};
use litellm_domain::authz::{AuthMethod, Caller, KeyScope, Subject};
use litellm_domain::ids::{McpServerId, McpToolId, OrgId, TeamId};
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::mcp::permission::{Effective, Layer, McpPermissionSet, TriState, effective};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::money::Money;
use litellm_domain::platform::prompt::allowance::PromptAllowance;
use litellm_domain::platform::search::SearchToolAllowance;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use zeroize::Zeroizing;

pub(crate) fn mcp_principal(tool_search: TriState) -> McpPrincipal {
    let facts = |kind: ScopeKind, id: &str| EntityFacts {
        scope: LimitScope::owner(kind, id),
        policy: None,
        policy_version: 1,
        blocked: false,
        expired: false,
        allowed_models: AllowedModels::Inherit,
    };
    let principal = Principal {
        key: None,
        via: AuthMethod::VirtualKey,
        org: OrgId::new(Ulid::new()),
        team: TeamId::new(Ulid::new()),
        project: None,
        user: None,
        service_account: None,
        membership: None,
        scopes: BTreeSet::from([KeyScope::Inference]),
        key_admission: KeyAdmission::default(),
        prompts: PromptAllowance::default(),
        search_tools: SearchToolAllowance::deny_all(),
        policies: Vec::new(),
        key_alias: None,
        network: KeyNetwork::default(),
        facts: PrincipalFacts {
            key: None,
            project: None,
            team: facts(ScopeKind::Team, "team"),
            membership: None,
            org: facts(ScopeKind::Org, "org"),
            end_user: None,
            tags: Vec::new(),
        },
        subject: Subject {
            caller: Caller::MasterKey,
            grants: Vec::new(),
        },
        snapshot_generation: 1,
    };
    McpPrincipal {
        principal: Arc::new(principal),
        access: Effective {
            tool_search,
            ..Effective::default()
        },
        upstream_credential: None,
        consumed: HashSet::new(),
        headers: HeaderMap::new(),
    }
}

fn catalog_tool(server: McpServerId, name: &str, description: &str, schema: Value) -> CatalogTool {
    CatalogTool {
        server,
        name: name.to_owned(),
        description: Some(description.to_owned()),
        input_schema: schema,
    }
}

fn open_schema() -> Value {
    json!({ "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] })
}

struct FakeCatalog(Vec<CatalogTool>);

impl ToolCatalog for FakeCatalog {
    fn all_tools<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Vec<CatalogTool>, FeatureError>> {
        Box::pin(async move { Ok(self.0.clone()) })
    }
}

#[derive(Default)]
struct FakeInvoker {
    calls: Mutex<Vec<ToolCallRequest>>,
    denied: Mutex<Option<String>>,
    count: AtomicUsize,
}

impl ToolInvoker for FakeInvoker {
    fn invoke<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
        request: ToolCallRequest,
        _cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolCallOutcome, McpCallError>> {
        Box::pin(async move {
            self.count.fetch_add(1, Ordering::SeqCst);
            let denied = self.denied.lock().unwrap().clone();
            let server = McpServerId::new(Ulid::new());
            self.calls.lock().unwrap().push(request.clone());
            if denied.as_deref() == Some(request.name.as_str()) {
                return Err(McpCallError::Unauthorized { server });
            }
            Ok(ToolCallOutcome {
                content: json!({ "content": [{ "type": "text", "text": "done" }] }),
                is_error: false,
                usage: ToolUsage {
                    server,
                    tool: McpToolId::new(Ulid::new()),
                    calls: 1,
                    cost: Money::ZERO,
                },
                diagnostics: None,
            })
        })
    }
}

fn ring(byte: u8) -> Vec<Zeroizing<[u8; 32]>> {
    vec![Zeroizing::new([byte; 32])]
}

struct Rig {
    search: ToolSearch<FakeCatalog, FakeInvoker>,
    invoker: Arc<FakeInvoker>,
    weather: CatalogTool,
    stocks: CatalogTool,
}

fn rig(byte: u8) -> Rig {
    let weather = catalog_tool(
        McpServerId::new(Ulid::new()),
        "weather-get_forecast",
        "Forecast for a city",
        open_schema(),
    );
    let stocks = catalog_tool(
        McpServerId::new(Ulid::new()),
        "stocks-quote",
        "Latest price of a ticker",
        json!({ "type": "object" }),
    );
    let calendar = catalog_tool(
        McpServerId::new(Ulid::new()),
        "calendar-add_event",
        "Create a calendar event",
        json!({ "type": "object" }),
    );
    let invoker = Arc::new(FakeInvoker::default());
    Rig {
        search: ToolSearch::new(
            Arc::new(FakeCatalog(vec![weather.clone(), stocks.clone(), calendar])),
            Arc::clone(&invoker),
            Arc::new(ProxyIds::new(ring(byte)).unwrap()),
        ),
        invoker,
        weather,
        stocks,
    }
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().unwrap().clone()
}

fn names(listed: &[Value]) -> Vec<&str> {
    listed.iter().map(|t| t["name"].as_str().unwrap()).collect()
}

#[tokio::test]
async fn tool_search_lists_only_core_and_two_virtual_tools() {
    let rig = rig(1);
    let on = mcp_principal(TriState::On);
    let listed = rig
        .search
        .list(&on, &RouteScope::Aggregate, false, &|t| {
            t.name == "stocks-quote"
        })
        .await
        .unwrap()
        .unwrap();
    assert_eq!(names(&listed), ["stocks-quote", SEARCH_TOOL, CALL_TOOL]);
    let off = mcp_principal(TriState::Off);
    assert!(
        rig.search
            .list(&off, &RouteScope::Aggregate, true, &|_| true)
            .await
            .unwrap()
            .is_none(),
        "an explicit Off beats an enabled default"
    );
}

#[test]
fn tool_search_state_is_tri_state_by_principal_layer() {
    let visible = BTreeSet::new();
    let layered = |org: TriState, key: TriState| {
        effective(
            &visible,
            &[
                (
                    Layer::Org,
                    McpPermissionSet {
                        tool_search: org,
                        ..McpPermissionSet::default()
                    },
                ),
                (
                    Layer::Key,
                    McpPermissionSet {
                        tool_search: key,
                        ..McpPermissionSet::default()
                    },
                ),
            ],
        )
        .tool_search
    };
    assert!(tool_search_enabled(
        layered(TriState::Off, TriState::On),
        false
    ));
    assert!(!tool_search_enabled(
        layered(TriState::On, TriState::Off),
        true
    ));
    assert!(tool_search_enabled(
        layered(TriState::Inherit, TriState::Inherit),
        true
    ));
    assert!(!tool_search_enabled(
        layered(TriState::Inherit, TriState::Inherit),
        false
    ));
    assert!(tool_search_enabled(
        layered(TriState::On, TriState::Inherit),
        false
    ));
}

#[test]
fn keyword_search_scores_without_embedding_settings() {
    let rig = rig(1);
    let tools = vec![
        rig.weather.clone(),
        rig.stocks.clone(),
        catalog_tool(
            McpServerId::new(Ulid::new()),
            "weather-radar",
            "Radar images",
            json!({}),
        ),
    ];
    let ranked: Vec<&str> = keyword_rank(&tools, "weather forecast", 10)
        .into_iter()
        .map(|t| t.name.as_str())
        .collect();
    assert_eq!(
        ranked,
        ["weather-get_forecast", "weather-radar"],
        "name and description tokens both count"
    );
    assert!(
        keyword_rank(&tools, "zzz", 10).is_empty(),
        "no token, no result"
    );
    assert_eq!(
        keyword_rank(&tools, "weather", 1).len(),
        1,
        "the limit applies"
    );
}

#[tokio::test]
async fn search_tool_returns_matches_and_rejects_oversized_query() {
    let rig = rig(1);
    let p = mcp_principal(TriState::On);
    let found = rig
        .search
        .search(
            &p,
            &RouteScope::Aggregate,
            &args(json!({ "query": "quote ticker" })),
        )
        .await
        .unwrap();
    let text = found["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("stocks-quote") && !text.contains("weather"));
    let refused = rig
        .search
        .search(
            &p,
            &RouteScope::Aggregate,
            &args(json!({ "query": "x".repeat(600) })),
        )
        .await
        .unwrap();
    assert_eq!(refused["isError"], true);
}

#[tokio::test]
async fn mcp_tool_call_reuses_pipeline_authorization_and_does_not_widen_access() {
    let rig = rig(1);
    let p = mcp_principal(TriState::On);
    let ok = rig
        .search
        .call(
            &p,
            &RouteScope::Aggregate,
            &args(json!({ "name": "weather-get_forecast", "arguments": { "city": "Oslo" } })),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(matches!(ok, VirtualCall::Outcome(_)));
    assert_eq!(
        rig.invoker.calls.lock().unwrap()[0].arguments["city"],
        "Oslo"
    );

    *rig.invoker.denied.lock().unwrap() = Some("weather-get_forecast".to_owned());
    let denied = rig
        .search
        .call(
            &p,
            &RouteScope::Aggregate,
            &args(json!({ "name": "weather-get_forecast", "arguments": { "city": "Oslo" } })),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(
        matches!(
            denied,
            VirtualCall::Failed(McpCallError::Unauthorized { .. })
        ),
        "the pipeline's refusal passes through unchanged"
    );

    let before = rig.invoker.count.load(Ordering::SeqCst);
    for name in [
        "not-a-visible-tool",
        SEARCH_TOOL,
        CALL_TOOL,
        PROXY_CALL_TOOL,
    ] {
        let outcome = rig
            .search
            .call(
                &p,
                &RouteScope::Aggregate,
                &args(json!({ "name": name })),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(matches!(outcome, VirtualCall::UnknownTool), "{name}");
    }
    assert_eq!(
        rig.invoker.count.load(Ordering::SeqCst),
        before,
        "a name the principal cannot see never reaches the pipeline, and virtual tools cannot recurse"
    );
}

#[test]
fn virtual_tool_argument_schema_depth_and_node_limits() {
    let schema = json!({ "type": "object" });
    let mut deep = json!("leaf");
    for _ in 0..40 {
        deep = json!({ "next": deep });
    }
    assert_eq!(check_argument_limits(&deep), Err(ArgumentError::TooDeep));
    assert_eq!(
        validate_arguments(&schema, &args(json!({ "a": deep }))),
        Err(ArgumentError::TooDeep)
    );
    let wide = json!({ "items": (0..20_000).collect::<Vec<u32>>() });
    assert_eq!(
        check_argument_limits(&wide),
        Err(ArgumentError::TooManyNodes)
    );
    assert_eq!(
        validate_arguments(&open_schema(), &args(json!({ "city": 5 }))),
        Err(ArgumentError::SchemaMismatch)
    );
    assert_eq!(
        validate_arguments(&open_schema(), &args(json!({ "city": "Rome" }))),
        Ok(())
    );
    assert_eq!(
        validate_arguments(&json!({ "type": 12 }), &args(json!({}))),
        Err(ArgumentError::SchemaMismatch),
        "a schema that does not compile refuses the call"
    );
}

#[tokio::test]
async fn proxy_mode_ids_are_opaque_stable_and_hide_server_names() {
    let rig = rig(1);
    let p = mcp_principal(TriState::On);
    let first = rig
        .search
        .proxy_search(
            &p,
            &RouteScope::Proxy,
            &args(json!({ "query": "forecast" })),
        )
        .await
        .unwrap();
    let again = rig
        .search
        .proxy_search(
            &p,
            &RouteScope::Proxy,
            &args(json!({ "query": "forecast" })),
        )
        .await
        .unwrap();
    assert_eq!(first, again, "ids are stable");
    let text = first["content"][0]["text"].as_str().unwrap();
    assert!(
        !text.contains("weather-get_forecast"),
        "the prefixed name is not shown"
    );
    assert!(!text.contains(&rig.weather.server.to_string()));
    let listed: Vec<Value> = serde_json::from_str(text).unwrap();
    let id = listed[0]["tool_id"].as_str().unwrap();
    assert_eq!(id.len(), 16);
    let schema = rig
        .search
        .proxy_schema(&p, &RouteScope::Proxy, &args(json!({ "tool_id": id })))
        .await
        .unwrap();
    assert!(
        schema["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("city")
    );
}

#[tokio::test]
async fn proxy_tool_id_from_other_key_ring_is_rejected() {
    let issuing = rig(1);
    let other = rig(2);
    let p = mcp_principal(TriState::On);
    let found = issuing
        .search
        .proxy_search(
            &p,
            &RouteScope::Proxy,
            &args(json!({ "query": "forecast" })),
        )
        .await
        .unwrap();
    let listed: Vec<Value> =
        serde_json::from_str(found["content"][0]["text"].as_str().unwrap()).unwrap();
    let id = listed[0]["tool_id"].as_str().unwrap();
    let rejected = other
        .search
        .proxy_call(
            &p,
            &RouteScope::Proxy,
            &args(json!({ "tool_id": id })),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(matches!(rejected, VirtualCall::UnknownTool));
    assert_eq!(other.invoker.count.load(Ordering::SeqCst), 0);
    let forged = other
        .search
        .proxy_schema(
            &p,
            &RouteScope::Proxy,
            &args(json!({ "tool_id": "AAAAAAAAAAAAAAAA" })),
        )
        .await
        .unwrap();
    assert_eq!(forged["isError"], true);

    let rotated = ProxyIds::new(vec![Zeroizing::new([3; 32]), Zeroizing::new([1; 32])]).unwrap();
    let tools = vec![issuing.weather.clone()];
    assert!(
        rotated.resolve(id, &tools).is_some(),
        "an older key of the ring still resolves"
    );
    assert_ne!(
        rotated.id_for(issuing.weather.server, &issuing.weather.name),
        id,
        "the newest key issues"
    );
}

#[tokio::test]
async fn proxy_call_validates_arguments_before_pipeline() {
    let rig = rig(1);
    let p = mcp_principal(TriState::On);
    let id = ProxyIds::new(ring(1))
        .unwrap()
        .id_for(rig.weather.server, &rig.weather.name);
    let invalid = rig
        .search
        .proxy_call(
            &p,
            &RouteScope::Proxy,
            &args(json!({ "tool_id": id, "arguments": { "city": 7 } })),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(matches!(
        invalid,
        VirtualCall::InvalidArguments(ArgumentError::SchemaMismatch)
    ));
    assert_eq!(
        rig.invoker.count.load(Ordering::SeqCst),
        0,
        "an invalid call never reaches the pipeline"
    );
    let valid = rig
        .search
        .proxy_call(
            &p,
            &RouteScope::Proxy,
            &args(json!({ "tool_id": id, "arguments": { "city": "Oslo" } })),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(matches!(valid, VirtualCall::Outcome(_)));
    assert_eq!(rig.invoker.count.load(Ordering::SeqCst), 1);
}

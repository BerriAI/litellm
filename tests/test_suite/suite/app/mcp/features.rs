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
        agent: None,
        agent_target: None,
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
        client_ip: None,
        agent: None,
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
        .unwrap()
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
        .unwrap()
        .unwrap();
    assert_eq!(refused["isError"], true);
}

#[tokio::test]
async fn a_search_limit_of_zero_above_the_cap_or_not_an_integer_is_invalid_params_not_clamped() {
    let rig = rig(1);
    let p = mcp_principal(TriState::On);
    for limit in [json!(0), json!(51), json!("5"), json!(-1), json!(null)] {
        for scope in [RouteScope::Aggregate, RouteScope::Proxy] {
            let arguments = args(json!({ "query": "forecast", "limit": limit }));
            let refused = match &scope {
                RouteScope::Proxy => rig.search.proxy_search(&p, &scope, &arguments).await,
                _ => rig.search.search(&p, &scope, &arguments).await,
            }
            .unwrap();
            assert_eq!(refused, Err(ArgumentError::SchemaMismatch), "limit {limit}");
        }
    }
    let at_cap = rig
        .search
        .search(
            &p,
            &RouteScope::Aggregate,
            &args(json!({ "query": "forecast", "limit": 50 })),
        )
        .await
        .unwrap();
    assert!(at_cap.is_ok(), "the cap itself is served");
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
        .unwrap()
        .unwrap();
    let again = rig
        .search
        .proxy_search(
            &p,
            &RouteScope::Proxy,
            &args(json!({ "query": "forecast" })),
        )
        .await
        .unwrap()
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
        .unwrap()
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

mod server_requests {
    //! Sampling, elicitation, roots, progress, subscriptions, `list_changed` and logging against
    //! fake peers, models, inference and stores (plan P7 Tasks 23 and 23b, design §8.10.10).

    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use futures_util::future::BoxFuture;
    use litellm_app::admission::AdmissionFailure;
    use litellm_app::mcp::McpPrincipal;
    use litellm_app::mcp::features::{
        ClientCaps, DownstreamPeer, ElicitationError, ElicitationRelay, FeatureError,
        ListChangedRouter, ListChangedSink, ListenAdmission, ListenPermit, LoggingError,
        LoggingRelay, ModelCandidate, PeerError, ProgressMap, RootsRelay, SamplingCall,
        SamplingChat, SamplingChatCall, SamplingError, SamplingModels, SamplingService,
        SessionSubscriber, SubscribeError, SubscriptionManager, SubscriptionStore, UpstreamListen,
        UpstreamLogging, chat_to_sampling, resolve_model, sampling_to_chat,
    };
    use litellm_domain::ids::{McpServerId, ModelGroupId, RequestId, UserId};
    use litellm_domain::limits::{LimitScope, ScopeKind};
    use litellm_domain::mcp::permission::TriState;
    use litellm_domain::mcp::session::SessionId;
    use litellm_ports::config::ServerFeatures;
    use serde_json::{Value, json};
    use tokio_util::sync::CancellationToken;
    use ulid::Ulid;

    use super::mcp_principal;
    use crate::support::capture_logs;

    const NEEDLE: &str = "needle-upstream-log-5d0e";

    fn caller(servers: &[McpServerId]) -> McpPrincipal {
        let mut principal = mcp_principal(TriState::Off);
        let mut inner = (*principal.principal).clone();
        inner.user = Some(UserId::new(Ulid::new()));
        principal.principal = Arc::new(inner);
        principal.access.servers = servers.iter().copied().collect();
        principal
    }

    fn server() -> McpServerId {
        McpServerId::new(Ulid::new())
    }

    fn sid(name: &str) -> SessionId {
        SessionId::new(name).unwrap()
    }

    struct Peer {
        caps: ClientCaps,
        answer: Mutex<Result<Value, PeerError>>,
        requests: Mutex<Vec<(String, Value)>>,
        notices: Mutex<Vec<(String, Value)>>,
    }

    impl Peer {
        fn new(caps: ClientCaps, answer: Result<Value, PeerError>) -> Arc<Peer> {
            Arc::new(Peer {
                caps,
                answer: Mutex::new(answer),
                requests: Mutex::new(Vec::new()),
                notices: Mutex::new(Vec::new()),
            })
        }
    }

    impl DownstreamPeer for Peer {
        fn caps(&self) -> ClientCaps {
            self.caps
        }

        fn request<'a>(
            &'a self,
            method: &'a str,
            params: Value,
            _timeout: Duration,
            _cancel: &'a CancellationToken,
        ) -> BoxFuture<'a, Result<Value, PeerError>> {
            Box::pin(async move {
                self.requests
                    .lock()
                    .unwrap()
                    .push((method.to_owned(), params));
                self.answer.lock().unwrap().clone()
            })
        }

        fn notify<'a>(
            &'a self,
            method: &'a str,
            params: Value,
        ) -> BoxFuture<'a, Result<(), PeerError>> {
            Box::pin(async move {
                self.notices
                    .lock()
                    .unwrap()
                    .push((method.to_owned(), params));
                Ok(())
            })
        }
    }

    struct Models(Vec<ModelCandidate>, Option<String>);

    impl SamplingModels for Models {
        fn candidates<'a>(
            &'a self,
            _principal: &'a McpPrincipal,
        ) -> BoxFuture<'a, Result<Vec<ModelCandidate>, SamplingError>> {
            Box::pin(async move { Ok(self.0.clone()) })
        }

        fn group_name<'a>(
            &'a self,
            _principal: &'a McpPrincipal,
            _group: ModelGroupId,
        ) -> BoxFuture<'a, Option<String>> {
            Box::pin(async move { self.1.clone() })
        }
    }

    struct Chat {
        reply: Mutex<Result<Value, SamplingError>>,
        seen: Mutex<Vec<(RequestId, Value, [u8; 32])>>,
    }

    impl Chat {
        fn new(reply: Result<Value, SamplingError>) -> Arc<Chat> {
            Arc::new(Chat {
                reply: Mutex::new(reply),
                seen: Mutex::new(Vec::new()),
            })
        }
    }

    impl SamplingChat for Chat {
        fn chat<'a>(
            &'a self,
            call: SamplingChatCall<'a>,
        ) -> BoxFuture<'a, Result<Value, SamplingError>> {
            Box::pin(async move {
                self.seen.lock().unwrap().push((
                    call.parent,
                    call.request.clone(),
                    call.principal.digest(),
                ));
                self.reply.lock().unwrap().clone()
            })
        }
    }

    fn candidate(name: &str, cost: Option<f64>, max_output: Option<u64>) -> ModelCandidate {
        ModelCandidate {
            name: name.to_owned(),
            cost_per_mtok: cost,
            max_output_tokens: max_output,
        }
    }

    fn catalog() -> Vec<ModelCandidate> {
        vec![
            candidate("gpt-small", Some(1.0), Some(4_000)),
            candidate("claude-large", Some(30.0), Some(64_000)),
            candidate("unpriced-model", None, Some(1_000_000)),
        ]
    }

    fn completion(text: &str) -> Value {
        json!({
            "id": "c1", "object": "chat.completion", "created": 1, "model": "gpt-small",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
        })
    }

    fn params() -> Value {
        json!({
            "messages": [{"role": "user", "content": {"type": "text", "text": "hi"}}],
            "maxTokens": 100,
            "modelPreferences": {"hints": [{"name": "claude"}]},
        })
    }

    fn sampling_features() -> ServerFeatures {
        ServerFeatures {
            allow_sampling: true,
            ..ServerFeatures::default()
        }
    }

    fn call<'a>(
        principal: Option<&'a McpPrincipal>,
        features: &'a ServerFeatures,
        parent: RequestId,
        peer: Option<&'a dyn DownstreamPeer>,
    ) -> SamplingCall<'a> {
        SamplingCall {
            principal,
            features,
            parent,
            peer,
            cancel: CancellationToken::new(),
            deadline: Instant::now() + Duration::from_secs(30),
        }
    }

    fn service(chat: &Arc<Chat>) -> SamplingService<Models, Chat> {
        SamplingService::new(
            Arc::new(Models(catalog(), None)),
            Arc::clone(chat),
            Duration::from_secs(10),
        )
    }

    #[tokio::test]
    async fn sampling_runs_full_pipeline_and_bills_with_parent_request_id() {
        let chat = Chat::new(Ok(completion("hello")));
        let principal = caller(&[]);
        let parent = RequestId::from_ulid(Ulid::new());
        let features = sampling_features();
        let result = service(&chat)
            .handle(call(Some(&principal), &features, parent, None), params())
            .await
            .unwrap();
        let seen = chat.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        // The inference runs as the caller, as a child of the tool call that triggered it.
        assert_eq!(seen[0].0, parent);
        assert_eq!(seen[0].2, principal.digest());
        assert_eq!(seen[0].1["model"], "claude-large");
        assert_eq!(seen[0].1["messages"][0]["content"][0]["text"], "hi");
        assert_eq!(result["role"], "assistant");
        assert_eq!(result["content"], json!({"type": "text", "text": "hello"}));
        assert_eq!(result["stopReason"], "endTurn");
    }

    #[tokio::test]
    async fn sampling_respects_budget_and_guardrails_of_the_caller() {
        let principal = caller(&[]);
        let features = sampling_features();
        let spent = AdmissionFailure::BudgetExceeded {
            scope: LimitScope::owner(ScopeKind::Team, "team"),
        };
        for (failure, status) in [
            (spent, 402),
            (AdmissionFailure::Forbidden, 403),
            (AdmissionFailure::ModelNotAllowed, 403),
        ] {
            let chat = Chat::new(Err(SamplingError::Refused(failure)));
            let error = service(&chat)
                .handle(
                    call(
                        Some(&principal),
                        &features,
                        RequestId::from_ulid(Ulid::new()),
                        None,
                    ),
                    params(),
                )
                .await
                .unwrap_err();
            assert_eq!(error.admission_status(), Some(status));
            assert_eq!(error.rpc_code(), -32000);
            // The pipeline saw the caller's own identity, never a gateway one.
            assert_eq!(chat.seen.lock().unwrap()[0].2, principal.digest());
        }
    }

    #[test]
    fn sampling_model_preference_resolution_order() {
        let models = catalog();
        let prefs = |value: Value| Some(value);
        // A hint names a model exactly, and beats the weights.
        let hinted = prefs(json!({"hints": [{"name": "gpt-small"}], "intelligencePriority": 1.0}));
        assert_eq!(
            resolve_model(hinted.as_ref(), &models, None).as_deref(),
            Some("gpt-small")
        );
        // Hints are tried in order; a substring matches when no name does.
        let hints = prefs(json!({"hints": [{"name": "nothing"}, {"name": "CLAUDE"}]}));
        assert_eq!(
            resolve_model(hints.as_ref(), &models, None).as_deref(),
            Some("claude-large")
        );
        // Without a hint the weights decide: cheap, or large output.
        let cheap = prefs(json!({"costPriority": 1.0}));
        assert_eq!(
            resolve_model(cheap.as_ref(), &models, None).as_deref(),
            Some("gpt-small")
        );
        let smart = prefs(json!({"intelligencePriority": 1.0}));
        assert_eq!(
            resolve_model(smart.as_ref(), &models, None).as_deref(),
            Some("claude-large"),
            "a model without a price is never chosen by weights"
        );
        // Nothing matches: the server's default, when the caller may use it, else no model.
        assert_eq!(
            resolve_model(None, &models, Some("gpt-small")).as_deref(),
            Some("gpt-small")
        );
        assert_eq!(resolve_model(None, &models, Some("not-allowed")), None);
        assert_eq!(resolve_model(None, &models, None), None);
    }

    #[tokio::test]
    async fn sampling_default_group_is_used_only_when_nothing_else_resolves() {
        let chat = Chat::new(Ok(completion("ok")));
        let principal = caller(&[]);
        let features = ServerFeatures {
            allow_sampling: true,
            sampling_default_model_group: Some(ModelGroupId::new(Ulid::new())),
            ..ServerFeatures::default()
        };
        let service = SamplingService::new(
            Arc::new(Models(catalog(), Some("gpt-small".to_owned()))),
            Arc::clone(&chat),
            Duration::from_secs(10),
        );
        let mut request = params();
        request["modelPreferences"] = json!({});
        service
            .handle(
                call(
                    Some(&principal),
                    &features,
                    RequestId::from_ulid(Ulid::new()),
                    None,
                ),
                request,
            )
            .await
            .unwrap();
        assert_eq!(chat.seen.lock().unwrap()[0].1["model"], "gpt-small");
        let none = SamplingService::new(
            Arc::new(Models(catalog(), None)),
            Arc::clone(&chat),
            Duration::from_secs(10),
        );
        let mut request = params();
        request["modelPreferences"] = json!({});
        let error = none
            .handle(
                call(
                    Some(&principal),
                    &features,
                    RequestId::from_ulid(Ulid::new()),
                    None,
                ),
                request,
            )
            .await
            .unwrap_err();
        assert_eq!(error, SamplingError::NoModel);
    }

    #[tokio::test]
    async fn sampling_denied_without_authenticated_user() {
        let chat = Chat::new(Ok(completion("never")));
        let features = sampling_features();
        let error = service(&chat)
            .handle(
                call(None, &features, RequestId::from_ulid(Ulid::new()), None),
                params(),
            )
            .await
            .unwrap_err();
        assert_eq!(error, SamplingError::NoAuthenticatedCaller);
        assert!(chat.seen.lock().unwrap().is_empty());
    }

    #[test]
    fn sampling_message_conversion_covers_tool_use_and_tool_result() {
        let request = json!({
            "systemPrompt": "be brief",
            "maxTokens": 50,
            "temperature": 0.2,
            "stopSequences": ["END"],
            "toolChoice": {"mode": "required"},
            "tools": [{"name": "lookup", "description": "d", "inputSchema": {"type": "object"}}],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "q"},
                    {"type": "image", "data": "AAAA", "mimeType": "image/png"},
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "let me look"},
                    {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"k": 1}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "toolUseId": "t1", "isError": true,
                     "content": [{"type": "text", "text": "nope"}]},
                ]},
            ],
        });
        let chat = sampling_to_chat(&request, "m").unwrap();
        let messages = chat["messages"].as_array().unwrap();
        assert_eq!(
            messages[0],
            json!({"role": "system", "content": "be brief"})
        );
        assert_eq!(
            messages[1]["content"][1]["image_url"]["url"],
            "data:image/png;base64,AAAA"
        );
        assert_eq!(messages[2]["tool_calls"][0]["id"], "t1");
        assert_eq!(
            messages[2]["tool_calls"][0]["function"]["arguments"],
            "{\"k\":1}"
        );
        assert_eq!(
            messages[3],
            json!({"role": "tool", "tool_call_id": "t1", "content": "Error: nope"})
        );
        assert_eq!(chat["tool_choice"], "required");
        assert_eq!(chat["tools"][0]["function"]["name"], "lookup");
        assert_eq!(chat["max_tokens"], 50);
        assert_eq!(chat["stream"], false);
        // Content the table does not cover is refused, not dropped.
        let bad = json!({"maxTokens": 5, "messages": [
            {"role": "user", "content": {"type": "resource", "resource": {}}}]});
        assert_eq!(
            sampling_to_chat(&bad, "m"),
            Err(SamplingError::InvalidParams("content_type"))
        );
        assert_eq!(
            sampling_to_chat(&json!({"messages": []}), "m"),
            Err(SamplingError::InvalidParams("messages"))
        );
        // And back: a tool call becomes a tool_use block.
        let answer = json!({
            "model": "m",
            "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": "calling",
                "tool_calls": [{"id": "c9", "type": "function",
                                "function": {"name": "lookup", "arguments": "{\"k\":2}"}}]}}],
        });
        let result = chat_to_sampling(&answer).unwrap();
        assert_eq!(result["stopReason"], "toolUse");
        assert_eq!(result["content"][1]["type"], "tool_use");
        assert_eq!(result["content"][1]["input"], json!({"k": 2}));
        let broken = json!({"choices": [{"message": {"role": "assistant", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "n", "arguments": "{oops"}}]}}]});
        assert_eq!(
            chat_to_sampling(&broken),
            Err(SamplingError::UnreadableReply)
        );
    }

    #[tokio::test]
    async fn sampling_relay_to_downstream_when_server_disallows() {
        let chat = Chat::new(Ok(completion("never")));
        let off = ServerFeatures::default();
        let principal = caller(&[]);
        let capable = Peer::new(
            ClientCaps {
                sampling: true,
                ..ClientCaps::default()
            },
            Ok(json!({"role": "assistant", "content": {"type": "text", "text": "from client"}})),
        );
        let result = service(&chat)
            .handle(
                call(
                    Some(&principal),
                    &off,
                    RequestId::from_ulid(Ulid::new()),
                    Some(capable.as_ref()),
                ),
                params(),
            )
            .await
            .unwrap();
        assert_eq!(result["content"]["text"], "from client");
        assert_eq!(capable.requests.lock().unwrap()[0].1, params());
        // Without the client's capability, or without a client, the method does not exist.
        let incapable = Peer::new(ClientCaps::default(), Ok(json!({})));
        for peer in [Some(incapable.as_ref() as &dyn DownstreamPeer), None] {
            let error = service(&chat)
                .handle(
                    call(
                        Some(&principal),
                        &off,
                        RequestId::from_ulid(Ulid::new()),
                        peer,
                    ),
                    params(),
                )
                .await
                .unwrap_err();
            assert_eq!(error, SamplingError::MethodNotFound);
            assert_eq!(error.rpc_code(), -32601);
        }
        assert!(
            chat.seen.lock().unwrap().is_empty(),
            "a server that may not sample never spends the caller's budget"
        );
    }

    fn form_client(answer: Result<Value, PeerError>) -> Arc<Peer> {
        Peer::new(
            ClientCaps {
                elicitation_form: true,
                ..ClientCaps::default()
            },
            answer,
        )
    }

    fn allowed() -> ServerFeatures {
        ServerFeatures {
            allow_elicitation: true,
            ..ServerFeatures::default()
        }
    }

    #[tokio::test]
    async fn elicitation_unsupported_mode_disconnect_and_timeout_are_errors_not_declines() {
        let relay = ElicitationRelay::new(Duration::from_secs(5));
        let cancel = CancellationToken::new();
        let form = json!({"mode": "form", "message": "m", "requestedSchema": {"type": "object"}});
        // A server that may not elicit gets -32601 and the client is never asked.
        let client = form_client(Ok(json!({"action": "accept"})));
        let error = relay
            .handle(
                &ServerFeatures::default(),
                Some(client.as_ref()),
                form.clone(),
                &cancel,
            )
            .await
            .unwrap_err();
        assert_eq!(error, ElicitationError::NotAllowed);
        assert!(client.requests.lock().unwrap().is_empty());
        // A mode the client did not declare.
        let url =
            json!({"mode": "url", "message": "m", "url": "https://x.test", "elicitationId": "e"});
        let error = relay
            .handle(&allowed(), Some(client.as_ref()), url, &cancel)
            .await
            .unwrap_err();
        assert_eq!(error, ElicitationError::UnsupportedMode);
        assert!(client.requests.lock().unwrap().is_empty());
        // No client at all, a client that times out, a client that is gone.
        let error = relay
            .handle(&allowed(), None, form.clone(), &cancel)
            .await
            .unwrap_err();
        assert_eq!(error, ElicitationError::Disconnected);
        for (answer, expected) in [
            (PeerError::Timeout, ElicitationError::Timeout),
            (PeerError::Disconnected, ElicitationError::Disconnected),
        ] {
            let client = form_client(Err(answer));
            let error = relay
                .handle(&allowed(), Some(client.as_ref()), form.clone(), &cancel)
                .await
                .unwrap_err();
            assert_eq!(error, expected);
        }
    }

    #[tokio::test]
    async fn elicitation_accept_decline_cancel_are_passed_through_verbatim() {
        let relay = ElicitationRelay::new(Duration::from_secs(5));
        let cancel = CancellationToken::new();
        let form = json!({"message": "m", "requestedSchema": {"type": "object"}});
        for answer in [
            json!({"action": "accept", "content": {"name": "x"}}),
            json!({"action": "decline"}),
            json!({"action": "cancel"}),
        ] {
            let client = form_client(Ok(answer.clone()));
            let result = relay
                .handle(&allowed(), Some(client.as_ref()), form.clone(), &cancel)
                .await
                .unwrap();
            assert_eq!(result, answer);
            assert_eq!(client.requests.lock().unwrap()[0].0, "elicitation/create");
        }
    }

    #[tokio::test]
    async fn roots_are_relayed_only_to_a_client_that_declared_them() {
        let relay = RootsRelay::new(Duration::from_secs(5));
        let cancel = CancellationToken::new();
        let roots = json!({"roots": [{"uri": "file:///w"}]});
        let client = Peer::new(
            ClientCaps {
                roots: true,
                ..ClientCaps::default()
            },
            Ok(roots.clone()),
        );
        assert_eq!(relay.list(Some(client.as_ref()), &cancel).await, Ok(roots));
        let plain = Peer::new(ClientCaps::default(), Ok(json!({})));
        assert_eq!(
            relay.list(Some(plain.as_ref()), &cancel).await,
            Err(PeerError::Unsupported)
        );
        assert!(plain.requests.lock().unwrap().is_empty());
        assert_eq!(
            relay.list(None, &cancel).await,
            Err(PeerError::Disconnected)
        );
    }

    #[test]
    fn client_caps_read_the_initialize_capabilities() {
        let bare = ClientCaps::from_json(&json!({"elicitation": {}, "sampling": {}}));
        assert!(bare.elicitation_form && !bare.elicitation_url && bare.sampling && !bare.roots);
        let url_only = ClientCaps::from_json(&json!({"elicitation": {"url": {}}}));
        assert!(!url_only.elicitation_form && url_only.elicitation_url);
        assert_eq!(ClientCaps::from_json(&json!({})), ClientCaps::default());
    }

    #[test]
    fn progress_token_is_remapped_to_the_downstream_token() {
        let map = ProgressMap::default();
        let upstream = map.issue(json!("client-token"));
        assert_ne!(upstream, json!("client-token"));
        let remapped = map
            .remap(&json!({"progressToken": upstream, "progress": 3, "total": 10}))
            .unwrap();
        assert_eq!(remapped["progressToken"], "client-token");
        assert_eq!(remapped["progress"], 3);
        // A token another call (or the upstream itself) made up is dropped.
        assert_eq!(
            map.remap(&json!({"progressToken": "gw-999", "progress": 1})),
            None
        );
        assert_eq!(map.remap(&json!({"progress": 1})), None);
        let other = ProgressMap::default();
        assert_eq!(other.remap(&json!({"progressToken": upstream})), None);
        map.release(&upstream);
        assert_eq!(map.remap(&json!({"progressToken": upstream})), None);
    }

    // ----- subscriptions, list_changed, logging -----

    #[derive(Default)]
    struct Store(Mutex<BTreeSet<(String, McpServerId, String)>>);

    impl SubscriptionStore for Store {
        fn add<'a>(
            &'a self,
            sid: &'a SessionId,
            server: McpServerId,
            uri: &'a str,
        ) -> BoxFuture<'a, Result<(), FeatureError>> {
            Box::pin(async move {
                self.0
                    .lock()
                    .unwrap()
                    .insert((sid.as_str().to_owned(), server, uri.to_owned()));
                Ok(())
            })
        }

        fn remove<'a>(
            &'a self,
            sid: &'a SessionId,
            server: McpServerId,
            uri: &'a str,
        ) -> BoxFuture<'a, Result<(), FeatureError>> {
            Box::pin(async move {
                self.0
                    .lock()
                    .unwrap()
                    .remove(&(sid.as_str().to_owned(), server, uri.to_owned()));
                Ok(())
            })
        }

        fn list<'a>(
            &'a self,
            sid: &'a SessionId,
        ) -> BoxFuture<'a, Result<Vec<(McpServerId, String)>, FeatureError>> {
            Box::pin(async move {
                Ok(self
                    .0
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|(held, _, _)| held == sid.as_str())
                    .map(|(_, server, uri)| (*server, uri.clone()))
                    .collect())
            })
        }
    }

    struct Permit(Arc<AtomicUsize>);

    impl Drop for Permit {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[derive(Default)]
    struct Admission {
        admits: AtomicUsize,
        live: Arc<AtomicUsize>,
        /// Permits it grants at once; zero is no limit.
        cap: AtomicUsize,
    }

    impl ListenAdmission for Admission {
        fn admit<'a>(
            &'a self,
            _principal: &'a McpPrincipal,
            _server: McpServerId,
        ) -> BoxFuture<'a, Result<ListenPermit, AdmissionFailure>> {
            Box::pin(async move {
                let cap = self.cap.load(Ordering::SeqCst);
                if cap > 0 && self.live.load(Ordering::SeqCst) >= cap {
                    return Err(AdmissionFailure::Forbidden);
                }
                self.admits.fetch_add(1, Ordering::SeqCst);
                self.live.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(Permit(Arc::clone(&self.live))) as ListenPermit)
            })
        }
    }

    #[derive(Default)]
    struct Upstream(Mutex<Vec<(McpServerId, String)>>);

    impl UpstreamListen for Upstream {
        fn listen<'a>(
            &'a self,
            _principal: &'a McpPrincipal,
            server: McpServerId,
            uri: &'a str,
        ) -> BoxFuture<'a, Result<(), FeatureError>> {
            Box::pin(async move {
                self.0.lock().unwrap().push((server, uri.to_owned()));
                Ok(())
            })
        }
    }

    struct Session {
        principal: Mutex<Option<McpPrincipal>>,
        notices: Mutex<Vec<(String, Value)>>,
    }

    impl Session {
        fn new(principal: Option<McpPrincipal>) -> Arc<Session> {
            Arc::new(Session {
                principal: Mutex::new(principal),
                notices: Mutex::new(Vec::new()),
            })
        }

        fn methods(&self) -> Vec<String> {
            self.notices
                .lock()
                .unwrap()
                .iter()
                .map(|(method, _)| method.clone())
                .collect()
        }
    }

    impl SessionSubscriber for Session {
        fn current<'a>(&'a self) -> BoxFuture<'a, Option<McpPrincipal>> {
            Box::pin(async move { self.principal.lock().unwrap().clone() })
        }

        fn notify<'a>(
            &'a self,
            method: &'a str,
            params: Value,
        ) -> BoxFuture<'a, Result<(), PeerError>> {
            Box::pin(async move {
                self.notices
                    .lock()
                    .unwrap()
                    .push((method.to_owned(), params));
                Ok(())
            })
        }
    }

    type Manager = SubscriptionManager<Store, Admission, Upstream>;

    fn manager(store: &Arc<Store>) -> (Manager, Arc<Admission>, Arc<Upstream>) {
        let admission = Arc::new(Admission::default());
        let upstream = Arc::new(Upstream::default());
        (
            SubscriptionManager::new(
                Arc::clone(store),
                Arc::clone(&admission),
                Arc::clone(&upstream),
            ),
            admission,
            upstream,
        )
    }

    #[tokio::test]
    async fn subscription_rechecks_authorization_before_every_push() {
        let store = Arc::new(Store::default());
        let (manager, admission, _) = manager(&store);
        let reach = server();
        let session = Session::new(Some(caller(&[reach])));
        let id = sid("s1");
        manager
            .subscribe(&id, session.clone(), reach, "file:///a")
            .await
            .unwrap();
        manager.resource_updated(reach, "file:///a").await;
        assert_eq!(session.methods(), ["notifications/resources/updated"]);
        // The caller loses the server: no update, the subscription closes with a message.
        *session.principal.lock().unwrap() = Some(caller(&[]));
        manager.resource_updated(reach, "file:///a").await;
        assert_eq!(
            session.methods(),
            ["notifications/resources/updated", "notifications/message"]
        );
        assert!(store.0.lock().unwrap().is_empty());
        assert_eq!(admission.live.load(Ordering::SeqCst), 0);
        // Nothing more is sent for it, and a session that is gone is not served either.
        manager.resource_updated(reach, "file:///a").await;
        assert_eq!(session.methods().len(), 2);
        let gone = Session::new(None);
        assert_eq!(
            manager
                .subscribe(&sid("s2"), gone, reach, "file:///a")
                .await,
            Err(SubscribeError::NotVisible)
        );
        // A server the caller never reached cannot be subscribed to.
        let stranger = Session::new(Some(caller(&[])));
        assert_eq!(
            manager
                .subscribe(&sid("s3"), stranger, server(), "file:///a")
                .await,
            Err(SubscribeError::NotVisible)
        );
    }

    #[tokio::test]
    async fn subscription_moves_with_stream_ownership() {
        let store = Arc::new(Store::default());
        let (first, first_admission, _) = manager(&store);
        let (second, second_admission, second_upstream) = manager(&store);
        let reach = server();
        let id = sid("s1");
        let session = Session::new(Some(caller(&[reach])));
        first
            .subscribe(&id, session.clone(), reach, "file:///a")
            .await
            .unwrap();
        first
            .subscribe(&id, session.clone(), reach, "file:///b")
            .await
            .unwrap();
        // The stream moves: the old holder lets go, the set stays with the session record.
        first.stream_moved(&id);
        assert_eq!(first_admission.live.load(Ordering::SeqCst), 0);
        assert_eq!(first.held_permits(), 0);
        assert_eq!(store.0.lock().unwrap().len(), 2);
        // The new holder listens upstream again and takes one permit for the server.
        second.adopt(&id, session.clone()).await;
        assert_eq!(second_admission.admits.load(Ordering::SeqCst), 1);
        assert_eq!(second_admission.live.load(Ordering::SeqCst), 1);
        let mut relistened = second_upstream.0.lock().unwrap().clone();
        relistened.sort();
        assert_eq!(
            relistened
                .iter()
                .map(|(_, uri)| uri.as_str())
                .collect::<Vec<_>>(),
            ["file:///a", "file:///b"]
        );
        // Adopting for a caller that lost the server closes the subscription instead.
        let (third, third_admission, third_upstream) = manager(&store);
        let revoked = Session::new(Some(caller(&[])));
        third.adopt(&id, revoked.clone()).await;
        assert_eq!(third_admission.admits.load(Ordering::SeqCst), 0);
        assert!(third_upstream.0.lock().unwrap().is_empty());
        assert!(store.0.lock().unwrap().is_empty());
        assert_eq!(revoked.methods(), ["notifications/message"]);
    }

    #[tokio::test]
    async fn subscription_holds_one_server_concurrency_permit_and_one_rpm() {
        let store = Arc::new(Store::default());
        let (manager, admission, _) = manager(&store);
        let reach = server();
        let other = server();
        let session = Session::new(Some(caller(&[reach, other])));
        let id = sid("s1");
        for uri in ["file:///a", "file:///b", "file:///c"] {
            manager
                .subscribe(&id, session.clone(), reach, uri)
                .await
                .unwrap();
        }
        assert_eq!(admission.admits.load(Ordering::SeqCst), 1);
        assert_eq!(admission.live.load(Ordering::SeqCst), 1);
        // Another server is another permit.
        manager
            .subscribe(&id, session.clone(), other, "file:///x")
            .await
            .unwrap();
        assert_eq!(admission.live.load(Ordering::SeqCst), 2);
        // The permit goes back with the last resource of the server, not before.
        manager.unsubscribe(&id, reach, "file:///a").await.unwrap();
        manager.unsubscribe(&id, reach, "file:///b").await.unwrap();
        assert_eq!(admission.live.load(Ordering::SeqCst), 2);
        manager.unsubscribe(&id, reach, "file:///c").await.unwrap();
        assert_eq!(admission.live.load(Ordering::SeqCst), 1);
        manager.revoke(&id).await;
        assert_eq!(admission.live.load(Ordering::SeqCst), 0);
    }

    #[derive(Default)]
    struct Sink(Mutex<Vec<McpServerId>>);

    impl ListChangedSink for Sink {
        fn list_changed(&self, server: McpServerId) {
            self.0.lock().unwrap().push(server);
        }
    }

    #[tokio::test]
    async fn list_changed_is_forwarded_only_when_still_visible() {
        let sink = Arc::new(Sink::default());
        let router = ListChangedRouter::new(Arc::clone(&sink));
        let changed = server();
        let sees = Session::new(Some(caller(&[changed])));
        let blind = Session::new(Some(caller(&[server()])));
        let gone = Session::new(None);
        router.register(sid("a"), sees.clone());
        router.register(sid("b"), blind.clone());
        router.register(sid("c"), gone.clone());
        router
            .list_changed(changed, "notifications/tools/list_changed")
            .await;
        // The catalog dropped what it cached, whoever may hear of it.
        assert_eq!(*sink.0.lock().unwrap(), vec![changed]);
        assert_eq!(sees.methods(), ["notifications/tools/list_changed"]);
        assert!(
            blind.methods().is_empty(),
            "a client never learns of tools it may not see"
        );
        assert!(gone.methods().is_empty());
        router.unregister(&sid("a"));
        router
            .list_changed(changed, "notifications/tools/list_changed")
            .await;
        assert_eq!(sees.methods().len(), 1);
    }

    #[derive(Default)]
    struct LevelLog(Mutex<Vec<(McpServerId, String)>>);

    impl UpstreamLogging for LevelLog {
        fn set_level<'a>(
            &'a self,
            _principal: &'a McpPrincipal,
            server: McpServerId,
            level: &'a str,
        ) -> BoxFuture<'a, Result<(), FeatureError>> {
            Box::pin(async move {
                self.0.lock().unwrap().push((server, level.to_owned()));
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn logging_set_level_fans_out_to_all_upstreams() {
        let log = Arc::new(LevelLog::default());
        let relay = LoggingRelay::new(Arc::clone(&log));
        let (a, b, hidden) = (server(), server(), server());
        let principal = caller(&[a, b]);
        let set = relay
            .set_level(&principal, &[a, b, hidden], "warning")
            .await
            .unwrap();
        assert_eq!(set, vec![a, b]);
        // A server the caller cannot reach is never contacted.
        let contacted: Vec<McpServerId> = log.0.lock().unwrap().iter().map(|(s, _)| *s).collect();
        assert_eq!(contacted, vec![a, b]);
        assert!(
            log.0
                .lock()
                .unwrap()
                .iter()
                .all(|(_, level)| level == "warning")
        );
        assert_eq!(
            relay.set_level(&principal, &[a], "loud").await,
            Err(LoggingError::InvalidLevel)
        );
        assert_eq!(log.0.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn upstream_log_content_never_enters_gateway_logs() {
        let log = Arc::new(LevelLog::default());
        let relay = LoggingRelay::new(log);
        let reach = server();
        let sees = Session::new(Some(caller(&[reach])));
        let blind = Session::new(Some(caller(&[])));
        let sessions: Vec<Arc<dyn SessionSubscriber>> = vec![sees.clone(), blind.clone()];
        let (logs, guard) = capture_logs();
        relay
            .forward(
                reach,
                &json!({"level": "error", "logger": "up", "data": NEEDLE}),
                &sessions,
            )
            .await;
        let logged = logs.text();
        drop(guard);
        assert!(
            !logged.contains(NEEDLE),
            "upstream log text reached the gateway log"
        );
        // The client that may see the server got it whole; the one that may not got nothing.
        assert_eq!(sees.notices.lock().unwrap()[0].1["data"], NEEDLE);
        assert!(blind.methods().is_empty());
    }
    mod listen {
        //! `subscriptions/listen` of the 2026-07-28 protocol (design §8.10.10): its own server-made
        //! key, the caps before any work, and the release of everything on every way out.

        use std::collections::BTreeMap;

        use litellm_app::mcp::features::{
            ListenService, MemorySubscriptions, ResourceServers, SessionFeatureError, listen_uris,
        };

        use super::*;

        #[derive(Default)]
        struct Resolver {
            calls: AtomicUsize,
            map: Mutex<BTreeMap<String, McpServerId>>,
        }

        impl ResourceServers for Resolver {
            fn server_of<'a>(
                &'a self,
                _principal: &'a McpPrincipal,
                _scope: &'a litellm_domain::mcp::session::RouteScope,
                uri: &'a str,
            ) -> BoxFuture<'a, Option<McpServerId>> {
                Box::pin(async move {
                    self.calls.fetch_add(1, Ordering::SeqCst);
                    self.map.lock().unwrap().get(uri).copied()
                })
            }
        }

        type Service = ListenService<Admission, Upstream, Sink, Resolver>;
        type Listens = SubscriptionManager<MemorySubscriptions, Admission, Upstream>;

        struct Rig {
            service: Arc<Service>,
            listens: Arc<Listens>,
            changes: Arc<ListChangedRouter<Sink>>,
            admission: Arc<Admission>,
            resolver: Arc<Resolver>,
        }

        fn rig(server: McpServerId, uris: &[&str], cap: usize) -> Rig {
            let admission = Arc::new(Admission::default());
            admission.cap.store(cap, Ordering::SeqCst);
            let resolver = Arc::new(Resolver::default());
            for uri in uris {
                resolver
                    .map
                    .lock()
                    .unwrap()
                    .insert((*uri).to_owned(), server);
            }
            let listens = Arc::new(SubscriptionManager::new(
                Arc::new(MemorySubscriptions::default()),
                Arc::clone(&admission),
                Arc::new(Upstream::default()),
            ));
            let changes = Arc::new(ListChangedRouter::new(Arc::new(Sink::default())));
            let service = Arc::new(ListenService::new(
                Arc::clone(&listens),
                Arc::clone(&changes),
                Arc::clone(&resolver),
            ));
            Rig {
                service,
                listens,
                changes,
                admission,
                resolver,
            }
        }

        fn start(
            rig: &Rig,
            session: &Arc<Session>,
            uris: &[&str],
            cancel: &CancellationToken,
        ) -> tokio::task::JoinHandle<Result<(), SessionFeatureError>> {
            let service = Arc::clone(&rig.service);
            let session: Arc<dyn SessionSubscriber> = session.clone();
            let principal = caller(&[]);
            let uris: Vec<String> = uris.iter().map(|uri| (*uri).to_owned()).collect();
            let cancel = cancel.clone();
            tokio::spawn(async move {
                service
                    .run(
                        session,
                        &principal,
                        &litellm_domain::mcp::session::RouteScope::Aggregate,
                        None,
                        uris,
                        cancel,
                    )
                    .await
            })
        }

        async fn until(what: &str, mut done: impl FnMut() -> bool) {
            for _ in 0..200 {
                if done() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            panic!("{what}");
        }

        #[tokio::test]
        async fn two_listens_with_the_same_jsonrpc_id_each_receive_only_their_own_notifications() {
            let reach = server();
            let rig = rig(reach, &["file:///a", "file:///b"], 0);
            let (first, second) = (
                Session::new(Some(caller(&[reach]))),
                Session::new(Some(caller(&[reach]))),
            );
            let (stop_a, stop_b) = (CancellationToken::new(), CancellationToken::new());
            // The listens carry no id of the client's: whatever it called them, they are two.
            let a = start(&rig, &first, &["file:///a"], &stop_a);
            let b = start(&rig, &second, &["file:///b"], &stop_b);
            until("both listens hold a permit", || {
                rig.admission.live.load(Ordering::SeqCst) == 2
            })
            .await;
            rig.listens.resource_updated(reach, "file:///a").await;
            assert_eq!(first.methods(), ["notifications/resources/updated"]);
            assert!(second.methods().is_empty(), "the other listen heard it");
            rig.listens.resource_updated(reach, "file:///b").await;
            assert_eq!(second.methods(), ["notifications/resources/updated"]);
            assert_eq!(first.methods().len(), 1);
            stop_a.cancel();
            stop_b.cancel();
            a.await.unwrap().unwrap();
            b.await.unwrap().unwrap();
        }

        #[test]
        fn a_key_that_is_taken_is_not_registered_again() {
            let changes = ListChangedRouter::new(Arc::new(Sink::default()));
            let (first, second) = (Session::new(None), Session::new(None));
            assert!(changes.try_register(sid("taken"), first));
            assert!(!changes.try_register(sid("taken"), second));
        }

        #[tokio::test]
        async fn a_listen_over_the_caps_is_refused_with_zero_catalog_calls() {
            let reach = server();
            let many: Vec<String> = (0..=100).map(|n| format!("file:///{n}")).collect();
            let rig = rig(reach, &[], 0);
            for uris in [many, vec!["x".repeat(3000)]] {
                let session = Session::new(Some(caller(&[reach])));
                let refs: Vec<&str> = uris.iter().map(String::as_str).collect();
                let stop = CancellationToken::new();
                let outcome = start(&rig, &session, &refs, &stop).await.unwrap();
                assert!(
                    matches!(
                        outcome,
                        Err(SessionFeatureError::Subscribe(
                            SubscribeError::TooMany | SubscribeError::InvalidUri
                        ))
                    ),
                    "{outcome:?}"
                );
            }
            assert_eq!(rig.resolver.calls.load(Ordering::SeqCst), 0);
            assert_eq!(rig.admission.admits.load(Ordering::SeqCst), 0);
            // The checks themselves.
            assert_eq!(
                listen_uris((0..=100).map(|n| n.to_string()).collect()),
                Err(SubscribeError::TooMany)
            );
            assert_eq!(
                listen_uris(vec!["x".repeat(3000)]),
                Err(SubscribeError::InvalidUri)
            );
        }

        #[tokio::test]
        async fn duplicate_uris_are_resolved_once() {
            let reach = server();
            let rig = rig(reach, &["file:///a", "file:///b"], 0);
            let session = Session::new(Some(caller(&[reach])));
            let stop = CancellationToken::new();
            stop.cancel();
            start(
                &rig,
                &session,
                &["file:///a", "file:///a", "file:///b", "file:///a"],
                &stop,
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(rig.resolver.calls.load(Ordering::SeqCst), 2);
            assert_eq!(
                listen_uris(vec!["a".into(), "a".into(), "b".into()]).unwrap(),
                ["a", "b"]
            );
        }

        #[tokio::test]
        async fn an_unseen_uri_refuses_the_whole_listen_and_holds_nothing() {
            let reach = server();
            let rig = rig(reach, &["file:///a"], 0);
            let session = Session::new(Some(caller(&[reach])));
            let outcome = start(
                &rig,
                &session,
                &["file:///a", "file:///hidden"],
                &CancellationToken::new(),
            )
            .await
            .unwrap();
            assert_eq!(outcome, Err(SessionFeatureError::UnknownResource));
            assert_eq!(rig.admission.admits.load(Ordering::SeqCst), 0);
            assert!(rig.changes.sessions().is_empty());
        }

        #[tokio::test]
        async fn dropping_the_listen_mid_stream_releases_the_permit_and_tells_nobody() {
            let reach = server();
            let rig = rig(reach, &["file:///a"], 1);
            let first = Session::new(Some(caller(&[reach])));
            let stop = CancellationToken::new();
            let running = start(&rig, &first, &["file:///a"], &stop);
            until("the listen holds the permit", || {
                rig.admission.live.load(Ordering::SeqCst) == 1
            })
            .await;
            // With the one permit held, a second listen on the server is refused.
            let blocked = Session::new(Some(caller(&[reach])));
            let refused = start(&rig, &blocked, &["file:///a"], &CancellationToken::new())
                .await
                .unwrap();
            assert!(matches!(
                refused,
                Err(SessionFeatureError::Subscribe(SubscribeError::Refused(_)))
            ));
            // The first listen's future is dropped, not cancelled: nothing runs its tail.
            running.abort();
            assert!(running.await.unwrap_err().is_cancelled());
            until("the permit is back", || {
                rig.admission.live.load(Ordering::SeqCst) == 0
            })
            .await;
            assert!(rig.changes.sessions().is_empty());
            assert!(first.methods().is_empty(), "teardown sends no notice");
            // A new listen on the same server gets the permit.
            let second = Session::new(Some(caller(&[reach])));
            let stop_second = CancellationToken::new();
            let next = start(&rig, &second, &["file:///a"], &stop_second);
            until("the new listen holds the permit", || {
                rig.admission.live.load(Ordering::SeqCst) == 1
            })
            .await;
            stop_second.cancel();
            next.await.unwrap().unwrap();
            until("the permit is back again", || {
                rig.admission.live.load(Ordering::SeqCst) == 0
            })
            .await;
            assert!(second.methods().is_empty());
        }
    }
}

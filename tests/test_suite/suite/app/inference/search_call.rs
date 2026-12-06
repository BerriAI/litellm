//! Serving a search request (plan P9 Task 32, design §8.23.9) over the rig's real admission,
//! ledger and the vendored price catalog.
//!
//! D2 exception: the provider that answers a search is a typed stand-in that returns the
//! response and usage the test gives. The tool registry, grants, price lookup, admission,
//! dispatch and settlement run for real.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::Principal;
use litellm_app::catalog::SnapshotPrices;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::CredentialResolver;
use litellm_app::inference::search::{
    CreateSearchTool, ProbeCheck, ProbeError, ProbeReport, SearchCallConfig, SearchCallParts,
    SearchCaller, SearchCalls, SearchReply, SearchRequest, SearchToolError, SearchToolProbe,
    SearchToolProbes, SearchToolService,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::RequestId;
use litellm_domain::money::Quantity;
use litellm_domain::platform::search::SearchToolAllowance;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::retry::RetryPolicy;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_postgres::search_tools::PgSearchToolRepo;
use litellm_ports::billing::SettleItem;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    FamilyPorts, ProviderPorts, ProviderRegistry, ResolvedCredentials, UpstreamError,
};
use litellm_ports::tenancy::Actor;
use litellm_protocol::search;
use litellm_test_suite::stubs::{StubBound, StubCountingSearch, StubFlakySearch, StubSearch};
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::rig::{Rig, offset_from_now, price_content};
use crate::app::admission::e2e::Setup;

const PRICED: &str = "tavily";
const UNPRICED: &str = "unpriced_search";

struct NoCredentials;

impl CredentialResolver for NoCredentials {
    fn resolve<'a>(
        &'a self,
        _: &'a DeploymentRow,
        _: Option<&'a litellm_util::secret::SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        Box::pin(std::future::ready(Ok(ResolvedCredentials::None)))
    }
}

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

fn provider(id: &'static str, reported_queries: Option<u64>) -> ProviderPorts {
    let response: search::Response = serde_json::from_value(json!({
        "id": "s-1",
        "results": [{"title": "t", "url": "https://example.com/a"}],
    }))
    .unwrap();
    let mut usage = Usage {
        requests: 1,
        ..Usage::default()
    };
    if let Some(queries) = reported_queries {
        usage.service.insert(
            ServiceUnit::SearchQueries { tier: None },
            Quantity::from_u64(queries),
        );
    }
    let port: Arc<StubSearch> = Arc::new(StubSearch {
        id,
        response,
        usage,
    });
    ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            search: Some(port),
            ..FamilyPorts::default()
        },
        bound: Arc::new(StubBound { id }),
    }
}

struct World {
    rig: Rig,
    caller: SearchCaller<PgSearchToolRepo, UlidGen>,
    tools: Arc<SearchToolService<PgSearchToolRepo, UlidGen>>,
    principal: Arc<Principal>,
    org_admin: Actor,
}

async fn world(case: &str, reported_queries: Option<u64>) -> World {
    world_with(
        case,
        RetryPolicy::default(),
        priced_and_unpriced(reported_queries),
    )
    .await
}

/// The priced and the unpriced stand-ins, each under its provider id.
fn priced_and_unpriced(reported_queries: Option<u64>) -> Vec<(&'static str, ProviderPorts)> {
    vec![
        (PRICED, provider(PRICED, reported_queries)),
        (UNPRICED, provider(UNPRICED, reported_queries)),
    ]
}

/// The world with `providers` as its search adapters, each under its provider id.
async fn world_with(
    case: &str,
    retry: RetryPolicy,
    providers: Vec<(&'static str, ProviderPorts)>,
) -> World {
    let mut rig = Rig::open(case, Setup::default()).await;
    rig.publish().await;
    let services = rig.services();
    let tools = Arc::new(SearchToolService::new(
        PgSearchToolRepo::new(rig.pools()),
        UlidGen,
        providers
            .iter()
            .map(|(id, _)| (*id).to_owned())
            .collect::<BTreeSet<_>>(),
    ));
    let registry = ProviderRegistry::new(providers.into_iter().map(|(_, ports)| ports)).unwrap();
    let caller = SearchCaller::new(SearchCallParts {
        tools: Arc::clone(&tools),
        providers: Arc::new(registry),
        credentials: Arc::new(NoCredentials),
        prices: Arc::new(SnapshotPrices::new(services.snapshot.clone())),
        admission: Arc::clone(&services.admission),
        snapshot: services.snapshot.clone(),
        clock: Arc::clone(&services.clock),
        tasks: services.tasks.clone(),
        cfg: SearchCallConfig::default(),
        retry,
    });
    let inbound = rig.inbound(json!({}), &[]);
    let principal = services
        .auth
        .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
        .await
        .unwrap();
    let org_admin = Actor {
        subject: Subject {
            caller: Caller::Session {
                user: rig.stack.fx.owner,
            },
            grants: vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(rig.org()),
            }],
        },
        audit_id: "test".to_owned(),
    };
    World {
        rig,
        caller,
        tools,
        principal,
        org_admin,
    }
}

impl World {
    async fn tool(&self, name: &str, provider: &str) {
        self.tool_with(name, provider, &[]).await;
    }

    async fn tool_with(&self, name: &str, provider: &str, fallbacks: &[&str]) {
        let created = self
            .tools
            .create(
                &self.org_admin,
                CreateSearchTool {
                    owner_org: Some(self.rig.org()),
                    name: name.to_owned(),
                    provider: provider.to_owned(),
                    credential: None,
                    params: Map::from_iter([(
                        "api_base".to_owned(),
                        Value::String("https://search.example.com".to_owned()),
                    )]),
                    info: Map::new(),
                    fallbacks: fallbacks.iter().map(|name| (*name).to_owned()).collect(),
                },
            )
            .await;
        created.unwrap();
    }

    async fn search(
        &self,
        name: Option<&str>,
        body: Value,
        principal: &Principal,
    ) -> Result<SearchReply, AppError> {
        self.caller
            .search(
                principal,
                SearchRequest {
                    name: name.map(str::to_owned),
                    request: serde_json::from_value(body).unwrap(),
                    request_id: RequestId::from_ulid(Ulid::new()),
                    cancel: CancellationToken::new(),
                },
            )
            .await
    }

    fn settled(&self) -> Vec<SettleItem> {
        self.rig
            .settled
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

fn queries_of(item: &SettleItem) -> Quantity {
    let UsageDetail::Service { usage, .. } = &item.usage_detail else {
        panic!("a search settles as a service usage");
    };
    usage.service[&ServiceUnit::SearchQueries { tier: None }]
}

#[tokio::test]
async fn a_search_is_billed_per_query_at_the_catalog_price() {
    let w = world("search_billed", Some(2)).await;
    w.tool("web", PRICED).await;
    let reply = w
        .search(Some("web"), json!({"query": ["a", "b"]}), &w.principal)
        .await
        .unwrap();
    assert!(reply.ratelimit.is_some());
    let items = w.settled();
    assert_eq!(items.len(), 1);
    assert_eq!(queries_of(&items[0]), Quantity::from_u64(2));
    assert_eq!(items[0].cost.total.amount(), dec("0.016"));
    w.rig.close().await;
}

#[tokio::test]
async fn an_answer_that_reports_no_queries_is_billed_for_the_queries_sent() {
    let w = world("search_unreported", None).await;
    w.tool("web", PRICED).await;
    w.search(Some("web"), json!({"query": ["a", "b", "c"]}), &w.principal)
        .await
        .unwrap();
    let items = w.settled();
    assert_eq!(queries_of(&items[0]), Quantity::from_u64(3));
    assert_eq!(items[0].cost.total.amount(), dec("0.024"));
    w.rig.close().await;
}

#[tokio::test]
async fn a_provider_the_catalog_does_not_price_is_refused_at_admission() {
    let w = world("search_unpriced", Some(1)).await;
    w.tool("cheap", UNPRICED).await;
    let refused = w
        .search(Some("cheap"), json!({"query": "a"}), &w.principal)
        .await
        .unwrap_err();
    assert!(
        matches!(
            refused,
            AppError::Admission(AdmissionFailure::Unboundable(ref why)) if why.reason == "price_missing"
        ),
        "{refused:?}"
    );
    assert!(w.settled().is_empty(), "nothing was reserved or settled");
    w.rig.close().await;
}

#[tokio::test]
async fn counts_above_the_caps_are_refused_and_never_trimmed() {
    let w = world("search_caps", Some(1)).await;
    w.tool("web", PRICED).await;
    for body in [
        json!({"query": ["1", "2", "3", "4", "5", "6"]}),
        json!({"query": []}),
        json!({"query": "a", "max_results": 21}),
    ] {
        let refused = w
            .search(Some("web"), body.clone(), &w.principal)
            .await
            .unwrap_err();
        assert!(matches!(refused, AppError::InvalidRequest { .. }), "{body}");
    }
    assert!(w.settled().is_empty());
    w.rig.close().await;
}

#[tokio::test]
async fn the_caller_cannot_choose_the_provider_key_or_base() {
    let w = world("search_override", Some(1)).await;
    w.tool("web", PRICED).await;
    for field in ["search_provider", "api_key", "api_base"] {
        let refused = w
            .search(
                Some("web"),
                json!({"query": "a", field: "attacker-chosen"}),
                &w.principal,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(refused, AppError::InvalidRequest { .. }),
            "{field}"
        );
    }
    w.rig.close().await;
}

#[tokio::test]
async fn a_url_in_the_request_never_reaches_the_provider() {
    let w = world("search_pointer", Some(1)).await;
    w.tool("web", PRICED).await;
    let refused = w
        .search(
            Some("web"),
            json!({"query": "a", "extra_source": {"url": "http://169.254.169.254/latest"}}),
            &w.principal,
        )
        .await
        .unwrap_err();
    assert!(matches!(refused, AppError::InvalidRequest { .. }));
    let allowed = w
        .search(
            Some("web"),
            json!({"query": "https://example.com is the question", "search_domain_filter": ["example.com"]}),
            &w.principal,
        )
        .await;
    assert!(allowed.is_ok(), "{allowed:?}");
    w.rig.close().await;
}

/// User ruling 122: a key the provider of the tool does not take is refused at the gateway.
#[tokio::test]
async fn search_unknown_field_is_refused_at_the_gateway() {
    let w = world("search_unknown_field", Some(1)).await;
    w.tool("web", PRICED).await;
    let refused = w
        .search(
            Some("web"),
            json!({"query": "a", "topic": "news"}),
            &w.principal,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(&refused, AppError::InvalidRequest { reason } if reason.contains("`topic`")),
        "{refused:?}"
    );
    w.rig.close().await;
}

#[tokio::test]
async fn a_tool_outside_the_principals_allowance_does_not_exist_for_it() {
    let w = world("search_allowance", Some(1)).await;
    w.tool("web", PRICED).await;
    w.tool("other", PRICED).await;
    let mut narrowed = (*w.principal).clone();
    narrowed.search_tools = SearchToolAllowance::from_layers([vec!["other".to_owned()]], false);
    let refused = w
        .search(Some("web"), json!({"query": "a"}), &narrowed)
        .await
        .unwrap_err();
    assert!(matches!(refused, AppError::NotFound), "{refused:?}");
    assert!(
        w.search(Some("other"), json!({"query": "a"}), &narrowed)
            .await
            .is_ok()
    );
    let mut denied = (*w.principal).clone();
    denied.search_tools = SearchToolAllowance::deny_all();
    let refused = w
        .search(Some("web"), json!({"query": "a"}), &denied)
        .await
        .unwrap_err();
    assert!(matches!(refused, AppError::NotFound), "{refused:?}");
    w.rig.close().await;
}

#[tokio::test]
async fn the_tool_is_named_once_and_an_unnamed_route_takes_the_body_name() {
    let w = world("search_naming", Some(1)).await;
    w.tool("web", PRICED).await;
    let refused = w
        .search(None, json!({"query": "a"}), &w.principal)
        .await
        .unwrap_err();
    assert!(matches!(refused, AppError::InvalidRequest { .. }));
    let refused = w
        .search(
            Some("web"),
            json!({"query": "a", "search_tool_name": "web"}),
            &w.principal,
        )
        .await
        .unwrap_err();
    assert!(matches!(refused, AppError::InvalidRequest { .. }));
    let named = w
        .search(
            None,
            json!({"query": "a", "search_tool_name": "web"}),
            &w.principal,
        )
        .await;
    assert!(named.is_ok(), "{named:?}");
    w.rig.close().await;
}

#[tokio::test]
async fn the_tool_listing_shows_only_usable_tools() {
    let w = world("search_listing", Some(1)).await;
    w.tool("web", PRICED).await;
    w.tool("other", PRICED).await;
    let mut narrowed = (*w.principal).clone();
    narrowed.search_tools = SearchToolAllowance::from_layers([vec!["web".to_owned()]], false);
    let listed = w.caller.tools(&narrowed).await.unwrap();
    let names: Vec<_> = listed.iter().map(|tool| tool.name.as_str()).collect();
    assert_eq!(names, ["web"]);
    w.rig.close().await;
}

struct Refused;

impl CredentialResolver for Refused {
    fn resolve<'a>(
        &'a self,
        _: &'a DeploymentRow,
        _: Option<&'a litellm_util::secret::SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        Box::pin(std::future::ready(Err(AppError::Internal(
            "the credential cannot be opened",
        ))))
    }
}

struct Probing {
    w: World,
    probe: SearchToolProbe<PgSearchToolRepo, UlidGen>,
    port: Arc<StubCountingSearch>,
}

async fn probing(case: &str, credentials: Arc<dyn CredentialResolver>) -> Probing {
    let w = world(case, Some(1)).await;
    let services = w.rig.services();
    let port = |id: &'static str, default_base: Option<&'static str>| {
        Arc::new(StubCountingSearch {
            id,
            default_base,
            calls: std::sync::atomic::AtomicUsize::new(0),
        })
    };
    let priced = port(PRICED, Some("https://search.example.com"));
    let unpriced = port(UNPRICED, Some("http://127.0.0.1:9"));
    let ports = |id: &'static str, search: Arc<StubCountingSearch>| ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            search: Some(search),
            ..FamilyPorts::default()
        },
        bound: Arc::new(StubBound { id }),
    };
    let registry = ProviderRegistry::new([
        ports(PRICED, Arc::clone(&priced)),
        ports(UNPRICED, unpriced),
    ])
    .unwrap();
    let probe = SearchToolProbe::new(
        Arc::clone(&w.tools),
        Arc::new(registry),
        credentials,
        Arc::new(SnapshotPrices::new(services.snapshot.clone())),
        services.snapshot.clone(),
        Arc::clone(&services.clock),
    );
    Probing {
        w,
        probe,
        port: priced,
    }
}

async fn tool_id(w: &World, name: &str) -> litellm_domain::ids::SearchToolId {
    w.tools
        .list(&w.org_admin)
        .await
        .unwrap()
        .into_iter()
        .find(|tool| tool.name == name)
        .unwrap()
        .id
}

#[tokio::test]
async fn a_priced_tool_is_ready_and_no_query_reaches_the_provider() {
    let p = probing("search_probe_ready", Arc::new(NoCredentials)).await;
    p.w.tool("web", PRICED).await;
    let id = tool_id(&p.w, "web").await;
    let report = p.probe.probe(&p.w.org_admin, id).await.unwrap();
    assert_eq!(
        report,
        ProbeReport::Ready {
            provider: PRICED.to_owned(),
            base_host: "search.example.com".to_owned(),
        }
    );
    assert_eq!(p.port.calls.load(Ordering::SeqCst), 0);
    assert!(p.w.settled().is_empty());
    p.w.rig.close().await;
}

#[tokio::test]
async fn a_provider_the_catalog_does_not_price_fails_the_price_check() {
    let p = probing("search_probe_unpriced", Arc::new(NoCredentials)).await;
    p.w.tool("cheap", UNPRICED).await;
    let id = tool_id(&p.w, "cheap").await;
    let report = p.probe.probe(&p.w.org_admin, id).await.unwrap();
    assert_eq!(
        report,
        ProbeReport::Failed {
            check: ProbeCheck::Price
        }
    );
    p.w.rig.close().await;
}

#[tokio::test]
async fn a_credential_that_cannot_be_opened_fails_the_credential_check() {
    let p = probing("search_probe_credential", Arc::new(Refused)).await;
    p.w.tool("web", PRICED).await;
    let id = tool_id(&p.w, "web").await;
    let report = p.probe.probe(&p.w.org_admin, id).await.unwrap();
    assert_eq!(
        report,
        ProbeReport::Failed {
            check: ProbeCheck::Credential
        }
    );
    p.w.rig.close().await;
}

#[tokio::test]
async fn a_second_check_of_the_same_tool_is_rate_limited() {
    let p = probing("search_probe_rate", Arc::new(NoCredentials)).await;
    p.w.tool("web", PRICED).await;
    let id = tool_id(&p.w, "web").await;
    p.probe.probe(&p.w.org_admin, id).await.unwrap();
    let second = p.probe.probe(&p.w.org_admin, id).await.unwrap_err();
    assert!(
        matches!(second, ProbeError::RateLimited { retry_after_seconds } if retry_after_seconds >= 1),
        "{second:?}"
    );
    p.w.rig.close().await;
}

#[tokio::test]
async fn an_actor_who_cannot_manage_the_tool_cannot_check_it() {
    let p = probing("search_probe_authz", Arc::new(NoCredentials)).await;
    p.w.tool("web", PRICED).await;
    let id = tool_id(&p.w, "web").await;
    let stranger = Actor {
        subject: Subject {
            caller: Caller::Session {
                user: p.w.rig.stack.fx.owner,
            },
            grants: Vec::new(),
        },
        audit_id: "test".to_owned(),
    };
    let refused = p.probe.probe(&stranger, id).await.unwrap_err();
    assert_eq!(refused, ProbeError::Tool(SearchToolError::NotFound));
    p.w.rig.close().await;
}

fn platform_actor(w: &World, role: Role) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session {
                user: w.rig.stack.fx.owner,
            },
            grants: vec![RoleGrant {
                role,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: "test".to_owned(),
    }
}

#[tokio::test]
async fn a_viewer_who_can_read_a_tool_cannot_check_it() {
    let p = probing("search_probe_viewer", Arc::new(NoCredentials)).await;
    let admin = platform_actor(&p.w, Role::PlatformAdmin);
    let created =
        p.w.tools
            .create(
                &admin,
                CreateSearchTool {
                    owner_org: None,
                    name: "global".to_owned(),
                    provider: PRICED.to_owned(),
                    credential: None,
                    params: Map::from_iter([(
                        "api_base".to_owned(),
                        Value::String("https://search.example.com".to_owned()),
                    )]),
                    info: Map::new(),
                    fallbacks: Vec::new(),
                },
            )
            .await
            .unwrap();
    let viewer = platform_actor(&p.w, Role::PlatformViewer);
    p.w.tools.get(&viewer, created.id).await.unwrap();
    let refused = p.probe.probe(&viewer, created.id).await.unwrap_err();
    assert_eq!(refused, ProbeError::Tool(SearchToolError::Forbidden));
    p.w.rig.close().await;
}

#[tokio::test]
async fn an_org_private_tool_that_falls_back_to_an_internal_default_base_fails_the_base_url_check()
{
    let p = probing("search_probe_internal", Arc::new(NoCredentials)).await;
    p.w.tools
        .create(
            &p.w.org_admin,
            CreateSearchTool {
                owner_org: Some(p.w.rig.org()),
                name: "internal".to_owned(),
                provider: UNPRICED.to_owned(),
                credential: None,
                params: Map::new(),
                info: Map::new(),
                fallbacks: Vec::new(),
            },
        )
        .await
        .unwrap();
    let id = tool_id(&p.w, "internal").await;
    let report = p.probe.probe(&p.w.org_admin, id).await.unwrap();
    assert_eq!(
        report,
        ProbeReport::Failed {
            check: ProbeCheck::BaseUrl
        }
    );
    p.w.rig.close().await;
}

#[tokio::test]
async fn a_provider_margin_prices_the_search_bound_and_settlement() {
    let w = world("search_margin", Some(2)).await;
    w.tool("web", PRICED).await;
    let body = json!({"query": ["a", "b"]});
    w.search(Some("web"), body.clone(), &w.principal)
        .await
        .unwrap();
    w.rig
        .publish_price_content(price_content(
            Some((PRICED, "1", (offset_from_now(3600), None))),
            None,
        ))
        .await;
    w.search(Some("web"), body, &w.principal).await.unwrap();
    let items = w.settled();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].cost.total.amount(), dec("0.016"));
    assert_eq!(
        items[1].cost.total.amount(),
        dec("0.032"),
        "the same search settles at twice the price under a margin of 100%"
    );
    let bounds =
        sqlx::query_scalar!("SELECT upper_bound FROM billing_operations ORDER BY event_at")
            .fetch_all(w.rig.pg())
            .await
            .unwrap();
    assert_eq!(bounds.len(), 2);
    assert_eq!(
        bounds[1],
        bounds[0] * Decimal::TWO,
        "the bound carries the margin"
    );
    assert!(items[1].cost.total.amount() <= bounds[1]);
    w.rig.close().await;
}

fn failure(class: UpstreamErrorClass, status: Option<u16>, sent: bool) -> UpstreamError {
    UpstreamError {
        class,
        status,
        provider_code: None,
        retry_after: None,
        sent,
    }
}

/// A search adapter `id` that fails first with `failures`, then answers one query, and has
/// `statuses` as the statuses its contract declares as not billed.
fn flaky_ports(
    id: &'static str,
    failures: Vec<UpstreamError>,
    statuses: &[u16],
) -> (Arc<StubFlakySearch>, ProviderPorts) {
    let mut usage = Usage {
        requests: 1,
        ..Usage::default()
    };
    usage.service.insert(
        ServiceUnit::SearchQueries { tier: None },
        Quantity::from_u64(1),
    );
    let port = Arc::new(StubFlakySearch {
        id,
        response: serde_json::from_value(json!({
            "id": "s-1",
            "results": [{"title": "t", "url": "https://example.com/a"}],
        }))
        .unwrap(),
        usage,
        failures: Mutex::new(VecDeque::from(failures)),
        proven_zero: statuses.iter().copied().collect(),
        calls: std::sync::atomic::AtomicUsize::new(0),
    });
    let ports = ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            search: Some(Arc::clone(&port) as Arc<dyn litellm_ports::search::SearchProvider>),
            ..FamilyPorts::default()
        },
        bound: Arc::new(StubBound { id }),
    };
    (port, ports)
}

/// The router's retry policy with a backoff of a few milliseconds.
fn fast_retry() -> RetryPolicy {
    RetryPolicy {
        base_ms: 5,
        max_ms: 20,
        ..RetryPolicy::default()
    }
}

/// A world whose only search provider fails first with `failures` and has `statuses` as the
/// statuses its contract declares as not billed; the backoff is a few milliseconds.
async fn flaky_world(
    case: &str,
    failures: Vec<UpstreamError>,
    statuses: &[u16],
) -> (World, Arc<StubFlakySearch>) {
    let (port, ports) = flaky_ports(PRICED, failures, statuses);
    let w = world_with(case, fast_retry(), vec![(PRICED, ports)]).await;
    w.tool("web", PRICED).await;
    (w, port)
}

fn calls(port: &StubFlakySearch) -> usize {
    port.calls.load(Ordering::SeqCst)
}

#[tokio::test]
async fn a_search_that_never_left_is_retried_and_billed_once() {
    let (w, port) = flaky_world(
        "search_retry_unsent",
        vec![failure(UpstreamErrorClass::Connection, None, false)],
        &[],
    )
    .await;
    w.search(Some("web"), json!({"query": "a"}), &w.principal)
        .await
        .unwrap();
    assert_eq!(calls(&port), 2);
    let items = w.settled();
    assert_eq!(items.len(), 1, "one operation, one settlement");
    assert_eq!(queries_of(&items[0]), Quantity::from_u64(1));
    assert_eq!(items[0].cost.total.amount(), dec("0.008"));
    w.rig.close().await;
}

#[tokio::test]
async fn a_status_the_provider_declares_unbilled_is_retried() {
    let (w, port) = flaky_world(
        "search_retry_proven_zero",
        vec![failure(UpstreamErrorClass::RateLimited, Some(429), true)],
        &[429],
    )
    .await;
    w.search(Some("web"), json!({"query": "a"}), &w.principal)
        .await
        .unwrap();
    assert_eq!(calls(&port), 2);
    assert_eq!(w.settled().len(), 1);
    w.rig.close().await;
}

#[tokio::test]
async fn a_failure_that_may_have_been_billed_is_not_retried() {
    let (w, port) = flaky_world(
        "search_retry_maybe_billed",
        vec![failure(UpstreamErrorClass::Server, Some(503), true)],
        &[429],
    )
    .await;
    let error = w
        .search(Some("web"), json!({"query": "a"}), &w.principal)
        .await
        .unwrap_err();
    assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
    assert_eq!(calls(&port), 1, "a second call could be billed again");
    assert_eq!(w.settled().len(), 1);
    w.rig.close().await;
}

#[tokio::test]
async fn retries_stop_at_the_policy_count_and_never_for_a_credential_failure() {
    let transient = failure(UpstreamErrorClass::Connection, None, false);
    let (w, port) = flaky_world(
        "search_retry_exhausted",
        vec![transient.clone(), transient.clone(), transient.clone()],
        &[],
    )
    .await;
    let error = w
        .search(Some("web"), json!({"query": "a"}), &w.principal)
        .await
        .unwrap_err();
    assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
    assert_eq!(calls(&port), 3, "the first call and two retries");
    w.rig.close().await;

    let (w, port) = flaky_world(
        "search_retry_auth",
        vec![failure(UpstreamErrorClass::Auth, Some(401), false)],
        &[],
    )
    .await;
    w.search(Some("web"), json!({"query": "a"}), &w.principal)
        .await
        .unwrap_err();
    assert_eq!(calls(&port), 1, "the same credential would fail again");
    w.rig.close().await;
}

#[tokio::test]
async fn a_retry_that_does_not_fit_the_timeout_is_not_made() {
    let (w, port) = flaky_world(
        "search_retry_budget",
        vec![UpstreamError {
            retry_after: Some(Duration::from_secs(3600)),
            ..failure(UpstreamErrorClass::Connection, None, false)
        }],
        &[],
    )
    .await;
    w.search(Some("web"), json!({"query": "a"}), &w.principal)
        .await
        .unwrap_err();
    assert_eq!(calls(&port), 1);
    w.rig.close().await;
}

/// A catalog-priced provider (0.005 per query) whose every search fails.
const FAILING: &str = "perplexity";
/// More failures than one tool's retries and two searches can use, so the provider never answers.
const FAILURES_QUEUED: usize = 16;

/// The calls one tool makes for a failure of `class` the provider provably did not bill: the first
/// and the retries the router's default policy (`[search.retry]` defaults) grants that class.
fn calls_with_retries(class: UpstreamErrorClass) -> usize {
    let retries = RetryPolicy::default()
        .per_class
        .get(&class)
        .copied()
        .unwrap_or(0);
    1 + usize::try_from(retries).unwrap()
}

/// A world whose tool `flaky` (added by each test) always fails as `error` says, besides the
/// priced and the unpriced stand-ins; the backoff is a few milliseconds.
async fn falling_back(
    case: &str,
    error: UpstreamError,
    proven_zero: &[u16],
) -> (World, Arc<StubFlakySearch>) {
    let (port, ports) = flaky_ports(FAILING, vec![error; FAILURES_QUEUED], proven_zero);
    let mut providers = priced_and_unpriced(Some(2));
    providers.push((FAILING, ports));
    let w = world_with(case, fast_retry(), providers).await;
    (w, port)
}

fn tool_of(item: &SettleItem) -> litellm_domain::resource::TargetRef {
    let UsageDetail::Service { target, .. } = &item.usage_detail else {
        panic!("a search settles as a service usage");
    };
    *target
}

#[tokio::test]
async fn an_unsent_failure_switches_to_the_fallback_and_each_tool_settles_on_its_own() {
    let (w, port) = falling_back(
        "search_fallback_unsent",
        failure(UpstreamErrorClass::Connection, None, false),
        &[],
    )
    .await;
    w.tool("web", PRICED).await;
    w.tool_with("flaky", FAILING, &["web"]).await;
    let reply = w
        .search(Some("flaky"), json!({"query": ["a", "b"]}), &w.principal)
        .await
        .unwrap();
    assert!(reply.ratelimit.is_some());
    assert_eq!(
        calls(&port),
        calls_with_retries(UpstreamErrorClass::Connection),
        "the primary's retries are spent before the fallback"
    );
    let items = w.settled();
    assert_eq!(items.len(), 2, "one settlement per tool");
    assert_eq!(
        items[0].cost.total.amount(),
        Decimal::ZERO,
        "the unsent attempt is free"
    );
    assert_eq!(queries_of(&items[1]), Quantity::from_u64(2));
    assert_eq!(
        items[1].cost.total.amount(),
        dec("0.016"),
        "the fallback bills at its own price"
    );
    assert_ne!(tool_of(&items[0]), tool_of(&items[1]));
    let operations = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
        .fetch_one(w.rig.pg())
        .await
        .unwrap();
    assert_eq!(operations, 2, "each tool is admitted separately");
    w.rig.close().await;
}

#[tokio::test]
async fn a_status_the_provider_declares_unbilled_switches_to_the_fallback() {
    let (w, port) = falling_back(
        "search_fallback_proven_zero",
        failure(UpstreamErrorClass::Overloaded, Some(529), true),
        &[529],
    )
    .await;
    w.tool("web", PRICED).await;
    w.tool_with("flaky", FAILING, &["web"]).await;
    w.search(Some("flaky"), json!({"query": ["a", "b"]}), &w.principal)
        .await
        .unwrap();
    assert_eq!(
        calls(&port),
        calls_with_retries(UpstreamErrorClass::Overloaded)
    );
    assert_eq!(w.settled().len(), 2);
    w.rig.close().await;
}

#[tokio::test]
async fn a_failure_that_may_have_been_billed_ends_the_search_without_trying_a_fallback() {
    let (w, port) = falling_back(
        "search_fallback_billed",
        failure(UpstreamErrorClass::Server, Some(500), true),
        &[529],
    )
    .await;
    w.tool("web", PRICED).await;
    w.tool_with("flaky", FAILING, &["web"]).await;
    let refused = w
        .search(Some("flaky"), json!({"query": ["a", "b"]}), &w.principal)
        .await
        .unwrap_err();
    assert!(matches!(refused, AppError::Upstream(_)), "{refused:?}");
    assert_eq!(
        calls(&port),
        1,
        "a possibly billed failure is neither retried nor followed"
    );
    assert_eq!(w.settled().len(), 1, "the fallback was never admitted");
    w.rig.close().await;
}

#[tokio::test]
async fn a_fallback_the_caller_may_not_use_or_that_is_gone_is_skipped_like_a_missing_tool() {
    let (w, port) = falling_back(
        "search_fallback_skipped",
        failure(UpstreamErrorClass::Connection, None, false),
        &[],
    )
    .await;
    w.tool("hidden", PRICED).await;
    w.tool("gone", PRICED).await;
    w.tool("web", PRICED).await;
    w.tool_with("flaky", FAILING, &["hidden", "gone", "web"])
        .await;
    let gone = tool_id(&w, "gone").await;
    w.tools.delete(&w.org_admin, gone).await.unwrap();
    let mut narrowed = (*w.principal).clone();
    narrowed.search_tools = SearchToolAllowance::from_layers(
        [vec![
            "flaky".to_owned(),
            "gone".to_owned(),
            "web".to_owned(),
        ]],
        false,
    );
    w.search(Some("flaky"), json!({"query": ["a", "b"]}), &narrowed)
        .await
        .unwrap();
    assert_eq!(
        calls(&port),
        calls_with_retries(UpstreamErrorClass::Connection)
    );
    let items = w.settled();
    assert_eq!(items.len(), 2, "only the usable fallback was admitted");
    assert_eq!(
        tool_of(&items[1]),
        litellm_domain::resource::TargetRef::SearchTool(tool_id(&w, "web").await)
    );

    let mut only_flaky = (*w.principal).clone();
    only_flaky.search_tools = SearchToolAllowance::from_layers([vec!["flaky".to_owned()]], false);
    let refused = w
        .search(Some("flaky"), json!({"query": "a"}), &only_flaky)
        .await
        .unwrap_err();
    assert!(
        matches!(refused, AppError::Upstream(_)),
        "with no usable fallback the caller gets the tool's own failure: {refused:?}"
    );
    w.rig.close().await;
}

#[tokio::test]
async fn an_unpriced_fallback_is_refused_at_admission_and_never_called() {
    let (w, port) = falling_back(
        "search_fallback_unpriced",
        failure(UpstreamErrorClass::Connection, None, false),
        &[],
    )
    .await;
    w.tool("cheap", UNPRICED).await;
    w.tool_with("flaky", FAILING, &["cheap"]).await;
    let refused = w
        .search(Some("flaky"), json!({"query": "a"}), &w.principal)
        .await
        .unwrap_err();
    assert!(
        matches!(
            refused,
            AppError::Admission(AdmissionFailure::Unboundable(ref why)) if why.reason == "price_missing"
        ),
        "{refused:?}"
    );
    assert_eq!(
        calls(&port),
        calls_with_retries(UpstreamErrorClass::Connection)
    );
    assert_eq!(w.settled().len(), 1, "only the failed primary settled");
    w.rig.close().await;
}

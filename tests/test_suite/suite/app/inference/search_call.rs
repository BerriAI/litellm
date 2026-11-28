//! Serving a search request (plan P9 Task 32, design §8.23.9) over the rig's real admission,
//! ledger and the vendored price catalog.
//!
//! D2 exception: the provider that answers a search is a typed stand-in that returns the
//! response and usage the test gives. The tool registry, grants, price lookup, admission,
//! dispatch and settlement run for real.

use std::collections::BTreeSet;
use std::sync::{Arc, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::Principal;
use litellm_app::catalog::SnapshotPrices;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::CredentialResolver;
use litellm_app::inference::search::{
    CreateSearchTool, SearchCallConfig, SearchCallParts, SearchCaller, SearchCalls, SearchReply,
    SearchRequest, SearchToolService,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::RequestId;
use litellm_domain::money::Quantity;
use litellm_domain::platform::search::SearchToolAllowance;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_postgres::search_tools::PgSearchToolRepo;
use litellm_ports::billing::SettleItem;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{FamilyPorts, ProviderPorts, ProviderRegistry, ResolvedCredentials};
use litellm_ports::tenancy::Actor;
use litellm_protocol::search;
use litellm_test_suite::stubs::{StubBound, StubSearch};
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::rig::Rig;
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
    let mut rig = Rig::open(case, Setup::default()).await;
    rig.publish().await;
    let services = rig.services();
    let tools = Arc::new(SearchToolService::new(
        PgSearchToolRepo::new(rig.pools()),
        UlidGen,
        BTreeSet::from([PRICED.to_owned(), UNPRICED.to_owned()]),
    ));
    let registry = ProviderRegistry::new([
        provider(PRICED, reported_queries),
        provider(UNPRICED, reported_queries),
    ])
    .unwrap();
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

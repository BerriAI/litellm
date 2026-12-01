//! `GET /v1/agents` over HTTP (plan P9 Task 28, design §8.23.7): authentication through the real
//! authenticator of the pipeline rig, query parsing, and what the answer shows.
//!
//! D2 exception: the service behind the route is a typed stand-in that returns a fixed listing and
//! records the query it was given. The listing itself is covered by `app::agents::service`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use axum::body::Body;
use axum::http::StatusCode;
use litellm_api_http::agents_list::{AgentsListApi, router};
use litellm_api_http::client_ip::TrustedProxies;
use litellm_app::agents::{
    AgentError, AgentFlows, Created, CredentialEdits, DiscoverRequest, Fired, Grantee,
    IdempotencyRequest, ListQuery, Listed,
};
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext};
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_domain::ids::{AgentId, GrantId};
use litellm_domain::platform::agent::record::{
    Agent, AgentSpec, CardVersion, ExecutionMode, Publicity,
};
use litellm_ports::platform::AgentGrant;
use litellm_ports::tenancy::Actor;
use serde_json::{Value, json};
use ulid::Ulid;

use super::inference::{Site, json_of, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const CANARY: &str = "canary-list-5d21";

pub(super) struct ViaServices<A: ApiAuthentication>(
    pub(super) Arc<litellm_app::inference::PipelineServices<A>>,
);

impl<A: ApiAuthentication + 'static> ApiAuthentication for ViaServices<A> {
    async fn authenticate_inference(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        self.0.auth.authenticate_inference(creds, ctx).await
    }

    async fn authenticate_admin(
        &self,
        _: Option<&Credentials>,
        _: &RequestContext,
    ) -> Result<Actor, AuthError> {
        Err(AuthError::Forbidden)
    }

    async fn authenticate_mcp(
        &self,
        _: &ApiCredentials,
        _: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        Err(AuthError::Forbidden)
    }
}

struct Listing {
    seen: Mutex<Vec<ListQuery>>,
    fail: Mutex<Option<AgentError>>,
}

fn agent() -> Agent {
    Agent {
        id: AgentId::new(Ulid::new()),
        spec: AgentSpec {
            owner_org: None,
            name: "translator".to_owned(),
            card: json!({"name": "translator", "url": "https://agent.example.com/"}),
            card_version: CardVersion::V1_0,
            backend_kind: "a2a".to_owned(),
            backend_url: Some(format!("https://agent.example.com/?token={CANARY}")),
            credential_id: None,
            static_headers: BTreeMap::from([("x-token".to_owned(), CANARY.to_owned())]),
            passthrough_headers: Vec::new(),
            kill_switch: None,
            enabled: true,
            execution_mode: ExecutionMode::Autonomous,
            price: None,
            require_trace_id: false,
            guardrails: Vec::new(),
            limit_policy: None,
            bridge_config: None,
        },
        visibility: Publicity::Private,
        identity_managed: false,
        created_by: None,
        created_at: jiff::Timestamp::UNIX_EPOCH,
        updated_at: jiff::Timestamp::UNIX_EPOCH,
        version: 1,
    }
}

struct Stub(Arc<Listing>);

impl AgentFlows for Stub {
    async fn create(&self, _: &Actor, _: AgentSpec) -> Result<Agent, AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn create_idempotent(
        &self,
        _: &Actor,
        _: AgentSpec,
        _: Option<IdempotencyRequest>,
    ) -> Result<Created, AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn get(&self, _: &Actor, _: AgentId) -> Result<Agent, AgentError> {
        Err(AgentError::NotFound)
    }
    async fn list(&self, _: &Actor) -> Result<Vec<Agent>, AgentError> {
        Ok(Vec::new())
    }
    async fn update(
        &self,
        _: &Actor,
        _: AgentId,
        _: u64,
        _: AgentSpec,
        _: CredentialEdits,
    ) -> Result<u64, AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn delete(&self, _: &Actor, _: AgentId) -> Result<(), AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn make_public(&self, _: &Actor, _: AgentId, _: u64) -> Result<u64, AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn fire_kill_switch(&self, _: &Actor, _: AgentId) -> Result<Option<Fired>, AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn discover(&self, _: &Actor, _: DiscoverRequest) -> Result<Value, AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn grant(&self, _: &Actor, _: AgentId, _: Grantee) -> Result<GrantId, AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn revoke_grant(&self, _: &Actor, _: AgentId, _: GrantId) -> Result<(), AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn grants(&self, _: &Actor, _: AgentId) -> Result<Vec<AgentGrant>, AgentError> {
        Err(AgentError::Unavailable)
    }
    async fn listing(
        &self,
        _: &Arc<Principal>,
        query: ListQuery,
    ) -> Result<Vec<Listed>, AgentError> {
        self.0
            .seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(query);
        if let Some(error) = self
            .0
            .fail
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        {
            return Err(error);
        }
        Ok(vec![Listed {
            agent: agent(),
            score: Some(0.5),
        }])
    }
}

fn app(site: &Site, listing: &Arc<Listing>) -> axum::Router {
    router(AgentsListApi {
        auth: Arc::new(ViaServices(site.rig.services())),
        service: Arc::new(Stub(Arc::clone(listing))),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
    })
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_agent_listing_authenticates_parses_its_query_and_shows_no_secret() {
    bounded(async {
        let site = Site::open("http_agents_list", Setup::default(), 100).await;
        let listing = Arc::new(Listing {
            seen: Mutex::new(Vec::new()),
            fail: Mutex::new(None),
        });
        let app = app(&site, &listing);
        let key = site.key().to_owned();

        let (status, _, _) = send(&app, request("GET", "/v1/agents", None, Body::empty())).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert!(
            listing.seen.lock().unwrap().is_empty(),
            "nothing ran before authentication"
        );

        let (status, headers, body) = send(
            &app,
            request(
                "GET",
                "/v1/agents?health_check=true&query=translate+a+pdf&top_k=7",
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers["cache-control"], "no-store");
        let text = String::from_utf8_lossy(&body).into_owned();
        assert!(!text.contains(CANARY), "{text}");
        let items = json_of(&body);
        assert_eq!(items[0]["agent_name"], "translator");
        assert_eq!(items[0]["search_score"], 0.5);
        assert!(items[0].get("static_headers").is_none() && items[0].get("backend_url").is_none());
        let seen = listing.seen.lock().unwrap().clone();
        assert!(seen[0].health_check);
        let search = seen[0].search.clone().unwrap();
        assert_eq!((search.text.as_str(), search.top_k), ("translate a pdf", 7));

        for bad in [
            "/v1/agents?health_check=maybe",
            "/v1/agents?top_k=0",
            "/v1/agents?top_k=101",
            "/v1/agents?query=",
        ] {
            let (status, _, _) = send(&app, request("GET", bad, Some(&key), Body::empty())).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
        }
        *listing.fail.lock().unwrap() = Some(AgentError::SearchNotConfigured);
        let (status, _, _) = send(
            &app,
            request("GET", "/v1/agents?query=x", Some(&key), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        *listing.fail.lock().unwrap() = Some(AgentError::Unavailable);
        let (status, _, _) = send(
            &app,
            request("GET", "/v1/agents", Some(&key), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        site.close().await;
    })
    .await;
}

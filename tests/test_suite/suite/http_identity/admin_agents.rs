//! `/admin/v1/agents` (plan P9 Task 28): what the HTTP edge shows and passes on.
//!
//! D2 exception: the service behind the routes is a typed stand-in that returns what the test
//! chooses and records what it was asked. The use cases themselves are covered by
//! `app::agents::service`; these cases check this repository's masking, preconditions, request
//! parsing and error mapping.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use http::{Method, StatusCode};
use litellm_api_http::admin::agents;
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_app::agents::{
    AgentError, AgentFlows, Created, CredentialEdit, CredentialEdits, DiscoverRequest, Fired,
    Grantee, IdempotencyRequest, ListQuery, Listed,
};
use litellm_app::auth::Principal;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{
    AgentId, CredentialId, GrantId, McpServerId, ModelGroupId, TeamId, UserId,
};
use litellm_domain::platform::agent::kill_switch::{
    KillMethod, KillOutcome, KillSwitchConfig, outcome,
};
use litellm_domain::platform::agent::record::{
    Agent, AgentMcpTool, AgentSpec, CardVersion, ExecutionMode, ModelGroupRef, Publicity,
};
use litellm_ports::platform::AgentGrant;
use litellm_ports::tenancy::Actor;
use serde_json::{Value, json};
use ulid::Ulid;

use super::{Req, body_json, ctx, edge};
use crate::support::bounded;

const CANARY: &str = "canary-secret-1c9d";

#[derive(Clone)]
struct Fixed(Actor);

impl AdminAuthority for Fixed {
    async fn authenticate(&self, _: &http::request::Parts) -> Result<AdminCaller, AdminError> {
        Ok(AdminCaller {
            actor: self.0.clone(),
            ctx: ctx(),
        })
    }
}

struct Asked {
    version: u64,
    spec: AgentSpec,
    edits: CredentialEdits,
}

struct Stub {
    agent: Agent,
    fired: Mutex<Result<Option<Fired>, AgentError>>,
    forced: Mutex<Option<AgentError>>,
    updates: Mutex<Vec<Asked>>,
    keys: Mutex<Vec<Option<IdempotencyRequest>>>,
    /// The specs the create route handed over, in order.
    created: Mutex<Vec<AgentSpec>>,
    replay: Mutex<bool>,
}

fn agent() -> Agent {
    let spec = AgentSpec {
        owner_org: None,
        name: "agent".to_owned(),
        card: json!({"name": "agent"}),
        card_version: CardVersion::V1_0,
        backend_kind: "a2a".to_owned(),
        backend_url: Some(format!(
            "https://ops:{CANARY}@agent.example.com/x?token={CANARY}#{CANARY}"
        )),
        credential_id: Some(CredentialId::new(Ulid::new())),
        static_headers: BTreeMap::from([("x-token".to_owned(), CANARY.to_owned())]),
        passthrough_headers: Vec::new(),
        kill_switch: Some(KillSwitchConfig {
            url: format!("https://hook.example.com/stop?token={CANARY}#{CANARY}"),
            method: KillMethod::Post,
            headers: BTreeMap::from([("x-hook".to_owned(), CANARY.to_owned())]),
            query_params: BTreeMap::from([("token".to_owned(), CANARY.to_owned())]),
            body: serde_json::from_value(json!({"secret": CANARY})).unwrap(),
            auth: None,
            credential_id: Some(CredentialId::new(Ulid::new())),
            disable_on_fire: false,
        }),
        enabled: true,
        execution_mode: ExecutionMode::Autonomous,
        price: None,
        require_trace_id: false,
        guardrails: Vec::new(),
        limit_policy: None,
        bridge_config: None,
        definition: None,
    };
    Agent {
        id: AgentId::new(Ulid::new()),
        spec,
        visibility: Publicity::Private,
        identity_managed: false,
        created_by: None,
        created_at: jiff::Timestamp::UNIX_EPOCH,
        updated_at: jiff::Timestamp::UNIX_EPOCH,
        version: 3,
    }
}

impl Stub {
    fn new() -> Arc<Stub> {
        Arc::new(Stub {
            agent: agent(),
            fired: Mutex::new(Ok(None)),
            forced: Mutex::new(None),
            updates: Mutex::new(Vec::new()),
            keys: Mutex::new(Vec::new()),
            created: Mutex::new(Vec::new()),
            replay: Mutex::new(false),
        })
    }

    fn forced(&self) -> Result<(), AgentError> {
        match self
            .forced
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

struct Shared(Arc<Stub>);

impl AgentFlows for Shared {
    async fn create(&self, _: &Actor, _: AgentSpec) -> Result<Agent, AgentError> {
        self.0.forced()?;
        Ok(self.0.agent.clone())
    }

    async fn create_idempotent(
        &self,
        _: &Actor,
        spec: AgentSpec,
        idempotency: Option<IdempotencyRequest>,
    ) -> Result<Created, AgentError> {
        self.0.forced()?;
        self.0
            .created
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(spec.clone());
        self.0
            .keys
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(idempotency);
        let replayed = *self.0.replay.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Created {
            agent: Agent {
                spec,
                ..self.0.agent.clone()
            },
            replayed,
        })
    }

    async fn get(&self, _: &Actor, _: AgentId) -> Result<Agent, AgentError> {
        self.0.forced()?;
        Ok(self.0.agent.clone())
    }

    async fn list(&self, _: &Actor) -> Result<Vec<Agent>, AgentError> {
        Ok(vec![self.0.agent.clone()])
    }

    async fn update(
        &self,
        _: &Actor,
        _: AgentId,
        expected_version: u64,
        spec: AgentSpec,
        edits: CredentialEdits,
    ) -> Result<u64, AgentError> {
        self.0.forced()?;
        self.0
            .updates
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Asked {
                version: expected_version,
                spec,
                edits,
            });
        Ok(expected_version + 1)
    }

    async fn delete(&self, _: &Actor, _: AgentId) -> Result<(), AgentError> {
        self.0.forced()
    }

    async fn make_public(&self, _: &Actor, _: AgentId, v: u64) -> Result<u64, AgentError> {
        self.0.forced()?;
        Ok(v + 1)
    }

    async fn fire_kill_switch(&self, _: &Actor, _: AgentId) -> Result<Option<Fired>, AgentError> {
        self.0
            .fired
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    async fn discover(&self, _: &Actor, _: DiscoverRequest) -> Result<Value, AgentError> {
        Ok(json!({"name": "remote"}))
    }

    async fn grant(&self, _: &Actor, _: AgentId, _: Grantee) -> Result<GrantId, AgentError> {
        Ok(GrantId::new(Ulid::new()))
    }

    async fn revoke_grant(&self, _: &Actor, _: AgentId, _: GrantId) -> Result<(), AgentError> {
        self.0.forced()
    }

    async fn grants(&self, _: &Actor, _: AgentId) -> Result<Vec<AgentGrant>, AgentError> {
        Ok(Vec::new())
    }

    async fn listing(&self, _: &Arc<Principal>, _: ListQuery) -> Result<Vec<Listed>, AgentError> {
        Ok(Vec::new())
    }
}

fn app(stub: &Arc<Stub>) -> axum::Router {
    let actor = Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(Ulid::new()),
            },
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: "test".to_owned(),
    };
    agents::router(
        Fixed(actor),
        Arc::new(Shared(Arc::clone(stub))),
        edge(&[], false, None),
    )
}

fn base_body() -> Value {
    json!({
        "name": "agent",
        "card": {"name": "agent"},
        "backend_kind": "a2a",
        "backend_url": "https://agent.example.com/",
        "price": {"cost_per_query": "0"},
    })
}

fn path(stub: &Stub, suffix: &str) -> String {
    format!("/admin/v1/agents/{}{suffix}", stub.agent.id)
}

#[tokio::test]
async fn a_read_never_shows_a_header_value_a_credential_or_a_query_secret() {
    bounded(async {
        let stub = Stub::new();
        let app = app(&stub);
        let reply = Req::get(&path(&stub, "")).send(&app).await;
        assert_eq!(reply.status(), StatusCode::OK);
        let text = body_json(reply).await;
        let rendered = text.to_string();
        assert!(!rendered.contains(CANARY), "{rendered}");
        assert_eq!(text["static_headers"]["x-token"], "********");
        assert_eq!(text["has_credential"], true);
        assert_eq!(text["kill_switch"]["headers"]["x-hook"], "********");
        assert_eq!(text["kill_switch"]["query_params"]["token"], "********");
        assert_eq!(text["kill_switch"]["has_credential"], true);
        assert!(text.get("credential_id").is_none());
        assert_eq!(text["backend_url"], "https://agent.example.com/x");
        assert_eq!(text["kill_switch"]["url"], "https://hook.example.com/stop");
        assert_eq!(text["kill_switch"]["body"]["secret"], "********");
        let listed = body_json(Req::get("/admin/v1/agents").send(&app).await).await;
        assert!(!listed.to_string().contains(CANARY));
    })
    .await;
}

#[tokio::test]
async fn an_update_needs_if_match_and_maps_credential_fields_to_edits() {
    bounded(async {
        let stub = Stub::new();
        let app = app(&stub);
        let uri = path(&stub, "");
        let put = |body: Value, version: Option<&str>| {
            let mut req = Req::new(Method::PUT, &uri).json(&body);
            if let Some(version) = version {
                req = req.header("if-match", version);
            }
            req
        };
        let missing = put(base_body(), None).send(&app).await;
        assert_eq!(missing.status(), StatusCode::PRECONDITION_REQUIRED);

        let kept = put(base_body(), Some("\"3\"")).send(&app).await;
        assert_eq!(kept.status(), StatusCode::OK);

        let mut cleared = base_body();
        cleared["credential_id"] = Value::Null;
        cleared["kill_switch"] = json!({"url": "https://hook.example.com/", "credential_id": null});
        put(cleared, Some("3")).send(&app).await;

        let id = CredentialId::new(Ulid::new());
        let mut set = base_body();
        set["credential_id"] = json!(id);
        set["kill_switch"] = json!({"url": "https://hook.example.com/", "credential_id": id});
        put(set, Some("3")).send(&app).await;

        let mut owned = base_body();
        owned["owner_org_id"] = json!(litellm_domain::ids::OrgId::new(Ulid::new()));
        let refused = put(owned, Some("3")).send(&app).await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);

        let asked = stub.updates.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(asked.len(), 3);
        assert_eq!(asked[0].version, 3);
        assert_eq!(asked[0].edits.backend, CredentialEdit::Keep);
        assert_eq!(asked[0].edits.kill_switch, CredentialEdit::Keep);
        assert_eq!(asked[1].edits.backend, CredentialEdit::Clear);
        assert_eq!(asked[1].edits.kill_switch, CredentialEdit::Clear);
        assert_eq!(asked[2].edits.backend, CredentialEdit::Set(id));
        assert_eq!(asked[2].edits.kill_switch, CredentialEdit::Set(id));
        assert_eq!(asked[2].spec.credential_id, Some(id));
        assert_eq!(asked[2].spec.card_version, CardVersion::V1_0);
    })
    .await;
}

#[tokio::test]
async fn a_create_or_update_without_a_full_price_is_refused_422_naming_price_and_free_states_zero()
{
    bounded(async {
        let stub = Stub::new();
        let app = app(&stub);
        let uri = path(&stub, "");
        let unpriced = [
            None,
            Some(json!({})),
            Some(json!({"input_cost_per_token": "0.001"})),
            Some(json!({"output_cost_per_token": "0.001"})),
        ];
        for price in unpriced {
            let mut body = base_body();
            match &price {
                Some(price) => body["price"] = price.clone(),
                None => {
                    body.as_object_mut().unwrap().remove("price");
                }
            }
            let created = Req::post("/admin/v1/agents").json(&body).send(&app).await;
            assert_eq!(
                created.status(),
                StatusCode::UNPROCESSABLE_ENTITY,
                "{price:?}"
            );
            let error = body_json(created).await;
            assert_eq!(error["error"]["code"], "validation_failed", "{price:?}");
            assert_eq!(
                error["error"]["details"]["fields"][0]["path"], "price",
                "{price:?}"
            );
            let updated = Req::new(Method::PUT, &uri)
                .json(&body)
                .header("if-match", "3")
                .send(&app)
                .await;
            assert_eq!(
                updated.status(),
                StatusCode::UNPROCESSABLE_ENTITY,
                "{price:?}"
            );
        }
        assert!(
            stub.created
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty(),
            "nothing unpriced reaches the service"
        );
        assert!(
            stub.updates
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty()
        );

        let mut tokens = base_body();
        tokens["price"] = json!({"input_cost_per_token": "0", "output_cost_per_token": "0.001"});
        for body in [base_body(), tokens] {
            let created = Req::post("/admin/v1/agents").json(&body).send(&app).await;
            assert_eq!(created.status(), StatusCode::CREATED, "{body}");
        }
    })
    .await;
}

#[tokio::test]
async fn the_kill_switch_answers_with_the_webhook_outcome_status() {
    bounded(async {
        let stub = Stub::new();
        let app = app(&stub);
        let uri = path(&stub, "/kill-switch");
        let fired = |status: Option<u16>| Fired {
            outcome: outcome(true, status),
            status,
            response_body: status.map(|_| "body".to_owned()),
            error: status.is_none().then_some("unreachable"),
            url: "https://hook.example.com/stop".to_owned(),
            method: "POST",
        };
        for (answer, expected) in [
            (Some(204), StatusCode::OK),
            (Some(500), StatusCode::BAD_GATEWAY),
            (None, StatusCode::BAD_GATEWAY),
        ] {
            *stub.fired.lock().unwrap_or_else(PoisonError::into_inner) = Ok(Some(fired(answer)));
            let reply = Req::post(&uri).send(&app).await;
            assert_eq!(reply.status(), expected);
            let body = body_json(reply).await;
            assert_eq!(body["status_code"], json!(answer));
        }
        assert_eq!(KillOutcome::Unconfigured400.status(), 400);
        *stub.fired.lock().unwrap_or_else(PoisonError::into_inner) = Ok(None);
        let none = Req::post(&uri).send(&app).await;
        assert_eq!(none.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            body_json(none).await["error"]["code"],
            "kill_switch_not_configured"
        );
    })
    .await;
}

#[tokio::test]
async fn service_errors_map_to_stable_statuses_and_codes() {
    bounded(async {
        let stub = Stub::new();
        let app = app(&stub);
        let cases = [
            (AgentError::NotFound, StatusCode::NOT_FOUND, "not_found"),
            (AgentError::Forbidden, StatusCode::FORBIDDEN, "forbidden"),
            (AgentError::Duplicate, StatusCode::CONFLICT, "duplicate"),
            (
                AgentError::VersionConflict,
                StatusCode::CONFLICT,
                "version_conflict",
            ),
            (AgentError::NotGlobal, StatusCode::CONFLICT, "not_global"),
            (
                AgentError::CredentialUnavailable,
                StatusCode::UNPROCESSABLE_ENTITY,
                "credential_unavailable",
            ),
            (
                AgentError::PrivateNetworkNeedsPlatformAdmin,
                StatusCode::FORBIDDEN,
                "private_network_requires_platform_admin",
            ),
            (
                AgentError::Unavailable,
                StatusCode::SERVICE_UNAVAILABLE,
                "unavailable",
            ),
        ];
        for (error, status, code) in cases {
            *stub.forced.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
            let reply = Req::post("/admin/v1/agents")
                .json(&base_body())
                .send(&app)
                .await;
            assert_eq!(reply.status(), status, "{code}");
            assert_eq!(body_json(reply).await["error"]["code"], code);
        }
        *stub.forced.lock().unwrap_or_else(PoisonError::into_inner) = None;
        let created = Req::post("/admin/v1/agents")
            .json(&base_body())
            .send(&app)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let unknown = Req::post("/admin/v1/agents")
            .json(&json!({"name": "x", "card": {}, "backend_kind": "a2a", "surprise": 1}))
            .send(&app)
            .await;
        assert_eq!(unknown.status(), StatusCode::BAD_REQUEST);
        let bad_id = Req::get("/admin/v1/agents/not-an-id").send(&app).await;
        assert_eq!(bad_id.status(), StatusCode::NOT_FOUND);
    })
    .await;
}

#[tokio::test]
async fn create_passes_the_idempotency_key_and_a_digest_that_ignores_secret_values() {
    bounded(async {
        let stub = Stub::new();
        let app = app(&stub);
        let post = |body: Value, key: Option<&str>| {
            let mut req = Req::post("/admin/v1/agents").json(&body);
            if let Some(key) = key {
                req = req.header("idempotency-key", key);
            }
            req
        };
        let with_secrets = |token: &str| {
            let mut body = base_body();
            body["static_headers"] = json!({"x-token": token});
            body["kill_switch"] = json!({
                "url": "https://hook.example.com/",
                "headers": {"x-hook": token},
                "query_params": {"t": token},
                "body": {"b": token},
            });
            body
        };
        assert_eq!(
            post(with_secrets("one"), None).send(&app).await.status(),
            StatusCode::CREATED
        );
        post(with_secrets("one"), Some("k-1")).send(&app).await;
        post(with_secrets("two"), Some("k-1")).send(&app).await;
        let mut renamed = with_secrets("one");
        renamed["name"] = json!("other-name");
        post(renamed, Some("k-1")).send(&app).await;

        {
            let keys = stub.keys.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(keys.len(), 4);
            assert!(keys[0].is_none());
            let (first, second, third) = (
                keys[1].clone().unwrap(),
                keys[2].clone().unwrap(),
                keys[3].clone().unwrap(),
            );
            assert_eq!(first.key, "k-1");
            assert_eq!(
                first.request_sha256, second.request_sha256,
                "a secret value does not enter the digest"
            );
            assert_ne!(first.request_sha256, third.request_sha256);
        }

        *stub.replay.lock().unwrap_or_else(PoisonError::into_inner) = true;
        let replay = post(base_body(), Some("k-1")).send(&app).await;
        assert_eq!(
            replay.status(),
            StatusCode::OK,
            "a replay is not a new resource"
        );
        *stub.forced.lock().unwrap_or_else(PoisonError::into_inner) =
            Some(AgentError::IdempotencyMismatch);
        let mismatch = post(base_body(), Some("k-1")).send(&app).await;
        assert_eq!(mismatch.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            body_json(mismatch).await["error"]["code"],
            "idempotency_mismatch"
        );
    })
    .await;
}

#[tokio::test]
async fn make_public_needs_if_match_delete_answers_no_content_and_refusals_keep_their_codes() {
    bounded(async {
        let stub = Stub::new();
        let app = app(&stub);

        let uri = path(&stub, "/make-public");
        let missing = Req::post(&uri).send(&app).await;
        assert_eq!(missing.status(), StatusCode::PRECONDITION_REQUIRED);
        let published = Req::post(&uri).header("if-match", "\"3\"").send(&app).await;
        assert_eq!(published.status(), StatusCode::OK);
        *stub.forced.lock().unwrap_or_else(PoisonError::into_inner) = Some(AgentError::NotGlobal);
        let refused = Req::post(&uri).header("if-match", "\"3\"").send(&app).await;
        assert_eq!(refused.status(), StatusCode::CONFLICT);
        assert_eq!(body_json(refused).await["error"]["code"], "not_global");

        let one = path(&stub, "");
        *stub.forced.lock().unwrap_or_else(PoisonError::into_inner) = Some(AgentError::Forbidden);
        let forbidden = Req::new(Method::DELETE, &one).send(&app).await;
        assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
        *stub.forced.lock().unwrap_or_else(PoisonError::into_inner) = None;
        let removed = Req::new(Method::DELETE, &one).send(&app).await;
        assert_eq!(removed.status(), StatusCode::NO_CONTENT);
        let bad = Req::new(Method::DELETE, "/admin/v1/agents/not-an-id")
            .send(&app)
            .await;
        assert_eq!(bad.status(), StatusCode::NOT_FOUND);

        let discovered = Req::post("/admin/v1/agents/discover")
            .json(&json!({"url": "https://agent.example.com/"}))
            .send(&app)
            .await;
        assert_eq!(discovered.status(), StatusCode::OK);
        // The reply is `{url, agent_card}` (the published admin document).
        assert_eq!(body_json(discovered).await["agent_card"]["name"], "remote");
        let unknown = Req::post("/admin/v1/agents/discover")
            .json(&json!({"url": "https://agent.example.com/", "surprise": 1}))
            .send(&app)
            .await;
        assert_eq!(unknown.status(), StatusCode::BAD_REQUEST);
    })
    .await;
}

/// A create body of a stored agent definition (§8.23.7.1) with `definition` as sent.
fn definition_body(definition: Value) -> Value {
    json!({
        "name": "helper",
        "card": {"name": "helper"},
        "backend_kind": "model_group",
        "definition": definition,
    })
}

#[tokio::test]
async fn a_definition_body_is_parsed_shown_and_refused_with_stable_codes() {
    bounded(async {
        let stub = Stub::new();
        let app = app(&stub);
        let post = |body: Value| Req::post("/admin/v1/agents").json(&body);
        let group = ModelGroupId::new(Ulid::new());
        let server = McpServerId::new(Ulid::new());
        let team = TeamId::new(Ulid::new());
        let user = UserId::new(Ulid::new());

        let pinned = definition_body(json!({
            "model_group_id": group,
            "system_prompt": "be brief",
            "mcp_tools": [{"server_id": server, "allowed_tools": ["search"], "auto_execute": true}],
            "owner_team_id": team,
            "owner_user_id": user,
        }));
        let reply = post(pinned).send(&app).await;
        assert_eq!(reply.status(), StatusCode::CREATED);
        let shown = body_json(reply).await;
        assert_eq!(shown["backend_kind"], "model_group");
        let view = &shown["definition"];
        assert_eq!(view["model_group_id"], json!(group.to_string()), "{shown}");
        assert_eq!(view["system_prompt"], "be brief");
        assert_eq!(view["mcp_tools"][0]["server_id"], json!(server.to_string()));
        assert_eq!(view["mcp_tools"][0]["allowed_tools"], json!(["search"]));
        assert_eq!(view["mcp_tools"][0]["auto_execute"], json!(true));
        assert_eq!(view["owner_team_id"], json!(team.to_string()));
        assert_eq!(view["owner_user_id"], json!(user.to_string()));

        let named = definition_body(json!({"model_group": "gpt-4o"}));
        let reply = post(named.clone()).send(&app).await;
        assert_eq!(reply.status(), StatusCode::CREATED);
        let shown = body_json(reply).await;
        assert!(
            shown["definition"]["model_group_id"].is_null(),
            "a group given by name has no pinned id until the service pins it: {shown}"
        );
        assert_eq!(shown["definition"]["mcp_tools"], json!([]));
        {
            let asked = stub.created.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(asked.len(), 2);
            assert_eq!(asked[0].backend_kind, "model_group");
            let first = asked[0].definition.as_ref().unwrap();
            assert_eq!(first.model_group, ModelGroupRef::Pinned(group));
            assert_eq!(first.system_prompt.as_deref(), Some("be brief"));
            assert_eq!(
                first.mcp_tools,
                vec![AgentMcpTool {
                    server_id: server,
                    allowed_tools: Some(vec!["search".to_owned()]),
                    auto_execute: true,
                }]
            );
            assert_eq!(
                (first.owner_team, first.owner_user),
                (Some(team), Some(user))
            );
            let second = asked[1].definition.as_ref().unwrap();
            assert_eq!(
                second.model_group,
                ModelGroupRef::Named("gpt-4o".to_owned())
            );
            assert_eq!((second.owner_team, second.owner_user), (None, None));
        }

        for (case, definition) in [
            (
                "both group fields",
                json!({"model_group": "gpt-4o", "model_group_id": group}),
            ),
            ("no group", json!({"system_prompt": "be brief"})),
            (
                "an unknown definition field",
                json!({"model_group": "gpt-4o", "tools": [{"type": "function"}]}),
            ),
            (
                "an unknown tool field",
                json!({"model_group": "gpt-4o",
                       "mcp_tools": [{"server_id": server, "require_approval": "never"}]}),
            ),
        ] {
            let reply = post(definition_body(definition)).send(&app).await;
            assert_eq!(reply.status(), StatusCode::BAD_REQUEST, "{case}");
        }
        assert_eq!(
            stub.created
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len(),
            2,
            "nothing the edge refused reached the service"
        );

        for (error, status, code) in [
            (
                AgentError::DanglingReference,
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_reference",
            ),
            (AgentError::Forbidden, StatusCode::FORBIDDEN, "forbidden"),
        ] {
            *stub.forced.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
            let reply = post(named.clone()).send(&app).await;
            assert_eq!(reply.status(), status, "{code}");
            assert_eq!(body_json(reply).await["error"]["code"], code);
        }
    })
    .await;
}

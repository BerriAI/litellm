//! `GET /admin/v1/claude-code-plugins/{id}`: the read of one registered plugin. Depends on
//! `feature/memory-skills` (the `claude_code_plugins` router and `PluginAdminFlows`); the module is
//! registered in `mod.rs` and compiles once that branch is merged. The decisions of the use case
//! are tested in `app::platform`; here the question is the id parsing, the error mapping and what
//! a reply shows.

use std::sync::Arc;

use http::StatusCode;
use litellm_api_http::admin::claude_code_plugins;
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_app::platform::claude_code_marketplace::{
    NewPlugin, PluginAdminFlows, PluginError, PluginSubmission,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ClaudeCodePluginId, UserId};
use litellm_ports::platform::ClaudeCodePlugin;
use litellm_ports::tenancy::Actor;
use serde_json::json;
use ulid::Ulid;

use super::{Base, Req, body_json, ctx, edge};

fn id(n: u128) -> Ulid {
    Ulid::from_parts(1_793_491_200_000, n)
}

fn now() -> jiff::Timestamp {
    jiff::Timestamp::from_second(1_793_491_200).unwrap_or(jiff::Timestamp::UNIX_EPOCH)
}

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

fn authority() -> Fixed {
    Fixed(Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(id(100)),
            },
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: "test".to_owned(),
    })
}

const KNOWN: u128 = 1;
const FORBIDDEN: u128 = 2;

fn plugin() -> ClaudeCodePlugin {
    ClaudeCodePlugin {
        id: ClaudeCodePluginId::new(id(KNOWN)),
        owner_org: None,
        name: "reader".to_owned(),
        plugin_version: Some("1.2.0".to_owned()),
        description: Some("reads".to_owned()),
        manifest: json!({"source": {"source": "github", "repo": "o/r"}}),
        enabled: false,
        created_at: now(),
        updated_at: now(),
        version: 4,
    }
}

/// The marketplace plugin routes over the real use case and repository of `base`.
pub(super) fn routes<Au: AdminAuthority>(
    base: &Base,
    auth: Au,
    edge: litellm_api_http::session::PublicEdge,
) -> axum::Router {
    let admin = litellm_app::platform::claude_code_marketplace::PluginAdmin::new(
        litellm_infra_postgres::claude_code_plugins::PgClaudeCodePluginRepo::new(&base.pools),
        litellm_app::UlidGen,
    );
    claude_code_plugins::router(auth, Arc::new(admin), edge)
}

/// Answers only the read: one known id, one the caller may not see, everything else unknown.
struct Reads;

impl PluginAdminFlows for Reads {
    async fn list(&self, _: &Actor) -> Result<Vec<ClaudeCodePlugin>, PluginError> {
        Err(PluginError::Unavailable)
    }

    async fn get(
        &self,
        _: &Actor,
        row: ClaudeCodePluginId,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        if row == ClaudeCodePluginId::new(id(KNOWN)) {
            Ok(plugin())
        } else if row == ClaudeCodePluginId::new(id(FORBIDDEN)) {
            Err(PluginError::Forbidden)
        } else {
            Err(PluginError::NotFound)
        }
    }

    async fn create(&self, _: &Actor, _: NewPlugin) -> Result<ClaudeCodePlugin, PluginError> {
        Err(PluginError::Unavailable)
    }

    async fn replace(
        &self,
        _: &Actor,
        _: ClaudeCodePluginId,
        _: u64,
        _: PluginSubmission,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        Err(PluginError::Unavailable)
    }

    async fn set_enabled(
        &self,
        _: &Actor,
        _: ClaudeCodePluginId,
        _: u64,
        _: bool,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        Err(PluginError::Unavailable)
    }

    async fn delete(&self, _: &Actor, _: ClaudeCodePluginId) -> Result<(), PluginError> {
        Err(PluginError::Unavailable)
    }
}

#[tokio::test]
async fn reading_a_plugin_returns_its_fields_and_maps_unknown_forbidden_and_malformed_ids() {
    let router = claude_code_plugins::router(authority(), Arc::new(Reads), edge(&[], false, None));
    let path = |n: u128| {
        format!(
            "/admin/v1/claude-code-plugins/{}",
            ClaudeCodePluginId::new(id(n))
        )
    };

    let found = Req::get(&path(KNOWN)).send(&router).await;
    assert_eq!(found.status(), StatusCode::OK);
    let body = body_json(found).await;
    assert_eq!(body["name"], "reader");
    assert_eq!(body["plugin_version"], "1.2.0");
    assert_eq!(body["enabled"], false);
    assert_eq!(body["version"], 4);

    assert_eq!(
        Req::get(&path(3)).send(&router).await.status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        Req::get(&path(FORBIDDEN)).send(&router).await.status(),
        StatusCode::FORBIDDEN
    );
    // An id taken from a path that does not parse names nothing, so it is not found (`path_id`).
    assert_eq!(
        Req::get("/admin/v1/claude-code-plugins/not-an-id")
            .send(&router)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
}

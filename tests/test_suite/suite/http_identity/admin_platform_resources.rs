//! `/admin/v1/memories`, `/admin/v1/skills` and `/admin/v1/claude-code-plugins`: the HTTP edge
//! over typed stand-ins for the use cases (D2 exception: the decisions of the use cases are tested
//! in `app::platform`; here the question is request parsing, preconditions, error mapping and what
//! a reply shows). The authority is a fixed actor.

use std::sync::Arc;

use http::{Method, StatusCode};
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::{claude_code_plugins, memories, skills};
use litellm_app::platform::claude_code_marketplace::{
    NewPlugin, PluginAdminFlows, PluginError, PluginSubmission,
};
use litellm_app::platform::memory::{
    AdminMemory, AdminMemoryEdit, MemoryAdminError, MemoryAdminFlows,
};
use litellm_app::platform::skills::{SkillAdminError, SkillAdminFlows};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ClaudeCodePluginId, MemoryId, OrgId, SkillId, UserId};
use litellm_domain::platform::marketplace::ManifestIssue;
use litellm_ports::platform::{ClaudeCodePlugin, MemoryAdminFilter, Skill, SkillArchive};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use super::{Req, body_json, ctx, edge};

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

// ----- memories -----

fn memory(value: Option<&str>) -> AdminMemory {
    AdminMemory {
        id: MemoryId::new(id(1)),
        org: OrgId::new(id(7)),
        key: "k".to_owned(),
        value: value.map(SecretValue::new),
        metadata: json!({"a": 1}),
        user: None,
        team: None,
        created_by: None,
        created_at: now(),
        updated_at: now(),
        version: 1,
    }
}

struct FakeMemories;

impl MemoryAdminFlows for FakeMemories {
    async fn list(
        &self,
        _: &Actor,
        _: MemoryAdminFilter,
        _: Option<MemoryId>,
        _: u64,
    ) -> Result<Vec<AdminMemory>, MemoryAdminError> {
        Ok(vec![memory(None)])
    }

    async fn get(&self, _: &Actor, row: MemoryId) -> Result<AdminMemory, MemoryAdminError> {
        if row == MemoryId::new(id(1)) {
            Ok(memory(Some("the-value")))
        } else {
            Err(MemoryAdminError::NotFound)
        }
    }

    async fn update(
        &self,
        _: &Actor,
        _: MemoryId,
        version: u64,
        _: AdminMemoryEdit,
    ) -> Result<AdminMemory, MemoryAdminError> {
        match version {
            9 => Err(MemoryAdminError::VersionConflict),
            8 => Err(MemoryAdminError::TooLarge),
            _ => Ok(memory(Some("changed"))),
        }
    }

    async fn delete(&self, _: &Actor, row: MemoryId) -> Result<(), MemoryAdminError> {
        if row == MemoryId::new(id(1)) {
            Ok(())
        } else {
            Err(MemoryAdminError::NotFound)
        }
    }
}

fn memory_router() -> axum::Router {
    memories::router(authority(), Arc::new(FakeMemories), edge(&[], false, None))
}

#[tokio::test]
async fn a_memory_listing_shows_no_value_and_a_read_shows_it() {
    let router = memory_router();
    let listed = body_json(Req::get("/admin/v1/memories").send(&router).await).await;
    assert_eq!(listed["items"][0]["key"], "k");
    assert_eq!(listed["items"][0]["value"], Value::Null);
    assert!(!listed.to_string().contains("the-value"));
    let shown = Req::get(&format!("/admin/v1/memories/{}", MemoryId::new(id(1))))
        .send(&router)
        .await;
    assert_eq!(shown.status(), StatusCode::OK);
    assert_eq!(body_json(shown).await["value"], "the-value");
    let missing = Req::get("/admin/v1/memories/not-an-id").send(&router).await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_memory_edit_needs_if_match_and_maps_the_refusals() {
    let router = memory_router();
    let uri = format!("/admin/v1/memories/{}", MemoryId::new(id(1)));
    let put = |version: Option<&str>, body: Value| {
        let mut request = Req::new(Method::PUT, &uri);
        if let Some(version) = version {
            request = request.header("if-match", version);
        }
        request.json(&body).send(&router)
    };
    let body = json!({"value": "v"});
    assert_eq!(
        put(None, body.clone()).await.status(),
        StatusCode::PRECONDITION_REQUIRED
    );
    let conflict = put(Some("9"), body.clone()).await;
    assert_eq!(conflict.status(), StatusCode::CONFLICT);
    assert_eq!(
        body_json(conflict).await["error"]["code"],
        "version_conflict"
    );
    let large = put(Some("8"), body.clone()).await;
    assert_eq!(large.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        put(Some("1"), json!({"value": "v", "org_id": "x"}))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    let done = put(Some("1"), body).await;
    assert_eq!(done.status(), StatusCode::OK);
    assert_eq!(body_json(done).await["value"], "changed");
}

#[tokio::test]
async fn a_memory_delete_answers_no_content_or_not_found() {
    let router = memory_router();
    let gone = Req::new(
        Method::DELETE,
        &format!("/admin/v1/memories/{}", MemoryId::new(id(1))),
    )
    .send(&router)
    .await;
    assert_eq!(gone.status(), StatusCode::NO_CONTENT);
    let other = Req::new(
        Method::DELETE,
        &format!("/admin/v1/memories/{}", MemoryId::new(id(2))),
    )
    .send(&router)
    .await;
    assert_eq!(other.status(), StatusCode::NOT_FOUND);
}

// ----- skills -----

fn skill() -> Skill {
    Skill {
        id: SkillId::new(id(1)),
        owner_org: Some(OrgId::new(id(7))),
        name: "s".to_owned(),
        team: None,
        owner_principal: None,
        display_title: None,
        description: None,
        instructions: Some("instructions-canary".to_owned()),
        public: false,
        archive: Some(SkillArchive {
            blob: litellm_domain::ids::BlobId::new(id(5)),
            sha256: "0".repeat(64),
            size: 3,
        }),
        embedding: None,
        embedding_model: None,
        created_at: now(),
        version: 1,
    }
}

struct FakeSkills;

impl SkillAdminFlows for FakeSkills {
    async fn list(&self, _: &Actor) -> Result<Vec<Skill>, SkillAdminError> {
        Ok(vec![skill()])
    }

    async fn get(&self, _: &Actor, row: SkillId) -> Result<Skill, SkillAdminError> {
        if row == SkillId::new(id(1)) {
            Ok(skill())
        } else {
            Err(SkillAdminError::NotFound)
        }
    }

    async fn delete(&self, _: &Actor, row: SkillId) -> Result<(), SkillAdminError> {
        if row == SkillId::new(id(1)) {
            Ok(())
        } else {
            Err(SkillAdminError::Forbidden)
        }
    }

    async fn set_public(
        &self,
        _: &Actor,
        _: SkillId,
        public: bool,
    ) -> Result<Skill, SkillAdminError> {
        Ok(Skill { public, ..skill() })
    }
}

fn skill_router() -> axum::Router {
    skills::router(authority(), Arc::new(FakeSkills), edge(&[], false, None))
}

#[tokio::test]
async fn a_skill_reply_never_carries_the_instructions_or_the_archive_content() {
    let router = skill_router();
    let listed = body_json(Req::get("/admin/v1/skills").send(&router).await).await;
    assert_eq!(listed["items"][0]["name"], "s");
    assert_eq!(listed["items"][0]["archive_size"], 3);
    assert!(!listed.to_string().contains("instructions-canary"));
    let one = Req::get(&format!("/admin/v1/skills/{}", SkillId::new(id(1))))
        .send(&router)
        .await;
    assert!(
        !body_json(one)
            .await
            .to_string()
            .contains("instructions-canary")
    );
}

#[tokio::test]
async fn a_skill_visibility_is_public_or_private_and_nothing_else() {
    let router = skill_router();
    let uri = format!("/admin/v1/skills/{}/visibility", SkillId::new(id(1)));
    let put = |body: Value| Req::new(Method::PUT, &uri).json(&body).send(&router);
    assert_eq!(
        put(json!({"visibility": "secret"})).await.status(),
        StatusCode::BAD_REQUEST
    );
    let published = put(json!({"visibility": "public"})).await;
    assert_eq!(published.status(), StatusCode::OK);
    assert_eq!(body_json(published).await["visibility"], "public");
    let gone = Req::new(
        Method::DELETE,
        &format!("/admin/v1/skills/{}", SkillId::new(id(2))),
    )
    .send(&router)
    .await;
    assert_eq!(gone.status(), StatusCode::FORBIDDEN);
}

// ----- claude-code plugins -----

fn plugin(name: &str, enabled: bool) -> ClaudeCodePlugin {
    ClaudeCodePlugin {
        id: ClaudeCodePluginId::new(id(1)),
        owner_org: None,
        name: name.to_owned(),
        plugin_version: Some("1.0.0".to_owned()),
        description: None,
        manifest: json!({"source": {"source": "github", "repo": "o/r"}}),
        enabled,
        created_at: now(),
        updated_at: now(),
        version: 1,
    }
}

struct FakePlugins;

impl PluginAdminFlows for FakePlugins {
    async fn list(&self, _: &Actor) -> Result<Vec<ClaudeCodePlugin>, PluginError> {
        Ok(vec![plugin("p", true)])
    }

    async fn get(&self, _: &Actor, _: ClaudeCodePluginId) -> Result<ClaudeCodePlugin, PluginError> {
        Ok(plugin("p", true))
    }

    async fn create(&self, _: &Actor, new: NewPlugin) -> Result<ClaudeCodePlugin, PluginError> {
        match new.name.as_str() {
            "dup" => Err(PluginError::Duplicate),
            "bad" => Err(PluginError::Invalid(ManifestIssue::Name)),
            name => Ok(plugin(name, new.plugin.enabled)),
        }
    }

    async fn replace(
        &self,
        _: &Actor,
        _: ClaudeCodePluginId,
        version: u64,
        _: PluginSubmission,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        if version == 9 {
            Err(PluginError::VersionConflict)
        } else {
            Ok(plugin("p", true))
        }
    }

    async fn set_enabled(
        &self,
        _: &Actor,
        _: ClaudeCodePluginId,
        _: u64,
        enabled: bool,
    ) -> Result<ClaudeCodePlugin, PluginError> {
        Ok(plugin("p", enabled))
    }

    async fn delete(&self, _: &Actor, _: ClaudeCodePluginId) -> Result<(), PluginError> {
        Err(PluginError::NotFound)
    }
}

fn plugin_router() -> axum::Router {
    claude_code_plugins::router(authority(), Arc::new(FakePlugins), edge(&[], false, None))
}

#[tokio::test]
async fn plugin_registration_maps_duplicates_and_invalid_manifests() {
    let router = plugin_router();
    let create = |name: &str| {
        Req::post("/admin/v1/claude-code-plugins")
            .json(
                &json!({"name": name, "manifest": {"source": {"source": "github", "repo": "o/r"}}}),
            )
            .send(&router)
    };
    let made = create("fine").await;
    assert_eq!(made.status(), StatusCode::CREATED);
    assert_eq!(body_json(made).await["name"], "fine");
    assert_eq!(create("dup").await.status(), StatusCode::CONFLICT);
    assert_eq!(create("bad").await.status(), StatusCode::BAD_REQUEST);
    let unknown = Req::post("/admin/v1/claude-code-plugins")
        .json(&json!({"name": "x", "manifest": {}, "extra": 1}))
        .send(&router)
        .await;
    assert_eq!(unknown.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn enabling_disabling_and_replacing_need_if_match() {
    let router = plugin_router();
    let base = format!(
        "/admin/v1/claude-code-plugins/{}",
        ClaudeCodePluginId::new(id(1))
    );
    for action in ["enable", "disable"] {
        let bare = Req::post(&format!("{base}/{action}")).send(&router).await;
        assert_eq!(bare.status(), StatusCode::PRECONDITION_REQUIRED);
    }
    let on = Req::post(&format!("{base}/enable"))
        .header("if-match", "1")
        .send(&router)
        .await;
    assert_eq!(body_json(on).await["enabled"], true);
    let off = Req::post(&format!("{base}/disable"))
        .header("if-match", "1")
        .send(&router)
        .await;
    assert_eq!(body_json(off).await["enabled"], false);
    let stale = Req::new(Method::PUT, &base)
        .header("if-match", "9")
        .json(&json!({"manifest": {"source": {"source": "github", "repo": "o/r"}}}))
        .send(&router)
        .await;
    assert_eq!(stale.status(), StatusCode::CONFLICT);
    let gone = Req::new(Method::DELETE, &base).send(&router).await;
    assert_eq!(gone.status(), StatusCode::NOT_FOUND);
}

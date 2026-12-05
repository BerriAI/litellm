//! `/admin/v1/policies`, `/admin/v1/policy-attachments`, the previews and the direct attachments
//! (plan P9 Task 13): the HTTP edge over the real services on real PostgreSQL, the real snapshot
//! and the real license machinery. The authority is a fixed actor; what is checked is request
//! parsing, preconditions, error mapping and what a reply shows.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::{Method, StatusCode};
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::policies;
use litellm_app::UlidGen;
use litellm_app::policy::admin::{PolicyAdmin, PolicyBindings};
use litellm_app::policy::preview::{DryRun, DryRunFailed, PipelineDryRun, PolicyPreview};
use litellm_app::policy::{DraftCache, PolicyResolver};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{GuardrailId, OrgId, UserId};
use litellm_domain::platform::policy::block::{PipelineStepResult, StepResult};
use litellm_domain::platform::policy::condition::NoCel;
use litellm_domain::platform::policy::pipeline::Pipeline;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_ports::tenancy::Actor;
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
use serde_json::{Value, json};
use std::time::Duration;
use ulid::Ulid;

use super::{Req, body_json, ctx, edge};
use crate::support::bounded;
use crate::support::guardrail_world::GuardrailWorld;

const DRIVER: &str = "block_code_execution";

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

struct Echo;

impl PipelineDryRun for Echo {
    fn run<'a>(
        &'a self,
        _org: OrgId,
        pipeline: &'a Pipeline,
        _text: &'a str,
    ) -> BoxFuture<'a, Result<DryRun, DryRunFailed>> {
        Box::pin(std::future::ready(Ok(DryRun {
            terminal: "allow",
            message: None,
            steps: pipeline
                .steps
                .iter()
                .map(|step| PipelineStepResult {
                    step: step.guardrail.clone(),
                    result: StepResult::Allow,
                })
                .collect(),
        })))
    }
}

fn actor(grant: RoleGrant) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![grant],
        },
        audit_id: user.to_string(),
    }
}

fn org_admin(org: OrgId) -> Actor {
    actor(RoleGrant {
        role: Role::OrgAdmin,
        scope: RoleScope::Org(org),
    })
}

fn root_user(w: &GuardrailWorld) -> UserId {
    match w.root.subject.caller {
        Caller::Session { user } => user,
        Caller::Key { .. } | Caller::External { .. } | Caller::MasterKey => {
            panic!("the root actor is a session")
        }
    }
}

/// The policy, attachment, preview and direct attachment routes over the services of `base`
/// (the admin sample rig). The dry run of a pipeline is the stand-in of this file, which runs no
/// guardrail; the license decisions are those of `base`'s licenses.
pub(super) fn rig_routes<Au: AdminAuthority>(
    base: &super::Base,
    snapshot: litellm_app::config::SnapshotHandle,
    auth: Au,
    edge: litellm_api_http::session::PublicEdge,
) -> axum::Router {
    let gate = || {
        litellm_app::license::Gate::new(
            base.license.clone(),
            litellm_infra_postgres::license::PgLicenseRepo::new(&base.pools, Arc::new(UlidGen)),
            UlidGen,
            Arc::new(litellm_app::license::GateCounters::default()),
        )
    };
    let admin = Arc::new(PolicyAdmin::new(PgPolicyRepo::new(&base.pools), UlidGen));
    let bindings = Arc::new(PolicyBindings::new(
        PgPolicyRepo::new(&base.pools),
        gate(),
        UlidGen,
    ));
    let preview = Arc::new(PolicyPreview::new(
        snapshot,
        PolicyResolver::new(
            PgPolicyRepo::new(&base.pools),
            Arc::new(NoCel),
            Arc::new(gate()),
            DraftCache {
                capacity: 16,
                ttl: Duration::from_secs(30),
            },
        ),
        Echo,
    ));
    policies::router(auth.clone(), admin, edge.clone())
        .merge(policies::bindings_router(
            auth.clone(),
            bindings,
            edge.clone(),
        ))
        .merge(policies::preview_router(auth, preview, edge))
}

struct Routes {
    admin: axum::Router,
    other: axum::Router,
    platform: axum::Router,
}

fn routes_for(w: &GuardrailWorld, actor: Actor) -> axum::Router {
    let auth = Fixed(actor);
    let admin = Arc::new(PolicyAdmin::new(PgPolicyRepo::new(&w.pools), UlidGen));
    let bindings = Arc::new(PolicyBindings::new(
        PgPolicyRepo::new(&w.pools),
        w.kit.gate(),
        UlidGen,
    ));
    let preview = Arc::new(PolicyPreview::new(
        w.handle.clone(),
        PolicyResolver::new(
            PgPolicyRepo::new(&w.pools),
            Arc::new(NoCel),
            w.kit.runtime_gate(),
            DraftCache {
                capacity: 16,
                ttl: Duration::from_secs(30),
            },
        ),
        Echo,
    ));
    policies::router(auth.clone(), admin, edge(&[], false, None))
        .merge(policies::bindings_router(
            auth.clone(),
            bindings,
            edge(&[], false, None),
        ))
        .merge(policies::preview_router(
            auth,
            preview,
            edge(&[], false, None),
        ))
}

fn routes(w: &GuardrailWorld) -> Routes {
    Routes {
        admin: routes_for(w, org_admin(w.a.org)),
        other: routes_for(w, org_admin(w.b.org)),
        platform: routes_for(w, w.root.clone()),
    }
}

async fn guard(w: &GuardrailWorld, name: &str, owner: Option<OrgId>) -> GuardrailId {
    GuardrailFixture::instance(&w.pool, &InstanceSpec::new(name, DRIVER, owner))
        .await
        .unwrap()
}

async fn code_of(reply: axum::response::Response) -> String {
    body_json(reply).await["error"]["code"]
        .as_str()
        .unwrap()
        .to_owned()
}

fn policy_body(w: &GuardrailWorld, name: &str, add: &[&str]) -> Value {
    json!({
        "owner_org_id": w.a.org,
        "name": name,
        "guardrails_add": add,
    })
}

async fn create(router: &axum::Router, body: &Value) -> Value {
    let reply = Req::post("/admin/v1/policies")
        .json(body)
        .send(router)
        .await;
    assert_eq!(reply.status(), StatusCode::CREATED);
    body_json(reply).await
}

async fn move_to(router: &axum::Router, created: &Value, to: &[&str]) -> Value {
    let id = created["policy"]["id"].as_str().unwrap();
    let mut version = created["policy"]["version"].as_u64().unwrap();
    let mut last = created["policy"].clone();
    for status in to {
        let reply = Req::new(Method::PUT, &format!("/admin/v1/policies/{id}/status"))
            .header("if-match", &version.to_string())
            .json(&json!({ "status": status }))
            .send(router)
            .await;
        assert_eq!(reply.status(), StatusCode::OK, "{status}");
        last = body_json(reply).await;
        version = last["version"].as_u64().unwrap();
    }
    last
}

#[tokio::test]
async fn create_read_list_and_status_show_what_was_written() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_basic").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let created = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        let id = created["policy"]["id"].as_str().unwrap().to_owned();
        assert_eq!(created["policy"]["status"], "draft");
        assert_eq!(created["policy"]["version_no"], 1);
        assert_eq!(created["policy"]["guardrails_add"], json!(["g"]));
        assert_eq!(created["warnings"], json!([]));

        let read = body_json(
            Req::get(&format!("/admin/v1/policies/{id}"))
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(read["name"], "p");
        let listed = body_json(Req::get("/admin/v1/policies").send(&r.admin).await).await;
        assert_eq!(listed["items"].as_array().unwrap().len(), 1);

        let promoted = move_to(&r.admin, &created, &["published", "production"]).await;
        assert_eq!(promoted["status"], "production");
        let second = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        assert_eq!(second["policy"]["version_no"], 2);
        let versions = body_json(
            Req::get(&format!("/admin/v1/policies/{id}/versions"))
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(versions["items"].as_array().unwrap().len(), 2);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn patch_and_status_need_if_match_and_each_failure_has_its_status() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_preconditions").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let created = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        let id = created["policy"]["id"].as_str().unwrap().to_owned();
        let uri = format!("/admin/v1/policies/{id}");

        let missing = Req::new(Method::PATCH, &uri)
            .json(&json!({"description": "x"}))
            .send(&r.admin)
            .await;
        assert_eq!(missing.status(), StatusCode::PRECONDITION_REQUIRED);
        let patched = Req::new(Method::PATCH, &uri)
            .header("if-match", "1")
            .json(&json!({"description": "edited", "condition": {"model": "gpt-.*"}}))
            .send(&r.admin)
            .await;
        assert_eq!(patched.status(), StatusCode::OK);
        let patched = body_json(patched).await;
        assert_eq!(patched["policy"]["description"], "edited");
        assert_eq!(patched["policy"]["guardrails_add"], json!(["g"]));
        let cleared = Req::new(Method::PATCH, &uri)
            .header("if-match", "2")
            .json(&json!({"description": null}))
            .send(&r.admin)
            .await;
        assert_eq!(
            body_json(cleared).await["policy"]["description"],
            Value::Null
        );
        let stale = Req::new(Method::PATCH, &uri)
            .header("if-match", "1")
            .json(&json!({"description": "late"}))
            .send(&r.admin)
            .await;
        assert_eq!(stale.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(stale).await, "version_conflict");

        let skip = Req::new(Method::PUT, &format!("{uri}/status"))
            .header("if-match", "3")
            .json(&json!({"status": "production"}))
            .send(&r.admin)
            .await;
        assert_eq!(skip.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(skip).await, "illegal_transition");
        let unknown = Req::new(Method::PUT, &format!("{uri}/status"))
            .header("if-match", "3")
            .json(&json!({"status": "sideways"}))
            .send(&r.admin)
            .await;
        assert_eq!(unknown.status(), StatusCode::BAD_REQUEST);

        move_to(
            &r.admin,
            &json!({"policy": {"id": id, "version": 3}}),
            &["published"],
        )
        .await;
        let frozen = Req::new(Method::PATCH, &uri)
            .header("if-match", "4")
            .json(&json!({"description": "no"}))
            .send(&r.admin)
            .await;
        assert_eq!(frozen.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(frozen).await, "not_draft");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn write_time_validation_is_422_with_a_code_per_finding() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_validation").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let post = |body: Value| {
            let router = r.admin.clone();
            async move {
                let reply = Req::post("/admin/v1/policies")
                    .json(&body)
                    .send(&router)
                    .await;
                (reply.status(), code_of(reply).await)
            }
        };
        let with = |extra: Value| {
            let mut body = policy_body(&w, "p", &["g"]);
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            body
        };
        assert_eq!(
            post(policy_body(&w, "p", &["missing"])).await,
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                "unknown_guardrail".to_owned()
            )
        );
        assert_eq!(
            post(with(json!({"condition": {"model": "(a)\\1"}}))).await,
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_condition".to_owned()
            )
        );
        assert_eq!(
            post(with(json!({"pipeline": {"mode": "pre_call", "steps": []}}))).await,
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_pipeline".to_owned()
            )
        );
        assert_eq!(
            post(with(json!({"condition": {"nope": 1}}))).await,
            (StatusCode::BAD_REQUEST, "invalid_request".to_owned())
        );
        assert_eq!(
            post(with(json!({"unknown_field": 1}))).await,
            (StatusCode::BAD_REQUEST, "invalid_request".to_owned())
        );
        let looped = create(&r.admin, &with(json!({"name": "a", "inherit": "b"}))).await;
        move_to(&r.admin, &looped, &["published", "production"]).await;
        assert_eq!(
            post(with(json!({"name": "b", "inherit": "a"}))).await,
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                "inheritance_cycle".to_owned()
            )
        );
        let removed = create(&r.admin, &with(json!({"guardrails_remove": ["gone"]}))).await;
        assert_eq!(removed["warnings"].as_array().unwrap().len(), 1);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn another_orgs_rows_do_not_exist_and_global_writes_need_the_platform() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_tenancy").await;
        guard(&w, "g", Some(w.a.org)).await;
        guard(&w, "global-g", None).await;
        let r = routes(&w);
        let created = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        let id = created["policy"]["id"].as_str().unwrap().to_owned();
        let uri = format!("/admin/v1/policies/{id}");

        assert_eq!(
            Req::get(&uri).send(&r.other).await.status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            Req::new(Method::DELETE, &uri).send(&r.other).await.status(),
            StatusCode::NOT_FOUND
        );
        let unknown = Req::get(&format!("/admin/v1/policies/{}", Ulid::new()))
            .send(&r.other)
            .await;
        assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
        let listed = body_json(Req::get("/admin/v1/policies").send(&r.other).await).await;
        assert!(listed["items"].as_array().unwrap().is_empty());

        let global = Req::post("/admin/v1/policies")
            .json(&json!({"name": "gp", "guardrails_add": ["global-g"]}))
            .send(&r.admin)
            .await;
        assert_eq!(global.status(), StatusCode::FORBIDDEN);
        assert_eq!(code_of(global).await, "forbidden");
        let allowed = Req::post("/admin/v1/policies")
            .json(&json!({"name": "gp", "guardrails_add": ["global-g"]}))
            .send(&r.platform)
            .await;
        assert_eq!(allowed.status(), StatusCode::CREATED);
        assert_eq!(
            Req::new(Method::DELETE, &uri).send(&r.admin).await.status(),
            StatusCode::NO_CONTENT
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_production_version_cannot_be_deleted_and_a_seed_policy_cannot_be_changed() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_protected").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let created = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        let id = created["policy"]["id"].as_str().unwrap().to_owned();
        let uri = format!("/admin/v1/policies/{id}");
        let promoted = move_to(&r.admin, &created, &["published", "production"]).await;
        let refused = Req::new(Method::DELETE, &uri).send(&r.admin).await;
        assert_eq!(refused.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(refused).await, "production_version");

        sqlx::query!(
            "UPDATE policies SET managed_by = 'seed' WHERE id = $1",
            to_uuid(Ulid::from_string(&id).unwrap())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        let version = promoted["version"].as_u64().unwrap().to_string();
        let demote = Req::new(Method::PUT, &format!("{uri}/status"))
            .header("if-match", &version)
            .json(&json!({"status": "published"}))
            .send(&r.admin)
            .await;
        assert_eq!(demote.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(demote).await, "seed_managed");
        let new_version = Req::post("/admin/v1/policies")
            .json(&policy_body(&w, "p", &["g"]))
            .send(&r.admin)
            .await;
        assert_eq!(new_version.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(new_version).await, "seed_managed");
        let delete = Req::new(Method::DELETE, &uri).send(&r.admin).await;
        assert_eq!(code_of(delete).await, "seed_managed");
        w.close().await;
    })
    .await;
}

fn platform_viewer() -> Actor {
    actor(RoleGrant {
        role: Role::PlatformViewer,
        scope: RoleScope::Platform,
    })
}

async fn status_of(router: &axum::Router, id: &str) -> StatusCode {
    Req::get(&format!("/admin/v1/policies/{id}"))
        .send(router)
        .await
        .status()
}

fn id_of(created: &Value) -> String {
    created["policy"]["id"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn deleting_all_versions_removes_every_version_of_the_name_with_one_audit_row() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_all_versions").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let first = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        move_to(&r.admin, &first, &["published"]).await;
        let second = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        assert_eq!(second["policy"]["version_no"], 2);
        let other = create(&r.admin, &policy_body(&w, "q", &["g"])).await;
        let (first, second, other) = (id_of(&first), id_of(&second), id_of(&other));

        let deleted = Req::new(
            Method::DELETE,
            &format!("/admin/v1/policies/{first}/versions"),
        )
        .send(&r.admin)
        .await;
        assert_eq!(deleted.status(), StatusCode::OK);
        assert_eq!(body_json(deleted).await, json!({"deleted": 2}));
        assert_eq!(status_of(&r.admin, &first).await, StatusCode::NOT_FOUND);
        assert_eq!(status_of(&r.admin, &second).await, StatusCode::NOT_FOUND);
        assert_eq!(status_of(&r.admin, &other).await, StatusCode::OK);
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "count!" FROM audit_log
                WHERE action = 'policy.delete_versions' AND target_id = $1"#,
            first
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        assert_eq!(audited, 1);
        let again = Req::new(
            Method::DELETE,
            &format!("/admin/v1/policies/{first}/versions"),
        )
        .send(&r.admin)
        .await;
        assert_eq!(again.status(), StatusCode::NOT_FOUND);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn deleting_all_versions_is_refused_whole_while_one_is_in_production_or_seed_managed() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_all_versions_protected").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let first = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        let promoted = move_to(&r.admin, &first, &["published", "production"]).await;
        let second = id_of(&create(&r.admin, &policy_body(&w, "p", &["g"])).await);
        let first = id_of(&first);

        let refused = Req::new(
            Method::DELETE,
            &format!("/admin/v1/policies/{second}/versions"),
        )
        .send(&r.admin)
        .await;
        assert_eq!(refused.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(refused).await, "production_version");
        assert_eq!(status_of(&r.admin, &first).await, StatusCode::OK);
        assert_eq!(status_of(&r.admin, &second).await, StatusCode::OK);

        let version = promoted["version"].as_u64().unwrap().to_string();
        let demoted = Req::new(Method::PUT, &format!("/admin/v1/policies/{first}/status"))
            .header("if-match", &version)
            .json(&json!({"status": "published"}))
            .send(&r.admin)
            .await;
        assert_eq!(demoted.status(), StatusCode::OK);
        sqlx::query!(
            "UPDATE policies SET managed_by = 'seed' WHERE id = $1",
            to_uuid(Ulid::from_string(&second).unwrap())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        let seeded = Req::new(
            Method::DELETE,
            &format!("/admin/v1/policies/{first}/versions"),
        )
        .send(&r.admin)
        .await;
        assert_eq!(seeded.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(seeded).await, "seed_managed");
        assert_eq!(status_of(&r.admin, &first).await, StatusCode::OK);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn deleting_all_versions_is_not_found_to_another_org_and_forbidden_to_a_platform_viewer() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_all_versions_refused").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let viewer = routes_for(&w, platform_viewer());
        let id = id_of(&create(&r.admin, &policy_body(&w, "p", &["g"])).await);
        let uri = format!("/admin/v1/policies/{id}/versions");

        let hidden = Req::new(Method::DELETE, &uri).send(&r.other).await;
        assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
        let forbidden = Req::new(Method::DELETE, &uri).send(&viewer).await;
        assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
        assert_eq!(code_of(forbidden).await, "forbidden");
        assert_eq!(status_of(&r.admin, &id).await, StatusCode::OK);
        w.close().await;
    })
    .await;
}

async fn delete_versions_audit_rows(w: &GuardrailWorld) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "count!" FROM audit_log WHERE action = 'policy.delete_versions'"#
    )
    .fetch_one(&w.pool)
    .await
    .unwrap()
}

/// The soft delete is scoped to the owner of the addressed policy: another org's policy of the
/// same name stays live when this org deletes its own, and addressing the other org's policy is
/// answered exactly as a missing id, with nothing written.
#[tokio::test]
async fn deleting_all_versions_never_touches_another_orgs_policy_of_the_same_name() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_all_versions_owner").await;
        guard(&w, "g", Some(w.a.org)).await;
        guard(&w, "gb", Some(w.b.org)).await;
        let r = routes(&w);
        let mine = id_of(&create(&r.admin, &policy_body(&w, "p", &["g"])).await);
        let theirs = id_of(
            &create(
                &r.other,
                &json!({"owner_org_id": w.b.org, "name": "p", "guardrails_add": ["gb"]}),
            )
            .await,
        );
        let missing = Ulid::new().to_string();

        // Addressing the other org's policy: the same answer as an id that does not exist.
        let foreign = Req::new(
            Method::DELETE,
            &format!("/admin/v1/policies/{theirs}/versions"),
        )
        .send(&r.admin)
        .await;
        let absent = Req::new(
            Method::DELETE,
            &format!("/admin/v1/policies/{missing}/versions"),
        )
        .send(&r.admin)
        .await;
        assert_eq!(foreign.status(), StatusCode::NOT_FOUND);
        assert_eq!(absent.status(), StatusCode::NOT_FOUND);
        assert_eq!(body_json(foreign).await, body_json(absent).await);
        assert_eq!(status_of(&r.other, &theirs).await, StatusCode::OK);
        assert_eq!(
            delete_versions_audit_rows(&w).await,
            0,
            "nothing was written"
        );

        // Deleting this org's own `p` leaves the other org's `p` live.
        let deleted = Req::new(
            Method::DELETE,
            &format!("/admin/v1/policies/{mine}/versions"),
        )
        .send(&r.admin)
        .await;
        assert_eq!(deleted.status(), StatusCode::OK);
        assert_eq!(body_json(deleted).await, json!({"deleted": 1}));
        assert_eq!(status_of(&r.admin, &mine).await, StatusCode::NOT_FOUND);
        assert_eq!(status_of(&r.other, &theirs).await, StatusCode::OK);
        let live = sqlx::query_scalar!(
            r#"SELECT deleted_at IS NULL AS "live!" FROM policies WHERE id = $1"#,
            to_uuid(Ulid::from_string(&theirs).unwrap())
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        assert!(live, "the other org's row is not soft-deleted");
        assert_eq!(delete_versions_audit_rows(&w).await, 1);
        w.close().await;
    })
    .await;
}

async fn validated(router: &axum::Router, body: &Value) -> (StatusCode, Value) {
    let reply = Req::post("/admin/v1/policies/validate")
        .json(body)
        .send(router)
        .await;
    let status = reply.status();
    (status, body_json(reply).await)
}

/// A validation of `policies` owned by organization A.
fn validation(w: &GuardrailWorld, policies: &[Value]) -> Value {
    json!({"owner_org_id": w.a.org, "policies": policies})
}

/// `(policy, code)` of every error of a validation reply, in order.
fn findings(reply: &Value) -> Vec<(String, String)> {
    reply["errors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e["policy"].as_str().unwrap().to_owned(),
                e["code"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

#[tokio::test]
async fn validate_collects_every_finding_of_every_policy_and_stores_nothing() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_validate").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);

        // A set whose child inherits from a parent validated with it is valid; a removal of a
        // guardrail that does not exist is a warning.
        let (status, reply) = validated(
            &r.admin,
            &validation(
                &w,
                &[
                    json!({"name": "base", "guardrails_add": ["g"]}),
                    json!({"name": "child", "inherit": "base", "guardrails_remove": ["gone"]}),
                ],
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        assert_eq!(reply["valid"], true);
        assert_eq!(reply["errors"], json!([]));
        assert_eq!(reply["warnings"][0]["policy"], "child");

        // Every finding, not the first: two unknown guardrails, a parent nobody has, a pipeline
        // step outside the policy's adds, and a cycle through the set.
        let (status, reply) = validated(
            &r.admin,
            &validation(
                &w,
                &[
                    json!({"name": "two", "guardrails_add": ["m1", "m2"]}),
                    json!({"name": "orphan", "inherit": "nobody"}),
                    json!({"name": "piped", "guardrails_add": ["g"],
                           "pipeline": {"mode": "pre_call", "steps": [{"guardrail": "g"}, {"guardrail": "other"}]}}),
                    json!({"name": "a", "inherit": "b"}),
                    json!({"name": "b", "inherit": "a"}),
                ],
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reply["valid"], false);
        let found = findings(&reply);
        let has = |policy: &str, code: &str| found.contains(&(policy.to_owned(), code.to_owned()));
        assert_eq!(
            found
                .iter()
                .filter(|(p, c)| p == "two" && c == "unknown_guardrail")
                .count(),
            2,
            "{found:?}"
        );
        assert!(has("orphan", "unknown_parent_policy"), "{found:?}");
        assert!(has("piped", "pipeline_guardrail_not_added"), "{found:?}");
        assert!(has("piped", "unknown_guardrail"), "{found:?}");
        assert!(has("a", "inheritance_cycle") && has("b", "inheritance_cycle"), "{found:?}");

        // A malformed policy ends the validation after the store-free pass, like a parse failure.
        let (_, reply) = validated(
            &r.admin,
            &validation(
                &w,
                &[
                    json!({"name": "bad", "pipeline": {"mode": "pre_call", "steps": []}}),
                    json!({"name": "fine", "guardrails_add": ["missing"]}),
                ],
            ),
        )
        .await;
        assert_eq!(findings(&reply), vec![("bad".to_owned(), "invalid_pipeline".to_owned())]);

        let listed = body_json(Req::get("/admin/v1/policies").send(&r.admin).await).await;
        assert!(listed["items"].as_array().unwrap().is_empty(), "nothing was stored");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn validate_reports_a_chain_of_one_hundred_parents_as_too_deep_and_ninety_nine_as_valid() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_validate_depth").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let root = create(&r.admin, &policy_body(&w, "root", &["g"])).await;
        move_to(&r.admin, &root, &["published", "production"]).await;

        // `p0 -> p1 -> ... -> p99 -> root`: p0 climbs 100 parents, p1 climbs 99.
        let chain: Vec<Value> = (0..100)
            .map(|i| {
                let parent = if i == 99 {
                    "root".to_owned()
                } else {
                    format!("p{}", i + 1)
                };
                json!({"name": format!("p{i}"), "inherit": parent})
            })
            .collect();
        let (status, reply) = validated(&r.admin, &validation(&w, &chain)).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        assert_eq!(
            findings(&reply),
            vec![("p0".to_owned(), "inheritance_too_deep".to_owned())]
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn validate_refuses_an_empty_oversized_or_repeated_set_and_unknown_fields() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_validate_shape").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let many: Vec<Value> = (0..101).map(|i| json!({"name": format!("p{i}")})).collect();
        for body in [
            validation(&w, &[]),
            validation(&w, &many),
            validation(&w, &[json!({"name": "p"}), json!({"name": "p"})]),
            validation(&w, &[json!({"name": "p", "unknown_field": 1})]),
            policy_body(&w, "p", &["g"]),
        ] {
            let (status, reply) = validated(&r.admin, &body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn validate_is_forbidden_to_a_caller_that_may_not_write_the_policy() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_validate_refused").await;
        guard(&w, "g", Some(w.a.org)).await;
        guard(&w, "global-g", None).await;
        let r = routes(&w);
        let viewer = routes_for(&w, platform_viewer());
        let body = validation(&w, &[json!({"name": "p", "guardrails_add": ["g"]})]);
        for router in [&r.other, &viewer] {
            let (status, reply) = validated(router, &body).await;
            assert_eq!(status, StatusCode::FORBIDDEN);
            assert_eq!(reply["error"]["code"], "forbidden");
        }
        let (status, _) = validated(
            &r.admin,
            &json!({"policies": [{"name": "gp", "guardrails_add": ["global-g"]}]}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "global policies are the platform's"
        );
        w.close().await;
    })
    .await;
}

fn attachment_body(w: &GuardrailWorld, policy: &str) -> Value {
    json!({"owner_org_id": w.a.org, "policy": policy, "tags": ["eu"], "priority": 3})
}

#[tokio::test]
async fn attachments_need_a_production_policy_and_are_listed_changed_and_removed() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_attachments").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let created = create(&r.admin, &policy_body(&w, "p", &["g"])).await;

        let draft_only = Req::post("/admin/v1/policy-attachments")
            .json(&attachment_body(&w, "p"))
            .send(&r.admin)
            .await;
        assert_eq!(draft_only.status(), StatusCode::NOT_FOUND);
        assert_eq!(code_of(draft_only).await, "policy_not_found");

        move_to(&r.admin, &created, &["published", "production"]).await;
        let made = Req::post("/admin/v1/policy-attachments")
            .json(&attachment_body(&w, "p"))
            .send(&r.admin)
            .await;
        assert_eq!(made.status(), StatusCode::CREATED);
        let made = body_json(made).await;
        let id = made["id"].as_str().unwrap().to_owned();
        assert_eq!(made["tags"], json!(["eu"]));
        assert_eq!(made["scope"], Value::Null);
        let uri = format!("/admin/v1/policy-attachments/{id}");

        let listed = body_json(
            Req::get("/admin/v1/policy-attachments")
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(listed["items"].as_array().unwrap().len(), 1);
        assert_eq!(
            Req::get(&uri).send(&r.other).await.status(),
            StatusCode::NOT_FOUND
        );
        let updated = Req::new(Method::PUT, &uri)
            .header("if-match", "1")
            .json(&json!({"policy": "p", "models": ["gpt-*"], "is_default": true}))
            .send(&r.admin)
            .await;
        assert_eq!(updated.status(), StatusCode::OK);
        let updated = body_json(updated).await;
        assert_eq!(updated["models"], json!(["gpt-*"]));
        assert_eq!(updated["tags"], json!([]));
        assert_eq!(updated["owner_org_id"], json!(w.a.org));
        let stale = Req::new(Method::PUT, &uri)
            .header("if-match", "1")
            .json(&json!({"policy": "p"}))
            .send(&r.admin)
            .await;
        assert_eq!(stale.status(), StatusCode::CONFLICT);

        let foreign_scope = Req::post("/admin/v1/policy-attachments")
            .json(&json!({"owner_org_id": w.a.org, "policy": "p", "scope_org_ids": [w.b.org]}))
            .send(&r.admin)
            .await;
        assert_eq!(foreign_scope.status(), StatusCode::BAD_REQUEST);
        let bad_scope = Req::post("/admin/v1/policy-attachments")
            .json(&json!({"owner_org_id": w.a.org, "policy": "p", "scope": "team"}))
            .send(&r.admin)
            .await;
        assert_eq!(bad_scope.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            Req::new(Method::DELETE, &uri).send(&r.other).await.status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            Req::new(Method::DELETE, &uri).send(&r.admin).await.status(),
            StatusCode::NO_CONTENT
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn estimate_impact_counts_the_requests_an_attachment_would_apply_to() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_impact").await;
        for (org, team, key) in [(w.a.org, w.a.team, w.a.key), (w.b.org, w.b.team, w.b.key)] {
            for _ in 0..2 {
                sqlx::query!(
                    "INSERT INTO spend_events (event_at, event_id, operation_id, request_id,
                        attempt_index, part_index, slot, role, origin, org_id, team_id, key_id,
                        tags, resource_kind, resource_id, charge_policy, status, catalog_version_id,
                        overrides_revision, cost, price_missing, detail, cost_breakdown)
                     VALUES (now(), $1, $2, $3, 0, 0, 0, 'primary', 'user', $4, $5, $6, '{eu}',
                        'model_group', $7, 'billable', 'settled', $8, 0, 0, false, '{}', '{}')",
                    to_uuid(Ulid::new()),
                    to_uuid(Ulid::new()),
                    to_uuid(Ulid::new()),
                    to_uuid(org.ulid()),
                    to_uuid(team.ulid()),
                    to_uuid(key.ulid()),
                    to_uuid(w.group.ulid()),
                    to_uuid(Ulid::new())
                )
                .execute(&w.pool)
                .await
                .unwrap();
            }
        }
        let r = routes(&w);
        let own = Req::post("/admin/v1/policy-attachments/estimate-impact")
            .json(&json!({"owner_org_id": w.a.org, "policy": "p", "tags": ["eu"], "days": 7}))
            .send(&r.admin)
            .await;
        assert_eq!(own.status(), StatusCode::OK);
        assert_eq!(body_json(own).await["affected_requests"], 2);
        let none = Req::post("/admin/v1/policy-attachments/estimate-impact")
            .json(&json!({"owner_org_id": w.a.org, "policy": "p", "tags": ["us"]}))
            .send(&r.admin)
            .await;
        assert_eq!(body_json(none).await["affected_requests"], 0);
        let foreign = Req::post("/admin/v1/policy-attachments/estimate-impact")
            .json(&json!({"owner_org_id": w.b.org, "policy": "p"}))
            .send(&r.admin)
            .await;
        assert_eq!(foreign.status(), StatusCode::FORBIDDEN);
        let everyone = Req::post("/admin/v1/policy-attachments/estimate-impact")
            .json(&json!({"policy": "p", "scope": "*"}))
            .send(&r.platform)
            .await;
        assert_eq!(body_json(everyone).await["affected_requests"], 4);
        let range = Req::post("/admin/v1/policy-attachments/estimate-impact")
            .json(&json!({"owner_org_id": w.a.org, "policy": "p", "days": 0}))
            .send(&r.admin)
            .await;
        assert_eq!(range.status(), StatusCode::BAD_REQUEST);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn compare_resolved_guardrails_and_overview_read_what_the_rows_say() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_reads").await;
        for name in ["g1", "g2"] {
            guard(&w, name, Some(w.a.org)).await;
        }
        let r = routes(&w);
        let base = create(&r.admin, &policy_body(&w, "base", &["g1"])).await;
        move_to(&r.admin, &base, &["published", "production"]).await;
        let child = create(
            &r.admin,
            &json!({"owner_org_id": w.a.org, "name": "child", "inherit": "base",
                    "guardrails_add": ["g2"], "guardrails_remove": ["g1"]}),
        )
        .await;
        let child_id = child["policy"]["id"].as_str().unwrap().to_owned();

        let resolved = body_json(
            Req::get(&format!(
                "/admin/v1/policies/{child_id}/resolved-guardrails"
            ))
            .send(&r.admin)
            .await,
        )
        .await;
        assert_eq!(resolved["resolved_guardrails"], json!(["g2"]));
        assert_eq!(resolved["inheritance_chain"], json!(["base", "child"]));
        assert_eq!(
            Req::get(&format!(
                "/admin/v1/policies/{child_id}/resolved-guardrails"
            ))
            .send(&r.other)
            .await
            .status(),
            StatusCode::NOT_FOUND
        );

        let second = create(
            &r.admin,
            &json!({"owner_org_id": w.a.org, "name": "base", "guardrails_add": ["g1", "g2"]}),
        )
        .await;
        let (a, b) = (
            base["policy"]["id"].as_str().unwrap(),
            second["policy"]["id"].as_str().unwrap(),
        );
        let compared = body_json(
            Req::get(&format!("/admin/v1/policies/compare?a={a}&b={b}"))
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(compared["changed_fields"], json!(["guardrails_add"]));
        assert_eq!(compared["a"]["version_no"], 1);
        assert_eq!(compared["b"]["version_no"], 2);
        let unrelated = Req::get(&format!("/admin/v1/policies/compare?a={a}&b={child_id}"))
            .send(&r.admin)
            .await;
        assert_eq!(unrelated.status(), StatusCode::BAD_REQUEST);
        let foreign = Req::get(&format!("/admin/v1/policies/compare?a={a}&b={b}"))
            .send(&r.other)
            .await;
        assert_eq!(foreign.status(), StatusCode::NOT_FOUND);
        let draft_view = body_json(
            Req::get(&format!("/admin/v1/policies/{b}/resolved-guardrails"))
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(draft_view["resolved_guardrails"], json!(["g1", "g2"]));
        let production_view = body_json(
            Req::get(&format!("/admin/v1/policies/{a}/resolved-guardrails"))
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(production_view["resolved_guardrails"], json!(["g1"]));
        let malformed = Req::get("/admin/v1/policies/compare?a=x&b=y")
            .send(&r.admin)
            .await;
        assert_eq!(malformed.status(), StatusCode::NOT_FOUND);

        let overview = body_json(
            Req::get("/admin/v1/policies/usage/overview")
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(
            overview["versions"],
            json!({"draft": 2, "published": 0, "production": 1})
        );
        assert_eq!(overview["attachments"], 0);
        let theirs = body_json(
            Req::get("/admin/v1/policies/usage/overview")
                .send(&r.other)
                .await,
        )
        .await;
        assert_eq!(theirs["versions"]["draft"], 0);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn direct_attachment_routes_follow_the_license_and_the_role() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_bindings").await;
        let r = routes(&w);
        let team = format!("/admin/v1/teams/{}/policies", w.a.team.ulid());
        let project = format!("/admin/v1/projects/{}/policies", w.a.project.ulid());

        let unlicensed = Req::new(Method::PUT, &team)
            .json(&json!({"policies": ["p"]}))
            .send(&r.admin)
            .await;
        assert_eq!(unlicensed.status(), StatusCode::FORBIDDEN);
        assert_eq!(code_of(unlicensed).await, "license_required");
        w.kit.grant(&["scoped_policies"]).await;
        for uri in [&team, &project] {
            let set = Req::new(Method::PUT, uri)
                .json(&json!({"policies": ["p", "q"]}))
                .send(&r.admin)
                .await;
            assert_eq!(set.status(), StatusCode::NO_CONTENT, "{uri}");
            let read = body_json(Req::get(uri).send(&r.admin).await).await;
            assert_eq!(read["policies"], json!(["p", "q"]));
        }
        assert_eq!(
            Req::get(&team).send(&r.other).await.status(),
            StatusCode::NOT_FOUND
        );
        let invalid = Req::new(Method::PUT, &team)
            .json(&json!({"policies": ["bad name"]}))
            .send(&r.admin)
            .await;
        assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
        let user = format!("/admin/v1/users/{}/policies", root_user(&w));
        let by_org = Req::new(Method::PUT, &user)
            .json(&json!({"policies": ["p"]}))
            .send(&r.admin)
            .await;
        assert_eq!(by_org.status(), StatusCode::NOT_FOUND);
        let by_platform = Req::new(Method::PUT, &user)
            .json(&json!({"policies": ["p"]}))
            .send(&r.platform)
            .await;
        assert_eq!(by_platform.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            Req::get("/admin/v1/teams/not-an-id/policies")
                .send(&r.admin)
                .await
                .status(),
            StatusCode::NOT_FOUND
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn resolve_preview_shows_what_a_request_would_get_and_fails_closed() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_http_preview").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let created = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        move_to(&r.admin, &created, &["published", "production"]).await;
        let attached = Req::post("/admin/v1/policy-attachments")
            .json(&json!({"owner_org_id": w.a.org, "policy": "p", "models": ["gpt-*"]}))
            .send(&r.admin)
            .await;
        assert_eq!(attached.status(), StatusCode::CREATED);
        w.publish().await;

        let hit = Req::post("/admin/v1/policies/resolve")
            .json(&json!({"model": "gpt-4o"}))
            .send(&r.admin)
            .await;
        assert_eq!(hit.status(), StatusCode::OK);
        let hit = body_json(hit).await;
        assert_eq!(hit["resolved_guardrails"], json!(["g"]));
        assert_eq!(hit["matching_policies"][0]["policy"], "p");
        assert_eq!(hit["matching_policies"][0]["matched_via"], "model:gpt-4o");
        let miss = body_json(
            Req::post("/admin/v1/policies/resolve")
                .json(&json!({"model": "claude-sonnet"}))
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(miss["matching_policies"], json!([]));

        let no_org = Req::post("/admin/v1/policies/resolve")
            .json(&json!({"model": "gpt-4o"}))
            .send(&r.platform)
            .await;
        assert_eq!(no_org.status(), StatusCode::BAD_REQUEST);
        let named = Req::post("/admin/v1/policies/resolve")
            .json(&json!({"org_id": w.a.org, "model": "gpt-4o"}))
            .send(&r.platform)
            .await;
        assert_eq!(named.status(), StatusCode::OK);
        let foreign = Req::post("/admin/v1/policies/resolve")
            .json(&json!({"org_id": w.a.org, "model": "gpt-4o"}))
            .send(&r.other)
            .await;
        assert_eq!(foreign.status(), StatusCode::NOT_FOUND);
        let unknown_team = Req::post("/admin/v1/policies/resolve")
            .json(&json!({"team_alias": "no-such-team"}))
            .send(&r.admin)
            .await;
        assert_eq!(unknown_team.status(), StatusCode::BAD_REQUEST);

        sqlx::query!("DELETE FROM guardrail_configs WHERE name = 'g'")
            .execute(&w.pool)
            .await
            .unwrap();
        w.publish().await;
        let broken = Req::post("/admin/v1/policies/resolve")
            .json(&json!({"model": "gpt-4o"}))
            .send(&r.admin)
            .await;
        assert_eq!(broken.status(), StatusCode::SERVICE_UNAVAILABLE);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn test_pipeline_validates_the_pipeline_and_runs_it_for_the_callers_org() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_http_dry_run").await;
        guard(&w, "g", Some(w.a.org)).await;
        w.publish().await;
        let r = routes(&w);
        let pipeline = json!({"mode": "pre_call", "steps": [{"guardrail": "g"}]});
        let run = Req::post("/admin/v1/policies/test-pipeline")
            .json(&json!({"pipeline": pipeline, "text": "hello"}))
            .send(&r.admin)
            .await;
        assert_eq!(run.status(), StatusCode::OK);
        let run = body_json(run).await;
        assert_eq!(run["terminal_action"], "allow");
        assert_eq!(run["step_results"], json!([{"step": "g", "result": "allow"}]));

        let unknown = Req::post("/admin/v1/policies/test-pipeline")
            .json(&json!({"pipeline": {"mode": "pre_call", "steps": [{"guardrail": "ghost"}]}, "text": "x"}))
            .send(&r.admin)
            .await;
        assert_eq!(unknown.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(code_of(unknown).await, "unknown_guardrail");
        let empty = Req::post("/admin/v1/policies/test-pipeline")
            .json(&json!({"pipeline": {"mode": "pre_call", "steps": []}, "text": "x"}))
            .send(&r.admin)
            .await;
        assert_eq!(code_of(empty).await, "invalid_pipeline");
        let malformed = Req::post("/admin/v1/policies/test-pipeline")
            .json(&json!({"pipeline": {"mode": "sideways"}, "text": "x"}))
            .send(&r.admin)
            .await;
        assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
        let foreign = Req::post("/admin/v1/policies/test-pipeline")
            .json(&json!({"org_id": w.a.org, "pipeline": pipeline, "text": "x"}))
            .send(&r.other)
            .await;
        assert_eq!(foreign.status(), StatusCode::NOT_FOUND);
        w.close().await;
    })
    .await;
}

fn member_routes(w: &GuardrailWorld) -> axum::Router {
    routes_for(
        w,
        actor(RoleGrant {
            role: Role::Member,
            scope: RoleScope::Org(w.a.org),
        }),
    )
}

#[tokio::test]
async fn put_status_walks_draft_to_published_to_production_for_a_writer_only() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_status_route").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let member = member_routes(&w);
        let created = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        let id = created["policy"]["id"].as_str().unwrap().to_owned();

        let by_member = Req::new(Method::PUT, &format!("/admin/v1/policies/{id}/status"))
            .header("if-match", "1")
            .json(&json!({ "status": "published" }))
            .send(&member)
            .await;
        // A member holds no read of policies, so the policy is hidden from it (visible, then
        // writable, design D3): either refusal, and the policy stays as it was (checked below).
        assert!(
            matches!(
                by_member.status(),
                StatusCode::FORBIDDEN | StatusCode::NOT_FOUND
            ),
            "{}",
            by_member.status()
        );
        let by_other_org = Req::new(Method::PUT, &format!("/admin/v1/policies/{id}/status"))
            .header("if-match", "1")
            .json(&json!({ "status": "published" }))
            .send(&r.other)
            .await;
        assert_eq!(by_other_org.status(), StatusCode::NOT_FOUND);
        let untouched = body_json(
            Req::get(&format!("/admin/v1/policies/{id}"))
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(untouched["status"], "draft");

        let published = Req::new(Method::PUT, &format!("/admin/v1/policies/{id}/status"))
            .header("if-match", "1")
            .json(&json!({ "status": "published" }))
            .send(&r.admin)
            .await;
        assert_eq!(published.status(), StatusCode::OK);
        let published = body_json(published).await;
        assert_eq!(published["status"], "published");
        let production = Req::new(Method::PUT, &format!("/admin/v1/policies/{id}/status"))
            .header("if-match", &published["version"].to_string())
            .json(&json!({ "status": "production" }))
            .send(&r.admin)
            .await;
        assert_eq!(production.status(), StatusCode::OK);
        assert_eq!(body_json(production).await["status"], "production");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn posting_a_policy_with_an_existing_name_appends_the_next_version_for_a_writer_only() {
    bounded(async {
        let w = GuardrailWorld::new("pol_http_next_version").await;
        guard(&w, "g", Some(w.a.org)).await;
        let r = routes(&w);
        let member = member_routes(&w);
        let created = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        let id = created["policy"]["id"].as_str().unwrap().to_owned();
        move_to(&r.admin, &created, &["published", "production"]).await;

        for denied in [&member, &r.other] {
            let reply = Req::post("/admin/v1/policies")
                .json(&policy_body(&w, "p", &["g"]))
                .send(denied)
                .await;
            assert!(
                matches!(
                    reply.status(),
                    StatusCode::FORBIDDEN | StatusCode::NOT_FOUND
                ),
                "{}",
                reply.status()
            );
        }
        let versions = body_json(
            Req::get(&format!("/admin/v1/policies/{id}/versions"))
                .send(&r.admin)
                .await,
        )
        .await;
        assert_eq!(versions["items"].as_array().unwrap().len(), 1);

        let second = create(&r.admin, &policy_body(&w, "p", &["g"])).await;
        assert_eq!(second["policy"]["version_no"], 2);
        assert_eq!(second["policy"]["status"], "draft");
        let versions = body_json(
            Req::get(&format!("/admin/v1/policies/{id}/versions"))
                .send(&r.admin)
                .await,
        )
        .await;
        let numbers: Vec<u64> = versions["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["version_no"].as_u64().unwrap())
            .collect();
        assert_eq!(numbers.len(), 2);
        assert!(numbers.contains(&1) && numbers.contains(&2));
        w.close().await;
    })
    .await;
}

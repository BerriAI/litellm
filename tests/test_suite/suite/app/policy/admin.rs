//! The policy management use cases over real PostgreSQL and the real license machinery (plan P9
//! Task 13; design §8.23.2): write-time validation, the status machine, the organization boundary
//! of every row, the impact estimate, and the policies attached to a team, project and user.

use litellm_app::UlidGen;
use litellm_app::policy::admin::{
    CreatePolicy, PolicyAdmin, PolicyBindings, PolicyError, PolicyHolder,
};
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{GuardrailId, OrgId, PolicyId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::platform::policy::state::PolicyStatus;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_infra_postgres::revision::read_all;
use litellm_ports::config::{ConfigScope, PolicyAttachmentRow};
use litellm_ports::platform::{DraftChange, PolicyAdminError};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec, PolicyFixture, PolicySpec};
use serde_json::json;
use ulid::Ulid;

use crate::support::bounded;
use crate::support::guardrail_world::GuardrailWorld;

const DRIVER: &str = "block_code_execution";

fn admin(w: &GuardrailWorld) -> PolicyAdmin<PgPolicyRepo, UlidGen> {
    PolicyAdmin::new(PgPolicyRepo::new(&w.pools), UlidGen)
}

fn bindings(
    w: &GuardrailWorld,
) -> PolicyBindings<PgPolicyRepo, litellm_infra_postgres::license::PgLicenseRepo, UlidGen> {
    PolicyBindings::new(PgPolicyRepo::new(&w.pools), w.kit.gate(), UlidGen)
}

fn org_admin(org: OrgId) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(org),
            }],
        },
        audit_id: user.to_string(),
    }
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn create(owner: Option<OrgId>, name: &str, add: &[&str]) -> CreatePolicy {
    CreatePolicy {
        owner_org: owner,
        name: name.to_owned(),
        inherit: None,
        description: None,
        add: strings(add),
        remove: Vec::new(),
        condition: None,
        pipeline: None,
    }
}

async fn guard(w: &GuardrailWorld, name: &str, owner: Option<OrgId>) -> GuardrailId {
    GuardrailFixture::instance(&w.pool, &InstanceSpec::new(name, DRIVER, owner))
        .await
        .unwrap()
}

async fn promote(
    svc: &PolicyAdmin<PgPolicyRepo, UlidGen>,
    actor: &Actor,
    id: PolicyId,
) -> Result<(), PolicyError> {
    let draft = svc.get(actor, id).await?;
    let published = svc
        .set_status(actor, id, draft.row.version, PolicyStatus::Published)
        .await?;
    svc.set_status(actor, id, published.row.version, PolicyStatus::Production)
        .await
        .map(drop)
}

#[tokio::test]
async fn policy_inheritance_cycle_is_422() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_cycle").await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let a = svc
            .create(
                &actor,
                CreatePolicy {
                    inherit: Some("b".to_owned()),
                    ..create(Some(w.a.org), "a", &[])
                },
            )
            .await
            .unwrap();
        promote(&svc, &actor, a.record.row.id).await.unwrap();

        let refused = svc
            .create(
                &actor,
                CreatePolicy {
                    inherit: Some("a".to_owned()),
                    ..create(Some(w.a.org), "b", &[])
                },
            )
            .await
            .unwrap_err();
        assert_eq!(refused, PolicyError::InheritanceCycle);
        let alone = svc
            .create(&actor, create(Some(w.a.org), "b", &[]))
            .await
            .unwrap();
        assert!(alone.warnings.is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn add_unknown_guardrail_is_422_remove_unknown_is_warning() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_guardrails").await;
        guard(&w, "known", Some(w.a.org)).await;
        guard(&w, "b-only", Some(w.b.org)).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);

        for add in [&["missing"][..], &["b-only"][..]] {
            let refused = svc
                .create(&actor, create(Some(w.a.org), "p", add))
                .await
                .unwrap_err();
            assert!(
                matches!(refused, PolicyError::UnknownGuardrail { .. }),
                "{add:?}"
            );
        }
        let saved = svc
            .create(
                &actor,
                CreatePolicy {
                    remove: strings(&["gone", "known"]),
                    ..create(Some(w.a.org), "p", &["known"])
                },
            )
            .await
            .unwrap();
        assert_eq!(saved.warnings.len(), 1);
        assert!(saved.warnings[0].contains("gone"));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_condition_and_a_pipeline_are_validated_at_write() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_validate").await;
        guard(&w, "g", Some(w.a.org)).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);

        let python_only = CreatePolicy {
            condition: Some(json!({ "model": "(a)\\1" })),
            ..create(Some(w.a.org), "p", &["g"])
        };
        assert!(matches!(
            svc.create(&actor, python_only).await.unwrap_err(),
            PolicyError::Condition(_)
        ));
        let malformed = CreatePolicy {
            condition: Some(json!({ "models": "x" })),
            ..create(Some(w.a.org), "p", &["g"])
        };
        assert!(matches!(
            svc.create(&actor, malformed).await.unwrap_err(),
            PolicyError::Invalid(_)
        ));
        let empty = CreatePolicy {
            pipeline: Some(json!({ "mode": "pre_call", "steps": [] })),
            ..create(Some(w.a.org), "p", &["g"])
        };
        assert!(matches!(
            svc.create(&actor, empty).await.unwrap_err(),
            PolicyError::Pipeline(_)
        ));
        let unknown_step = CreatePolicy {
            pipeline: Some(json!({ "mode": "pre_call", "steps": [{ "guardrail": "ghost" }] })),
            ..create(Some(w.a.org), "p", &["g"])
        };
        assert!(matches!(
            svc.create(&actor, unknown_step).await.unwrap_err(),
            PolicyError::UnknownGuardrail { .. }
        ));
        let fine = CreatePolicy {
            condition: Some(json!({ "model": "gpt-.*" })),
            pipeline: Some(json!({ "mode": "pre_call", "steps": [{ "guardrail": "g" }] })),
            ..create(Some(w.a.org), "p", &["g"])
        };
        svc.create(&actor, fine).await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn production_promotion_demotes_the_previous_production_in_one_transaction() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_promote").await;
        guard(&w, "g", Some(w.a.org)).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let first = svc
            .create(&actor, create(Some(w.a.org), "p", &["g"]))
            .await
            .unwrap();
        let second = svc
            .create(&actor, create(Some(w.a.org), "p", &["g"]))
            .await
            .unwrap();
        promote(&svc, &actor, first.record.row.id).await.unwrap();
        promote(&svc, &actor, second.record.row.id).await.unwrap();

        let versions = svc.versions(&actor, first.record.row.id).await.unwrap();
        let status = |id: PolicyId| {
            versions
                .iter()
                .find(|v| v.row.id == id)
                .map(|v| v.row.status)
        };
        assert_eq!(status(first.record.row.id), Some(PolicyStatus::Published));
        assert_eq!(status(second.record.row.id), Some(PolicyStatus::Production));
        assert_eq!(
            versions
                .iter()
                .map(|v| v.row.version_no)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(versions[1].parent_version, Some(first.record.row.id));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_promotions_serialize_and_leave_exactly_one_production() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_race").await;
        guard(&w, "g", Some(w.a.org)).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let mut published = Vec::new();
        for _ in 0..2 {
            let saved = svc
                .create(&actor, create(Some(w.a.org), "p", &["g"]))
                .await
                .unwrap();
            let version = svc
                .set_status(
                    &actor,
                    saved.record.row.id,
                    saved.record.row.version,
                    PolicyStatus::Published,
                )
                .await
                .unwrap();
            published.push(version);
        }
        let go = |version: &litellm_ports::platform::PolicyRecord| {
            svc.set_status(
                &actor,
                version.row.id,
                version.row.version,
                PolicyStatus::Production,
            )
        };
        let (left, right) = tokio::join!(go(&published[0]), go(&published[1]));
        assert!(
            left.is_ok() || right.is_ok(),
            "at least one promotion goes through: {left:?} {right:?}"
        );
        let production = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM policies WHERE status = 'production'"#
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        assert_eq!(production, 1);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn draft_to_production_is_rejected_and_only_a_draft_is_editable() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_machine").await;
        guard(&w, "g", Some(w.a.org)).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let saved = svc
            .create(&actor, create(Some(w.a.org), "p", &["g"]))
            .await
            .unwrap();
        let id = saved.record.row.id;
        let refused = svc
            .set_status(
                &actor,
                id,
                saved.record.row.version,
                PolicyStatus::Production,
            )
            .await
            .unwrap_err();
        assert!(matches!(refused, PolicyError::Transition(_)));

        let published = svc
            .set_status(
                &actor,
                id,
                saved.record.row.version,
                PolicyStatus::Published,
            )
            .await
            .unwrap();
        let change = DraftChange {
            inherit: None,
            description: Some(Some("edited".to_owned())),
            add: None,
            remove: None,
            condition: None,
            pipeline: None,
        };
        assert_eq!(
            svc.patch(&actor, id, published.row.version, change)
                .await
                .unwrap_err(),
            PolicyError::NotDraft
        );
        let back = svc
            .set_status(&actor, id, published.row.version, PolicyStatus::Draft)
            .await
            .unwrap_err();
        assert!(
            matches!(back, PolicyError::Transition(_)),
            "published never goes back to draft"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn stale_if_match_is_rejected_and_a_patch_changes_only_what_it_names() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_stale").await;
        guard(&w, "g", Some(w.a.org)).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let saved = svc
            .create(
                &actor,
                CreatePolicy {
                    description: Some("kept".to_owned()),
                    ..create(Some(w.a.org), "p", &["g"])
                },
            )
            .await
            .unwrap();
        let id = saved.record.row.id;
        let version = saved.record.row.version;
        let patch = |description: &str| DraftChange {
            inherit: None,
            description: Some(Some(description.to_owned())),
            add: None,
            remove: None,
            condition: None,
            pipeline: None,
        };
        let edited = svc.patch(&actor, id, version, patch("new")).await.unwrap();
        assert_eq!(edited.record.description.as_deref(), Some("new"));
        assert_eq!(edited.record.row.add, strings(&["g"]));
        assert_eq!(
            svc.patch(&actor, id, version, patch("again"))
                .await
                .unwrap_err(),
            PolicyError::VersionConflict
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_admin_cannot_write_global_policy_or_global_attachment() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_global").await;
        guard(&w, "g", None).await;
        let svc = admin(&w);
        let org = org_admin(w.a.org);

        assert_eq!(
            svc.create(&org, create(None, "global-p", &["g"]))
                .await
                .unwrap_err(),
            PolicyError::Forbidden
        );
        let row = PolicyAttachmentRow {
            owner_org: None,
            policy: "global-p".to_owned(),
            global: true,
            teams: Vec::new(),
            keys: Vec::new(),
            models: Vec::new(),
            tags: Vec::new(),
            priority: None,
            is_default: false,
            scope_orgs: Vec::new(),
        };
        assert_eq!(
            svc.create_attachment(&org, row.clone()).await.unwrap_err(),
            PolicyError::Forbidden
        );
        let global = svc
            .create(&w.root, create(None, "global-p", &["g"]))
            .await
            .unwrap();
        promote(&svc, &w.root, global.record.row.id).await.unwrap();
        svc.create_attachment(&w.root, row).await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn another_orgs_policy_and_attachment_do_not_exist_for_an_org_admin() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_tenant").await;
        guard(&w, "g", Some(w.b.org)).await;
        let svc = admin(&w);
        let theirs = svc
            .create(&org_admin(w.b.org), create(Some(w.b.org), "p", &["g"]))
            .await
            .unwrap();
        let row = PolicyAttachmentRow {
            owner_org: Some(w.b.org),
            policy: "p".to_owned(),
            global: false,
            teams: Vec::new(),
            keys: Vec::new(),
            models: Vec::new(),
            tags: Vec::new(),
            priority: None,
            is_default: false,
            scope_orgs: Vec::new(),
        };
        promote(&svc, &org_admin(w.b.org), theirs.record.row.id)
            .await
            .unwrap();
        let attachment = svc
            .create_attachment(&org_admin(w.b.org), row)
            .await
            .unwrap();

        let mine = org_admin(w.a.org);
        assert_eq!(
            svc.get(&mine, theirs.record.row.id).await.unwrap_err(),
            PolicyError::NotFound
        );
        assert_eq!(
            svc.get(&mine, PolicyId::new(Ulid::new()))
                .await
                .unwrap_err(),
            PolicyError::NotFound,
            "a foreign id and an unknown id answer alike"
        );
        assert_eq!(
            svc.delete(&mine, theirs.record.row.id).await.unwrap_err(),
            PolicyError::NotFound
        );
        assert_eq!(
            svc.attachment(&mine, attachment.id).await.unwrap_err(),
            PolicyError::NotFound
        );
        assert!(svc.list(&mine).await.unwrap().is_empty());
        assert!(svc.attachments(&mine).await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn attachment_with_foreign_org_scope_is_422() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_scope").await;
        let svc = admin(&w);
        let row = PolicyAttachmentRow {
            owner_org: Some(w.a.org),
            policy: "p".to_owned(),
            global: false,
            teams: Vec::new(),
            keys: Vec::new(),
            models: Vec::new(),
            tags: Vec::new(),
            priority: None,
            is_default: false,
            scope_orgs: vec![w.b.org],
        };
        assert!(matches!(
            svc.create_attachment(&org_admin(w.a.org), row)
                .await
                .unwrap_err(),
            PolicyError::Invalid(_)
        ));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn policy_changes_bump_the_org_config_revision_in_the_same_transaction() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_revision").await;
        guard(&w, "g", Some(w.a.org)).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let revision = || async {
            let mut conn = w.pool.acquire().await.unwrap();
            read_all(&mut conn).await.unwrap()
        };
        let before = revision().await;
        let saved = svc
            .create(&actor, create(Some(w.a.org), "p", &["g"]))
            .await
            .unwrap();
        let after_create = revision().await;
        assert_ne!(
            before.get(&ConfigScope::Org(w.a.org)),
            after_create.get(&ConfigScope::Org(w.a.org))
        );
        assert_eq!(
            before.get(&ConfigScope::Org(w.b.org)),
            after_create.get(&ConfigScope::Org(w.b.org)),
            "another organization's revision does not move"
        );
        svc.set_status(
            &actor,
            saved.record.row.id,
            saved.record.row.version,
            PolicyStatus::Published,
        )
        .await
        .unwrap();
        assert_ne!(
            after_create.get(&ConfigScope::Org(w.a.org)),
            revision().await.get(&ConfigScope::Org(w.a.org))
        );

        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn estimate_impact_never_counts_other_orgs_requests() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_impact").await;
        for (org, team, key) in [(w.a.org, w.a.team, w.a.key), (w.b.org, w.b.team, w.b.key)] {
            for _ in 0..3 {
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
        let svc = admin(&w);
        let row = |owner: Option<OrgId>, tags: &[&str]| PolicyAttachmentRow {
            owner_org: owner,
            policy: "p".to_owned(),
            global: false,
            teams: Vec::new(),
            keys: Vec::new(),
            models: Vec::new(),
            tags: strings(tags),
            priority: None,
            is_default: false,
            scope_orgs: Vec::new(),
        };

        let mine = org_admin(w.a.org);
        let own = svc
            .estimate_impact(&mine, &row(Some(w.a.org), &["eu"]), 7)
            .await
            .unwrap();
        assert_eq!((own.requests, own.shapes), (3, 1));
        let nothing = svc
            .estimate_impact(&mine, &row(Some(w.a.org), &["us"]), 7)
            .await
            .unwrap();
        assert_eq!(nothing.requests, 0);
        assert_eq!(
            svc.estimate_impact(&mine, &row(Some(w.b.org), &["eu"]), 7)
                .await
                .unwrap_err(),
            PolicyError::Forbidden
        );
        let global_for_org_admin = svc.estimate_impact(&mine, &row(None, &["eu"]), 7).await;
        assert_eq!(global_for_org_admin.unwrap_err(), PolicyError::Forbidden);

        let everyone = svc
            .estimate_impact(&w.root, &row(None, &["eu"]), 7)
            .await
            .unwrap();
        assert_eq!(everyone.requests, 6);
        let listed = PolicyAttachmentRow {
            scope_orgs: vec![w.b.org],
            global: true,
            ..row(None, &["eu"])
        };
        assert_eq!(
            svc.estimate_impact(&w.root, &listed, 7)
                .await
                .unwrap()
                .requests,
            3,
            "a global attachment counts only the organizations it lists"
        );
        assert!(matches!(
            svc.estimate_impact(&mine, &row(Some(w.a.org), &[]), 0)
                .await
                .unwrap_err(),
            PolicyError::Invalid(_)
        ));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn unlicensed_direct_attachment_write_follows_the_gate_matrix() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_gate").await;
        let svc = bindings(&w);
        let org = org_admin(w.a.org);
        let team = PolicyHolder::Team(w.a.team);

        assert_eq!(
            svc.set(&org, team, strings(&["p"])).await.unwrap_err(),
            PolicyError::LicenseRequired {
                feature: FeatureId::ScopedPolicies
            }
        );
        assert_eq!(svc.get(&org, team).await.unwrap(), Vec::<String>::new());

        let license = w.kit.grant(&["scoped_policies"]).await;
        svc.set(&org, team, strings(&["p", "q"])).await.unwrap();
        assert_eq!(svc.get(&org, team).await.unwrap(), strings(&["p", "q"]));

        w.kit.applier().revoke(license).await;
        assert_eq!(
            svc.set(&org, team, strings(&["p", "q", "r"]))
                .await
                .unwrap_err(),
            PolicyError::LicenseRequired {
                feature: FeatureId::ScopedPolicies
            },
            "widening without a license is refused"
        );
        svc.set(&org, team, strings(&["p"])).await.unwrap();
        svc.set(&org, team, Vec::new()).await.unwrap();
        assert!(svc.get(&org, team).await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn project_and_user_bindings_are_written_read_and_bounded_by_role() {
    bounded(async {
        let mut w = GuardrailWorld::new("pol_admin_holders").await;
        w.kit.grant(&["scoped_policies"]).await;
        let svc = bindings(&w);
        let org = org_admin(w.a.org);
        let project = PolicyHolder::Project(w.a.project);
        svc.set(&org, project, strings(&["p"])).await.unwrap();
        assert_eq!(svc.get(&org, project).await.unwrap(), strings(&["p"]));

        let user = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email) VALUES ($1, 'holder@example.test')",
            to_uuid(user.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        let holder = PolicyHolder::User(user);
        svc.set(&w.root, holder, strings(&["u"])).await.unwrap();
        assert_eq!(svc.get(&w.root, holder).await.unwrap(), strings(&["u"]));
        assert_eq!(
            svc.set(&org, holder, strings(&["x"])).await.unwrap_err(),
            PolicyError::NotFound,
            "an organization's admin does not reach a user that has no organization"
        );

        let other = org_admin(w.b.org);
        assert_eq!(
            svc.set(&other, project, strings(&["x"])).await.unwrap_err(),
            PolicyError::NotFound,
            "another organization's project does not exist"
        );
        assert_eq!(
            svc.set(
                &org,
                PolicyHolder::Team(w.a.team),
                vec!["bad name".to_owned()]
            )
            .await
            .unwrap_err(),
            PolicyError::Invalid("a policy name is not valid, or too many are listed")
        );
        w.publish().await;
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_binding_changed_since_it_was_read_is_a_conflict_and_the_audit_holds_hashes_only() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_audit").await;
        w.kit.grant(&["scoped_policies"]).await;
        let svc = bindings(&w);
        let org = org_admin(w.a.org);
        let team = PolicyHolder::Team(w.a.team);
        svc.set(&org, team, strings(&["canary-policy-name"]))
            .await
            .unwrap();

        let repo = PgPolicyRepo::new(&w.pools);
        let audit = litellm_ports::tenancy::AuditEntry {
            id: litellm_domain::ids::EventId::new(Ulid::new()),
            actor_kind: litellm_ports::tenancy::AuditActorKind::System,
            actor_id: "test".to_owned(),
        };
        use litellm_ports::platform::PolicyBindingRepo;
        assert_eq!(
            repo.set_binding(&audit, team, &strings(&["stale"]), &strings(&["x"]))
                .await
                .unwrap_err(),
            PolicyAdminError::VersionConflict
        );
        let details = sqlx::query_scalar!(
            r#"SELECT details::text AS "d!" FROM audit_log WHERE action = 'policy.bind'"#
        )
        .fetch_all(&w.pool)
        .await
        .unwrap();
        assert_eq!(details.len(), 1);
        assert!(!details[0].contains("canary-policy-name"), "{}", details[0]);
        assert!(details[0].contains("hash_after"));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_production_version_cannot_be_deleted_and_a_deleted_one_is_gone() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_delete").await;
        guard(&w, "g", Some(w.a.org)).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let saved = svc
            .create(&actor, create(Some(w.a.org), "p", &["g"]))
            .await
            .unwrap();
        let id = saved.record.row.id;
        promote(&svc, &actor, id).await.unwrap();
        assert_eq!(
            svc.delete(&actor, id).await.unwrap_err(),
            PolicyError::ProductionDelete
        );
        let draft = svc
            .create(&actor, create(Some(w.a.org), "p", &["g"]))
            .await
            .unwrap();
        svc.delete(&actor, draft.record.row.id).await.unwrap();
        assert_eq!(
            svc.get(&actor, draft.record.row.id).await.unwrap_err(),
            PolicyError::NotFound
        );
        PolicyFixture::policy(
            &w.pool,
            &PolicySpec::production("other", Some(w.a.org), &["g"]),
        )
        .await
        .unwrap();
        w.close().await;
    })
    .await;
}

fn plain_row(owner: Option<OrgId>, policy: &str) -> PolicyAttachmentRow {
    PolicyAttachmentRow {
        owner_org: owner,
        policy: policy.to_owned(),
        global: owner.is_none(),
        teams: Vec::new(),
        keys: Vec::new(),
        models: Vec::new(),
        tags: Vec::new(),
        priority: None,
        is_default: false,
        scope_orgs: Vec::new(),
    }
}

#[tokio::test]
async fn an_attachment_needs_a_production_policy_the_owner_can_see() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_attach_production").await;
        guard(&w, "g", Some(w.a.org)).await;
        guard(&w, "global-g", None).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let draft = svc
            .create(&actor, create(Some(w.a.org), "p", &["g"]))
            .await
            .unwrap();
        assert_eq!(
            svc.create_attachment(&actor, plain_row(Some(w.a.org), "p"))
                .await
                .unwrap_err(),
            PolicyError::PolicyMissing
        );
        assert_eq!(
            svc.create_attachment(&actor, plain_row(Some(w.a.org), "nobody"))
                .await
                .unwrap_err(),
            PolicyError::PolicyMissing
        );
        promote(&svc, &actor, draft.record.row.id).await.unwrap();
        let made = svc
            .create_attachment(&actor, plain_row(Some(w.a.org), "p"))
            .await
            .unwrap();
        let other = svc
            .create(&actor, create(Some(w.a.org), "q", &["g"]))
            .await
            .unwrap();
        promote(&svc, &actor, other.record.row.id).await.unwrap();
        assert_eq!(
            svc.update_attachment(&actor, made.id, made.version, plain_row(None, "missing"))
                .await
                .unwrap_err(),
            PolicyError::PolicyMissing,
            "a change is held to the same rule"
        );

        let global = svc
            .create(&w.root, create(None, "gp", &["global-g"]))
            .await
            .unwrap();
        promote(&svc, &w.root, global.record.row.id).await.unwrap();
        svc.create_attachment(&actor, plain_row(Some(w.a.org), "gp"))
            .await
            .unwrap();
        assert_eq!(
            svc.create_attachment(&w.root, plain_row(None, "p"))
                .await
                .unwrap_err(),
            PolicyError::PolicyMissing,
            "a global attachment cannot name an organization's policy"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_seed_policy_cannot_be_changed_promoted_deleted_or_versioned() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_seed").await;
        guard(&w, "g", Some(w.a.org)).await;
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let saved = svc
            .create(&actor, create(Some(w.a.org), "p", &["g"]))
            .await
            .unwrap();
        let id = saved.record.row.id;
        sqlx::query!(
            "UPDATE policies SET managed_by = 'seed' WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        let version = saved.record.row.version;
        assert_eq!(
            svc.set_status(&actor, id, version, PolicyStatus::Published)
                .await
                .unwrap_err(),
            PolicyError::SeedManaged
        );
        let change = DraftChange {
            inherit: None,
            description: Some(None),
            add: None,
            remove: None,
            condition: None,
            pipeline: None,
        };
        assert_eq!(
            svc.patch(&actor, id, version, change).await.unwrap_err(),
            PolicyError::SeedManaged
        );
        assert_eq!(
            svc.delete(&actor, id).await.unwrap_err(),
            PolicyError::SeedManaged
        );
        assert_eq!(
            svc.create(&actor, create(Some(w.a.org), "p", &["g"]))
                .await
                .unwrap_err(),
            PolicyError::SeedManaged
        );
        svc.create(&actor, create(Some(w.a.org), "other", &["g"]))
            .await
            .unwrap();
        assert!(svc.get(&actor, id).await.unwrap().managed_by_seed);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn compare_resolves_and_overview_stay_inside_the_callers_organizations() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_reads").await;
        for name in ["g1", "g2"] {
            guard(&w, name, Some(w.a.org)).await;
        }
        let svc = admin(&w);
        let actor = org_admin(w.a.org);
        let base = svc
            .create(&actor, create(Some(w.a.org), "base", &["g1"]))
            .await
            .unwrap();
        promote(&svc, &actor, base.record.row.id).await.unwrap();
        let child = svc
            .create(
                &actor,
                CreatePolicy {
                    inherit: Some("base".to_owned()),
                    remove: strings(&["g1"]),
                    ..create(Some(w.a.org), "child", &["g2"])
                },
            )
            .await
            .unwrap();
        let resolved = svc
            .resolved_guardrails(&actor, child.record.row.id)
            .await
            .unwrap();
        assert_eq!(resolved.guardrails, strings(&["g2"]));
        assert_eq!(resolved.chain, strings(&["base", "child"]));

        let next = svc
            .create(&actor, create(Some(w.a.org), "base", &["g1", "g2"]))
            .await
            .unwrap();
        let comparison = svc
            .compare(&actor, base.record.row.id, next.record.row.id)
            .await
            .unwrap();
        assert_eq!(comparison.changed, ["guardrails_add"]);
        assert_eq!(
            svc.compare(&actor, base.record.row.id, child.record.row.id)
                .await
                .unwrap_err(),
            PolicyError::NotComparable
        );
        let stranger = org_admin(w.b.org);
        assert_eq!(
            svc.compare(&stranger, base.record.row.id, next.record.row.id)
                .await
                .unwrap_err(),
            PolicyError::NotFound
        );
        let mine = svc.overview(&actor).await.unwrap();
        assert_eq!(
            (
                mine.versions.draft,
                mine.versions.production,
                mine.attachments
            ),
            (2, 1, 0)
        );
        assert_eq!(svc.overview(&stranger).await.unwrap().versions.draft, 0);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn overview_counts_the_entities_that_carry_policies_directly() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_direct_counts").await;
        let svc = admin(&w);
        PolicyFixture::set_team(&w.pool, w.a.team.ulid(), &strings(&["p"]))
            .await
            .unwrap();
        PolicyFixture::set_team(&w.pool, w.b.team.ulid(), &strings(&["p"]))
            .await
            .unwrap();
        PolicyFixture::set_project(&w.pool, w.a.project.ulid(), &strings(&["p"]))
            .await
            .unwrap();
        PolicyFixture::set_key(&w.pool, w.a.key.ulid(), &strings(&["p"]))
            .await
            .unwrap();
        let mine = svc.overview(&org_admin(w.a.org)).await.unwrap();
        assert_eq!(
            (
                mine.direct.teams,
                mine.direct.projects,
                mine.direct.keys,
                mine.direct.users
            ),
            (1, 1, 1, 0)
        );
        let all = svc.overview(&w.root).await.unwrap();
        assert_eq!((all.direct.teams, all.direct.users), (2, 0));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_admin_write_only_key_reads_no_policy_overview_counts() {
    bounded(async {
        let w = GuardrailWorld::new("pol_admin_write_only_key").await;
        let svc = admin(&w);
        PolicyFixture::set_team(&w.pool, w.a.team.ulid(), &strings(&["p"]))
            .await
            .unwrap();
        svc.create(&org_admin(w.a.org), create(Some(w.a.org), "base", &["g1"]))
            .await
            .unwrap();
        let write_only = Actor {
            subject: Subject {
                caller: Caller::Key {
                    key: w.a.key,
                    owner_user: None,
                    scopes: [KeyScope::AdminWrite].into_iter().collect(),
                },
                grants: vec![RoleGrant {
                    role: Role::OrgAdmin,
                    scope: RoleScope::Org(w.a.org),
                }],
            },
            audit_id: "write-only-key".to_owned(),
        };
        assert_eq!(
            svc.overview(&write_only).await.unwrap_err(),
            PolicyError::Forbidden,
            "a key without admin:read reaches no organization, so it reads no counts"
        );
        assert!(svc.list(&write_only).await.unwrap().is_empty());
        assert!(svc.attachments(&write_only).await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

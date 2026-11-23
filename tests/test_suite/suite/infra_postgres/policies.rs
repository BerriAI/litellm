//! Policy persistence (plan P9 Task 11, design §8.23.2) on real PostgreSQL: what the configuration
//! snapshot carries per scope, the version read by id, and what a malformed stored row does.

use litellm_domain::ids::{OrgId, PolicyId};
use litellm_domain::platform::policy::condition::Condition;
use litellm_domain::platform::policy::pipeline::PipelineMode;
use litellm_domain::platform::policy::state::PolicyStatus;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::config::{PolicyConfigs, SnapshotError, SnapshotSource};
use litellm_ports::platform::{PolicyRepo, PolicyRepoError};
use litellm_test_suite::tenant::{AttachmentSpec, PolicyFixture, PolicySpec};
use litellm_util::secret::SecretValue;
use serde_json::json;
use ulid::Ulid;

use super::bounded;
use crate::support::guardrail_world::GuardrailWorld;

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn source(w: &GuardrailWorld) -> PgSnapshotSource {
    PgSnapshotSource::new(
        &w.pools,
        SecretValue::new(w.db.url()),
        format!("litellm-test-policies-listen-{}", Ulid::new()),
    )
}

fn production_names(configs: &PolicyConfigs) -> Vec<String> {
    let mut names: Vec<String> = configs
        .production
        .iter()
        .map(|row| row.name.clone())
        .collect();
    names.sort();
    names
}

#[tokio::test]
async fn snapshot_carries_production_versions_and_attachments_by_scope() {
    bounded(async {
        let w = GuardrailWorld::new("pg_policies_snapshot").await;
        let (a, b) = (w.a.org, w.b.org);
        PolicyFixture::policy(&w.pool, &PolicySpec::production("global-one", None, &["g"]))
            .await
            .unwrap();
        PolicyFixture::policy(&w.pool, &PolicySpec::production("a-one", Some(a), &["g"]))
            .await
            .unwrap();
        PolicyFixture::policy(
            &w.pool,
            &PolicySpec {
                version_no: 2,
                status: "draft".to_owned(),
                ..PolicySpec::production("a-one", Some(a), &["other"])
            },
        )
        .await
        .unwrap();
        PolicyFixture::policy(&w.pool, &PolicySpec::production("b-one", Some(b), &["g"]))
            .await
            .unwrap();
        let removed = PolicyFixture::policy(
            &w.pool,
            &PolicySpec::production("a-removed", Some(a), &["g"]),
        )
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE policies SET deleted_at = now() WHERE id = $1",
            to_uuid(removed.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        PolicyFixture::attach(
            &w.pool,
            &AttachmentSpec {
                global: true,
                scope_orgs: vec![b],
                ..AttachmentSpec::new("global-one", None)
            },
        )
        .await
        .unwrap();
        PolicyFixture::attach(
            &w.pool,
            &AttachmentSpec {
                teams: strings(&["team-*"]),
                tags: strings(&["eu"]),
                priority: Some(3),
                is_default: true,
                ..AttachmentSpec::new("a-one", Some(a))
            },
        )
        .await
        .unwrap();

        let data = source(&w).load_full().await.unwrap();
        assert_eq!(production_names(&data.global.policies), ["global-one"]);
        assert_eq!(production_names(&data.orgs[&a].policies), ["a-one"]);
        assert_eq!(production_names(&data.orgs[&b].policies), ["b-one"]);
        let own = &data.orgs[&a].policies.production[0];
        assert_eq!(
            (own.status, own.version_no, own.owner_org, own.add.clone()),
            (PolicyStatus::Production, 1, Some(a), strings(&["g"]))
        );

        let global = &data.global.policies.attachments;
        assert_eq!(global.len(), 1);
        assert_eq!(
            (
                global[0].global,
                global[0].scope_orgs.clone(),
                global[0].owner_org
            ),
            (true, vec![b], None)
        );
        let private = &data.orgs[&a].policies.attachments;
        assert_eq!(private.len(), 1);
        assert_eq!(
            (
                private[0].teams.clone(),
                private[0].tags.clone(),
                private[0].priority,
                private[0].is_default,
                private[0].owner_org
            ),
            (
                strings(&["team-*"]),
                strings(&["eu"]),
                Some(3),
                true,
                Some(a)
            )
        );
        assert!(data.orgs[&b].policies.attachments.is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn snapshot_decodes_the_stored_condition_and_pipeline() {
    bounded(async {
        let w = GuardrailWorld::new("pg_policies_decode").await;
        PolicyFixture::policy(
            &w.pool,
            &PolicySpec {
                condition: Some(json!({ "model": ["gpt-4o", "claude-.*"] })),
                pipeline: Some(json!({
                    "mode": "pre_call",
                    "steps": [{ "guardrail": "pii", "on_fail": "block" }]
                })),
                inherit: Some("parent".to_owned()),
                remove: strings(&["x"]),
                ..PolicySpec::production("full", Some(w.a.org), &["g"])
            },
        )
        .await
        .unwrap();
        let data = source(&w).load_full().await.unwrap();
        let row = &data.orgs[&w.a.org].policies.production[0];
        assert_eq!(
            row.condition,
            Some(Condition {
                model: Some(strings(&["gpt-4o", "claude-.*"])),
                cel: None
            })
        );
        let pipeline = row.pipeline.as_ref().unwrap();
        assert_eq!(pipeline.mode, PipelineMode::PreCall);
        assert_eq!(pipeline.steps[0].guardrail, "pii");
        assert_eq!(
            (row.inherit.as_deref(), row.remove.clone()),
            (Some("parent"), strings(&["x"]))
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_malformed_stored_policy_fails_the_load_and_names_the_table() {
    bounded(async {
        let w = GuardrailWorld::new("pg_policies_malformed").await;
        PolicyFixture::policy(
            &w.pool,
            &PolicySpec {
                pipeline: Some(json!({ "mode": "sideways", "steps": [] })),
                ..PolicySpec::production("broken", Some(w.a.org), &["g"])
            },
        )
        .await
        .unwrap();
        let error = source(&w).load_full().await.unwrap_err();
        assert!(
            matches!(
                &error,
                SnapshotError::Decode {
                    table: "policies",
                    ..
                }
            ),
            "{error:?}"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn version_reads_any_status_and_never_a_deleted_or_unknown_row() {
    bounded(async {
        let w = GuardrailWorld::new("pg_policies_version").await;
        let repo = PgPolicyRepo::new(&w.pools);
        let draft = PolicyFixture::policy(
            &w.pool,
            &PolicySpec {
                status: "draft".to_owned(),
                ..PolicySpec::production("d", Some(w.a.org), &["g"])
            },
        )
        .await
        .unwrap();
        let live = repo.version(draft).await.unwrap().unwrap();
        assert_eq!(
            (live.id, live.status, live.owner_org),
            (draft, PolicyStatus::Draft, Some(w.a.org))
        );

        sqlx::query!(
            "UPDATE policies SET deleted_at = now() WHERE id = $1",
            to_uuid(draft.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        assert_eq!(repo.version(draft).await.unwrap(), None);
        assert_eq!(
            repo.version(PolicyId::new(Ulid::new())).await.unwrap(),
            None
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_malformed_stored_version_is_corrupt_not_absent() {
    bounded(async {
        let w = GuardrailWorld::new("pg_policies_corrupt").await;
        let repo = PgPolicyRepo::new(&w.pools);
        let broken = PolicyFixture::policy(
            &w.pool,
            &PolicySpec {
                status: "draft".to_owned(),
                condition: Some(json!({ "unknown": 1 })),
                ..PolicySpec::production("c", Some(w.a.org), &["g"])
            },
        )
        .await
        .unwrap();
        assert_eq!(repo.version(broken).await, Err(PolicyRepoError::Corrupt));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn team_and_project_rows_carry_their_direct_policies() {
    bounded(async {
        let w = GuardrailWorld::new("pg_policies_direct").await;
        PolicyFixture::set_team(&w.pool, w.a.team.ulid(), &strings(&["t1", "t2"]))
            .await
            .unwrap();
        PolicyFixture::set_project(&w.pool, w.a.project.ulid(), &strings(&["p1"]))
            .await
            .unwrap();
        let data = source(&w).load_full().await.unwrap();
        let org: &OrgId = &w.a.org;
        let team = data.orgs[org]
            .teams
            .iter()
            .find(|t| t.id == w.a.team)
            .unwrap();
        let other = data.orgs[org]
            .teams
            .iter()
            .find(|t| t.id == w.a.other_team)
            .unwrap();
        let project = data.orgs[org]
            .projects
            .iter()
            .find(|p| p.id == w.a.project)
            .unwrap();
        assert_eq!(team.policies, strings(&["t1", "t2"]));
        assert!(other.policies.is_empty());
        assert_eq!(project.policies, strings(&["p1"]));
        w.close().await;
    })
    .await;
}

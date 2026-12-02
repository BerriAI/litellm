//! Guardrail rows in the configuration snapshot (plan Task 39; design §8.20.3): where each row
//! lands, how every column is decoded and which rows are refused.

use std::collections::BTreeSet;

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::OnFail;
use litellm_domain::guardrails::mounts::InstanceStatus;
use litellm_domain::ids::{GuardrailId, OrgId};
use litellm_domain::integrations::consent::DataCategory;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::config::{
    ConfigScope, ConfigSnapshotData, GuardrailConfigRow, GuardrailConsentRow, GuardrailMountRow,
    MountScope, SnapshotError, SnapshotSource,
};
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
use litellm_util::secret::SecretValue;
use serde_json::json;
use ulid::Ulid;

use crate::support::bounded;
use crate::support::guardrail_world::GuardrailWorld;

fn source(w: &GuardrailWorld) -> PgSnapshotSource {
    PgSnapshotSource::new(
        &w.pools,
        SecretValue::new(w.db.url()),
        format!("litellm-test-guardrail-loader-{}", Ulid::new()),
    )
}

async fn load(w: &GuardrailWorld) -> Result<ConfigSnapshotData, SnapshotError> {
    source(w).load_full().await
}

fn mounts_of(data: &ConfigSnapshotData, org: Option<OrgId>) -> BTreeSet<(MountScope, GuardrailId)> {
    let configs = match org {
        None => &data.global.guardrails,
        Some(org) => &data.orgs.get(&org).unwrap().guardrails,
    };
    configs
        .mounts
        .iter()
        .map(|m| (m.scope, m.guardrail))
        .collect()
}

#[tokio::test]
async fn instances_land_in_their_owners_scope_with_every_column_decoded() {
    bounded(async {
        let w = GuardrailWorld::new("gr_loader_columns").await;
        let mut wide = InstanceSpec::new("wide", "block_code_execution", None);
        wide.group_name = Some("replicas".to_owned());
        wide.default_on = true;
        wide.enforced = true;
        wide.priority = -2;
        wide.weight = 4;
        wide.modes = vec!["pre_call".to_owned(), "during_call".to_owned()];
        let wide = GuardrailFixture::instance(&w.pool, &wide).await.unwrap();
        sqlx::query!(
            "UPDATE guardrail_configs SET params = $2, stream_policy = 'holdback', \
             on_unreachable = 'fail_open', on_error = 'fail_closed', timeout_ms = 250, \
             num_retries = 3, run_in_parallel = true, scan_raw_request = true, in_spend = true, \
             logging_only = true, version = 7 \
             WHERE id = $1",
            to_uuid(wide.ulid()),
            json!({"languages": ["sh"]})
        )
        .execute(&w.pool)
        .await
        .unwrap();
        let mine = InstanceSpec::new("mine", "tool_permission", Some(w.a.org));
        let mine = GuardrailFixture::instance(&w.pool, &mine).await.unwrap();

        let data = load(&w).await.unwrap();
        assert_eq!(
            data.global.guardrails.instances,
            [GuardrailConfigRow {
                id: wide,
                name: "wide".to_owned(),
                driver: "block_code_execution".to_owned(),
                group_name: Some("replicas".to_owned()),
                modes: vec![Mode::PreCall, Mode::DuringCall],
                params: json!({"languages": ["sh"]}),
                credential_id: None,
                default_on: true,
                enforced: true,
                priority: -2,
                weight: 4,
                run_in_parallel: true,
                scan_raw_request: true,
                stream_policy: Some("holdback".to_owned()),
                on_unreachable: Some(OnFail::Open),
                on_error: Some(OnFail::Closed),
                timeout_ms: Some(250),
                num_retries: Some(3),
                in_spend: Some(true),
                logging_only: true,
                owner_org: None,
                status: InstanceStatus::Active,
                version: 7,
            }]
        );
        let own = &data.orgs.get(&w.a.org).unwrap().guardrails.instances;
        assert_eq!(own.iter().map(|r| r.id).collect::<Vec<_>>(), [mine]);
        assert_eq!(own.first().unwrap().owner_org, Some(w.a.org));
        assert!(
            data.orgs
                .get(&w.b.org)
                .unwrap()
                .guardrails
                .instances
                .is_empty()
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn mounts_live_in_the_scope_of_the_entity_they_are_attached_to() {
    bounded(async {
        let w = GuardrailWorld::new("gr_loader_mounts").await;
        let shared = InstanceSpec::new("shared", "block_code_execution", None);
        let shared = GuardrailFixture::instance(&w.pool, &shared).await.unwrap();
        for (kind, scope) in [
            ("org", w.a.org.ulid()),
            ("team", w.a.team.ulid()),
            ("project", w.a.project.ulid()),
            ("key", w.b.key.ulid()),
            ("model_group", w.group.ulid()),
            ("deployment", w.deployment.ulid()),
        ] {
            GuardrailFixture::mount(&w.pool, kind, scope, shared)
                .await
                .unwrap();
        }

        let data = load(&w).await.unwrap();
        assert_eq!(
            mounts_of(&data, Some(w.a.org)),
            BTreeSet::from([
                (MountScope::Org(w.a.org), shared),
                (MountScope::Team(w.a.team), shared),
                (MountScope::Project(w.a.project), shared),
            ])
        );
        assert_eq!(
            mounts_of(&data, Some(w.b.org)),
            BTreeSet::from([(MountScope::Key(w.b.key), shared)])
        );
        assert_eq!(
            mounts_of(&data, None),
            BTreeSet::from([
                (MountScope::ModelGroup(w.group), shared),
                (MountScope::Deployment(w.deployment), shared),
            ])
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_mount_whose_entity_is_gone_is_left_out() {
    bounded(async {
        let w = GuardrailWorld::new("gr_loader_dangling").await;
        let shared = InstanceSpec::new("shared", "block_code_execution", None);
        let shared = GuardrailFixture::instance(&w.pool, &shared).await.unwrap();
        for kind in ["org", "team", "project", "key", "model_group", "deployment"] {
            GuardrailFixture::mount(&w.pool, kind, Ulid::new(), shared)
                .await
                .unwrap();
        }
        let data = load(&w).await.unwrap();
        assert!(mounts_of(&data, None).is_empty());
        assert!(mounts_of(&data, Some(w.a.org)).is_empty());
        assert!(mounts_of(&data, Some(w.b.org)).is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn consents_are_read_per_organization_for_guardrail_targets_only() {
    bounded(async {
        let w = GuardrailWorld::new("gr_loader_consents").await;
        let shared = InstanceSpec::new("shared", "block_code_execution", None);
        let shared = GuardrailFixture::instance(&w.pool, &shared).await.unwrap();
        GuardrailFixture::consent(&w.pool, w.a.org, shared, &["content", "tools"])
            .await
            .unwrap();
        sqlx::query!(
            "INSERT INTO plugin_consents (org_id, target_kind, target_id, data_categories, consented_by) \
             VALUES ($1, 'integration', $2, '{content}', 'test')",
            to_uuid(w.b.org.ulid()),
            to_uuid(shared.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();

        let data = load(&w).await.unwrap();
        assert_eq!(
            data.orgs.get(&w.a.org).unwrap().guardrails.consents,
            [GuardrailConsentRow {
                guardrail: shared,
                categories: BTreeSet::from([DataCategory::Content, DataCategory::Tools]),
            }]
        );
        assert!(data.orgs.get(&w.b.org).unwrap().guardrails.consents.is_empty());
        assert!(data.global.guardrails.consents.is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_organization_scope_load_reads_only_its_own_guardrail_rows() {
    bounded(async {
        let w = GuardrailWorld::new("gr_loader_partial").await;
        let global = InstanceSpec::new("global", "block_code_execution", None);
        let global = GuardrailFixture::instance(&w.pool, &global).await.unwrap();
        let own = InstanceSpec::new("own", "block_code_execution", Some(w.a.org));
        let own = GuardrailFixture::instance(&w.pool, &own).await.unwrap();
        GuardrailFixture::mount(&w.pool, "team", w.a.team.ulid(), global)
            .await
            .unwrap();
        GuardrailFixture::mount(&w.pool, "model_group", w.group.ulid(), own)
            .await
            .unwrap();

        let partial = source(&w)
            .load_scopes(&BTreeSet::from([ConfigScope::Org(w.a.org)]))
            .await
            .unwrap();
        assert!(partial.global.is_none());
        let config = partial.orgs.get(&w.a.org).unwrap().as_ref().unwrap();
        assert_eq!(
            config
                .guardrails
                .instances
                .iter()
                .map(|r| r.id)
                .collect::<Vec<_>>(),
            [own]
        );
        assert_eq!(
            config.guardrails.mounts,
            [GuardrailMountRow {
                scope: MountScope::Team(w.a.team),
                guardrail: global,
            }]
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_row_that_does_not_decode_is_refused_with_its_id() {
    bounded(async {
        let w = GuardrailWorld::new("gr_loader_decode").await;
        let broken = InstanceSpec::new("broken", "block_code_execution", None);
        let broken = GuardrailFixture::instance(&w.pool, &broken).await.unwrap();
        let id = to_uuid(broken.ulid());
        let decode = |reason: &str| {
            Err(SnapshotError::Decode {
                table: "guardrail_configs",
                id: broken.to_string(),
                reason: reason.to_owned(),
            })
        };

        sqlx::query!(
            "UPDATE guardrail_configs SET modes = '{pre_call,bogus}' WHERE id = $1",
            id
        )
        .execute(&w.pool)
        .await
        .unwrap();
        assert_eq!(load(&w).await.map(drop), decode("mode bogus"));
        sqlx::query!(
            "UPDATE guardrail_configs SET modes = '{pre_call}' WHERE id = $1",
            id
        )
        .execute(&w.pool)
        .await
        .unwrap();

        sqlx::query!(
            "UPDATE guardrail_configs SET on_unreachable = 'maybe' WHERE id = $1",
            id
        )
        .execute(&w.pool)
        .await
        .unwrap();
        assert_eq!(load(&w).await.map(drop), decode("on_unreachable maybe"));
        sqlx::query!(
            "UPDATE guardrail_configs SET on_unreachable = NULL, on_error = 'later' WHERE id = $1",
            id
        )
        .execute(&w.pool)
        .await
        .unwrap();
        assert_eq!(load(&w).await.map(drop), decode("on_error later"));
        sqlx::query!(
            "UPDATE guardrail_configs SET on_error = NULL, weight = -1 WHERE id = $1",
            id
        )
        .execute(&w.pool)
        .await
        .unwrap();
        assert_eq!(load(&w).await.map(drop), decode("weight -1"));
        sqlx::query!(
            "UPDATE guardrail_configs SET weight = 1, num_retries = 300 WHERE id = $1",
            id
        )
        .execute(&w.pool)
        .await
        .unwrap();
        assert_eq!(load(&w).await.map(drop), decode("num_retries 300"));
        sqlx::query!(
            "UPDATE guardrail_configs SET num_retries = 2 WHERE id = $1",
            id
        )
        .execute(&w.pool)
        .await
        .unwrap();
        assert!(load(&w).await.is_ok());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_unknown_data_category_in_a_consent_is_refused() {
    bounded(async {
        let w = GuardrailWorld::new("gr_loader_category").await;
        let shared = InstanceSpec::new("shared", "block_code_execution", None);
        let shared = GuardrailFixture::instance(&w.pool, &shared).await.unwrap();
        GuardrailFixture::consent(&w.pool, w.a.org, shared, &["content", "telepathy"])
            .await
            .unwrap();
        assert_eq!(
            load(&w).await.map(drop),
            Err(SnapshotError::Decode {
                table: "plugin_consents",
                id: shared.to_string(),
                reason: "data category telepathy".to_owned(),
            })
        );
        w.close().await;
    })
    .await;
}

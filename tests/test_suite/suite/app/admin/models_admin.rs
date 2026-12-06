//! Model group and deployment use cases (plan P10 Task 16; design §8.11.4, §6.3) over real
//! PostgreSQL: who may write which owner's rows, what a write validates, what it leaves behind.

use std::collections::{BTreeMap, BTreeSet};

use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::models::{DeploymentPatch, GroupPatch, ProbeTarget};
use litellm_domain::admission::models::{ModelGroupKind, WildcardPolicy};
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::policy::{DeploymentParams, Endpoint, FailedJobBilling};
use litellm_domain::usage::detail::EndpointFamily;
use litellm_test_suite::http_fixture::HttpFixture;
use rust_decimal::Decimal;
use serde_json::json;
use ulid::Ulid;

use super::model_rig::{Rig, VIDEO_MODEL, deployment_draft, group_draft, url};

fn paths(failure: &AdminFailure) -> Vec<String> {
    match failure {
        AdminFailure::Validation { fields } => fields.iter().map(|f| f.path.clone()).collect(),
        other => panic!("not a validation failure: {other:?}"),
    }
}

fn rename(name: &str) -> GroupPatch {
    GroupPatch {
        name: Some(name.to_owned()),
        ..GroupPatch::default()
    }
}

#[tokio::test]
async fn org_admin_manages_private_groups_not_global_and_global_by_platform_only() {
    let rig = Rig::new("models_scope", false).await;
    let private = rig.group(&rig.admin_a, Some(rig.org_a), "private-a").await;
    let global = rig.group(&rig.root, None, "global-1").await;

    // Creation: an organization's administrator creates for its own organization only.
    for (by, owner) in [
        (&rig.admin_a, Some(rig.org_b)),
        (&rig.admin_a, None),
        (&rig.member, Some(rig.org_a)),
        (&rig.viewer, Some(rig.org_a)),
    ] {
        assert_eq!(
            rig.models
                .create_group(by, group_draft(owner, "refused"))
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
    }

    // Reads of rows the caller may not see look like missing rows.
    assert_eq!(
        rig.models
            .get_group(&rig.admin_a, global.id)
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    assert_eq!(
        rig.models
            .get_group(&rig.admin_b, private.id)
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    assert_eq!(
        rig.models
            .get_group(&rig.member, private.id)
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );

    // Writes to rows of another owner, and to rows that do not exist, are refused alike; only a
    // platform-wide writer learns a row is missing.
    assert_eq!(
        rig.models
            .update_group(&rig.admin_a, global.id, 1, rename("x"))
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        rig.models
            .update_group(&rig.admin_b, private.id, 1, rename("x"))
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        rig.models
            .delete_group(&rig.admin_b, private.id)
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    let missing = ModelGroupId::new(Ulid::new());
    assert_eq!(
        rig.models
            .update_group(&rig.admin_a, missing, 1, rename("x"))
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        rig.models
            .update_group(&rig.root, missing, 1, rename("x"))
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );

    // Lists show each caller its own scope.
    let ids = |rows: Vec<litellm_app::admin::models::GroupRecord>| -> BTreeSet<ModelGroupId> {
        rows.into_iter().map(|g| g.id).collect()
    };
    assert_eq!(
        ids(rig
            .models
            .list_groups(&rig.admin_a, None, 50)
            .await
            .unwrap()),
        BTreeSet::from([private.id])
    );
    assert_eq!(
        ids(rig.models.list_groups(&rig.root, None, 50).await.unwrap()),
        BTreeSet::from([private.id, global.id])
    );
    assert!(
        rig.models
            .list_groups(&rig.member, None, 50)
            .await
            .unwrap()
            .is_empty()
    );

    // The owner edits and the platform edits anything; the global group is the platform's.
    let renamed = rig
        .models
        .update_group(&rig.admin_a, private.id, 1, rename("private-a2"))
        .await
        .unwrap();
    assert_eq!((renamed.name.as_str(), renamed.version), ("private-a2", 2));
    assert_eq!(
        rig.models
            .update_group(&rig.root, global.id, 1, rename("global-2"))
            .await
            .unwrap()
            .version,
        2
    );
    // A stale version is a conflict, not a lost update.
    assert_eq!(
        rig.models
            .update_group(&rig.admin_a, private.id, 1, rename("late"))
            .await
            .unwrap_err(),
        AdminFailure::VersionConflict
    );
    // A private group is never public; a group never changes kind.
    let public = GroupPatch {
        public: Some(true),
        ..GroupPatch::default()
    };
    assert_eq!(
        paths(
            &rig.models
                .update_group(&rig.admin_a, private.id, 2, public)
                .await
                .unwrap_err()
        ),
        ["public"]
    );
}

#[tokio::test]
async fn k8s_service_endpoint_is_platform_only_and_global_only() {
    let rig = Rig::new("models_k8s", false).await;
    let k8s: Endpoint = serde_json::from_value(json!({
        "kind": "k8s_service", "scheme": "http", "service_host": "models.ns.svc.cluster.local",
        "port": 8080, "allowed_cidrs": ["10.0.0.0/8"]
    }))
    .unwrap();
    let global = rig.group(&rig.root, None, "global").await;
    let private = rig.group(&rig.admin_a, Some(rig.org_a), "private").await;
    let mut draft = deployment_draft(global.id, "https://unused.example.com");
    draft.endpoint = k8s.clone();
    // An organization's administrator cannot write the global group's deployments at all.
    assert_eq!(
        rig.models
            .create_deployment(&rig.admin_a, draft.clone())
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    rig.models
        .create_deployment(&rig.root, draft)
        .await
        .unwrap();
    // A private deployment never has one, whoever writes it.
    let mut private_draft = deployment_draft(private.id, "https://unused.example.com");
    private_draft.endpoint = k8s;
    for by in [&rig.admin_a, &rig.root] {
        assert_eq!(
            paths(
                &rig.models
                    .create_deployment(by, private_draft.clone())
                    .await
                    .unwrap_err()
            ),
            ["endpoint"]
        );
    }
}

#[tokio::test]
async fn org_deployment_to_private_address_is_refused_at_write() {
    let rig = Rig::new("models_private_address", false).await;
    let private = rig.group(&rig.admin_a, Some(rig.org_a), "private").await;
    for refused in [
        "http://127.0.0.1:11434",
        "http://10.1.2.3/v1",
        "http://192.168.0.9",
        "http://169.254.169.254/latest/meta-data",
        "http://100.64.0.1",
        "http://[::1]:8080",
        "http://localhost:8080",
    ] {
        let failure = rig
            .models
            .create_deployment(&rig.admin_a, deployment_draft(private.id, refused))
            .await
            .unwrap_err();
        assert_eq!(paths(&failure), ["endpoint"], "{refused} was accepted");
    }
    // The platform may point a global deployment at an internal address.
    let global = rig.group(&rig.root, None, "global").await;
    rig.models
        .create_deployment(
            &rig.root,
            deployment_draft(global.id, "http://127.0.0.1:11434"),
        )
        .await
        .unwrap();
    // A public address is accepted for the organization.
    rig.models
        .create_deployment(
            &rig.admin_a,
            deployment_draft(private.id, "https://93.184.216.34/v1"),
        )
        .await
        .unwrap();
    // The same refusal on update.
    let row = rig
        .models
        .list_deployments(&rig.admin_a, Some(private.id), None, 10)
        .await
        .unwrap()
        .remove(0);
    let patch = DeploymentPatch {
        endpoint: Some(url("http://10.0.0.1")),
        ..DeploymentPatch::default()
    };
    assert_eq!(
        paths(
            &rig.models
                .update_deployment(&rig.admin_a, row.id, row.version, patch)
                .await
                .unwrap_err()
        ),
        ["endpoint"]
    );
}

#[tokio::test]
async fn org_test_connection_to_private_address_is_refused() {
    let rig = Rig::new("models_probe_private", false).await;
    let upstream = HttpFixture::start(None).await.unwrap();
    for refused in [
        "http://10.0.0.5:11434".to_owned(),
        format!("http://127.0.0.1:{}/", upstream.port()),
    ] {
        let failure = rig
            .models
            .test_connection(
                &rig.admin_a,
                ProbeTarget::Draft {
                    owner_org: Some(rig.org_a),
                    provider: "ollama".to_owned(),
                    endpoint: url(&refused),
                    credential_secret: None,
                },
            )
            .await
            .unwrap_err();
        assert_eq!(paths(&failure), ["endpoint"], "{refused} was probed");
    }
    assert_eq!(upstream.connections(), 0, "nothing connected");
    // Another organization's administrator cannot probe on this organization's behalf.
    assert_eq!(
        rig.models
            .test_connection(
                &rig.admin_b,
                ProbeTarget::Draft {
                    owner_org: Some(rig.org_a),
                    provider: "ollama".to_owned(),
                    endpoint: url("https://93.184.216.34"),
                    credential_secret: None,
                },
            )
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
}

#[tokio::test]
async fn test_connection_never_follows_a_redirect() {
    let rig = Rig::new("models_probe_redirect", false).await;
    let target = HttpFixture::start(None).await.unwrap();
    let redirecting = HttpFixture::start(Some(format!("http://127.0.0.1:{}/", target.port())))
        .await
        .unwrap();
    let probe = |path: &str| ProbeTarget::Draft {
        owner_org: None,
        provider: "ollama".to_owned(),
        endpoint: url(&format!("http://127.0.0.1:{}{path}", redirecting.port())),
        credential_secret: None,
    };
    let answered = rig
        .models
        .test_connection(&rig.root, probe("/redirect"))
        .await
        .unwrap();
    assert_eq!((answered.reachable, answered.status), (true, Some(302)));
    assert_eq!(target.connections(), 0, "the redirect was not followed");
    let plain = rig
        .models
        .test_connection(&rig.root, probe("/"))
        .await
        .unwrap();
    assert_eq!(plain.status, Some(200));
    // A saved deployment is checked the same way.
    let global = rig.group(&rig.root, None, "global").await;
    let saved = rig
        .models
        .create_deployment(
            &rig.root,
            deployment_draft(
                global.id,
                &format!("http://127.0.0.1:{}/redirect", redirecting.port()),
            ),
        )
        .await
        .unwrap();
    let summary = rig
        .models
        .test_connection(&rig.root, ProbeTarget::Saved(saved.id))
        .await
        .unwrap();
    assert_eq!(summary.status, Some(302));
    assert_eq!(target.connections(), 0);
}

#[tokio::test]
async fn ptu_and_tpm_must_be_positive_and_schema_check_maps_to_validation() {
    let rig = Rig::new("models_positive", false).await;
    let global = rig.group(&rig.root, None, "global").await;
    let mut draft = deployment_draft(global.id, "https://api.example.com");
    draft.ptu_count = Some(0);
    draft.tpm = Some(0);
    draft.rpm = Some(0);
    draft.cost_per_ptu_per_hour = Some(Decimal::new(-1, 0));
    assert_eq!(
        paths(
            &rig.models
                .create_deployment(&rig.root, draft)
                .await
                .unwrap_err()
        ),
        ["rpm", "tpm", "ptu_count", "cost_per_ptu_per_hour"].map(str::to_owned)
    );
    // A valid capacity is stored.
    let mut ok = deployment_draft(global.id, "https://api.example.com");
    ok.ptu_count = Some(2);
    ok.tpm = Some(100_000);
    ok.rpm = Some(600);
    ok.cost_per_ptu_per_hour = Some(Decimal::new(125, 2));
    let row = rig.models.create_deployment(&rig.root, ok).await.unwrap();
    assert_eq!(
        (row.ptu_count, row.tpm, row.rpm),
        (Some(2), Some(100_000), Some(600))
    );
    // The embeddings batch may only lower what the adapter takes.
    let mut batch = deployment_draft(global.id, "https://api.example.com");
    batch.params = DeploymentParams {
        embeddings_max_batch: std::num::NonZeroU32::new(101),
        ..DeploymentParams::default()
    };
    assert_eq!(
        paths(
            &rig.models
                .create_deployment(&rig.root, batch)
                .await
                .unwrap_err()
        ),
        ["params.embeddings_max_batch"]
    );
}

/// Ruling 132: a declared realtime transcription model without a price is refused at write.
#[tokio::test]
async fn realtime_transcription_model_without_price_is_validation_error() {
    let unpriced = Rig::new("models_transcription_unpriced", false).await;
    let group = unpriced.group(&unpriced.root, None, "global").await;
    let mut draft = deployment_draft(group.id, "https://api.example.com");
    draft.params = DeploymentParams {
        realtime_transcription_models: BTreeSet::from(["gpt-4o-transcribe".to_owned()]),
        ..DeploymentParams::default()
    };
    let refused = unpriced
        .models
        .create_deployment(&unpriced.root, draft.clone())
        .await
        .unwrap_err();
    assert!(
        paths(&refused)
            .iter()
            .any(|path| path == "params.realtime_transcription_models"),
        "{:?}",
        paths(&refused)
    );
    let priced = Rig::new("models_transcription_priced", true).await;
    let group = priced.group(&priced.root, None, "global").await;
    draft.group = group.id;
    priced
        .models
        .create_deployment(&priced.root, draft)
        .await
        .unwrap();
}

#[tokio::test]
async fn extra_endpoint_without_price_is_validation_error() {
    let unpriced = Rig::new("models_unpriced", false).await;
    let group = unpriced.group(&unpriced.root, None, "global").await;
    let mut draft = deployment_draft(group.id, "https://api.example.com");
    draft.params = DeploymentParams {
        extra_endpoints: BTreeSet::from([EndpointFamily::Images]),
        ..DeploymentParams::default()
    };
    assert_eq!(
        paths(
            &unpriced
                .models
                .create_deployment(&unpriced.root, draft.clone())
                .await
                .unwrap_err()
        ),
        ["params.extra_endpoints"]
    );
    let priced = Rig::new("models_priced", true).await;
    let group = priced.group(&priced.root, None, "global").await;
    draft.group = group.id;
    priced
        .models
        .create_deployment(&priced.root, draft)
        .await
        .unwrap();
}

#[tokio::test]
async fn credential_origin_binding_rejects_foreign_origin() {
    let rig = Rig::new("models_binding", false).await;
    let private = rig.group(&rig.admin_a, Some(rig.org_a), "private").await;
    let bound = rig
        .api_key_credential(
            &rig.admin_a,
            Some(rig.org_a),
            "bound",
            Some("openai"),
            &["https://api.example.com"],
        )
        .await;
    let mut draft = deployment_draft(private.id, "https://other.example.org/v1");
    draft.credential = Some(bound);
    assert_eq!(
        paths(
            &rig.models
                .create_deployment(&rig.admin_a, draft.clone())
                .await
                .unwrap_err()
        ),
        ["credential_id"]
    );
    // The provider the credential is bound to counts, aliases resolved.
    draft.endpoint = url("https://api.example.com/v1");
    draft.provider = "ollama".to_owned();
    assert_eq!(
        paths(
            &rig.models
                .create_deployment(&rig.admin_a, draft.clone())
                .await
                .unwrap_err()
        ),
        ["credential_id"]
    );
    draft.provider = "aiohttp_openai".to_owned();
    let row = rig
        .models
        .create_deployment(&rig.admin_a, draft)
        .await
        .unwrap();
    assert_eq!(row.provider, "openai", "an alias is stored as its provider");
    // An organization never uses a global credential, nor another organization's.
    let global_credential = rig
        .api_key_credential(&rig.root, None, "platform-key", None, &[])
        .await;
    let foreign = rig
        .api_key_credential(&rig.admin_b, Some(rig.org_b), "foreign", None, &[])
        .await;
    for credential in [global_credential, foreign] {
        let mut refused = deployment_draft(private.id, "https://api.example.com");
        refused.credential = Some(credential);
        assert_eq!(
            paths(
                &rig.models
                    .create_deployment(&rig.admin_a, refused)
                    .await
                    .unwrap_err()
            ),
            ["credential_id"]
        );
    }
    // And a global deployment never uses an organization's credential.
    let global = rig.group(&rig.root, None, "global").await;
    let mut cross = deployment_draft(global.id, "https://api.example.com");
    cross.credential = Some(bound);
    assert_eq!(
        paths(
            &rig.models
                .create_deployment(&rig.root, cross)
                .await
                .unwrap_err()
        ),
        ["credential_id"]
    );
}

fn reserving(classes: &[(&str, i64)]) -> GroupAdmission {
    GroupAdmission {
        priority_reservation: classes
            .iter()
            .map(|(class, tenths)| ((*class).to_owned(), Decimal::new(*tenths, 1)))
            .collect::<BTreeMap<_, _>>(),
        ..GroupAdmission::default()
    }
}

#[tokio::test]
async fn admission_write_is_gated_narrowing_allowed() {
    let rig = Rig::new("models_admission_gate", false).await;
    // Without the license a first reservation is refused.
    let mut draft = group_draft(None, "reserved");
    draft.admission = reserving(&[("gold", 4)]);
    assert!(matches!(
        rig.models.create_group(&rig.root, draft).await.unwrap_err(),
        AdminFailure::LicenseRequired { .. }
    ));
    // A group that already holds reservations (stored while a license was in force).
    let group = rig.group(&rig.root, None, "reserved").await;
    sqlx::query!(
        "UPDATE model_groups SET admission = $2 WHERE id = $1",
        litellm_infra_postgres::ids::to_uuid(group.id.ulid()),
        serde_json::to_value(reserving(&[("gold", 4), ("silver", 2)])).unwrap()
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    let patch = |admission| GroupPatch {
        admission: Some(admission),
        ..GroupPatch::default()
    };
    // Widening is refused, narrowing and removing pass.
    assert!(matches!(
        rig.models
            .update_group(
                &rig.root,
                group.id,
                1,
                patch(reserving(&[("gold", 4), ("silver", 2), ("bronze", 1)]))
            )
            .await
            .unwrap_err(),
        AdminFailure::LicenseRequired { .. }
    ));
    let narrowed = rig
        .models
        .update_group(&rig.root, group.id, 1, patch(reserving(&[("gold", 4)])))
        .await
        .unwrap();
    assert_eq!(narrowed.version, 2);
    let removed = rig
        .models
        .update_group(&rig.root, group.id, 2, patch(GroupAdmission::default()))
        .await
        .unwrap();
    assert!(removed.admission.priority_reservation.is_empty());
}

#[tokio::test]
async fn write_bumps_scope_revision_and_snapshot_follows() {
    let rig = Rig::new("models_revision", false).await;
    let (org_before, global_before) = (
        rig.revision(Some(rig.org_a)).await,
        rig.revision(None).await,
    );
    let private = rig.group(&rig.admin_a, Some(rig.org_a), "private").await;
    assert_eq!(rig.revision(Some(rig.org_a)).await, org_before + 1);
    assert_eq!(
        rig.revision(None).await,
        global_before,
        "another scope is untouched"
    );
    let deployment = rig
        .models
        .create_deployment(
            &rig.admin_a,
            deployment_draft(private.id, "https://api.example.com"),
        )
        .await
        .unwrap();
    assert_eq!(rig.revision(Some(rig.org_a)).await, org_before + 2);
    rig.models
        .set_enabled(&rig.admin_a, deployment.id, None, false)
        .await
        .unwrap();
    assert_eq!(rig.revision(Some(rig.org_a)).await, org_before + 3);
    rig.group(&rig.root, None, "global").await;
    assert_eq!(rig.revision(None).await, global_before + 1);
    // The configuration the data plane loads next holds the writes.
    let snapshot = rig.snapshot().await;
    let org = &snapshot.orgs[&rig.org_a];
    assert_eq!(
        org.model_groups
            .iter()
            .map(|g| g.name.as_str())
            .collect::<Vec<_>>(),
        ["private"]
    );
    assert_eq!(org.deployments.len(), 1);
    assert!(
        !org.deployments[0].enabled,
        "the disable is in the snapshot"
    );
    assert_eq!(
        snapshot
            .global
            .model_groups
            .iter()
            .map(|g| g.name.as_str())
            .collect::<Vec<_>>(),
        ["global"]
    );
    let actions = rig.audit_actions().await;
    for expected in [
        "model_group.create",
        "deployment.create",
        "deployment.disable",
    ] {
        assert!(
            actions.iter().any(|a| a == expected),
            "no {expected} in {actions:?}"
        );
    }
    // A refused write leaves no revision and no audit row behind.
    let revision = rig.revision(Some(rig.org_a)).await;
    let audited = rig.audit_actions().await.len();
    rig.models
        .create_deployment(
            &rig.admin_a,
            deployment_draft(private.id, "http://10.0.0.1"),
        )
        .await
        .unwrap_err();
    assert_eq!(rig.revision(Some(rig.org_a)).await, revision);
    assert_eq!(rig.audit_actions().await.len(), audited);
}

#[tokio::test]
async fn delete_global_group_referenced_by_fallback_is_refused() {
    let rig = Rig::new("models_delete_fallback", false).await;
    let primary = rig.group(&rig.root, None, "primary").await;
    let backup = rig.group(&rig.root, None, "backup").await;
    rig.models
        .create_deployment(
            &rig.root,
            deployment_draft(backup.id, "https://api.example.com"),
        )
        .await
        .unwrap();
    let draft = litellm_app::admin::routing::FallbackDraft {
        generic: vec![litellm_app::admin::routing::GroupRef::Id(backup.id)],
        ..Default::default()
    };
    rig.routing
        .put_fallbacks(&rig.root, primary.id, 1, draft)
        .await
        .unwrap();
    assert_eq!(
        rig.models
            .delete_group(&rig.root, backup.id)
            .await
            .unwrap_err(),
        AdminFailure::CascadeConflict {
            kind: "fallback".to_owned(),
            count: 1
        }
    );
    // Once no chain names it the group goes, with its deployments.
    rig.routing
        .put_fallbacks(&rig.root, primary.id, 2, Default::default())
        .await
        .unwrap();
    rig.models.delete_group(&rig.root, backup.id).await.unwrap();
    assert!(
        rig.models
            .list_deployments(&rig.root, Some(backup.id), None, 10)
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        rig.models
            .get_group(&rig.root, backup.id)
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
}

/// Design §8.3 and §8.23.18, ruling 126: a group a budget chain names is referenced like one any
/// other chain names; the chain round-trips through the fallbacks resource.
#[tokio::test]
async fn delete_group_named_only_by_a_budget_chain_is_refused() {
    let rig = Rig::new("models_delete_budget_fallback", false).await;
    let primary = rig.group(&rig.root, None, "primary").await;
    let backup = rig.group(&rig.root, None, "backup").await;
    let draft = litellm_app::admin::routing::FallbackDraft {
        budget: vec![litellm_app::admin::routing::GroupRef::Name(
            "backup".to_owned(),
        )],
        ..Default::default()
    };
    let (chains, _) = rig
        .routing
        .put_fallbacks(&rig.root, primary.id, 1, draft)
        .await
        .unwrap();
    assert_eq!(chains.budget, vec![backup.id]);
    assert!(chains.generic.is_empty());
    assert_eq!(
        rig.models
            .delete_group(&rig.root, backup.id)
            .await
            .unwrap_err(),
        AdminFailure::CascadeConflict {
            kind: "fallback".to_owned(),
            count: 1
        }
    );
}

#[tokio::test]
async fn alias_collision_with_another_group_is_refused() {
    let rig = Rig::new("models_alias", false).await;
    let mut first = group_draft(Some(rig.org_a), "alpha");
    first.aliases = vec!["fast".to_owned()];
    let alpha = rig.models.create_group(&rig.admin_a, first).await.unwrap();
    // Another alias or a name equal to an existing alias or name, in the same owner.
    let mut alias_clash = group_draft(Some(rig.org_a), "beta");
    alias_clash.aliases = vec!["fast".to_owned()];
    assert_eq!(
        paths(
            &rig.models
                .create_group(&rig.admin_a, alias_clash)
                .await
                .unwrap_err()
        ),
        ["name"]
    );
    assert_eq!(
        paths(
            &rig.models
                .create_group(&rig.admin_a, group_draft(Some(rig.org_a), "fast"))
                .await
                .unwrap_err()
        ),
        ["name"]
    );
    let mut to_name = group_draft(Some(rig.org_a), "beta");
    to_name.aliases = vec!["alpha".to_owned()];
    assert_eq!(
        paths(
            &rig.models
                .create_group(&rig.admin_a, to_name)
                .await
                .unwrap_err()
        ),
        ["name"]
    );
    // The same names in another organization do not collide.
    let mut other = group_draft(Some(rig.org_b), "beta");
    other.aliases = vec!["fast".to_owned()];
    rig.models.create_group(&rig.admin_b, other).await.unwrap();
    // Setting an alias on an existing group is checked the same way.
    let beta = rig
        .models
        .create_group(&rig.admin_a, group_draft(Some(rig.org_a), "gamma"))
        .await
        .unwrap();
    let patch = GroupPatch {
        aliases: Some(vec!["fast".to_owned()]),
        ..GroupPatch::default()
    };
    assert_eq!(
        paths(
            &rig.models
                .update_group(&rig.admin_a, beta.id, 1, patch)
                .await
                .unwrap_err()
        ),
        ["name"]
    );
    // A group's own aliases are not a collision with itself.
    let keep = GroupPatch {
        aliases: Some(vec!["fast".to_owned(), "quick".to_owned()]),
        ..GroupPatch::default()
    };
    assert_eq!(
        rig.models
            .update_group(&rig.admin_a, alpha.id, 1, keep)
            .await
            .unwrap()
            .aliases,
        ["fast", "quick"]
    );
}

#[test]
fn a_family_is_priced_by_its_own_metered_units() {
    use litellm_app::admin::models::family_priced;
    use litellm_domain::cost::price::Prices;
    let none = Prices::default();
    // A family that meters a unit needs a price for it; one that meters nothing needs none.
    for metered in [
        EndpointFamily::Chat,
        EndpointFamily::Images,
        EndpointFamily::Audio,
        EndpointFamily::Rerank,
        EndpointFamily::Ocr,
        EndpointFamily::Search,
        EndpointFamily::Video,
    ] {
        assert!(!family_priced(&none, metered), "{metered:?} is unpriced");
    }
    for free in [
        EndpointFamily::Files,
        EndpointFamily::Batches,
        EndpointFamily::Passthrough,
    ] {
        assert!(family_priced(&none, free), "{free:?} meters nothing");
    }

    // Prices with rates: a family is priced by the units it bills and by no other.
    let priced = |entry: serde_json::Value| {
        litellm_domain::cost::lower::lower_override_entry(entry.as_object().unwrap())
            .unwrap()
            .prices
    };
    let tokens =
        priced(json!({"input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002}));
    for family in [
        EndpointFamily::Chat,
        EndpointFamily::Messages,
        EndpointFamily::Embeddings,
        EndpointFamily::Rerank,
    ] {
        assert!(family_priced(&tokens, family), "{family:?} bills tokens");
    }
    for unrelated in [
        EndpointFamily::Images,
        EndpointFamily::Ocr,
        EndpointFamily::Video,
    ] {
        assert!(
            !family_priced(&tokens, unrelated),
            "{unrelated:?} bills units other than tokens"
        );
    }
    let images = priced(json!({"output_cost_per_image": 0.02}));
    assert!(family_priced(&images, EndpointFamily::Images));
    assert!(!family_priced(&images, EndpointFamily::Chat));
    let pages = priced(json!({"ocr_cost_per_page": 0.001}));
    assert!(family_priced(&pages, EndpointFamily::Ocr));
    assert!(!family_priced(&pages, EndpointFamily::Chat));
    // A family that bills nothing is priced whatever the entry holds.
    assert!(family_priced(&tokens, EndpointFamily::Files));
}

async fn account_of(
    rig: &Rig,
    owner: Option<litellm_domain::ids::OrgId>,
    name: &str,
) -> litellm_domain::ids::SubscriptionAccountId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO subscription_accounts (id, owner_org, name, provider, account_id, monthly_fee, billing_period_start)
         VALUES ($1, $2, $3, 'chatgpt', $3, 20, '2026-01-01'::date)",
        litellm_infra_postgres::ids::to_uuid(id),
        owner.map(|o| litellm_infra_postgres::ids::to_uuid(o.ulid())),
        name,
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    litellm_domain::ids::SubscriptionAccountId::new(id)
}

#[tokio::test]
async fn a_deployment_is_covered_only_by_an_account_of_its_own_owner() {
    let rig = Rig::new("models_subscription", false).await;
    let private = rig
        .group(&rig.admin_a, Some(rig.org_a), "private-sub")
        .await;
    let global = rig.group(&rig.root, None, "global-sub").await;
    let own = account_of(&rig, Some(rig.org_a), "own").await;
    let foreign = account_of(&rig, Some(rig.org_b), "foreign").await;
    let platform = account_of(&rig, None, "platform").await;
    let org_row = rig
        .models
        .create_deployment(
            &rig.admin_a,
            deployment_draft(private.id, "https://93.184.216.34/v1"),
        )
        .await
        .unwrap();
    let global_row = rig
        .models
        .create_deployment(
            &rig.root,
            deployment_draft(global.id, "https://93.184.216.34/v2"),
        )
        .await
        .unwrap();
    let cover = |account| DeploymentPatch {
        subscription_account: Some(account),
        ..DeploymentPatch::default()
    };

    // An organization's deployment takes its own organization's account only: not another
    // organization's, not a gateway-wide one, not one that does not exist.
    for refused in [
        foreign,
        platform,
        litellm_domain::ids::SubscriptionAccountId::new(Ulid::new()),
    ] {
        let failure = rig
            .models
            .update_deployment(
                &rig.admin_a,
                org_row.id,
                org_row.version,
                cover(Some(refused)),
            )
            .await
            .unwrap_err();
        assert_eq!(paths(&failure), ["subscription_account_id"]);
    }
    let covered = rig
        .models
        .update_deployment(&rig.admin_a, org_row.id, org_row.version, cover(Some(own)))
        .await
        .unwrap();
    assert_eq!(covered.subscription_account, Some(own));
    let stored = sqlx::query_scalar!(
        "SELECT subscription_account_id FROM deployments WHERE id = $1",
        litellm_infra_postgres::ids::to_uuid(org_row.id.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(
        stored,
        Some(litellm_infra_postgres::ids::to_uuid(own.ulid()))
    );

    // A gateway-wide deployment takes a gateway-wide account, and an organization's
    // administrator cannot write it at all.
    let denied = rig
        .models
        .update_deployment(
            &rig.admin_a,
            global_row.id,
            global_row.version,
            cover(Some(platform)),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        denied,
        AdminFailure::NotFound | AdminFailure::Forbidden
    ));
    let failure = rig
        .models
        .update_deployment(
            &rig.root,
            global_row.id,
            global_row.version,
            cover(Some(own)),
        )
        .await
        .unwrap_err();
    assert_eq!(paths(&failure), ["subscription_account_id"]);
    rig.models
        .update_deployment(
            &rig.root,
            global_row.id,
            global_row.version,
            cover(Some(platform)),
        )
        .await
        .unwrap();

    // The coverage ends with a null.
    let uncovered = rig
        .models
        .update_deployment(&rig.admin_a, org_row.id, covered.version, cover(None))
        .await
        .unwrap();
    assert_eq!(uncovered.subscription_account, None);
}

#[tokio::test]
async fn lar1_type_is_validated_stored_patched_and_cleared() {
    let rig = Rig::new("models_lar1_type", false).await;
    let group = rig.group(&rig.admin_a, Some(rig.org_a), "lar1-group").await;
    // A value that is not one of the four deployment types is refused with its field path.
    let mut bad = deployment_draft(group.id, "https://93.184.216.34/v1");
    bad.lar1_type = Some("cloud-medium".to_owned());
    assert_eq!(
        paths(
            &rig.models
                .create_deployment(&rig.admin_a, bad)
                .await
                .unwrap_err()
        ),
        ["lar1_type"]
    );
    let mut draft = deployment_draft(group.id, "https://93.184.216.34/v1");
    draft.lar1_type = Some("local".to_owned());
    let created = rig
        .models
        .create_deployment(&rig.admin_a, draft)
        .await
        .unwrap();
    assert_eq!(created.lar1_type.as_deref(), Some("local"));
    // Patching: another valid type, an invalid one, then null clears it.
    let patch = |value| DeploymentPatch {
        lar1_type: Some(value),
        ..DeploymentPatch::default()
    };
    let changed = rig
        .models
        .update_deployment(
            &rig.admin_a,
            created.id,
            created.version,
            patch(Some("deep".to_owned())),
        )
        .await
        .unwrap();
    assert_eq!(changed.lar1_type.as_deref(), Some("deep"));
    assert_eq!(
        paths(
            &rig.models
                .update_deployment(
                    &rig.admin_a,
                    created.id,
                    changed.version,
                    patch(Some("x".to_owned()))
                )
                .await
                .unwrap_err()
        ),
        ["lar1_type"]
    );
    let cleared = rig
        .models
        .update_deployment(&rig.admin_a, created.id, changed.version, patch(None))
        .await
        .unwrap();
    assert_eq!(cleared.lar1_type, None);
    // Another organization's admin cannot write it: the same authority as every deployment field.
    assert!(
        rig.models
            .update_deployment(
                &rig.admin_b,
                created.id,
                cleared.version,
                patch(Some("local".to_owned()))
            )
            .await
            .is_err()
    );
}

#[tokio::test]
async fn a_stored_routing_policy_that_no_longer_validates_blocks_group_edits_with_the_routing_path()
{
    let rig = Rig::new("models_routing_check", false).await;
    let group = rig.group(&rig.root, None, "global-routing").await;
    // A policy stored by an earlier version: the lar1 strategy with thresholds out of order.
    let stored = json!({
        "strategy": "lar1",
        "strategy_args": {"confidence_threshold_low": 0.8, "confidence_threshold_medium": 0.5}
    });
    sqlx::query!(
        "UPDATE model_groups SET routing_policy = $2 WHERE id = $1",
        litellm_infra_postgres::ids::to_uuid(group.id.ulid()),
        stored
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    let failure = rig
        .models
        .update_group(&rig.root, group.id, 1, rename("global-routing-2"))
        .await
        .unwrap_err();
    assert_eq!(paths(&failure), ["routing"]);
    assert!(
        matches!(&failure, AdminFailure::Validation { fields } if fields[0].reason.contains("lar1 thresholds"))
    );
}

/// A video deployment must declare `failed_job_billing` (user ruling 76): an exact deployment of a
/// model priced for video seconds, and a wildcard deployment whose adapter serves video jobs. A
/// wildcard deployment of an adapter without video, and a declared one, are accepted.
#[tokio::test]
async fn video_deployment_without_failed_job_billing_is_validation_error() {
    let rig = Rig::new("models_video_billing", false).await;
    let declared = DeploymentParams {
        failed_job_billing: Some(FailedJobBilling::Charged),
        ..DeploymentParams::default()
    };
    let exact = rig.group(&rig.root, None, "video").await;
    let mut draft = deployment_draft(exact.id, "https://api.example.com");
    draft.upstream_model = VIDEO_MODEL.to_owned();
    assert_eq!(
        paths(
            &rig.models
                .create_deployment(&rig.root, draft.clone())
                .await
                .unwrap_err()
        ),
        ["params.failed_job_billing"]
    );
    draft.params = declared.clone();
    rig.models
        .create_deployment(&rig.root, draft)
        .await
        .unwrap();

    let mut wildcard_group = group_draft(None, "openai/*");
    wildcard_group.kind = ModelGroupKind::Wildcard;
    wildcard_group.wildcard = Some(WildcardPolicy::default());
    let wildcard = rig
        .models
        .create_group(&rig.root, wildcard_group)
        .await
        .unwrap();
    let mut draft = deployment_draft(wildcard.id, "https://api.example.com");
    draft.upstream_model = "{capture}".to_owned();
    assert_eq!(
        paths(
            &rig.models
                .create_deployment(&rig.root, draft.clone())
                .await
                .unwrap_err()
        ),
        ["params.failed_job_billing"]
    );
    let mut without_video = draft.clone();
    without_video.provider = "ollama".to_owned();
    rig.models
        .create_deployment(&rig.root, without_video)
        .await
        .unwrap();
    draft.params = declared;
    rig.models
        .create_deployment(&rig.root, draft)
        .await
        .unwrap();
}

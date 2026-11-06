use litellm_app::error::AppError;
use litellm_domain::managed::ManagedId;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::resources::{MetadataPatch, ResourceRepo};
use serde_json::json;

use super::{LEAK, provider_id, unknown_id, world};
use crate::support::{bounded, capture_logs};

fn is_not_found(error: &AppError) -> bool {
    matches!(error, AppError::NotFound)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn foreign_resource_reference_is_404() {
    bounded(async {
        let mut w = world("res_foreign_ref", 2).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "a").await.unwrap();
        let id = made.record.id.to_string();
        assert_eq!(
            w.svc
                .resolve_refs(std::slice::from_ref(&id), &owner)
                .await
                .unwrap()
                .refs()
                .len(),
            1
        );
        let peer = w.peer().await;
        let other = w.other_team().await;
        let missing = unknown_id().to_string();
        let mut answers = Vec::new();
        for (who, p, target) in [
            ("same team, other member", &peer, &id),
            ("other team", &other, &id),
            ("nobody's id", &owner, &missing),
        ] {
            let error = w
                .svc
                .resolve_refs(std::slice::from_ref(target), p)
                .await
                .unwrap_err();
            assert!(is_not_found(&error), "{who}: {error:?}");
            answers.push(format!("{error:?}"));
        }
        assert!(
            answers.windows(2).all(|pair| pair[0] == pair[1]),
            "{answers:?}"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn forged_gateway_id_is_404() {
    bounded(async {
        let w = world("res_forged_id", 1).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "a").await.unwrap();
        let real = made.record.id.to_string();
        let provider = provider_id(w.deployments[0], "a");
        let lowered = real.to_lowercase();
        let legacy = "bGl0ZWxsbV9wcm94eTtmaWxlX2lkOmZpbGUtYWJj";
        for forged in [
            provider.as_str(),
            lowered.as_str(),
            legacy,
            "file-lgw_01ARZ3NDEKTSV4RRFFQ69G5FAV",
            "",
            "file-abc",
        ] {
            let error = w
                .svc
                .resolve_refs(&[forged.to_owned()], &owner)
                .await
                .unwrap_err();
            assert!(is_not_found(&error), "{forged}: {error:?}");
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn creating_or_deleting_resource_reference_is_409_resource_not_ready() {
    bounded(async {
        let mut w = world("res_not_ready", 2).await;
        let owner = w.owner().await;
        let mut spec = w.spec(MinBindings::All);
        spec.activation = litellm_app::resources::Activation::OnSettle;
        let pending = w
            .svc
            .create(&*w.kind, &owner, spec, &"p".to_owned())
            .await
            .unwrap();
        assert_eq!(pending.record.state, ResourceState::Creating);
        let id = pending.record.id.to_string();
        let error = w
            .svc
            .resolve_refs(std::slice::from_ref(&id), &owner)
            .await
            .unwrap_err();
        assert!(matches!(error, AppError::ResourceNotReady), "{error:?}");
        let other = w.other_team().await;
        let foreign = w
            .svc
            .resolve_refs(std::slice::from_ref(&id), &other)
            .await
            .unwrap_err();
        assert!(
            is_not_found(&foreign),
            "ownership is judged before readiness: {foreign:?}"
        );

        let active = w.create(&owner, MinBindings::All, "b").await.unwrap();
        let moved = w
            .rig
            .resources_repo
            .transition(
                &active.record.id,
                ResourceState::Active,
                ResourceState::Deleting,
                active.record.version,
            )
            .await
            .unwrap();
        assert!(moved);
        let deleting = w
            .svc
            .resolve_refs(&[active.record.id.to_string()], &owner)
            .await
            .unwrap_err();
        assert!(
            matches!(deleting, AppError::ResourceNotReady),
            "{deleting:?}"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn partial_upload_below_min_bindings_compensates() {
    bounded(async {
        let w = world("res_partial_upload", 3).await;
        let owner = w.owner().await;
        w.kind.fail_create_on(w.deployments[1]);
        let (logs, _guard) = capture_logs();
        let error = w.create(&owner, MinBindings::All, "up").await.unwrap_err();
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        assert!(
            !error.client_message().contains(LEAK),
            "{}",
            error.client_message()
        );
        let id = {
            let creates = w.kind.creates.lock().unwrap().clone();
            assert_eq!(creates.len(), 3);
            sqlx::query_scalar!("SELECT id FROM managed_resources")
                .fetch_one(&w.rig.stack.fx.h.pool)
                .await
                .unwrap()
        };
        let id = ManagedId::parse(&id).unwrap();
        assert_eq!(w.row(&id).await.state, ResourceState::Deleted);
        let mut deleted: Vec<_> = w.kind.deleted().into_iter().map(|(d, _)| d).collect();
        deleted.sort();
        let mut want = vec![w.deployments[0], w.deployments[2]];
        want.sort();
        assert_eq!(deleted, want, "only the copies that exist are deleted");
        let bindings = w.bindings(&id).await;
        assert!(bindings.iter().all(|b| b.state == BindingState::Deleted));
        let failed = bindings.iter().find(|b| b.last_error.is_some()).unwrap();
        assert_eq!(failed.deployment, w.deployments[1]);
        let text = failed.last_error.clone().unwrap();
        assert!(!text.contains(LEAK), "{text}");
        assert!(!logs.text().contains(&provider_id(w.deployments[0], "up")));
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn min_bindings_any_succeeds_with_one_active() {
    bounded(async {
        let w = world("res_min_any", 3).await;
        let owner = w.owner().await;
        w.kind.fail_create_on(w.deployments[0]);
        w.kind.fail_create_on(w.deployments[1]);
        let made = w.create(&owner, MinBindings::Any, "any").await.unwrap();
        assert_eq!(made.record.state, ResourceState::Active);
        let active: Vec<_> = w
            .bindings(&made.record.id)
            .await
            .into_iter()
            .filter(|b| b.state == BindingState::Active)
            .map(|b| b.deployment)
            .collect();
        assert_eq!(active, vec![w.deployments[2]]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn delete_hides_immediately_and_retries_failed_bindings() {
    bounded(async {
        let w = world("res_delete_retry", 3).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "d").await.unwrap();
        let id = made.record.id.clone();
        w.kind.fail_delete_on(w.deployments[1]);
        w.svc.delete(id.as_str(), &owner).await.unwrap();
        let hidden = w.svc.get(id.as_str(), &owner).await.unwrap_err();
        assert!(is_not_found(&hidden), "{hidden:?}");
        assert_eq!(w.row(&id).await.state, ResourceState::Deleting);
        let states: Vec<_> = w.bindings(&id).await.into_iter().map(|b| (b.deployment, b.state, b.attempts)).collect();
        assert_eq!(states.iter().filter(|s| s.1 == BindingState::Deleted).count(), 2);
        let stuck = states.iter().find(|s| s.1 == BindingState::Deleting).unwrap();
        assert_eq!((stuck.0, stuck.2), (w.deployments[1], 1));
        let again = w.svc.delete(id.as_str(), &owner).await.unwrap_err();
        assert!(is_not_found(&again));

        w.kind.heal_delete_on(w.deployments[1]);
        sqlx::query!(
            "UPDATE managed_resource_bindings SET updated_at = now() - interval '1 hour' WHERE resource_id = $1",
            id.as_str()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(report.deleted, 1, "{report:?}");
        assert_eq!(w.row(&id).await.state, ResourceState::Deleted);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn binding_404_counts_as_deleted() {
    bounded(async {
        let w = world("res_binding_404", 2).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "g").await.unwrap();
        w.kind
            .gone_on_delete
            .lock()
            .unwrap()
            .insert(w.deployments[0]);
        w.svc.delete(made.record.id.as_str(), &owner).await.unwrap();
        assert_eq!(w.row(&made.record.id).await.state, ResourceState::Deleted);
        assert!(
            w.bindings(&made.record.id)
                .await
                .iter()
                .all(|b| b.state == BindingState::Deleted)
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn derived_resources_inherit_owner_and_parent() {
    bounded(async {
        let mut w = world("res_derived", 1).await;
        let owner = w.owner().await;
        let parent = w.create(&owner, MinBindings::All, "p").await.unwrap();
        let mut spec = w.spec(MinBindings::All);
        spec.parent = Some(parent.record.id.to_string());
        let child = w
            .svc
            .create(&*w.kind, &owner, spec.clone(), &"c".to_owned())
            .await
            .unwrap();
        assert_eq!(child.record.parent.as_ref(), Some(&parent.record.id));
        assert_eq!(child.record.owner, parent.record.owner);
        let other = w.other_team().await;
        let refused = w
            .svc
            .create(&*w.kind, &other, spec, &"c2".to_owned())
            .await
            .unwrap_err();
        assert!(is_not_found(&refused), "{refused:?}");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn billing_resource_id_uses_internal_uuid_not_the_text_id() {
    bounded(async {
        let w = world("res_internal_id", 1).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "i").await.unwrap();
        let set = w
            .svc
            .resolve_refs(&[made.record.id.to_string()], &owner)
            .await
            .unwrap();
        let resolved = &set.refs()[0];
        assert_eq!(resolved.internal_id, made.record.internal_id);
        assert_ne!(resolved.internal_id.to_string(), made.record.id.to_string());
        let stored = sqlx::query_scalar!(
            "SELECT internal_id FROM managed_resources WHERE id = $1",
            made.record.id.as_str()
        )
        .fetch_one(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(stored, to_uuid(made.record.internal_id));
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn resource_debug_and_logs_hide_provider_resource_id() {
    bounded(async {
        let w = world("res_secret_hygiene", 2).await;
        let owner = w.owner().await;
        let (logs, _guard) = capture_logs();
        let made = w.create(&owner, MinBindings::All, "s").await.unwrap();
        let set = w
            .svc
            .resolve_refs(&[made.record.id.to_string()], &owner)
            .await
            .unwrap();
        let shown = format!(
            "{set:?} {:?} {:?}",
            made.record,
            w.bindings(&made.record.id).await
        );
        w.kind.fail_delete_on(w.deployments[0]);
        w.svc.delete(made.record.id.as_str(), &owner).await.unwrap();
        for deployment in &w.deployments {
            let secret = provider_id(*deployment, "s");
            assert!(!shown.contains(&secret), "debug output leaks {secret}");
            assert!(!logs.text().contains(&secret), "logs leak {secret}");
        }
        assert!(
            !logs.text().contains(LEAK),
            "logs leak the raw upstream detail"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn resource_cache_evicts_on_state_change() {
    bounded(async {
        let w = world("res_cache", 1).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "c").await.unwrap();
        let id = made.record.id.to_string();
        w.svc
            .resolve_refs(std::slice::from_ref(&id), &owner)
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE managed_resources SET state = 'deleting', version = version + 1 WHERE id = $1",
            id
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        w.svc
            .resolve_refs(std::slice::from_ref(&id), &owner)
            .await
            .expect("a cached resolution is served within its TTL");
        w.svc.evict(made.record.owner.team, &made.record.id).await;
        let error = w
            .svc
            .resolve_refs(std::slice::from_ref(&id), &owner)
            .await
            .unwrap_err();
        assert!(matches!(error, AppError::ResourceNotReady), "{error:?}");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_service_state_change_evicts_the_cached_reference() {
    bounded(async {
        let w = world("res_cache_local", 1).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "c").await.unwrap();
        let id = made.record.id.to_string();
        w.svc
            .resolve_refs(std::slice::from_ref(&id), &owner)
            .await
            .unwrap();
        w.svc.delete(&id, &owner).await.unwrap();
        let error = w.svc.resolve_refs(&[id], &owner).await.unwrap_err();
        assert!(is_not_found(&error), "{error:?}");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn list_and_update_apply_the_ownership_rule() {
    bounded(async {
        let mut w = world("res_list_update", 2).await;
        let owner = w.owner().await;
        let peer = w.peer().await;
        let a = w.create(&owner, MinBindings::All, "a").await.unwrap();
        let b = w.create(&owner, MinBindings::All, "b").await.unwrap();
        let listed = w.svc.list(&owner, "file", None, 10).await.unwrap();
        assert_eq!(listed.len(), 2);
        let first = w.svc.list(&owner, "file", None, 1).await.unwrap();
        assert_eq!(first.len(), 1);
        let next = w
            .svc
            .list(&owner, "file", Some(first[0].id.as_str()), 10)
            .await
            .unwrap();
        assert_eq!(next.len(), 1);
        assert_ne!(next[0].id, first[0].id);
        assert!(
            w.svc
                .list(&peer, "file", None, 10)
                .await
                .unwrap()
                .is_empty()
        );
        let other = w.other_team().await;
        assert!(
            w.svc
                .list(&other, "file", None, 10)
                .await
                .unwrap()
                .is_empty()
        );

        let patch = MetadataPatch {
            metadata: Some(json!({"k": "v"})),
            expires_at: None,
        };
        let refused = w
            .svc
            .update(
                &*w.kind,
                a.record.id.as_str(),
                &peer,
                patch.clone(),
                Some(&"u".to_owned()),
            )
            .await
            .unwrap_err();
        assert!(is_not_found(&refused), "{refused:?}");
        assert!(
            w.kind.updates.lock().unwrap().is_empty(),
            "a refused update reaches no provider"
        );
        let updated = w
            .svc
            .update(
                &*w.kind,
                b.record.id.as_str(),
                &owner,
                patch,
                Some(&"u".to_owned()),
            )
            .await
            .unwrap();
        assert_eq!(updated.metadata, json!({"k": "v"}));
        assert_eq!(
            w.kind.updates.lock().unwrap().len(),
            2,
            "one update per active binding"
        );
        w.close().await;
    })
    .await;
}

/// Every way into a managed resource, driven with callers that must not reach it: each answers
/// the same `NotFound`, and no failure text a client could read carries the upstream detail.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_entry_point_enforces_ownership_and_redaction() {
    bounded(async {
        let mut w = world("res_entry_points", 2).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "e").await.unwrap();
        let id = made.record.id.to_string();
        let peer = w.peer().await;
        let other = w.other_team().await;
        for (who, p) in [("peer", &peer), ("other team", &other)] {
            let patch = MetadataPatch { metadata: Some(json!({})), expires_at: None };
            let mut spec = w.spec(MinBindings::All);
            spec.parent = Some(id.clone());
            let answers = [
                ("get", w.svc.get(&id, p).await.map(drop)),
                ("delete", w.svc.delete(&id, p).await),
                ("update", w.svc.update(&*w.kind, &id, p, patch, None).await.map(drop)),
                ("resolve_refs", w.svc.resolve_refs(std::slice::from_ref(&id), p).await.map(drop)),
                (
                    "create under the parent",
                    w.svc.create(&*w.kind, p, spec, &"x".to_owned()).await.map(drop),
                ),
            ];
            for (entry, answer) in answers {
                let error = answer.unwrap_err();
                assert!(is_not_found(&error), "{who} {entry}: {error:?}");
                assert_eq!(error.client_message(), "not found", "{who} {entry}");
            }
            assert!(w.svc.list(p, "file", None, 10).await.unwrap().is_empty(), "{who} list");
        }
        assert_eq!(w.row(&made.record.id).await.state, ResourceState::Active, "nothing was changed");
        assert_eq!(w.kind.deleted().len(), 0);

        w.kind.fail_create_on(w.deployments[0]);
        let failed = w.create(&owner, MinBindings::All, "f").await.unwrap_err();
        assert!(!failed.client_message().contains(LEAK), "{}", failed.client_message());
        let stored = sqlx::query_scalar!(
            r#"SELECT coalesce(string_agg(last_error, ' '), '') AS "t!" FROM managed_resource_bindings"#
        )
        .fetch_one(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert!(!stored.contains(LEAK), "{stored}");
        w.close().await;
    })
    .await;
}

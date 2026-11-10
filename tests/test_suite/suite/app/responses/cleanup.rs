//! The hourly cleanup of stored Responses (plan P4 Task 8; design §8.15, §8.16): it removes
//! deleted and expired resources, then the items nothing references, then residual events; it
//! never touches the ledger, and a resource it removed is not revived by a late settlement.

use std::collections::BTreeSet;
use std::time::Duration;

use litellm_app::SystemClock;
use litellm_app::jobs::Job;
use litellm_app::responses::cleanup::ResponsesCleanup;
use litellm_domain::ids::{InstanceId, ResponseId};
use litellm_domain::state::response::ResponseState;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::responses::PgResponseRepo;
use litellm_ports::billing::{BillingRepo, SettleEffect};
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_ports::responses::{ResponseRecord, ResponseRow};
use serde_json::json;
use ulid::Ulid;

use super::{
    MODEL, World, ask, complete, create, expire, id_of, insert_generating, principal, reader, row,
    world,
};
use crate::support::bounded;

fn job(w: &World) -> ResponsesCleanup<PgResponseRepo, SystemClock> {
    ResponsesCleanup {
        repo: w.rig.responses_repo.clone(),
        clock: SystemClock,
        batch: 2,
        item_grace: Duration::ZERO,
    }
}

/// A lease for a job that was never elected, so its epoch is the 0 the fence expects.
fn lease() -> LeaderLease {
    LeaderLease {
        job: JobName("responses_cleanup"),
        epoch: LeaderEpoch(0),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

async fn ledger(w: &World) -> (Vec<(String, i64)>, i64) {
    let states = sqlx::query!(
        r#"SELECT state, count(*) AS "n!" FROM billing_operations GROUP BY state ORDER BY state"#
    )
    .fetch_all(&w.rig.stack.fx.h.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| (r.state, r.n))
    .collect();
    let events = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
        .fetch_one(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
    (states, events)
}

async fn item_hashes(w: &World) -> BTreeSet<String> {
    sqlx::query!("SELECT content_hash FROM response_items")
        .fetch_all(&w.rig.stack.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| hex::encode(r.content_hash))
        .collect()
}

async fn response_ids(w: &World) -> BTreeSet<String> {
    sqlx::query!("SELECT id FROM responses")
        .fetch_all(&w.rig.stack.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| r.id)
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cleanup_reclaims_items_without_touching_ledger() {
    bounded(async {
        let w = world("resp_cleanup").await;
        let live = complete(create(&w.rig, ask("kept")).await.unwrap());
        let deleted = complete(create(&w.rig, ask("deleted")).await.unwrap());
        let expired = complete(create(&w.rig, ask("expired")).await.unwrap());
        let generating = ResponseId::from_ulid(Ulid::new());
        insert_generating(&w, generating, "in_progress", &["still running"]).await;
        sqlx::query!(
            "UPDATE responses SET expires_at = now() - interval '1 hour' WHERE id = $1",
            generating.to_string()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        reader(&w.rig).delete(&owner, &deleted.id).await.unwrap();
        expire(&w.rig, &id_of(&expired)).await;

        let referenced = |ids: Vec<ResponseRow>| -> BTreeSet<String> {
            ids.iter()
                .flat_map(|r| r.input_snapshot.iter().chain(&r.output_items))
                .map(ToString::to_string)
                .collect()
        };
        let survivors = vec![
            row(&w.rig, &id_of(&live)).await.unwrap(),
            row(&w.rig, &generating).await.unwrap(),
        ];
        let kept_items = referenced(survivors);
        let items_before = item_hashes(&w).await;
        assert!(
            items_before.len() > kept_items.len(),
            "something to reclaim"
        );
        let ledger_before = ledger(&w).await;

        job(&w).run_once(&lease()).await.unwrap();

        let kept_rows: BTreeSet<String> = [live.id.clone(), generating.to_string()]
            .into_iter()
            .collect();
        assert_eq!(response_ids(&w).await, kept_rows);
        assert_eq!(
            item_hashes(&w).await,
            kept_items,
            "exactly the items of the live and the generating resources remain"
        );
        assert_eq!(ledger(&w).await, ledger_before, "the ledger was touched");

        job(&w).run_once(&lease()).await.unwrap();
        assert_eq!(
            response_ids(&w).await,
            kept_rows,
            "a second run finds nothing"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cleanup_removes_residual_events_of_terminal_resources_only() {
    bounded(async {
        let w = world("resp_cleanup_events").await;
        let done = complete(create(&w.rig, ask("hi")).await.unwrap());
        let running = ResponseId::from_ulid(Ulid::new());
        insert_generating(&w, running, "in_progress", &["go"]).await;
        for id in [id_of(&done), running] {
            sqlx::query!(
                "INSERT INTO response_events (response_id, seq, event_type, payload_enc) \
                 VALUES ($1, 0, 'response.created', $2)",
                id.to_string(),
                &[0u8][..]
            )
            .execute(&w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        }
        job(&w).run_once(&lease()).await.unwrap();
        let left = sqlx::query!("SELECT response_id FROM response_events")
            .fetch_all(&w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].response_id, running.to_string());
        w.rig.close().await;
    })
    .await;
}

fn record_of(row: &ResponseRow) -> ResponseRecord {
    ResponseRecord {
        id: row.id,
        team: row.owner.team,
        user: row.owner.user,
        service_account: row.owner.service_account,
        key: row.key,
        model_group: row.model_group,
        origin_deployment: row.origin_deployment,
        previous_response: row.previous_response,
        depth: row.depth,
        protocol: row.protocol,
        background: row.background,
        status: ResponseState::Completed,
        input_snapshot: row.input_snapshot.clone(),
        output_items: row.output_items.clone(),
        envelope: row
            .envelope
            .clone()
            .expect("a stored terminal has an envelope"),
        usage: row.usage.clone(),
        created_at: row.created_at,
        expires_at: row.expires_at,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_swept_response_is_not_revived_by_a_late_settlement() {
    bounded(async {
        let w = world("resp_cleanup_resurrection").await;
        let made = complete(create(&w.rig, ask("hi")).await.unwrap());
        let id = id_of(&made);
        let saved = row(&w.rig, &id).await.unwrap();
        let op = sqlx::query_scalar!("SELECT id FROM billing_operations WHERE response_saved")
            .fetch_one(&w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        let op = litellm_domain::ids::OperationId::new(Ulid::from(op));

        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        reader(&w.rig).delete(&owner, &made.id).await.unwrap();
        job(&w).run_once(&lease()).await.unwrap();
        assert!(row(&w.rig, &id).await.is_none(), "the cleanup removed it");

        let replay = || {
            vec![SettleEffect::SaveResponse {
                op,
                record: Box::new(record_of(&saved)),
            }]
        };
        w.rig.stack.repo.apply_effects(replay()).await.unwrap();
        assert!(
            row(&w.rig, &id).await.is_none(),
            "a late settlement revived a swept response"
        );
        job(&w).run_once(&lease()).await.unwrap();
        w.rig.stack.repo.apply_effects(replay()).await.unwrap();
        assert!(row(&w.rig, &id).await.is_none());
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_delete_makes_responses_unreadable_and_keeps_ledger() {
    bounded(async {
        use litellm_app::admin::keys::OwnerRef;
        use litellm_domain::authz::Role;
        use litellm_ports::tenancy::CascadeMode;

        use super::super::keys::{body, request};

        let mut w = world("resp_cleanup_org_delete").await;
        let (org, team, secret) = {
            let fx = &w.rig.stack.fx;
            let org = fx.h.org("doomed").await;
            let team = fx.h.team(org, "doomed-team").await;
            let user = fx.h.user("doomed@example.test", None).await;
            let actor = fx.h.member(user, org, Some(team), Role::Member).await;
            let secret = fx
                .keys
                .create(&actor, request(team, OwnerRef::User(user)), "doomed", &body("doomed"))
                .await
                .unwrap()
                .secret;
            sqlx::query!(
                "INSERT INTO grants (id, model_group_id, org_id, team_id, project_id, created_by_user_id) \
                 VALUES ($1, $2, $3, NULL, NULL, $4)",
                to_uuid(Ulid::new()),
                to_uuid(w.group.ulid()),
                to_uuid(org.ulid()),
                to_uuid(fx.owner.ulid())
            )
            .execute(&fx.h.pool)
            .await
            .unwrap();
            (org, team, secret)
        };
        w.rig.bump_org(org).await;
        w.rig.publish().await;

        let made = complete(
            super::create_as(&w.rig, &secret, ask("doomed words"))
                .await
                .unwrap(),
        );
        let id = id_of(&made);
        let ledger_before = ledger(&w).await;

        {
            let fx = &w.rig.stack.fx;
            fx.h.tenancy
                .delete_team(&fx.h.root, team, CascadeMode::Revoke)
                .await
                .unwrap();
            fx.h.tenancy.delete_org(&fx.h.root, org).await.unwrap();
        }
        w.rig.bump_org(org).await;
        w.rig.publish().await;

        let creds = litellm_app::auth::Credentials::Bearer(secret);
        let inbound = w.rig.inbound(json!({"model": MODEL}), &[]);
        let authenticated = litellm_app::identity::api_auth::ApiAuthentication::authenticate_inference(
            &w.rig.svc.auth,
            Some(&creds),
            &inbound.ctx,
        )
        .await;
        assert!(authenticated.is_err(), "the deleted organization's key still works");
        assert!(row(&w.rig, &id).await.is_some(), "the row waits for its retention");
        assert_eq!(ledger(&w).await, ledger_before, "the ledger keeps its rows");

        expire(&w.rig, &id).await;
        job(&w).run_once(&lease()).await.unwrap();
        assert!(row(&w.rig, &id).await.is_none());
        assert_eq!(ledger(&w).await, ledger_before);
        w.rig.close().await;
    })
    .await;
}

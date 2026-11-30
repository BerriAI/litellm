//! The shared idempotency digest, header rule and claim (plan P10 Task 5; design §8.11; D6, D28)
//! over real PostgreSQL.

use futures_util::future::join_all;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::idempotent::{SECRET_FIELDS, request_digest, resolve};
use litellm_infra_postgres::idempotency::{claim, finish};
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey, RequiredPolicy};
use litellm_test_suite::pg::TestDb;
use serde_json::json;
use sqlx::PgPool;
use std::time::Duration;

async fn db(case: &str) -> (TestDb, PgPool) {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    (db, pool)
}

fn key(principal: &str, name: &str, body: &serde_json::Value) -> IdempotencyKey {
    IdempotencyKey {
        principal_id: principal.to_owned(),
        key: name.to_owned(),
        request_sha256: request_digest("create", None, body),
    }
}

#[test]
fn digest_ignores_key_order_and_strips_secret_fields() {
    let a =
        json!({"name": "ci", "scopes": ["inference"], "secret": "one", "nested": {"b": 1, "a": 2}});
    let b =
        json!({"nested": {"a": 2, "b": 1}, "scopes": ["inference"], "name": "ci", "secret": "two"});
    assert_eq!(
        request_digest("create", None, &a),
        request_digest("create", None, &b)
    );
    for field in SECRET_FIELDS {
        let with = json!({"name": "ci", field: "x"});
        assert_eq!(
            request_digest("create", None, &with),
            request_digest("create", None, &json!({"name": "ci"})),
            "{field}"
        );
    }
    assert_ne!(
        request_digest("create", None, &a),
        request_digest("rotate", None, &a),
        "the operation is part of the digest"
    );
    assert_ne!(
        request_digest("create", Some("k1"), &a),
        request_digest("create", Some("k2"), &a),
        "the target is part of the digest"
    );
    assert_ne!(
        request_digest("create", None, &json!({"name": "ci"})),
        request_digest("create", None, &json!({"name": "other"}))
    );
}

#[test]
fn missing_header_on_required_route_is_400_idempotency_key_required() {
    assert_eq!(
        resolve(RequiredPolicy::Required, None),
        Err(AdminFailure::IdempotencyKeyRequired)
    );
    assert_eq!(resolve(RequiredPolicy::Optional, None), Ok(None));
    assert_eq!(
        resolve(RequiredPolicy::Required, Some("abc")),
        Ok(Some("abc".to_owned()))
    );
}

#[test]
fn header_longer_than_255_is_400() {
    let long = "k".repeat(256);
    for policy in [RequiredPolicy::Required, RequiredPolicy::Optional] {
        assert!(matches!(
            resolve(policy, Some(&long)),
            Err(AdminFailure::InvalidRequest { .. })
        ));
        assert!(matches!(
            resolve(policy, Some("")),
            Err(AdminFailure::InvalidRequest { .. })
        ));
    }
    assert!(resolve(RequiredPolicy::Required, Some(&"k".repeat(255))).is_ok());
}

#[tokio::test]
async fn same_key_same_request_replays_status_and_body() {
    let (_db, pool) = db("idem_replay").await;
    let k = key("user:a", "k1", &json!({"n": 1}));
    let mut tx = pool.begin().await.unwrap();
    assert_eq!(claim(&mut tx, &k).await.unwrap(), IdemOutcome::Fresh);
    finish(
        &mut tx,
        &k,
        Some("res-1"),
        201,
        Some(&json!({"id": "res-1"})),
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
    let mut tx = pool.begin().await.unwrap();
    assert_eq!(
        claim(&mut tx, &k).await.unwrap(),
        IdemOutcome::Replay {
            resource_id: Some("res-1".to_owned()),
            status: 201,
            body: Some(json!({"id": "res-1"})),
        }
    );
}

#[tokio::test]
async fn same_key_different_request_is_422_idempotency_mismatch() {
    let (_db, pool) = db("idem_mismatch").await;
    let first = key("user:a", "k1", &json!({"n": 1}));
    let mut tx = pool.begin().await.unwrap();
    claim(&mut tx, &first).await.unwrap();
    finish(&mut tx, &first, None, 200, None).await.unwrap();
    tx.commit().await.unwrap();
    let other = key("user:a", "k1", &json!({"n": 2}));
    let mut tx = pool.begin().await.unwrap();
    assert_eq!(claim(&mut tx, &other).await.unwrap(), IdemOutcome::Mismatch);
    // The same key of another principal is another record.
    let theirs = key("user:b", "k1", &json!({"n": 2}));
    assert_eq!(claim(&mut tx, &theirs).await.unwrap(), IdemOutcome::Fresh);
}

#[tokio::test]
async fn rolled_back_write_leaves_no_record() {
    let (_db, pool) = db("idem_rollback").await;
    let k = key("user:a", "k1", &json!({"n": 1}));
    let mut tx = pool.begin().await.unwrap();
    claim(&mut tx, &k).await.unwrap();
    tx.rollback().await.unwrap();
    let rows = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM idempotency_keys"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(rows, 0);
    let mut tx = pool.begin().await.unwrap();
    assert_eq!(claim(&mut tx, &k).await.unwrap(), IdemOutcome::Fresh);
}

#[tokio::test]
async fn concurrent_same_key_runs_the_write_once() {
    let (_db, pool) = db("idem_concurrent").await;
    let k = key("user:a", "k1", &json!({"n": 1}));
    let attempts = (0..8).map(|_| {
        let pool = pool.clone();
        let k = k.clone();
        async move {
            let mut tx = pool.begin().await.unwrap();
            match claim(&mut tx, &k).await.unwrap() {
                IdemOutcome::Fresh => {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    finish(
                        &mut tx,
                        &k,
                        Some("res-1"),
                        201,
                        Some(&json!({"id": "res-1"})),
                    )
                    .await
                    .unwrap();
                    tx.commit().await.unwrap();
                    true
                }
                IdemOutcome::Replay { body, .. } => {
                    assert_eq!(body, Some(json!({"id": "res-1"})));
                    false
                }
                IdemOutcome::Mismatch => panic!("the same request cannot mismatch"),
            }
        }
    });
    let ran: usize = join_all(attempts)
        .await
        .into_iter()
        .filter(|fresh| *fresh)
        .count();
    assert_eq!(ran, 1, "exactly one writer");
}

#[tokio::test]
async fn expired_record_is_replaced() {
    let (_db, pool) = db("idem_expired").await;
    let k = key("user:a", "k1", &json!({"n": 1}));
    let mut tx = pool.begin().await.unwrap();
    claim(&mut tx, &k).await.unwrap();
    finish(&mut tx, &k, Some("old"), 201, Some(&json!({"id": "old"})))
        .await
        .unwrap();
    tx.commit().await.unwrap();
    sqlx::query!(
        "UPDATE idempotency_keys SET expires_at = clock_timestamp() - interval '1 second'"
    )
    .execute(&pool)
    .await
    .unwrap();
    let different = key("user:a", "k1", &json!({"n": 99}));
    let mut tx = pool.begin().await.unwrap();
    assert_eq!(
        claim(&mut tx, &different).await.unwrap(),
        IdemOutcome::Fresh
    );
}

#[tokio::test]
async fn response_carrying_plaintext_is_never_stored() {
    let (_db, pool) = db("idem_plaintext").await;
    let k = key("user:a", "k1", &json!({"n": 1}));
    let mut tx = pool.begin().await.unwrap();
    claim(&mut tx, &k).await.unwrap();
    finish(&mut tx, &k, Some("key-id"), 201, None)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let stored = sqlx::query_scalar!(r#"SELECT response AS "response!" FROM idempotency_keys"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(stored, json!({"status": 201, "body": null}));
    let mut tx = pool.begin().await.unwrap();
    assert_eq!(
        claim(&mut tx, &k).await.unwrap(),
        IdemOutcome::Replay {
            resource_id: Some("key-id".to_owned()),
            status: 201,
            body: None
        }
    );
}

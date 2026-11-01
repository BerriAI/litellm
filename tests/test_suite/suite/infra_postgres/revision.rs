use std::collections::BTreeMap;
use std::time::Duration;

use litellm_domain::ids::OrgId;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::revision::{RevisionError, bump, ensure_org_scope, read_all};
use litellm_ports::config::{
    ConfigNotification, ConfigScope, NOTIFY_CHANNEL, NotificationError, RevisionVector,
};
use litellm_test_suite::pg::TestDb;
use sqlx::PgPool;
use sqlx::postgres::PgListener;
use ulid::Ulid;

use super::bounded;

async fn insert_org(pool: &PgPool, name: &str) -> OrgId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO organizations (id, name) VALUES ($1, $2)",
        to_uuid(id),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    OrgId::new(id)
}

async fn listener(db: &TestDb) -> PgListener {
    let mut l = PgListener::connect(&db.url()).await.unwrap();
    l.listen(NOTIFY_CHANNEL).await.unwrap();
    l
}

async fn next_within(l: &mut PgListener, wait: Duration) -> Option<String> {
    match tokio::time::timeout(wait, l.recv()).await {
        Ok(msg) => Some(msg.unwrap().payload().to_owned()),
        Err(_) => None,
    }
}

async fn bump_committed(pool: &PgPool, scope: &ConfigScope) -> u64 {
    let mut tx = pool.begin().await.unwrap();
    let rev = bump(&mut tx, scope).await.unwrap();
    tx.commit().await.unwrap();
    rev
}

async fn vector(pool: &PgPool) -> RevisionVector {
    let mut conn = pool.acquire().await.unwrap();
    read_all(&mut conn).await.unwrap()
}

#[tokio::test]
async fn bump_increments_only_its_scope() {
    bounded(async {
        let db = TestDb::fresh("revision_scoped_bump").unwrap();
        let pool = db.pool().await.unwrap();
        let a = insert_org(&pool, "a").await;
        let b = insert_org(&pool, "b").await;
        assert_eq!(bump_committed(&pool, &ConfigScope::Org(a)).await, 1);
        assert_eq!(bump_committed(&pool, &ConfigScope::Org(a)).await, 2);
        assert_eq!(bump_committed(&pool, &ConfigScope::Global).await, 1);
        let v = vector(&pool).await;
        assert_eq!(v.global, 1);
        assert_eq!(v.orgs, BTreeMap::from([(a, 2), (b, 0)]));
        assert_eq!(v.get(&ConfigScope::Org(a)), Some(2));
        assert_eq!(v.get(&ConfigScope::Org(OrgId::new(Ulid::new()))), None);
        pool.close().await;
    })
    .await;
}

#[tokio::test]
async fn rolled_back_bump_does_not_advance_or_notify() {
    bounded(async {
        let db = TestDb::fresh("revision_rollback").unwrap();
        let pool = db.pool().await.unwrap();
        let a = insert_org(&pool, "a").await;
        let mut l = listener(&db).await;
        let before = vector(&pool).await;

        let mut tx = pool.begin().await.unwrap();
        assert_eq!(bump(&mut tx, &ConfigScope::Org(a)).await.unwrap(), 1);
        tx.rollback().await.unwrap();

        assert_eq!(vector(&pool).await, before);
        assert_eq!(next_within(&mut l, Duration::from_millis(500)).await, None);
        assert_eq!(bump_committed(&pool, &ConfigScope::Org(a)).await, 1);
        let payload = next_within(&mut l, Duration::from_secs(5)).await.unwrap();
        let n = ConfigNotification::from_payload(&payload).unwrap();
        assert_eq!(n.revision, 1);
        pool.close().await;
    })
    .await;
}

#[tokio::test]
async fn notification_is_delivered_after_commit_with_scope_payload() {
    bounded(async {
        let db = TestDb::fresh("revision_notify_commit").unwrap();
        let pool = db.pool().await.unwrap();
        let a = insert_org(&pool, "a").await;
        let mut l = listener(&db).await;

        let mut tx = pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Org(a)).await.unwrap();
        assert_eq!(next_within(&mut l, Duration::from_millis(500)).await, None);
        tx.commit().await.unwrap();

        let payload = next_within(&mut l, Duration::from_secs(5)).await.unwrap();
        assert_eq!(
            ConfigNotification::from_payload(&payload).unwrap(),
            ConfigNotification {
                scope: ConfigScope::Org(a),
                revision: 1
            }
        );
        let json: serde_json::Value = serde_json::from_str(&payload).unwrap();
        let mut keys: Vec<&str> = json
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, ["org_id", "revision", "scope"]);
        assert_eq!(json["scope"], "org");
        assert_eq!(json["org_id"], a.to_string());

        bump_committed(&pool, &ConfigScope::Global).await;
        let payload = next_within(&mut l, Duration::from_secs(5)).await.unwrap();
        assert_eq!(payload, r#"{"scope":"global","revision":1}"#);
        pool.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_writes_do_not_serialize_across_orgs() {
    bounded(async {
        let db = TestDb::fresh("revision_org_locks").unwrap();
        let pool = db.pool().await.unwrap();
        let a = insert_org(&pool, "a").await;
        let b = insert_org(&pool, "b").await;
        // Third transaction needs its own connection, so use a separate pool.
        let pool3 = db.pool().await.unwrap();

        let mut tx1 = pool.begin().await.unwrap();
        bump(&mut tx1, &ConfigScope::Org(a)).await.unwrap();

        let mut tx2 = pool3.begin().await.unwrap();
        let other =
            tokio::time::timeout(Duration::from_secs(1), bump(&mut tx2, &ConfigScope::Org(b)))
                .await
                .expect("bump of another org must not wait")
                .unwrap();
        assert_eq!(other, 1);
        tx2.commit().await.unwrap();

        let mut tx3 = pool3.begin().await.unwrap();
        sqlx::query!("SET LOCAL lock_timeout = '300ms'")
            .execute(&mut *tx3)
            .await
            .unwrap();
        let err = bump(&mut tx3, &ConfigScope::Org(a)).await.unwrap_err();
        match err {
            RevisionError::Db(sqlx::Error::Database(db_err)) => {
                assert_eq!(db_err.code().as_deref(), Some("55P03"));
            }
            other => panic!("expected lock timeout, got {other:?}"),
        }
        drop(tx3);
        tx1.rollback().await.unwrap();
        pool3.close().await;
        pool.close().await;
    })
    .await;
}

#[tokio::test]
async fn revision_increments_independent_of_row_versions() {
    bounded(async {
        let db = TestDb::fresh("revision_vs_row_versions").unwrap();
        let pool = db.pool().await.unwrap();
        let a = insert_org(&pool, "a").await;
        let scope = ConfigScope::Org(a);
        let ids = [Ulid::new(), Ulid::new()];
        for (n, id) in ids.iter().enumerate() {
            sqlx::query!(
                "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
                to_uuid(*id),
                to_uuid(a.ulid()),
                format!("t{n}")
            )
            .execute(&pool)
            .await
            .unwrap();
        }
        sqlx::query!(
            "UPDATE teams SET version = 5 WHERE id = $1",
            to_uuid(ids[0])
        )
        .execute(&pool)
        .await
        .unwrap();
        let stats = |pool: PgPool| async move {
            sqlx::query!(r#"SELECT count(*) AS "n!", max(version) AS "max!" FROM teams"#)
                .fetch_one(&pool)
                .await
                .map(|r| (r.n, r.max))
                .unwrap()
        };
        let before = stats(pool.clone()).await;

        // Update the low-version row (max(version) unchanged) and bump.
        let mut tx = pool.begin().await.unwrap();
        sqlx::query!(
            "UPDATE teams SET name = 'renamed' WHERE id = $1",
            to_uuid(ids[1])
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        assert_eq!(bump(&mut tx, &scope).await.unwrap(), 1);
        tx.commit().await.unwrap();
        assert_eq!(stats(pool.clone()).await, before);

        // Delete and re-insert (row count unchanged) and bump.
        let mut tx = pool.begin().await.unwrap();
        sqlx::query!("DELETE FROM teams WHERE id = $1", to_uuid(ids[1]))
            .execute(&mut *tx)
            .await
            .unwrap();
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name, version) VALUES ($1, $2, 'again', 1)",
            to_uuid(Ulid::new()),
            to_uuid(a.ulid())
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        assert_eq!(bump(&mut tx, &scope).await.unwrap(), 2);
        tx.commit().await.unwrap();
        assert_eq!(stats(pool.clone()).await, before);
        pool.close().await;
    })
    .await;
}

#[tokio::test]
async fn unknown_org_scope_is_an_error() {
    bounded(async {
        let db = TestDb::fresh("revision_unknown_org").unwrap();
        let pool = db.pool().await.unwrap();
        let ghost = OrgId::new(Ulid::new());
        let mut conn = pool.acquire().await.unwrap();
        let err = bump(&mut conn, &ConfigScope::Org(ghost)).await.unwrap_err();
        assert!(
            matches!(err, RevisionError::UnknownScope(ConfigScope::Org(id)) if id == ghost),
            "{err:?}"
        );
        drop(conn);
        pool.close().await;
    })
    .await;
}

#[tokio::test]
async fn trigger_created_scope_is_bumpable_and_ensure_is_idempotent() {
    bounded(async {
        let db = TestDb::fresh("revision_trigger_scope").unwrap();
        let pool = db.pool().await.unwrap();
        let a = insert_org(&pool, "a").await;
        assert_eq!(bump_committed(&pool, &ConfigScope::Org(a)).await, 1);
        let mut conn = pool.acquire().await.unwrap();
        ensure_org_scope(&mut conn, a).await.unwrap();
        ensure_org_scope(&mut conn, a).await.unwrap();
        let v = read_all(&mut conn).await.unwrap();
        assert_eq!(v.get(&ConfigScope::Org(a)), Some(1));
        drop(conn);
        pool.close().await;
    })
    .await;
}

#[test]
fn revision_vector_serde_shape() {
    let a = OrgId::new(Ulid::new());
    let v = RevisionVector {
        global: 3,
        orgs: BTreeMap::from([(a, 2)]),
    };
    let json = serde_json::to_value(&v).unwrap();
    assert_eq!(
        json,
        serde_json::json!({"global": 3, "orgs": {a.to_string(): 2}})
    );
    let back: RevisionVector = serde_json::from_value(json).unwrap();
    assert_eq!(back, v);

    let err = ConfigNotification::from_payload(r#"{"scope":"tenant","revision":1}"#).unwrap_err();
    assert!(matches!(err, NotificationError::UnknownScope(_)), "{err:?}");
    assert!(matches!(
        ConfigNotification::from_payload("not json"),
        Err(NotificationError::Json(_))
    ));
    assert!(matches!(
        ConfigNotification::from_payload(r#"{"scope":"org","org_id":"zzz","revision":1}"#),
        Err(NotificationError::InvalidOrgId(_))
    ));
    let n = ConfigNotification {
        scope: ConfigScope::Org(a),
        revision: 7,
    };
    assert_eq!(
        ConfigNotification::from_payload(&n.to_payload()).unwrap(),
        n
    );
}

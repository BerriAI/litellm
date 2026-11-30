//! The alert tables (plan Task 62b): what `alert_deliveries` can hold.

use litellm_test_suite::pg::TestDb;
use std::collections::BTreeSet;

use crate::support::bounded;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn deliveries_row_has_no_body_or_secret_columns() {
    bounded(async {
        let db = TestDb::fresh("alert_deliveries_columns").unwrap();
        let pool = db.pool().await.unwrap();
        let columns: BTreeSet<String> = sqlx::query_scalar!(
            r#"SELECT column_name AS "name!" FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'alert_deliveries'"#
        )
        .fetch_all(&pool)
        .await
        .unwrap()
        .into_iter()
        .collect();
        let expected: BTreeSet<String> = [
            "id",
            "alert_type",
            "dedup_key",
            "channel_id",
            "recipient_sha256",
            "template",
            "result",
            "attempted_at",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(
            columns, expected,
            "a delivery records who, what kind and how it ended, never a body or a secret"
        );
        pool.close().await;
    })
    .await;
}

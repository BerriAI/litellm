use jiff::civil::Date;
use jiff::tz::TimeZone;
use jiff::{Timestamp, ToSpan};
use litellm_infra_postgres::error::DbError;
use litellm_infra_postgres::partitions::{PartitionedTable, default_rows, drop_before, ensure};
use litellm_test_suite::pg::{TestDb, sqlstate};
use sqlx::PgPool;

use super::bounded;
use crate::support::wait_for_lock_waiters;

/// First day of the current UTC month.
fn current_month() -> Date {
    Timestamp::now()
        .to_zoned(TimeZone::UTC)
        .date()
        .first_of_month()
}

fn utc_midnight(d: Date) -> Timestamp {
    d.to_zoned(TimeZone::UTC).unwrap().timestamp()
}

fn month_partition(t: PartitionedTable, month: Date) -> String {
    format!("{}_p{}", t.name(), month.strftime("%Y%m"))
}

/// Names of the partitions currently attached to `t`, sorted.
async fn partitions(pool: &PgPool, t: PartitionedTable) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT c.relname::text AS "name!"
           FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
           WHERE inh.inhparent = $1::text::regclass
           ORDER BY 1"#,
        t.name()
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

async fn table_exists(pool: &PgPool, name: &str) -> bool {
    sqlx::query_scalar!(r#"SELECT to_regclass($1) IS NOT NULL AS "exists!""#, name)
        .fetch_one(pool)
        .await
        .unwrap()
}

#[tokio::test]
async fn ensure_creates_months_ahead_idempotently() {
    bounded(async {
        let db = TestDb::fresh("partitions_ensure").unwrap();
        let pool = db.pool().await.unwrap();
        let t = PartitionedTable::SpendEvents;
        let mut conn = pool.acquire().await.unwrap();
        assert_eq!(ensure(&mut conn, t, 3).await.unwrap(), 4);
        assert_eq!(ensure(&mut conn, t, 3).await.unwrap(), 0);
        let month = current_month();
        let mut expected: Vec<String> = (0..4)
            .map(|i| month_partition(t, month + i.months()))
            .collect();
        expected.push("spend_events_default".to_owned());
        expected.sort();
        assert_eq!(partitions(&pool, t).await, expected);
        assert_eq!(default_rows(&mut conn, t).await.unwrap(), 0);
    })
    .await;
}

#[tokio::test]
async fn concurrent_ensure_calls_serialize() {
    bounded(async {
        let db = TestDb::fresh("partitions_concurrent_ensure").unwrap();
        let pool = db.pool().await.unwrap();
        let observer = db.pool().await.unwrap();
        let t = PartitionedTable::SpendEvents;

        // The first caller holds the parent's advisory lock until it commits.
        let mut first = pool.begin().await.unwrap();
        let created_first = ensure(&mut first, t, 3).await.unwrap();
        let mut conn = pool.acquire().await.unwrap();
        let second = tokio::spawn(async move { ensure(&mut conn, t, 3).await });
        wait_for_lock_waiters(&observer, 1).await;
        first.commit().await.unwrap();
        let created_second = second.await.unwrap().unwrap();

        assert_eq!(created_first + created_second, 4);
        assert_eq!(created_second, 0);
        let month = current_month();
        let mut expected: Vec<String> = (0..4)
            .map(|i| month_partition(t, month + i.months()))
            .collect();
        expected.push("spend_events_default".to_owned());
        expected.sort();
        assert_eq!(partitions(&pool, t).await, expected);
    })
    .await;
}

#[tokio::test]
async fn ensure_rejects_unknown_granularity() {
    bounded(async {
        let db = TestDb::fresh("partitions_bad_granularity").unwrap();
        let pool = db.pool().await.unwrap();
        let err = sqlx::query_scalar!(
            "SELECT litellm_ensure_partitions('spend_events'::regclass, 'week', 1)"
        )
        .fetch_one(&pool)
        .await
        .unwrap_err();
        assert_eq!(sqlstate(err).as_deref(), Some("P0001"));
        assert_eq!(
            partitions(&pool, PartitionedTable::SpendEvents).await,
            ["spend_events_default"]
        );
    })
    .await;
}

#[tokio::test]
async fn drop_before_skips_default_and_newer() {
    bounded(async {
        let db = TestDb::fresh("partitions_drop_before").unwrap();
        let pool = db.pool().await.unwrap();
        let t = PartitionedTable::SpendEvents;
        let mut conn = pool.acquire().await.unwrap();
        assert_eq!(ensure(&mut conn, t, 3).await.unwrap(), 4);
        let month = current_month();
        let next = utc_midnight(month + 1.month());

        // Upper bounds later than the cutoff are kept: mid-month, and one microsecond before
        // the current partition's UTC upper bound.
        let mid = utc_midnight(month + 14.days());
        assert_eq!(drop_before(&mut conn, t, mid).await.unwrap(), 0);
        let just_before = next.checked_sub(1.microsecond()).unwrap();
        assert_eq!(drop_before(&mut conn, t, just_before).await.unwrap(), 0);

        // Upper bound equal to the cutoff: detached and dropped.
        assert_eq!(drop_before(&mut conn, t, next).await.unwrap(), 1);
        let current = month_partition(t, month);
        assert!(!table_exists(&pool, &current).await);
        let mut expected: Vec<String> = (1..4)
            .map(|i| month_partition(t, month + i.months()))
            .collect();
        expected.push("spend_events_default".to_owned());
        expected.sort();
        assert_eq!(partitions(&pool, t).await, expected);

        // A cutoff far in the future still never touches the DEFAULT partition.
        let far = utc_midnight(month + 10.years());
        assert_eq!(drop_before(&mut conn, t, far).await.unwrap(), 3);
        assert_eq!(partitions(&pool, t).await, ["spend_events_default"]);
    })
    .await;
}

#[tokio::test]
async fn archive_partitions_use_date_bounds() {
    bounded(async {
        let db = TestDb::fresh("partitions_archive_dates").unwrap();
        let pool = db.pool().await.unwrap();
        let t = PartitionedTable::BillingArchive;
        let mut conn = pool.acquire().await.unwrap();
        assert_eq!(ensure(&mut conn, t, 1).await.unwrap(), 2);
        let month = current_month();
        let current = month_partition(t, month);

        let bound = sqlx::query_scalar!(
            r#"SELECT pg_get_expr(relpartbound, oid) AS "bound!" FROM pg_class
               WHERE oid = $1::text::regclass"#,
            current
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(
            bound,
            format!(
                "FOR VALUES FROM ('{}') TO ('{}')",
                month,
                month + 1.month()
            )
        );

        let landed = sqlx::query_scalar!(
            r#"INSERT INTO billing_operations_archive
                 (request_month, operation_id, request_id, attempt_index, part_index, slot,
                  final_state, terminal_at)
               VALUES (date_trunc('month', now() AT TIME ZONE 'UTC')::date, gen_random_uuid(),
                       gen_random_uuid(), 0, 0, 0, 'settled', clock_timestamp())
               RETURNING tableoid::regclass::text AS "part!""#
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(landed, current);
        assert_eq!(default_rows(&mut conn, t).await.unwrap(), 0);

        let far = sqlx::query_scalar!(
            r#"INSERT INTO billing_operations_archive
                 (request_month, operation_id, request_id, attempt_index, part_index, slot,
                  final_state, terminal_at)
               VALUES ((date_trunc('month', now() AT TIME ZONE 'UTC') + interval '5 years')::date,
                       gen_random_uuid(), gen_random_uuid(), 0, 0, 0, 'cancelled', clock_timestamp())
               RETURNING tableoid::regclass::text AS "part!""#
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(far, "billing_operations_archive_default");
        assert_eq!(default_rows(&mut conn, t).await.unwrap(), 1);
    })
    .await;
}

#[tokio::test]
async fn day_partitioned_tables_follow_the_day_granularity() {
    bounded(async {
        let db = TestDb::fresh("partitions_day_tables").unwrap();
        let pool = db.pool().await.unwrap();
        let mut conn = pool.acquire().await.unwrap();
        let today = Timestamp::now().to_zoned(TimeZone::UTC).date();
        for t in [PartitionedTable::EventLog, PartitionedTable::EventPayloads] {
            assert_eq!(ensure(&mut conn, t, 3).await.unwrap(), 4, "{}", t.name());
            assert_eq!(ensure(&mut conn, t, 3).await.unwrap(), 0, "{}", t.name());
            let mut expected: Vec<String> = (0..4)
                .map(|i| format!("{}_p{}", t.name(), (today + i.days()).strftime("%Y%m%d")))
                .collect();
            expected.push(format!("{}_default", t.name()));
            expected.sort();
            assert_eq!(partitions(&pool, t).await, expected);
            assert_eq!(default_rows(&mut conn, t).await.unwrap(), 0);

            let cutoff = utc_midnight(today + 2.days());
            assert_eq!(drop_before(&mut conn, t, cutoff).await.unwrap(), 2);
            assert_eq!(
                partitions(&pool, t).await.len(),
                3,
                "two days and the default remain"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn drop_refuses_partition_names_outside_the_granularity_rule() {
    bounded(async {
        let db = TestDb::fresh("partitions_name_rule").unwrap();
        let pool = db.pool().await.unwrap();
        let mut conn = pool.acquire().await.unwrap();
        // The drop function acts on six or eight digits after `_p`, whatever the table's
        // granularity; the caller's rule is stricter, so a day-style name on a month table and a
        // month-style name on a day table are both refused.
        sqlx::query!(
            "CREATE TABLE spend_events_p20200101 PARTITION OF spend_events
               FOR VALUES FROM ('2020-01-01 00:00:00+00') TO ('2020-01-02 00:00:00+00')"
        )
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TABLE event_log_p202001 PARTITION OF event_log
               FOR VALUES FROM ('2020-01-01') TO ('2020-02-01')"
        )
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query!(
            r#"CREATE TABLE "spend_events_p202001; DROP TABLE users" PARTITION OF spend_events
                 FOR VALUES FROM ('2020-02-01 00:00:00+00') TO ('2020-03-01 00:00:00+00')"#
        )
        .execute(&pool)
        .await
        .unwrap();
        let far = utc_midnight(current_month() + 10.years());

        for t in [PartitionedTable::SpendEvents, PartitionedTable::EventLog] {
            let before = partitions(&pool, t).await;
            let error = drop_before(&mut conn, t, far).await.unwrap_err();
            assert!(
                matches!(error, DbError::PartitionName { count: 1, .. }),
                "{}: {error}",
                t.name()
            );
            assert!(!error.to_string().contains("DROP TABLE"));
            assert_eq!(
                partitions(&pool, t).await,
                before,
                "{}: no DDL ran",
                t.name()
            );
        }

        sqlx::query!("DROP TABLE spend_events_p20200101")
            .execute(&pool)
            .await
            .unwrap();
        assert_eq!(
            drop_before(&mut conn, PartitionedTable::SpendEvents, far)
                .await
                .unwrap(),
            0,
            "a name the drop function does not match is left alone, not refused"
        );
        assert!(table_exists(&pool, "\"spend_events_p202001; DROP TABLE users\"").await);
    })
    .await;
}

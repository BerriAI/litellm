use std::time::Duration;

use litellm_db_migrate::{Error, Finding, IndexCheck, Session, check_index};
use rstest::rstest;

mod support;

use support::{Database, TIMEOUT};

/// Hex text that PostgreSQL's compression cannot shrink: md5 digests of consecutive numbers.
const NOISE: &str = "(SELECT string_agg(md5(i::text), '') FROM generate_series(1, 200) AS i)";

fn columns(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

/// Whether PostgreSQL refuses `CREATE INDEX` on the table as it stands.
async fn postgres_refuses(database: &Database, table: &str, index_columns: &str) -> bool {
    let mut session = database.session().await;
    let refused = session
        .batch(&format!(
            "CREATE INDEX probe_built ON {table} ({index_columns})"
        ))
        .await
        .is_err();
    database.run("DROP INDEX IF EXISTS probe_built").await;
    refused
}

#[rstest]
#[case::key_then_timestamp(&["k", "t"], "NULL", "'2025-06-03 14:02:11'", 2684, "k up to 2685 bytes")]
#[case::short_text_then_key(&["s", "k"], "repeat('q', 20)", "NULL", 2668, "s up to 20 bytes, k up to 2669 bytes")]
#[case::null_then_key(&["s", "k"], "NULL", "NULL", 2684, "k up to 2685 bytes")]
#[tokio::test]
async fn the_entry_size_check_draws_the_line_exactly_where_postgres_does(
    #[case] index_columns: &[&str],
    #[case] s_value: &str,
    #[case] t_value: &str,
    #[case] longest_fitting_key: usize,
    #[case] described_as: &str,
) {
    let database = Database::start().await;
    database
        .run(&format!(
            "CREATE TABLE entry_probe (s text, k text, t timestamp(3));
            INSERT INTO entry_probe VALUES ({s_value}, left({NOISE}, {longest_fitting_key}), {t_value}::timestamp(3)),
            ({s_value}, left({NOISE}, {}), {t_value}::timestamp(3))",
            longest_fitting_key + 1
        ))
        .await;
    let names = columns(index_columns);
    let check = IndexCheck {
        schema: "public",
        table: "entry_probe",
        index: "entry_probe_idx",
        columns: &names,
    };

    let finding = check_index(&database.connector, &check, TIMEOUT)
        .await
        .unwrap();

    assert_eq!(
        finding,
        Some(Finding::Blocked {
            rows: 1,
            detail: format!(
                "with an index entry over 2704 bytes, largest 2712 bytes ({described_as})"
            ),
        })
    );
    assert!(postgres_refuses(&database, "entry_probe", &index_columns.join(", ")).await);
    database
        .run(&format!(
            "DELETE FROM entry_probe WHERE octet_length(k) = {}",
            longest_fitting_key + 1
        ))
        .await;
    assert!(!postgres_refuses(&database, "entry_probe", &index_columns.join(", ")).await);
}

#[rstest]
#[tokio::test]
async fn a_value_postgres_compresses_under_the_limit_is_not_counted() {
    let database = Database::start().await;
    database
        .run(&format!(
            "CREATE TABLE compress_probe (k text);
            INSERT INTO compress_probe VALUES (repeat('a', 3000)), (left({NOISE}, 3000))"
        ))
        .await;
    let names = columns(&["k"]);
    let check = IndexCheck {
        schema: "public",
        table: "compress_probe",
        index: "compress_probe_idx",
        columns: &names,
    };

    let finding = check_index(&database.connector, &check, TIMEOUT)
        .await
        .unwrap();

    assert_eq!(
        finding,
        Some(Finding::Blocked {
            rows: 1,
            detail: "with an index entry over 2704 bytes, largest 3016 bytes (k up to 3000 bytes)"
                .into(),
        })
    );
    database
        .run("DELETE FROM compress_probe WHERE k <> repeat('a', 3000)")
        .await;
    assert!(!postgres_refuses(&database, "compress_probe", "k").await);
}

#[rstest]
#[tokio::test]
async fn a_scan_that_cannot_finish_in_time_is_unverified_rather_than_passed() {
    let database = Database::start().await;
    database
        .run(
            "CREATE TABLE preflight_slow (k text);
            INSERT INTO preflight_slow SELECT md5(i::text) || repeat('a', 1500) FROM generate_series(1, 200000) AS i",
        )
        .await;
    let names = columns(&["k"]);
    let check = IndexCheck {
        schema: "public",
        table: "preflight_slow",
        index: "preflight_slow_idx",
        columns: &names,
    };
    let timeout = Duration::from_millis(10);

    let finding = check_index(&database.connector, &check, timeout)
        .await
        .unwrap();

    assert_eq!(finding, Some(Finding::CouldNotVerify { timeout }));
}

#[rstest]
#[tokio::test]
async fn a_scan_postgres_fails_for_another_reason_is_an_error_not_an_unverified_finding() {
    let database = Database::start().await;
    database
        .run(
            "CREATE VIEW broken AS SELECT (i / (i - i))::text AS k FROM generate_series(1, 3) AS i",
        )
        .await;
    let names = columns(&["k"]);
    let check = IndexCheck {
        schema: "public",
        table: "broken",
        index: "broken_idx",
        columns: &names,
    };

    let result = check_index(&database.connector, &check, TIMEOUT).await;

    let Err(Error::Query(error)) = result else {
        panic!("expected the division error, got {result:?}");
    };
    assert_eq!(
        error.sqlstate.map(|state| state.to_string()).as_deref(),
        Some("22012")
    );
}

#[rstest]
#[case::missing_table("absent", "absent_idx")]
#[case::index_already_valid("built", "built_idx")]
#[tokio::test]
async fn there_is_nothing_to_count_for_a_missing_table_or_a_built_index(
    #[case] table: &str,
    #[case] index: &str,
) {
    let database = Database::start().await;
    database
        .run(&format!(
            "CREATE TABLE built (k text); INSERT INTO built VALUES (left({NOISE}, 200)); CREATE INDEX built_idx ON built (k)"
        ))
        .await;
    let names = columns(&["k"]);
    let check = IndexCheck {
        schema: "public",
        table,
        index,
        columns: &names,
    };

    let finding = check_index(&database.connector, &check, TIMEOUT)
        .await
        .unwrap();

    assert_eq!(finding, None);
}

#[rstest]
#[tokio::test]
async fn the_check_counts_exactly_the_compressed_keys_postgres_rejects_at_the_limit() {
    let database = Database::start().await;
    database
        .run(
            "CREATE TABLE stored_probe (k text);
            INSERT INTO stored_probe
            SELECT left((SELECT string_agg(encode(sha256(i::text::bytea), 'hex'), '') FROM generate_series(0, 39) AS i), n)
                || repeat('a', 1500)
            FROM generate_series(2400, 2499) AS n",
        )
        .await;
    let names = columns(&["k"]);
    let check = IndexCheck {
        schema: "public",
        table: "stored_probe",
        index: "stored_probe_idx",
        columns: &names,
    };

    let finding = check_index(&database.connector, &check, TIMEOUT)
        .await
        .unwrap();

    let keys = database.rows("SELECT k FROM stored_probe").await;
    let mut rejected = 0;
    for key in keys {
        let key = key[0].clone().unwrap();
        database
            .run(&format!(
                "DROP TABLE IF EXISTS one_key; CREATE TABLE one_key (k text); INSERT INTO one_key VALUES ('{key}')"
            ))
            .await;
        rejected += usize::from(postgres_refuses(&database, "one_key", "k").await);
    }
    assert!(
        (1..100).contains(&rejected),
        "the probe must straddle the limit, PostgreSQL rejected {rejected}"
    );
    let Some(Finding::Blocked { rows, .. }) = finding else {
        panic!("expected blocked rows, got {finding:?}");
    };
    assert_eq!(rows, rejected as u64);
}

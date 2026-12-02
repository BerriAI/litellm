//! The read-only G9 check of `bench_sql_checks backlog` (adr_007 G9) over real ledger rows.

use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::BillingRepo;
use litellm_test_suite::sql_checks::backlog;

use super::{Ledger, bounded};

#[tokio::test]
async fn backlog_check_counts_uncertain_and_old_non_terminal_rows() {
    bounded(async {
        let l = Ledger::open("billing_backlog_check", 2).await;
        let mut ids = Vec::new();
        for _ in 0..3 {
            let admitted = l.repo.admit(l.batch(Vec::new(), "0.10")).await.unwrap();
            ids.push(to_uuid(admitted.ops[0].id.ulid()));
        }
        assert_eq!(
            backlog(&l.pool)
                .await
                .map(|b| (b.uncertain, b.old_non_terminal))
                .unwrap(),
            (0, 0),
            "three fresh reserved operations are not backlog"
        );
        sqlx::query!(
            "UPDATE billing_operations SET created_at = clock_timestamp() - interval '11 minutes'
              WHERE id = $1",
            ids[0]
        )
        .execute(&l.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE billing_operations SET state = 'uncertain' WHERE id = ANY($1)",
            &ids[1..]
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let counts = backlog(&l.pool).await.unwrap();
        assert_eq!(
            (counts.uncertain, counts.old_non_terminal),
            (2, 1),
            "one reserved operation older than ten minutes, two uncertain"
        );
        l.close().await;
    })
    .await;
}

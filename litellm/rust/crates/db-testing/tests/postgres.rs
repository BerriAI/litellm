use std::fs;

use litellm_db_migrate::SqlxConnector;
use litellm_db_migrate::{Connector, Session};
use litellm_db_testing::{MigratedPostgres, PRISMA_MIGRATIONS_DIR};
use rstest::rstest;

#[rstest]
#[tokio::test]
async fn every_shipped_migration_is_recorded_as_finished() {
    let postgres = MigratedPostgres::start().await.unwrap();
    let mut session = SqlxConnector::new(postgres.url().parse().unwrap())
        .coordinator()
        .await
        .unwrap();

    let finished = session
        .query(
            "SELECT count(DISTINCT migration_name)::text FROM _prisma_migrations
            WHERE finished_at IS NOT NULL AND rolled_back_at IS NULL",
            &[],
        )
        .await
        .unwrap();

    let shipped = fs::read_dir(PRISMA_MIGRATIONS_DIR)
        .unwrap()
        .filter(|entry| entry.as_ref().unwrap().file_type().unwrap().is_dir())
        .count();
    assert_eq!(finished, [[Some(shipped.to_string())]]);
}

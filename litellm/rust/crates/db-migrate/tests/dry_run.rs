use litellm_db_migrate::{Applied, DryRun, deploy, dry_run};
use rstest::rstest;

mod support;

use support::{Database, Scripts, TIMEOUT, row, target};

const TEAM: &str = "CREATE TABLE team (id text PRIMARY KEY, alias text);";

fn names(run: &DryRun) -> Vec<(String, Vec<String>)> {
    let DryRun::Ran { applied, .. } = run else {
        panic!("expected a run, got {run:?}");
    };
    applied
        .iter()
        .map(|Applied { name, replayed, .. }| (name.clone(), replayed.clone()))
        .collect()
}

#[rstest]
#[tokio::test]
async fn a_migration_needing_an_earlier_pending_one_is_replayed_with_it_and_everything_rolls_back()
{
    let database = Database::start().await;
    let shipped = Scripts::new(&[("010_team", TEAM)]);
    deploy(&database.connector, &shipped, &target("public"), TIMEOUT)
        .await
        .unwrap();
    let next = shipped
        .with("020_add_region", "ALTER TABLE team ADD COLUMN region text;")
        .with(
            "030_index_region",
            "CREATE INDEX CONCURRENTLY team_region_idx ON team (region);",
        )
        .with(
            "040_index_alias",
            "CREATE INDEX team_alias_idx ON team (alias);",
        );
    let ledger = "SELECT count(*)::text FROM _prisma_migrations";
    let before = database.rows(ledger).await;

    let run = dry_run(&database.connector, &next, "public", TIMEOUT)
        .await
        .unwrap();

    assert!(run.ok(), "{run:?}");
    assert_eq!(
        names(&run),
        [
            ("020_add_region".to_owned(), Vec::<String>::new()),
            (
                "030_index_region".to_owned(),
                vec!["020_add_region".to_owned()]
            ),
            ("040_index_alias".to_owned(), Vec::new()),
        ]
    );
    assert_eq!(database.rows(ledger).await, before);
    assert_eq!(
        database
            .rows(
                "SELECT (SELECT count(*) FROM information_schema.columns WHERE table_name = 'team' \
                 AND column_name = 'region')::text, (SELECT count(*) FROM pg_indexes WHERE tablename = 'team' \
                 AND indexname <> 'team_pkey')::text"
            )
            .await,
        [row(&[Some("0"), Some("0")])]
    );
}

#[rstest]
#[tokio::test]
async fn the_first_migration_postgres_rejects_ends_the_run_in_its_own_words() {
    let database = Database::start().await;
    let shipped = Scripts::new(&[("010_team", TEAM)]);
    deploy(&database.connector, &shipped, &target("public"), TIMEOUT)
        .await
        .unwrap();
    database
        .run("INSERT INTO team (id) VALUES ('no-alias')")
        .await;
    let next = shipped
        .with(
            "020_require_alias",
            "ALTER TABLE team ALTER COLUMN alias SET NOT NULL;",
        )
        .with("030_after", "CREATE TABLE after_it (id int);");

    let run = dry_run(&database.connector, &next, "public", TIMEOUT)
        .await
        .unwrap();

    let DryRun::Ran {
        applied,
        rejected: Some(rejected),
    } = &run
    else {
        panic!("expected a rejection, got {run:?}");
    };
    assert!(applied.is_empty());
    assert_eq!(rejected.name, "020_require_alias");
    assert!(
        rejected
            .error
            .contains(r#"column "alias" of relation "team" contains null values"#),
        "{rejected:?}"
    );
    assert!(
        run.report()
            .starts_with("Migration 020_require_alias fails on this database after ")
    );
    assert_eq!(
        database
            .rows("SELECT is_nullable::text FROM information_schema.columns WHERE table_name = 'team' AND column_name = 'alias'")
            .await,
        [row(&[Some("YES")])]
    );
}

#[rstest]
#[tokio::test]
async fn a_script_cannot_commit_its_way_out_of_the_rolled_back_transaction() {
    let database = Database::start().await;
    let scripts = Scripts::new(&[("010_escape", "CREATE TABLE escaped (id int); COMMIT;")]);

    let run = dry_run(&database.connector, &scripts, "public", TIMEOUT)
        .await
        .unwrap();

    assert!(!run.ok(), "{run:?}");
    assert_eq!(
        database.rows("SELECT to_regclass('escaped')::text").await,
        [row(&[None])]
    );
}

#[rstest]
#[tokio::test]
async fn a_database_with_tables_but_no_history_needs_a_baseline_and_gets_no_history_table() {
    let database = Database::start().await;
    database.run(TEAM).await;
    let scripts = Scripts::new(&[("010_team", TEAM)]);

    let run = dry_run(&database.connector, &scripts, "public", TIMEOUT)
        .await
        .unwrap();

    assert_eq!(run, DryRun::NeedsBaseline);
    assert_eq!(
        database
            .rows("SELECT to_regclass('_prisma_migrations')::text")
            .await,
        [row(&[None])]
    );
}

#[rstest]
#[tokio::test]
async fn an_up_to_date_database_has_nothing_to_dry_run() {
    let database = Database::start().await;
    let shipped = Scripts::new(&[("010_team", TEAM)]);
    deploy(&database.connector, &shipped, &target("public"), TIMEOUT)
        .await
        .unwrap();

    let run = dry_run(&database.connector, &shipped, "public", TIMEOUT)
        .await
        .unwrap();

    assert_eq!(
        run.report(),
        "No pending migrations, this database is on this version's schema."
    );
}

#[rstest]
#[tokio::test]
async fn a_schema_that_does_not_exist_yet_is_created_inside_the_dry_run_and_left_absent() {
    let database = Database::start().await;
    database
        .run("CREATE TABLE outside_the_schema (id int)")
        .await;
    let scripts = Scripts::new(&[("010_team", TEAM)]);

    let run = dry_run(&database.connector, &scripts, "future schema", TIMEOUT)
        .await
        .unwrap();

    assert_eq!(names(&run), [("010_team".to_owned(), Vec::new())]);
    assert_eq!(
        database
            .rows("SELECT to_regnamespace('\"future schema\"')::text")
            .await,
        [row(&[None])]
    );
}

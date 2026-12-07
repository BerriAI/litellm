//! The customer app definition's database read against a Prisma-migrated Postgres. Each entry
//! literal is what Python's `AppStore.definition` caches for the stored row.

mod support;

use std::sync::Arc;

use litellm_auth_store::{AppDefinitionDatabase, Error};
use litellm_db_testing::MigratedPostgres;
use litellm_repositories::ConfigRepository;
use rstest::rstest;

use support::{database, dumped, execute};

#[rstest]
#[case::no_row(
    None,
    Some(r#"{"resource_type": null, "auto_create_customers_without_app": true}"#)
)]
#[case::a_locked_definition(
    Some(
        r#"INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ('customer_app_definition', '{"resource_type": "team", "auto_create_customers_without_app": false, "locked": true}')"#
    ),
    Some(r#"{"resource_type": "team", "auto_create_customers_without_app": false}"#)
)]
#[case::a_definition_stored_as_json_text(
    Some(
        r#"INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ('customer_app_definition', to_jsonb('{"resource_type": "virtual_key"}'::text))"#
    ),
    Some(r#"{"resource_type": "virtual_key", "auto_create_customers_without_app": true}"#)
)]
#[case::a_null_definition(
    Some(
        r#"INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ('customer_app_definition', NULL)"#
    ),
    None
)]
#[tokio::test]
async fn the_definition_reads_as_python_caches_it(
    #[case] stored: Option<&'static str>,
    #[case] cached: Option<&str>,
) {
    let postgres = MigratedPostgres::start().await.unwrap();
    if let Some(stored) = stored {
        execute(postgres.pool(), stored).await;
    }
    let definitions =
        AppDefinitionDatabase::new(Arc::new(ConfigRepository::new(database(&postgres))));

    let read = definitions.find_definition().await;

    assert_eq!(
        read.map(dumped)
            .map_err(|error| matches!(error, Error::Row { .. })),
        cached.map(str::to_owned).ok_or(true)
    );
}

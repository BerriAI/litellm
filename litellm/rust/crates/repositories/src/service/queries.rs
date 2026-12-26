//! The statements behind services, the APIs agent sessions reach through the proxy.

use litellm_db::Error;
use serde_json::value::RawValue;
use sqlx::{PgExecutor, types::Json};

use crate::RawJson;

/// One stored service. `auth` names where its key goes and which secret holds it, never the key.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct Service {
    pub service_id: String,
    pub name: String,
    pub r#type: String,
    pub settings: RawJson,
    pub source: String,
    pub auth: RawJson,
    pub how_to_use: String,
    pub enabled: bool,
}

/// What an admin says about a service, stored whole on every write.
pub struct ServiceDefinition<'a> {
    pub name: &'a str,
    pub r#type: &'a str,
    /// What only this type of service has.
    pub settings: &'a RawValue,
    pub source: &'a str,
    pub auth: &'a RawValue,
    pub how_to_use: &'a str,
    pub enabled: bool,
}

pub(super) async fn insert_service(
    executor: impl PgExecutor<'_>,
    service_id: &str,
    service: &ServiceDefinition<'_>,
    created_by: Option<&str>,
) -> Result<bool, Error> {
    let done = sqlx::query_file!(
        "src/service/queries/insert_service.sql",
        service_id,
        service.name,
        service.r#type,
        Json(service.settings) as _,
        service.source,
        Json(service.auth) as _,
        service.how_to_use,
        service.enabled,
        created_by,
    )
    .execute(executor)
    .await?;
    Ok(done.rows_affected() == 1)
}

pub(super) async fn update_service(
    executor: impl PgExecutor<'_>,
    service: &ServiceDefinition<'_>,
    updated_by: Option<&str>,
) -> Result<bool, Error> {
    let done = sqlx::query_file!(
        "src/service/queries/update_service.sql",
        service.name,
        service.r#type,
        Json(service.settings) as _,
        service.source,
        Json(service.auth) as _,
        service.how_to_use,
        service.enabled,
        updated_by,
    )
    .execute(executor)
    .await?;
    Ok(done.rows_affected() == 1)
}

pub(super) async fn delete_service(
    executor: impl PgExecutor<'_>,
    name: &str,
) -> Result<bool, Error> {
    let done = sqlx::query_file!("src/service/queries/delete_service.sql", name)
        .execute(executor)
        .await?;
    Ok(done.rows_affected() == 1)
}

pub(super) async fn find_services(
    executor: impl PgExecutor<'_>,
    names: Option<&[String]>,
) -> Result<Vec<Service>, Error> {
    Ok(
        sqlx::query_file_as!(Service, "src/service/queries/find_services.sql", names as _)
            .fetch_all(executor)
            .await?,
    )
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use serde_json::value::RawValue;
    use sqlx::PgPool;

    use super::{ServiceDefinition, delete_service, find_services, insert_service, update_service};
    use crate::test_support::database_pool;

    fn raw(json: &str) -> Result<Box<RawValue>, serde_json::Error> {
        RawValue::from_string(json.to_owned())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_name_is_taken_once_and_a_change_keeps_the_service_id(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let (settings, moved_settings) = (raw(r#"{"url":"a"}"#)?, raw(r#"{"url":"b"}"#)?);
        let auth = raw("[]")?;
        let first = ServiceDefinition {
            name: "svc-test-a",
            r#type: "http",
            settings: &settings,
            source: "default",
            auth: &auth,
            how_to_use: "read only",
            enabled: true,
        };
        let moved = ServiceDefinition {
            settings: &moved_settings,
            enabled: false,
            ..first
        };
        let unknown = ServiceDefinition {
            name: "svc-test-none",
            ..moved
        };

        assert!(insert_service(&mut *tx, "id-1", &first, Some("admin")).await?);
        assert!(!insert_service(&mut *tx, "id-2", &moved, None).await?);
        let names = ["svc-test-a".to_owned(), "svc-test-none".to_owned()];
        let stored = find_services(&mut *tx, Some(&names)).await?;
        assert!(update_service(&mut *tx, &moved, None).await?);
        assert!(!update_service(&mut *tx, &unknown, None).await?);
        let changed = find_services(&mut *tx, Some(&names)).await?;

        let seen = |services: &[super::Service]| {
            services
                .iter()
                .map(|service| {
                    (
                        service.service_id.clone(),
                        service.r#type.clone(),
                        service.settings.0.get().replace(' ', ""),
                        service.enabled,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            seen(&stored),
            [("id-1".into(), "http".into(), settings.get().into(), true)]
        );
        assert_eq!(
            seen(&changed),
            [(
                "id-1".into(),
                "http".into(),
                moved_settings.get().into(),
                false
            )]
        );
        assert!(delete_service(&mut *tx, "svc-test-a").await?);
        assert!(!delete_service(&mut *tx, "svc-test-a").await?);
        assert!(find_services(&mut *tx, Some(&names)).await?.is_empty());
        Ok(())
    }
}

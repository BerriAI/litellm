//! The statements behind a person's connections to services, kept in the table of per-user provider credentials.

use litellm_db::Error;
use sqlx::PgExecutor;

/// One person's stored key for one service, encrypted by the caller.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct ServiceConnection {
    pub credential_name: String,
    pub credential_b64: String,
}

pub(super) async fn upsert_service_connection(
    executor: impl PgExecutor<'_>,
    id: &str,
    user_id: &str,
    credential_name: &str,
    credential_b64: &str,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/service_connection/queries/upsert_service_connection.sql",
        id,
        user_id,
        credential_name,
        credential_b64,
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn delete_service_connections(
    executor: impl PgExecutor<'_>,
    credential_name: &str,
    user_id: Option<&str>,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/service_connection/queries/delete_service_connections.sql",
        credential_name,
        user_id,
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn find_service_connections(
    executor: impl PgExecutor<'_>,
    user_id: &str,
    credential_names: &[String],
) -> Result<Vec<ServiceConnection>, Error> {
    Ok(sqlx::query_file_as!(
        ServiceConnection,
        "src/service_connection/queries/find_service_connections.sql",
        user_id,
        credential_names,
    )
    .fetch_all(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use sqlx::PgPool;

    use super::{delete_service_connections, find_service_connections, upsert_service_connection};
    use crate::test_support::database_pool;

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_connection_is_replaced_read_and_removed_for_its_own_person_and_service_only(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        sqlx::query!(
            r#"INSERT INTO "LiteLLM_UserProviderCredentials" (id, user_id, credential_name, provider, credential_b64)
               VALUES ('conn-other', 'conn-alice', 'service:c', 'github_copilot', 'theirs')"#
        )
        .execute(&mut *tx)
        .await?;
        for (id, person, service, value) in [
            ("conn-1", "conn-alice", "service:a", "first"),
            ("conn-2", "conn-alice", "service:a", "second"),
            ("conn-3", "conn-alice", "service:b", "b"),
            ("conn-4", "conn-bob", "service:a", "bob"),
            ("conn-5", "conn-alice", "service:c", "must not replace"),
        ] {
            upsert_service_connection(&mut *tx, id, person, service, value).await?;
        }
        let asked = ["service:a", "service:b", "service:c"].map(str::to_owned);
        let read = async |tx: &mut sqlx::PgTransaction<'_>, person: &str| {
            let mut values: Vec<_> = find_service_connections(&mut **tx, person, &asked)
                .await?
                .into_iter()
                .map(|found| found.credential_b64)
                .collect();
            values.sort();
            Ok::<_, litellm_db::Error>(values)
        };

        assert_eq!(read(&mut tx, "conn-alice").await?, ["b", "second"]);
        assert!(
            find_service_connections(&mut *tx, "conn-alice", &[])
                .await?
                .is_empty()
        );
        delete_service_connections(&mut *tx, "service:a", Some("conn-alice")).await?;
        assert_eq!(read(&mut tx, "conn-alice").await?, ["b"]);
        assert_eq!(read(&mut tx, "conn-bob").await?, ["bob"]);
        delete_service_connections(&mut *tx, "service:a", None).await?;
        delete_service_connections(&mut *tx, "service:c", None).await?;
        assert!(read(&mut tx, "conn-bob").await?.is_empty());
        let kept = sqlx::query_scalar!(
            r#"SELECT credential_b64 FROM "LiteLLM_UserProviderCredentials" WHERE id = 'conn-other'"#
        )
        .fetch_one(&mut *tx)
        .await?;
        assert_eq!(kept, "theirs");
        Ok(())
    }
}

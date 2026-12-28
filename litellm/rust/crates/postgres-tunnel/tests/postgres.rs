//! A real client reaches a real Postgres through the tunnel, which is the only one that knows the password.

use std::{error::Error as StdError, future::pending, str::FromStr, sync::Arc};

use litellm_db_testing::MigratedPostgres;
use litellm_postgres_tunnel::{Encryption, Login, Target, serve};
use litellm_secret_value::SecretValue;
use rstest::rstest;
use sqlx::{
    Connection, PgConnection,
    postgres::{PgConnectOptions, PgSslMode},
};
use tokio::net::TcpListener;

#[rstest]
#[case::the_stored_password(None, None)]
#[case::a_wrong_password(Some("credential-value"), Some("28000"))]
#[tokio::test]
async fn a_client_without_a_password_gets_the_stored_login(
    #[case] stored: Option<&str>,
    #[case] refused: Option<&str>,
) -> Result<(), Box<dyn StdError>> {
    let postgres = MigratedPostgres::start().await?;
    let address = PgConnectOptions::from_str(postgres.url())?;
    let target = Arc::new(Target {
        host: address.get_host().to_owned(),
        port: address.get_port(),
        database: address.get_database().unwrap_or("postgres").to_owned(),
        encryption: Encryption::Off,
    });
    let login = Arc::new(Login {
        username: address.get_username().to_owned(),
        password: SecretValue::new(stored.unwrap_or(postgres.password())),
    });
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    litellm_call_scope::spawn_detached(async move {
        while let Ok((client, _)) = listener.accept().await {
            let (target, login) = (Arc::clone(&target), Arc::clone(&login));
            litellm_call_scope::spawn_detached(async move {
                serve(client, &target, &login, |_| {}, pending()).await
            });
        }
    });
    let client = PgConnectOptions::new_without_pgpass()
        .host("127.0.0.1")
        .port(port)
        .username("agent")
        .ssl_mode(PgSslMode::Disable);

    match (PgConnection::connect_with(&client).await, refused) {
        (Ok(mut connection), None) => {
            #[expect(clippy::disallowed_methods, reason = "not a query of the proxy")]
            let found: (String, i64) =
                sqlx::query_as("SELECT current_user::text, count(*) FROM generate_series(1, 5000)")
                    .fetch_one(&mut connection)
                    .await?;
            assert_eq!(found, (address.get_username().to_owned(), 5000));
        }
        (Err(sqlx::Error::Database(error)), Some(code)) => {
            assert_eq!(error.code().as_deref(), Some(code));
            assert!(!error.message().contains("credential-value"));
        }
        (Ok(_), Some(_)) => panic!("a wrong password must not connect"),
        (Err(error), _) => return Err(error.into()),
    }
    Ok(())
}

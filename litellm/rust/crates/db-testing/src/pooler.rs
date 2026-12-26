use std::time::Duration;

use testcontainers_modules::testcontainers::{
    ContainerAsync, GenericImage, ImageExt,
    core::{IntoContainerPort, WaitFor, wait::LogWaitStrategy},
    runners::AsyncRunner,
};

use crate::{
    Error, MigratedPostgres,
    postgres::{DATABASE, PORT, USER, connection_url},
};

const PGBOUNCER_IMAGE: &str = "ghcr.io/cloudnative-pg/pgbouncer";
const PGBOUNCER_TAG: &str =
    "1.19.1@sha256:cb86024711fc540005ef341cae64eca6e3e99f58632f2c4a13069902dd84d1d6";
const PGBOUNCER_PORT: u16 = 6432;

const SUPAVISOR_IMAGE: &str = "supabase/supavisor";
const SUPAVISOR_TAG: &str =
    "2.7.4@sha256:466297ba00956e2d1cbd56a4362fbd5dbc9c2a47ad83e8ca9bdb877f743315ee";
const SUPAVISOR_SESSION_PORT: u16 = 5432;
const SUPAVISOR_TRANSACTION_PORT: u16 = 6543;
const SUPAVISOR_TENANT: &str = "pooled";
const SUPAVISOR_TENANT_SEED: &str = include_str!("supavisor_tenant.exs");
const SUPAVISOR_STARTUP: Duration = Duration::from_secs(180);
// The tenant seed boots the application once and exits before the server boots it for good.
const SUPAVISOR_BOOTS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolerImage {
    /// PgBouncer before 1.20 with no `ignore_startup_parameters`, so it refuses every startup parameter it
    /// does not track.
    PgBouncer,
    Supavisor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::Display)]
pub enum PoolMode {
    #[strum(serialize = "session")]
    Session,
    #[strum(serialize = "transaction")]
    Transaction,
}

pub struct Pooler {
    _container: ContainerAsync<GenericImage>,
    url: String,
}

impl Pooler {
    pub async fn start(
        image: PoolerImage,
        mode: PoolMode,
        postgres: &MigratedPostgres,
    ) -> Result<Self, Error> {
        match image {
            PoolerImage::PgBouncer => Self::pgbouncer(mode, postgres, 20).await,
            PoolerImage::Supavisor => supavisor(mode, postgres).await,
        }
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub async fn pgbouncer(
        mode: PoolMode,
        postgres: &MigratedPostgres,
        server_connections: u16,
    ) -> Result<Pooler, Error> {
        Self::pgbouncer_with_reset(mode, postgres, server_connections, false).await
    }

    pub async fn pgbouncer_with_reset(
        mode: PoolMode,
        postgres: &MigratedPostgres,
        server_connections: u16,
        reset_always: bool,
    ) -> Result<Pooler, Error> {
        Self::pgbouncer_with_rotation(mode, postgres, server_connections, reset_always, false).await
    }

    pub async fn pgbouncer_with_rotation(
        mode: PoolMode,
        postgres: &MigratedPostgres,
        server_connections: u16,
        reset_always: bool,
        round_robin: bool,
    ) -> Result<Pooler, Error> {
        let password = postgres.password();
        let config = format!(
            "[databases]\n\
         * = host={} port={PORT} user={USER} password={password}\n\
         [pgbouncer]\n\
         listen_addr = 0.0.0.0\n\
         listen_port = {PGBOUNCER_PORT}\n\
         auth_type = scram-sha-256\n\
         auth_file = /pool/users.txt\n\
         default_pool_size = {server_connections}\n\
         server_reset_query_always = {}\n\
         server_round_robin = {}\n\
         pool_mode = {mode}\n",
            postgres.bridge_address(),
            u8::from(reset_always),
            u8::from(round_robin),
        );
        let container = GenericImage::new(PGBOUNCER_IMAGE, PGBOUNCER_TAG)
            .with_entrypoint("/usr/bin/pgbouncer")
            .with_exposed_port(PGBOUNCER_PORT.tcp())
            .with_wait_for(WaitFor::message_on_stderr("process up"))
            .with_cmd(["/pool/pgbouncer.ini"])
            .with_copy_to("/pool/pgbouncer.ini", config.into_bytes())
            .with_copy_to(
                "/pool/users.txt",
                format!("\"{USER}\" \"{password}\"\n").into_bytes(),
            )
            .start()
            .await?;
        let url = connection_url(
            "postgresql",
            USER,
            password,
            container.get_host().await?,
            container.get_host_port_ipv4(PGBOUNCER_PORT).await?,
        );
        Ok(Pooler {
            _container: container,
            url,
        })
    }
}

async fn supavisor(mode: PoolMode, postgres: &MigratedPostgres) -> Result<Pooler, Error> {
    #[expect(
        clippy::disallowed_methods,
        reason = "Supavisor's own schema is outside the compile-checked query set"
    )]
    sqlx::query("CREATE SCHEMA IF NOT EXISTS _supavisor")
        .execute(postgres.pool())
        .await?;
    let upstream = postgres.bridge_address();
    let container = GenericImage::new(SUPAVISOR_IMAGE, SUPAVISOR_TAG)
        .with_exposed_port(SUPAVISOR_SESSION_PORT.tcp())
        .with_exposed_port(SUPAVISOR_TRANSACTION_PORT.tcp())
        .with_wait_for(WaitFor::log(
            LogWaitStrategy::stdout_or_stderr("Access SupavisorWeb.Endpoint")
                .with_times(SUPAVISOR_BOOTS),
        ))
        .with_cmd([
            "/bin/sh",
            "-c",
            r#"/app/bin/migrate && /app/bin/supavisor eval "$TENANT_SEED" && /app/bin/server"#,
        ])
        .with_startup_timeout(SUPAVISOR_STARTUP)
        // Unset, the entry script exits when it cannot raise the open-file limit, which a CI runner forbids.
        .with_env_var("RLIMIT_NOFILE", "")
        .with_env_var("PORT", "4000")
        .with_env_var(
            "DATABASE_URL",
            connection_url("ecto", USER, postgres.password(), upstream, PORT),
        )
        .with_env_var("CLUSTER_POSTGRES", "true")
        .with_env_var("REGION", "local")
        .with_env_var("ERL_AFLAGS", "-proto_dist inet_tcp")
        .with_env_var("SECRET_KEY_BASE", "k".repeat(64))
        .with_env_var("VAULT_ENC_KEY", "v".repeat(32))
        .with_env_var("API_JWT_SECRET", "j".repeat(32))
        .with_env_var("METRICS_JWT_SECRET", "j".repeat(32))
        .with_env_var("TENANT_SEED", SUPAVISOR_TENANT_SEED)
        .with_env_var("TENANT", SUPAVISOR_TENANT)
        .with_env_var("UPSTREAM_HOST", upstream.to_string())
        .with_env_var("UPSTREAM_PORT", PORT.to_string())
        .with_env_var("UPSTREAM_DATABASE", DATABASE)
        .with_env_var("UPSTREAM_USER", USER)
        .with_env_var("UPSTREAM_PASSWORD", postgres.password())
        .start()
        .await?;
    let port = match mode {
        PoolMode::Session => SUPAVISOR_SESSION_PORT,
        PoolMode::Transaction => SUPAVISOR_TRANSACTION_PORT,
    };
    let url = connection_url(
        "postgresql",
        &format!("{USER}.{SUPAVISOR_TENANT}"),
        postgres.password(),
        container.get_host().await?,
        container.get_host_port_ipv4(port).await?,
    );
    Ok(Pooler {
        _container: container,
        url,
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use sqlx::{ConnectOptions, PgPool, postgres::PgConnectOptions};

    use super::{MigratedPostgres, PoolMode, Pooler, PoolerImage};

    #[rstest]
    #[tokio::test]
    async fn pgbouncer_requires_the_fixture_password() {
        let postgres = MigratedPostgres::start().await.unwrap();
        let pooler = Pooler::start(PoolerImage::PgBouncer, PoolMode::Session, &postgres)
            .await
            .unwrap();
        let valid = pooler
            .url()
            .parse::<PgConnectOptions>()
            .unwrap()
            .extra_float_digits(None);
        let pool = PgPool::connect_with(valid.clone()).await.unwrap();
        pool.close().await;

        let rejected = valid.password("incorrect").connect().await;
        assert!(matches!(rejected, Err(sqlx::Error::Database(_))));
    }
}

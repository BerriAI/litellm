use std::time::Duration;

use testcontainers_modules::testcontainers::{
    ContainerAsync, GenericImage, ImageExt,
    core::{Host, IntoContainerPort, WaitFor, wait::LogWaitStrategy},
    runners::AsyncRunner,
};

use crate::{
    Error, MigratedPostgres,
    postgres::{DATABASE, PASSWORD, USER},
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

const UPSTREAM_HOST: &str = "host.docker.internal";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolerImage {
    /// PgBouncer before 1.20 with no `ignore_startup_parameters`, so it refuses every startup parameter it
    /// does not track.
    PgBouncer,
    Supavisor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolMode {
    Session,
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
            PoolerImage::PgBouncer => pgbouncer(mode, postgres).await,
            PoolerImage::Supavisor => supavisor(mode, postgres).await,
        }
    }

    pub fn url(&self) -> &str {
        &self.url
    }
}

async fn pgbouncer(mode: PoolMode, postgres: &MigratedPostgres) -> Result<Pooler, Error> {
    let pool_mode = match mode {
        PoolMode::Session => "session",
        PoolMode::Transaction => "transaction",
    };
    let config = format!(
        "[databases]\n\
         * = host={UPSTREAM_HOST} port={} user={USER} password={PASSWORD}\n\
         [pgbouncer]\n\
         listen_addr = 0.0.0.0\n\
         listen_port = {PGBOUNCER_PORT}\n\
         auth_type = trust\n\
         auth_file = /pool/users.txt\n\
         pool_mode = {pool_mode}\n",
        postgres.host_port(),
    );
    let container = GenericImage::new(PGBOUNCER_IMAGE, PGBOUNCER_TAG)
        .with_entrypoint("/usr/bin/pgbouncer")
        .with_exposed_port(PGBOUNCER_PORT.tcp())
        .with_wait_for(WaitFor::message_on_stderr("process up"))
        .with_cmd(["/pool/pgbouncer.ini"])
        .with_host(UPSTREAM_HOST, Host::HostGateway)
        .with_copy_to("/pool/pgbouncer.ini", config.into_bytes())
        .with_copy_to(
            "/pool/users.txt",
            format!("\"{USER}\" \"{PASSWORD}\"\n").into_bytes(),
        )
        .start()
        .await?;
    let url = format!(
        "postgresql://{USER}:{PASSWORD}@{}:{}/{DATABASE}",
        container.get_host().await?,
        container.get_host_port_ipv4(PGBOUNCER_PORT).await?,
    );
    Ok(Pooler {
        _container: container,
        url,
    })
}

async fn supavisor(mode: PoolMode, postgres: &MigratedPostgres) -> Result<Pooler, Error> {
    #[expect(
        clippy::disallowed_methods,
        reason = "Supavisor's own schema is outside the compile-checked query set"
    )]
    sqlx::query("CREATE SCHEMA IF NOT EXISTS _supavisor")
        .execute(postgres.pool())
        .await?;
    let upstream_port = postgres.host_port();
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
        .with_host(UPSTREAM_HOST, Host::HostGateway)
        .with_startup_timeout(SUPAVISOR_STARTUP)
        .with_env_var("PORT", "4000")
        .with_env_var(
            "DATABASE_URL",
            format!("ecto://{USER}:{PASSWORD}@{UPSTREAM_HOST}:{upstream_port}/{DATABASE}"),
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
        .with_env_var("UPSTREAM_HOST", UPSTREAM_HOST)
        .with_env_var("UPSTREAM_PORT", upstream_port.to_string())
        .with_env_var("UPSTREAM_DATABASE", DATABASE)
        .with_env_var("UPSTREAM_USER", USER)
        .with_env_var("UPSTREAM_PASSWORD", PASSWORD)
        .start()
        .await?;
    let port = match mode {
        PoolMode::Session => SUPAVISOR_SESSION_PORT,
        PoolMode::Transaction => SUPAVISOR_TRANSACTION_PORT,
    };
    let url = format!(
        "postgresql://{USER}.{SUPAVISOR_TENANT}:{PASSWORD}@{}:{}/{DATABASE}",
        container.get_host().await?,
        container.get_host_port_ipv4(port).await?,
    );
    Ok(Pooler {
        _container: container,
        url,
    })
}

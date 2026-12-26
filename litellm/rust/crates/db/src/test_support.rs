use std::{error::Error as StdError, str::FromStr};

use litellm_secret_value::SecretValue;
use rstest::fixture;
use sqlx::{PgPool, postgres::PgConnectOptions};

use crate::{ConnectOptions, PoolLimits, Schema, SslMode};

#[fixture]
pub async fn database_pool() -> Result<PgPool, Box<dyn StdError>> {
    let database_url = std::env::var("DATABASE_URL")?;
    Ok(PgPool::connect(&database_url).await?)
}

pub fn database_connect_options() -> Result<ConnectOptions, Box<dyn StdError>> {
    let database_url = std::env::var("DATABASE_URL")?;
    let options = PgConnectOptions::from_str(&database_url)?;
    Ok(ConnectOptions {
        host: options.get_host().to_owned(),
        port: options.get_port(),
        socket: None,
        username: options.get_username().to_owned(),
        password: url::Url::parse(&database_url)?
            .password()
            .map(SecretValue::new),
        database: options.get_database().unwrap_or("postgres").to_owned(),
        ssl_mode: SslMode::Prefer,
        ssl_root_cert: None,
        ssl_client: None,
        application_name: None,
        schema: Schema::Unpinned,
        options: Vec::new(),
        statement_cache_capacity: 100,
        pool: PoolLimits {
            max_connections: 4,
            acquire_timeout_seconds: Some(10.0),
            connect_timeout_seconds: Some(5.0),
            idle_timeout_seconds: None,
            socket_timeout_seconds: None,
        },
    })
}

pub fn local_connect_options(port: u16) -> ConnectOptions {
    ConnectOptions {
        host: "127.0.0.1".to_owned(),
        port,
        socket: None,
        username: "litellm".to_owned(),
        password: None,
        database: "proxy".to_owned(),
        ssl_mode: SslMode::Disable,
        ssl_root_cert: None,
        ssl_client: None,
        application_name: None,
        schema: Schema::Unpinned,
        options: Vec::new(),
        statement_cache_capacity: 0,
        pool: PoolLimits {
            max_connections: 1,
            acquire_timeout_seconds: Some(60.0),
            connect_timeout_seconds: Some(5.0),
            idle_timeout_seconds: None,
            socket_timeout_seconds: None,
        },
    }
}

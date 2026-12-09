//! The upstream TLS settings written to PgBouncer's ini file.

use std::{fmt, path::Path};

use litellm_db::{ConnectOptions as PoolOptions, SslMode};
use litellm_python_compat::repr::str_repr;

use crate::{DatabaseUrl, Error, Overlay, query::Key, tls::CaFile};

#[derive(Clone, Copy, PartialEq, Eq, strum::EnumString, strum::Display)]
enum Mode {
    #[strum(serialize = "disable")]
    Disable,
    #[strum(serialize = "allow")]
    Allow,
    #[strum(serialize = "prefer")]
    Prefer,
    #[strum(serialize = "require")]
    Require,
    #[strum(serialize = "verify-ca")]
    VerifyCa,
    #[strum(serialize = "verify-full")]
    VerifyFull,
}

/// PgBouncer can only verify a server against a CA file.
pub struct ConnectOptions {
    mode: Mode,
    ca_file: Option<CaFile>,
}

#[derive(Debug, thiserror::Error)]
pub enum Refusal {
    #[error(transparent)]
    Pool(#[from] Error),
    #[error("unsupported sslmode {0} on DATABASE_URL")]
    UnsupportedMode(String),
    #[error(
        "DATABASE_URL asks for a verified TLS connection but names no CA bundle; add sslcert=<ca.pem> (or sslrootcert=) so the in-container PgBouncer can verify Postgres"
    )]
    NoCaFile,
    #[error("client certificates (sslidentity) are not supported with the in-container PgBouncer")]
    ClientIdentity,
}

impl ConnectOptions {
    fn new(mode: Mode, ca_file: Option<CaFile>) -> Result<Self, Refusal> {
        if matches!(mode, Mode::VerifyCa | Mode::VerifyFull) && ca_file.is_none() {
            return Err(Refusal::NoCaFile);
        }
        Ok(Self { mode, ca_file })
    }

    pub fn ca_source(&self) -> Option<&Path> {
        self.ca_file.as_ref().map(|file| file.0.as_path())
    }

    /// PgBouncer reads the runtime copy after dropping privileges.
    pub fn with_runtime_ca(mut self, copy: &Path) -> Self {
        self.ca_file = self.ca_file.map(|_| CaFile(copy.into()));
        self
    }
}

pub struct Upstream {
    pub tls: ConnectOptions,
    pub host: String,
    pub port: u16,
}

pub async fn upstream(url: &DatabaseUrl, overlay: &Overlay) -> Result<Upstream, Refusal> {
    if url.query.last(Key::Sslidentity).is_some() || url.query.get(Key::Sslkey).is_some() {
        return Err(Refusal::ClientIdentity);
    }
    if let Some(mode) = url.query.get(Key::Sslmode)
        && mode.parse::<Mode>().is_err()
    {
        return Err(Refusal::UnsupportedMode(str_repr(mode)));
    }
    let (pool, _) = crate::resolve_endpoint(url, overlay).await?;
    Ok(Upstream {
        tls: ConnectOptions::try_from(&pool)?,
        host: pool
            .socket
            .map_or(pool.host, |dir| dir.to_string_lossy().into_owned()),
        port: pool.port,
    })
}

impl TryFrom<&PoolOptions> for ConnectOptions {
    type Error = Refusal;

    fn try_from(pool: &PoolOptions) -> Result<Self, Self::Error> {
        if pool.ssl_client.is_some() {
            return Err(Refusal::ClientIdentity);
        }
        let mode = match pool.ssl_mode {
            SslMode::Disable => Mode::Disable,
            SslMode::Prefer => Mode::Prefer,
            SslMode::Require => Mode::Require,
            SslMode::VerifyCa => Mode::VerifyCa,
            SslMode::VerifyFull => Mode::VerifyFull,
        };
        Self::new(mode, pool.ssl_root_cert.clone().map(CaFile))
    }
}

impl fmt::Display for ConnectOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "server_tls_sslmode = {}", self.mode)?;
        if let Some(ca) = self.ca_source() {
            write!(f, "\nserver_tls_ca_file = {}", ca.display())?;
        }
        Ok(())
    }
}

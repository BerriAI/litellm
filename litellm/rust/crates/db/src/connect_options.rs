use std::{path::PathBuf, time::Duration};

use litellm_secret_value::SecretValue;
use serde::Deserialize;
use sqlx::{
    PgPool,
    postgres::{PgConnectOptions, PgPoolOptions, PgSslMode},
};

use crate::Error;

const WAIT_FOREVER: Duration = Duration::from_secs(100 * 365 * 24 * 60 * 60);

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ConnectOptions {
    pub host: String,
    pub port: u16,
    pub socket: Option<PathBuf>,
    pub username: String,
    pub password: Option<SecretValue>,
    pub database: String,
    pub ssl_mode: SslMode,
    pub ssl_root_cert: Option<PathBuf>,
    pub ssl_client: Option<ClientIdentity>,
    pub application_name: Option<String>,
    pub schema: Option<String>,
    pub options: Vec<(String, String)>,
    pub statement_cache_capacity: usize,
    pub pool: PoolLimits,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum SslMode {
    Disable,
    Prefer,
    Require,
    VerifyCa,
    VerifyFull,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ClientIdentity {
    pub cert_pem: String,
    pub key_pem: SecretValue,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct PoolLimits {
    pub max_connections: u32,
    pub acquire_timeout_seconds: Option<f64>,
    pub connect_timeout_seconds: Option<f64>,
    pub idle_timeout_seconds: Option<f64>,
    pub socket_timeout_seconds: Option<f64>,
}

impl From<SslMode> for PgSslMode {
    fn from(mode: SslMode) -> Self {
        match mode {
            SslMode::Disable => Self::Disable,
            SslMode::Prefer => Self::Prefer,
            SslMode::Require => Self::Require,
            SslMode::VerifyCa => Self::VerifyCa,
            SslMode::VerifyFull => Self::VerifyFull,
        }
    }
}

impl ConnectOptions {
    pub fn with_password(&self, password: SecretValue) -> Self {
        Self {
            password: Some(password),
            ..self.clone()
        }
    }

    pub fn pool_options(&self) -> Result<PgPoolOptions, Error> {
        let limits = self.pool;
        Ok(PgPoolOptions::new()
            .min_connections(0)
            .max_connections(limits.max_connections)
            .acquire_timeout(seconds(limits.acquire_timeout_seconds)?.unwrap_or(WAIT_FOREVER))
            .idle_timeout(seconds(limits.idle_timeout_seconds)?))
    }

    pub fn pool(&self) -> Result<PgPool, Error> {
        Ok(self
            .pool_options()?
            .connect_lazy_with(PgConnectOptions::from(self)))
    }

    pub fn names_statements(&self) -> bool {
        self.statement_cache_capacity > 0
    }

    pub fn socket_timeout(&self) -> Result<Option<Duration>, Error> {
        seconds(self.pool.socket_timeout_seconds)
    }

    pub fn connect_timeout(&self) -> Result<Option<Duration>, Error> {
        seconds(self.pool.connect_timeout_seconds)
    }
}

impl From<&ConnectOptions> for PgConnectOptions {
    fn from(settings: &ConnectOptions) -> Self {
        let options = Self::new_without_pgpass()
            .host(&settings.host)
            .port(settings.port)
            .username(&settings.username)
            .database(&settings.database)
            .ssl_mode(settings.ssl_mode.into())
            .extra_float_digits(None)
            .statement_cache_capacity(settings.statement_cache_capacity);
        let options = match settings.options.as_slice() {
            [] => options,
            settings => options.options(settings.iter().map(|(name, value)| (name, value))),
        };
        let options = match &settings.socket {
            Some(directory) => options.socket(directory),
            None => options,
        };
        let options = match &settings.password {
            Some(password) => options.password(password.expose()),
            None => options,
        };
        let options = match &settings.application_name {
            Some(name) => options.application_name(name),
            None => options,
        };
        let options = match &settings.ssl_client {
            Some(identity) => options
                .ssl_client_cert_from_pem(&identity.cert_pem)
                .ssl_client_key_from_pem(identity.key_pem.expose()),
            None => options,
        };
        match &settings.ssl_root_cert {
            Some(cert) => options.ssl_root_cert(cert),
            None => options,
        }
    }
}

fn seconds(value: Option<f64>) -> Result<Option<Duration>, Error> {
    value
        .map(Duration::try_from_secs_f64)
        .transpose()
        .map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use std::{error::Error as StdError, path::PathBuf, time::Duration};

    use litellm_secret_value::SecretValue;
    use rstest::rstest;
    use sqlx::{
        Connection, PgConnection,
        postgres::{PgConnectOptions, PgSslMode},
    };
    use tokio::{io::AsyncReadExt, net::TcpListener};

    use super::{ConnectOptions, PoolLimits, SslMode, WAIT_FOREVER};
    use crate::{Error, test_support::database_connect_options};

    const LIMITS: PoolLimits = PoolLimits {
        max_connections: 7,
        acquire_timeout_seconds: Some(2.5),
        connect_timeout_seconds: Some(5.0),
        idle_timeout_seconds: Some(60.0),
        socket_timeout_seconds: None,
    };

    fn endpoint() -> ConnectOptions {
        ConnectOptions {
            host: "db.internal".to_owned(),
            port: 6543,
            socket: None,
            username: "litellm".to_owned(),
            password: Some(SecretValue::new("first")),
            database: "proxy".to_owned(),
            ssl_mode: SslMode::VerifyFull,
            ssl_root_cert: None,
            ssl_client: None,
            application_name: Some("litellm-native".to_owned()),
            schema: None,
            options: vec![("statement_timeout".to_owned(), "30000".to_owned())],
            statement_cache_capacity: 100,
            pool: LIMITS,
        }
    }

    #[test]
    fn maps_to_sqlx_connect_options() {
        let options = PgConnectOptions::from(&endpoint());

        assert_eq!(options.get_host(), "db.internal");
        assert_eq!(options.get_port(), 6543);
        assert_eq!(options.get_socket(), None);
        assert_eq!(options.get_username(), "litellm");
        assert_eq!(options.get_database(), Some("proxy"));
        assert_eq!(options.get_application_name(), Some("litellm-native"));
        assert!(matches!(options.get_ssl_mode(), PgSslMode::VerifyFull));
        assert_eq!(options.get_options(), Some("-c statement_timeout=30000"));
    }

    // What PgBouncer before 1.20 tracks, which refuses any other startup parameter (`options` included)
    // unless ignore_startup_parameters lists it: https://www.pgbouncer.org/config.html#ignore_startup_parameters
    // and the 1.20.0 entry of https://www.pgbouncer.org/changelog.html (both read 2026-12-03)
    const PGBOUNCER_STARTUP_PARAMETERS: [&str; 7] = [
        "user",
        "database",
        "client_encoding",
        "datestyle",
        "timezone",
        "standard_conforming_strings",
        "application_name",
    ];

    async fn startup_parameter_names(
        endpoint: ConnectOptions,
    ) -> Result<Vec<String>, Box<dyn StdError>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let local = ConnectOptions {
            host: "127.0.0.1".to_owned(),
            port: listener.local_addr()?.port(),
            ssl_mode: SslMode::Disable,
            ..endpoint
        };
        let client = tokio::spawn(async move {
            PgConnection::connect_with(&PgConnectOptions::from(&local)).await
        });
        let (mut socket, _) = listener.accept().await?;
        let length = usize::try_from(socket.read_u32().await?)?;
        let mut packet = vec![0; length - 4];
        socket.read_exact(&mut packet).await?;
        client.abort();
        Ok(packet[4..]
            .split(|byte| *byte == 0)
            .step_by(2)
            .take_while(|name| !name.is_empty())
            .map(|name| String::from_utf8_lossy(name).to_lowercase())
            .collect())
    }

    #[rstest]
    #[case::no_session_settings(None)]
    #[case::custom_schema(Some("tenant"))]
    #[tokio::test]
    async fn sends_only_startup_parameters_pgbouncer_accepts(
        #[case] search_path: Option<&str>,
    ) -> Result<(), Box<dyn StdError>> {
        let names = startup_parameter_names(ConnectOptions {
            schema: search_path.map(str::to_owned),
            options: Vec::new(),
            ..endpoint()
        })
        .await?;

        let refused: Vec<&String> = names
            .iter()
            .filter(|name| !PGBOUNCER_STARTUP_PARAMETERS.contains(&name.as_str()))
            .collect();
        assert_eq!(refused, Vec::<&String>::new());
        assert!(names.contains(&"application_name".to_owned()));
        Ok(())
    }

    #[test]
    fn connects_through_a_unix_socket_directory() {
        let options = PgConnectOptions::from(&ConnectOptions {
            socket: Some(PathBuf::from("/cloudsql/project:region:instance")),
            ..endpoint()
        });

        assert_eq!(
            options.get_socket(),
            Some(&PathBuf::from("/cloudsql/project:region:instance"))
        );
    }

    #[tokio::test]
    async fn applies_pool_limits() -> Result<(), Error> {
        let pool = endpoint().pool()?;

        assert_eq!(pool.options().get_max_connections(), 7);
        assert_eq!(pool.options().get_min_connections(), 0);
        assert_eq!(
            pool.options().get_acquire_timeout(),
            Duration::from_millis(2500)
        );
        assert_eq!(
            pool.options().get_idle_timeout(),
            Some(Duration::from_secs(60))
        );
        assert_eq!(pool.size(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn missing_acquire_timeout_waits_forever() -> Result<(), Error> {
        let pool = ConnectOptions {
            pool: PoolLimits {
                acquire_timeout_seconds: None,
                ..LIMITS
            },
            ..endpoint()
        }
        .pool()?;

        assert_eq!(pool.options().get_acquire_timeout(), WAIT_FOREVER);
        Ok(())
    }

    #[rstest]
    #[case::negative(-1.0)]
    #[case::not_a_number(f64::NAN)]
    #[tokio::test]
    async fn rejects_invalid_durations(#[case] seconds: f64) {
        let error = ConnectOptions {
            pool: PoolLimits {
                acquire_timeout_seconds: Some(seconds),
                ..LIMITS
            },
            ..endpoint()
        }
        .pool()
        .expect_err("an invalid duration must not build a pool");

        assert!(matches!(error, Error::InvalidDuration(_)));
    }

    #[test]
    fn redacts_password() {
        assert!(!format!("{:?}", endpoint()).contains("first"));
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn waits_past_an_exhausted_pool_without_a_timeout() -> Result<(), Box<dyn StdError>> {
        let endpoint = database_connect_options()?;
        let pool = ConnectOptions {
            pool: PoolLimits {
                max_connections: 1,
                acquire_timeout_seconds: None,
                ..endpoint.pool
            },
            ..endpoint
        }
        .pool()?;
        let held = pool.acquire().await?;
        let waiter = tokio::spawn({
            let pool = pool.clone();
            async move { pool.acquire().await.map(drop) }
        });

        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(!waiter.is_finished());
        drop(held);

        waiter.await??;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn applies_session_options() -> Result<(), Box<dyn StdError>> {
        let pool = ConnectOptions {
            schema: Some("Other Schema".to_owned()),
            options: vec![
                ("statement_timeout".to_owned(), "1234".to_owned()),
                ("search_path".to_owned(), "overridden".to_owned()),
            ],
            application_name: Some("litellm-native".to_owned()),
            ..database_connect_options()?
        }
        .pool()?;

        #[expect(
            clippy::disallowed_methods,
            reason = "Session settings are not part of the compile-checked schema"
        )]
        let (statement_timeout, search_path, application_name): (String, String, String) =
            sqlx::query_as(
                "SELECT current_setting('statement_timeout'), current_setting('search_path'), \
                 current_setting('application_name')",
            )
            .fetch_one(&pool)
            .await?;

        assert_eq!(statement_timeout, "1234ms");
        assert_eq!(search_path, "overridden");
        assert_eq!(application_name, "litellm-native");
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn rotated_password_reaches_new_connections() -> Result<(), Box<dyn StdError>> {
        let endpoint = database_connect_options()?;
        let pool = endpoint
            .with_password(SecretValue::new("not-the-password"))
            .pool()?;
        #[expect(clippy::disallowed_methods, reason = "A probe query needs no schema")]
        let probe = || sqlx::query("SELECT 1");
        let stale = probe().execute(&pool).await;

        pool.set_connect_options(PgConnectOptions::from(&endpoint));
        probe().execute(&pool).await?;

        assert!(stale.is_err());
        Ok(())
    }

    struct AcceptTls;

    impl sqlx_core::net::WithSocket for AcceptTls {
        type Output = ();

        async fn with_socket<S: sqlx_core::net::Socket>(self, _socket: S) -> Self::Output {}
    }

    struct ConnectAndHandshake<'a> {
        config: sqlx_core::net::tls::TlsConfig<'a>,
    }

    impl sqlx_core::net::WithSocket for ConnectAndHandshake<'_> {
        type Output = sqlx::Result<()>;

        async fn with_socket<S: sqlx_core::net::Socket>(self, socket: S) -> Self::Output {
            sqlx_core::net::tls::handshake(socket, self.config, AcceptTls).await
        }
    }

    fn run_openssl(dir: &std::path::Path, args: &[&str]) -> Result<(), Box<dyn StdError>> {
        let output = std::process::Command::new("openssl")
            .current_dir(dir)
            .args(args)
            .output()?;
        if !output.status.success() {
            return Err(format!(
                "openssl {:?} failed: {}",
                args,
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
        Ok(())
    }

    struct TestPki {
        ca_pem: Vec<u8>,
        other_ca_pem: Vec<u8>,
        server_crt_pem: Vec<u8>,
        server_key_pem: Vec<u8>,
    }

    fn generate_test_pki(dir: &std::path::Path, san: &str) -> Result<TestPki, Box<dyn StdError>> {
        run_openssl(
            dir,
            &[
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                "ca.key",
                "-out",
                "ca.pem",
                "-days",
                "2",
                "-subj",
                "/CN=test-ca",
            ],
        )?;
        run_openssl(
            dir,
            &[
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                "other-ca.key",
                "-out",
                "other-ca.pem",
                "-days",
                "2",
                "-subj",
                "/CN=other-ca",
            ],
        )?;
        run_openssl(
            dir,
            &[
                "req",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                "server.key",
                "-out",
                "server.csr",
                "-subj",
                "/CN=db.lab.test",
            ],
        )?;
        std::fs::write(dir.join("ext.cnf"), format!("subjectAltName={san}\n"))?;
        run_openssl(
            dir,
            &[
                "x509",
                "-req",
                "-in",
                "server.csr",
                "-CA",
                "ca.pem",
                "-CAkey",
                "ca.key",
                "-CAcreateserial",
                "-out",
                "server.crt",
                "-days",
                "2",
                "-extfile",
                "ext.cnf",
            ],
        )?;
        Ok(TestPki {
            ca_pem: std::fs::read(dir.join("ca.pem"))?,
            other_ca_pem: std::fs::read(dir.join("other-ca.pem"))?,
            server_crt_pem: std::fs::read(dir.join("server.crt"))?,
            server_key_pem: std::fs::read(dir.join("server.key"))?,
        })
    }

    #[rstest]
    #[case::trailing_dot_san_and_dialed_host("DNS:db.lab.test.", "db.lab.test.", true, true)]
    #[case::trailing_dot_san_without_dialed_dot("DNS:db.lab.test.", "db.lab.test", true, true)]
    #[case::trailing_dot_san_case_insensitive("DNS:DB.Lab.Test.", "db.lab.test.", true, true)]
    #[case::normal_san_without_dot("DNS:db.lab.test", "db.lab.test", true, true)]
    #[case::trailing_dot_san_host_mismatch("DNS:other.lab.test.", "db.lab.test.", true, false)]
    #[case::wildcard_trailing_dot_san_rejected("DNS:*.lab.test.", "db.lab.test.", true, false)]
    #[case::double_trailing_dot_san_rejected("DNS:db.lab.test..", "db.lab.test.", true, false)]
    #[case::untrusted_ca_still_rejected("DNS:db.lab.test.", "db.lab.test.", false, false)]
    #[tokio::test]
    async fn verify_full_normalizes_single_trailing_dot_san(
        #[case] san: &str,
        #[case] dialed_host: &str,
        #[case] trust_issuing_ca: bool,
        #[case] should_succeed: bool,
    ) -> Result<(), Box<dyn StdError>> {
        use rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = tempfile::tempdir()?;
        let pki = generate_test_pki(dir.path(), san)?;

        let certs: Vec<CertificateDer<'static>> =
            CertificateDer::pem_slice_iter(&pki.server_crt_pem).collect::<Result<_, _>>()?;
        let key = PrivateKeyDer::from_pem_slice(&pki.server_key_pem)?;
        let provider = std::sync::Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let server_config = std::sync::Arc::new(
            rustls::ServerConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()?
                .with_no_client_auth()
                .with_single_cert(certs, key)?,
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();

        let server = tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let Ok(mut conn) = rustls::ServerConnection::new(server_config) else {
                return;
            };
            let mut buf = [0u8; 4096];
            while conn.is_handshaking() {
                let mut out = Vec::new();
                while conn.wants_write() {
                    if conn.write_tls(&mut out).is_err() {
                        return;
                    }
                }
                if !out.is_empty() && stream.write_all(&out).await.is_err() {
                    return;
                }
                if conn.wants_read() {
                    let Ok(n) = stream.read(&mut buf).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    let mut slice = &buf[..n];
                    if conn.read_tls(&mut slice).is_err() || conn.process_new_packets().is_err() {
                        let mut err_out = Vec::new();
                        let _ = conn.write_tls(&mut err_out);
                        let _ = stream.write_all(&err_out).await;
                        return;
                    }
                }
            }
            let mut out = Vec::new();
            while conn.wants_write() {
                if conn.write_tls(&mut out).is_err() {
                    return;
                }
            }
            let _ = stream.write_all(&out).await;
        });

        let root_cert = sqlx_core::net::tls::CertificateInput::Inline(if trust_issuing_ca {
            pki.ca_pem
        } else {
            pki.other_ca_pem
        });
        let config = sqlx_core::net::tls::TlsConfig {
            accept_invalid_certs: false,
            accept_invalid_hostnames: false,
            hostname: dialed_host,
            root_cert_path: Some(&root_cert),
            client_cert_path: None,
            client_key_path: None,
        };

        let result =
            sqlx_core::net::connect_tcp("127.0.0.1", port, ConnectAndHandshake { config }).await?;
        let _ = server.await;

        assert_eq!(
            result.is_ok(),
            should_succeed,
            "san={san}, dialed={dialed_host}, trust_ca={trust_issuing_ca}, result={result:?}"
        );
        Ok(())
    }
}

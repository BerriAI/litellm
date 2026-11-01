//! The bootstrap configuration (design §8.12): TOML, unknown keys rejected, durations in
//! humantime form. `check-config` and startup share every offline check (syntax, keys, value
//! formats, cross-field rules, outbound clients and the catalog source); only startup builds the
//! secret resolver, which reads backend credentials from the environment (a failure there also
//! exits 2). Errors name the key path and never echo a value.

use std::fmt;
use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use http::HeaderValue;
use ipnet::IpNet;
use litellm_api_http::inbound::InboundConfig;
use litellm_app::auth::{AuthConfig, MASTER_KEY_MIN_CHARS};
use litellm_app::config::ReloadConfig;
use litellm_app::config::seed::{parse_seed, validate};
use litellm_domain::cost::catalog::MAX_CATALOG_BYTES;
use litellm_domain::secret_ref::{SecretField, SecretRef};
use litellm_infra_catalog::remote::{RefreshSourceConfig, RemoteCatalogSource, RetryPolicy};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_postgres::durability::Durability;
use litellm_infra_postgres::pools::{self, PoolSizes, PoolsConfig};
use litellm_infra_redis::{RedisConfig, RedisMode, check_url as check_redis_url};
use litellm_infra_secrets::{
    AwsSecretsConfig, AzureSecretsConfig, CyberArkConfig, GcpSecretsConfig, KekConfig,
    SecretsConfig, VaultAuth, VaultConfig,
};
use litellm_infra_telemetry::{LogConfig, build_subscriber};
use litellm_ports::secrets::KekId;
use litellm_util::error::value_free_de_message;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde::de::{self, Deserializer};
use sha2::{Digest, Sha256};
use url::Url;

/// Why a configuration file was rejected. No variant carries a configured value.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ConfigError {
    #[error("cannot read the configuration file {}: {error}", path.display())]
    Read {
        path: PathBuf,
        error: std::io::Error,
    },
    #[error("invalid configuration at `{key}`{}: {reason}", line_suffix(*line))]
    Invalid {
        key: String,
        line: Option<usize>,
        reason: String,
    },
}

fn line_suffix(line: Option<usize>) -> String {
    line.map(|line| format!(" (line {line})"))
        .unwrap_or_default()
}

fn invalid(key: &str, reason: impl fmt::Display) -> ConfigError {
    ConfigError::Invalid {
        key: key.to_owned(),
        line: None,
        reason: reason.to_string(),
    }
}

/// A loaded file: the checked configuration, its raw table (for hot-reload diffs) and the
/// sha256 of its bytes.
pub(crate) struct LoadedConfig {
    pub(crate) config: BootstrapConfig,
    pub(crate) raw: toml::Table,
    pub(crate) sha256: String,
}

/// Reads and checks `path`.
pub(crate) fn load(path: &Path) -> Result<LoadedConfig, ConfigError> {
    let bytes = std::fs::read(path).map_err(|error| ConfigError::Read {
        path: path.to_owned(),
        error,
    })?;
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let text = String::from_utf8(bytes).map_err(|_| invalid("<file>", "not UTF-8"))?;
    let (config, raw) = parse(&text)?;
    Ok(LoadedConfig {
        config,
        raw,
        sha256,
    })
}

/// Checks `text` completely; the raw table is returned alongside.
pub(crate) fn parse(text: &str) -> Result<(BootstrapConfig, toml::Table), ConfigError> {
    let config: BootstrapConfig = serde_path_to_error::deserialize(toml::Deserializer::new(text))
        .map_err(|error| {
        let key = error.path().to_string();
        toml_error(text, key, &error.into_inner())
    })?;
    let raw: toml::Table =
        toml::from_str(text).map_err(|error| toml_error(text, "<file>".to_owned(), &error))?;
    // The filter syntax is only known to the logging stack; build one subscriber to check it.
    // Its parse error may quote the directive, so only the category is reported.
    build_subscriber(&config.log.config(), std::io::sink)
        .map_err(|_| invalid("log.level", "not a valid log filter directive"))?;
    config.check_rules()?;
    Ok((config, raw))
}

/// A TOML syntax or type error at `key`: its line and the value-free text of the message (a
/// type error quotes the value, which may be a secret pasted into the wrong key).
fn toml_error(text: &str, key: String, error: &toml::de::Error) -> ConfigError {
    ConfigError::Invalid {
        key,
        line: error.span().map(|span| line_of(text, span.start)),
        reason: value_free_de_message(error.message()),
    }
}

/// Offline validation for `check-config`: the file and the outbound objects built from it.
pub(crate) fn check(path: &Path) -> Result<(), ConfigError> {
    let loaded = load(path)?;
    let http = loaded.config.http_clients()?;
    loaded.config.catalog_source(&http)?;
    Ok(())
}

/// Reads and checks the seed file at `path` (syntax, payloads, references) and returns its text.
/// Errors name the credential or reference at fault and never echo a payload.
pub(crate) fn load_seed(path: &Path) -> Result<String, ConfigError> {
    let bytes = std::fs::read(path)
        .map_err(|error| invalid("seed", format!("cannot read {}: {error}", path.display())))?;
    let text = String::from_utf8(bytes).map_err(|_| invalid("seed", "not UTF-8"))?;
    let document = parse_seed(&text).map_err(|error| invalid("seed", error))?;
    validate(&document).map_err(|error| invalid("seed", error))?;
    Ok(text)
}

fn line_of(text: &str, offset: usize) -> usize {
    text.get(..offset)
        .map_or(0, |head| head.matches('\n').count())
        .saturating_add(1)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BootstrapConfig {
    #[serde(default)]
    pub(crate) server: ServerSection,
    #[serde(default)]
    pub(crate) log: LogSection,
    pub(crate) postgres: PostgresSection,
    pub(crate) redis: RedisSection,
    #[serde(default)]
    pub(crate) secrets: SecretsSection,
    pub(crate) kek: Keks,
    #[serde(default)]
    pub(crate) config_sync: ConfigSyncSection,
    #[serde(default)]
    pub(crate) heartbeat: HeartbeatSection,
    #[serde(default)]
    pub(crate) readiness: ReadinessSection,
    #[serde(default)]
    pub(crate) catalog: CatalogSection,
    #[serde(default)]
    pub(crate) seed: SeedSection,
    #[serde(default)]
    http: HttpSection,
    #[serde(default)]
    pub(crate) auth: AuthSection,
}

impl BootstrapConfig {
    /// The outbound client factory; rejects a proxy URL with userinfo.
    pub(crate) fn http_clients(&self) -> Result<HttpClients, ConfigError> {
        let defaults = HttpConfig::default();
        let http = &self.http;
        HttpClients::new(HttpConfig {
            connect_timeout: http.connect_timeout.unwrap_or(defaults.connect_timeout),
            request_timeout: http.request_timeout.unwrap_or(defaults.request_timeout),
            proxy: http.proxy.clone(),
            user_agent: http.user_agent.clone().unwrap_or(defaults.user_agent),
            ..defaults
        })
        .map_err(|error| invalid("http", error))
    }

    /// The remote catalog source when refreshing is enabled (design §8.8: off by default).
    pub(crate) fn catalog_source(
        &self,
        http: &HttpClients,
    ) -> Result<Option<RemoteCatalogSource>, ConfigError> {
        self.catalog
            .refresh
            .as_ref()
            .map(|refresh| {
                RemoteCatalogSource::new(
                    http,
                    RefreshSourceConfig {
                        url: refresh.url.clone(),
                        expected_sha256: refresh.expected_sha256.clone(),
                        pinned_commit: refresh.pinned_commit.clone(),
                        allow_private: refresh.allow_private_cidrs.clone(),
                        max_bytes: MAX_CATALOG_BYTES,
                        retry: RetryPolicy::default(),
                    },
                )
                .map_err(|error| invalid("catalog", error))
            })
            .transpose()
    }

    /// Cross-field rules and the syntax of every connection URL given inline (a `secret://`
    /// reference is checked once resolved, in the `secrets_kek` step).
    fn check_rules(&self) -> Result<(), ConfigError> {
        let sync = &self.config_sync;
        if sync.check_interval >= sync.deadline {
            return Err(invalid(
                "config_sync.check_interval",
                "must be shorter than config_sync.deadline",
            ));
        }
        let readiness = &self.readiness;
        if readiness.probe_interval >= readiness.probe_max_age {
            return Err(invalid(
                "readiness.probe_interval",
                "must be shorter than readiness.probe_max_age",
            ));
        }
        for (key, field, kind) in self.connection_urls() {
            if let SecretField::Inline(url) = field {
                kind.check(url).map_err(|reason| invalid(&key, reason))?;
            }
        }
        if let Some(SecretField::Inline(master_key)) = &self.auth.master_key {
            check_master_key(master_key)?;
        }
        Ok(())
    }

    /// Every connection URL with its key and the client it is for.
    fn connection_urls(&self) -> Vec<(String, &SecretField, UrlKind)> {
        let postgres = &self.postgres;
        let pg = UrlKind::Postgres;
        let mut urls = vec![
            (POSTGRES_URL.to_owned(), &postgres.url, pg),
            (POSTGRES_LISTEN_URL.to_owned(), &postgres.listen_url, pg),
        ];
        if let Some(replica) = &postgres.read_replica_url {
            urls.push((POSTGRES_READ_REPLICA_URL.to_owned(), replica, pg));
        }
        match &self.redis.topology {
            RedisTopology::Single(url) => urls.push((REDIS_URL.to_owned(), url, UrlKind::Redis)),
            RedisTopology::Cluster(nodes) => {
                for (index, url) in nodes.iter().enumerate() {
                    urls.push((redis_node_key(index), url, UrlKind::Redis));
                }
            }
        }
        urls
    }
}

// Keys of the connection URLs, as errors name them.
pub(crate) const POSTGRES_URL: &str = "postgres.url";
pub(crate) const POSTGRES_LISTEN_URL: &str = "postgres.listen_url";
pub(crate) const POSTGRES_READ_REPLICA_URL: &str = "postgres.read_replica_url";
pub(crate) const REDIS_URL: &str = "redis.url";

pub(crate) const AUTH_MASTER_KEY: &str = "auth.master_key";

/// The master key length rule of `Authenticator::new` (E-T19-1), checked when the file is
/// loaded (inline) or once the reference is resolved; the error never carries the value.
pub(crate) fn check_master_key(master_key: &SecretValue) -> Result<(), ConfigError> {
    if master_key.expose().chars().count() < MASTER_KEY_MIN_CHARS {
        return Err(invalid(
            AUTH_MASTER_KEY,
            format!("must be at least {MASTER_KEY_MIN_CHARS} characters"),
        ));
    }
    Ok(())
}

/// The key of the cluster seed node at `index`.
pub(crate) fn redis_node_key(index: usize) -> String {
    format!("redis.urls[{index}]")
}

/// The client a connection URL is for; its syntax is checked by that client's own parser.
#[derive(Debug, Clone, Copy)]
pub(crate) enum UrlKind {
    Postgres,
    Redis,
}

impl UrlKind {
    /// The error names the expected form, never the value.
    pub(crate) fn check(self, url: &SecretValue) -> Result<(), String> {
        match self {
            UrlKind::Postgres => pools::check_url(url).map_err(|error| error.to_string()),
            UrlKind::Redis => check_redis_url(url).map_err(|error| error.to_string()),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct ServerSection {
    pub(crate) listen: SocketAddr,
    #[serde(deserialize_with = "de_opt_http_url")]
    public_base_url: Option<Url>,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) shutdown_grace: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) header_read_timeout: Duration,
    pub(crate) inbound: InboundSection,
    pub(crate) http1: Http1Section,
    pub(crate) http2: Http2Section,
}

impl Default for ServerSection {
    fn default() -> Self {
        ServerSection {
            listen: SocketAddr::from(([0, 0, 0, 0], 4000)),
            public_base_url: None,
            shutdown_grace: Duration::from_secs(30),
            header_read_timeout: Duration::from_secs(10),
            inbound: InboundSection::default(),
            http1: Http1Section::default(),
            http2: Http2Section::default(),
        }
    }
}

impl ServerSection {
    /// The externally visible base URL, when configured.
    pub(crate) fn public_base_url(&self) -> Option<&Url> {
        self.public_base_url.as_ref()
    }
}

/// Smallest read buffer hyper accepts for HTTP/1 (it panics below it).
const MIN_HTTP1_BUF: usize = 8192;

/// HTTP/1.1 connection limits.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct Http1Section {
    /// Largest read buffer, which bounds the request head (at least 8192).
    #[serde(deserialize_with = "de_http1_buf")]
    pub(crate) max_buf_size: usize,
}

impl Default for Http1Section {
    fn default() -> Self {
        Http1Section {
            max_buf_size: 64 * 1024,
        }
    }
}

fn de_http1_buf<'de, D: Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    let size = usize::deserialize(d)?;
    if size < MIN_HTTP1_BUF {
        return Err(de::Error::custom(format!(
            "must be at least {MIN_HTTP1_BUF}"
        )));
    }
    Ok(size)
}

/// HTTP/2 (h2c) connection limits.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct Http2Section {
    /// Interval of the PING that detects a dead peer.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) keep_alive_interval: Duration,
    /// How long a PING may go unanswered before the connection is closed.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) keep_alive_timeout: Duration,
    pub(crate) max_concurrent_streams: NonZeroU32,
    /// Largest decoded header list of one request, in bytes.
    pub(crate) max_header_list_size: NonZeroU32,
}

impl Default for Http2Section {
    fn default() -> Self {
        Http2Section {
            keep_alive_interval: Duration::from_secs(30),
            keep_alive_timeout: Duration::from_secs(10),
            max_concurrent_streams: NonZeroU32::new(256).unwrap_or(NonZeroU32::MIN),
            max_header_list_size: NonZeroU32::new(64 * 1024).unwrap_or(NonZeroU32::MIN),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct InboundSection {
    max_body_bytes: NonZeroUsize,
    max_concurrency: NonZeroUsize,
    data_plane_cors_origins: Vec<Origin>,
    admin_cors_origins: Vec<Origin>,
}

impl Default for InboundSection {
    fn default() -> Self {
        InboundSection {
            max_body_bytes: NonZeroUsize::new(33_554_432).unwrap_or(NonZeroUsize::MIN),
            max_concurrency: NonZeroUsize::new(4096).unwrap_or(NonZeroUsize::MIN),
            data_plane_cors_origins: Vec::new(),
            admin_cors_origins: Vec::new(),
        }
    }
}

impl InboundSection {
    pub(crate) fn inbound_config(&self) -> InboundConfig {
        let origins = |list: &[Origin]| list.iter().map(|origin| origin.0.clone()).collect();
        InboundConfig {
            max_body_bytes: self.max_body_bytes.get(),
            max_concurrency: self.max_concurrency.get(),
            data_plane_cors_origins: origins(&self.data_plane_cors_origins),
            admin_cors_origins: origins(&self.admin_cors_origins),
        }
    }
}

/// A CORS origin, parsed into a header value while loading (D25).
#[derive(Debug, Clone)]
struct Origin(HeaderValue);

impl<'de> Deserialize<'de> for Origin {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        HeaderValue::from_str(&raw)
            .map(Origin)
            .map_err(|_| de::Error::custom("not a valid header value for a CORS origin"))
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct LogSection {
    level: String,
}

impl Default for LogSection {
    fn default() -> Self {
        LogSection {
            level: LogConfig::default().level,
        }
    }
}

impl LogSection {
    pub(crate) fn config(&self) -> LogConfig {
        LogConfig {
            level: self.level.clone(),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PostgresSection {
    pub(crate) url: SecretField,
    /// Direct connection (no transaction pooler) for `LISTEN` and the job lock session.
    pub(crate) listen_url: SecretField,
    #[serde(default)]
    pub(crate) read_replica_url: Option<SecretField>,
    #[serde(default = "default_durability")]
    pub(crate) durability: Durability,
    #[serde(default)]
    pools: PoolsSection,
}

fn default_durability() -> Durability {
    Durability::SyncReplicated
}

impl PostgresSection {
    pub(crate) fn pools_config(
        &self,
        url: SecretValue,
        read_replica_url: Option<SecretValue>,
        application_name: String,
    ) -> PoolsConfig {
        let pools = &self.pools;
        PoolsConfig {
            url,
            read_replica_url,
            sizes: PoolSizes {
                auth: pools.auth.get(),
                admission: pools.admission.get(),
                admin: pools.admin.get(),
                jobs: pools.jobs.get(),
                analytics: pools.analytics.get(),
            },
            acquire_timeout: pools.acquire_timeout,
            analytics_statement_timeout: pools.analytics_statement_timeout,
            application_name,
            close_timeout: pools.close_timeout,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct PoolsSection {
    auth: NonZeroU32,
    admission: NonZeroU32,
    admin: NonZeroU32,
    jobs: NonZeroU32,
    analytics: NonZeroU32,
    #[serde(deserialize_with = "de_duration")]
    acquire_timeout: Duration,
    #[serde(deserialize_with = "de_duration")]
    analytics_statement_timeout: Duration,
    #[serde(deserialize_with = "de_duration")]
    close_timeout: Duration,
}

impl Default for PoolsSection {
    fn default() -> Self {
        let sizes = PoolSizes::default();
        let size = |n: u32| NonZeroU32::new(n).unwrap_or(NonZeroU32::MIN);
        PoolsSection {
            auth: size(sizes.auth),
            admission: size(sizes.admission),
            admin: size(sizes.admin),
            jobs: size(sizes.jobs),
            analytics: size(sizes.analytics),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            close_timeout: Duration::from_secs(30),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RedisModeName {
    #[default]
    Single,
    Cluster,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRedis {
    #[serde(default)]
    mode: RedisModeName,
    #[serde(default)]
    url: Option<SecretField>,
    #[serde(default)]
    urls: Vec<SecretField>,
    #[serde(default)]
    key_prefix: Option<String>,
    #[serde(default, deserialize_with = "de_opt_duration")]
    health_interval: Option<Duration>,
}

/// Redis endpoints by topology; unset tuning keys keep the client defaults.
#[derive(Debug, Deserialize)]
#[serde(try_from = "RawRedis")]
pub(crate) struct RedisSection {
    pub(crate) topology: RedisTopology,
    key_prefix: Option<String>,
    health_interval: Option<Duration>,
}

#[derive(Debug)]
pub(crate) enum RedisTopology {
    Single(SecretField),
    Cluster(Vec<SecretField>),
}

impl TryFrom<RawRedis> for RedisSection {
    type Error = &'static str;

    fn try_from(raw: RawRedis) -> Result<Self, Self::Error> {
        let topology = match (raw.mode, raw.url, raw.urls.is_empty()) {
            (RedisModeName::Single, Some(url), true) => RedisTopology::Single(url),
            (RedisModeName::Single, _, _) => {
                return Err("mode = \"single\" requires `url` and no `urls`");
            }
            (RedisModeName::Cluster, None, false) => RedisTopology::Cluster(raw.urls),
            (RedisModeName::Cluster, _, _) => {
                return Err("mode = \"cluster\" requires a non-empty `urls` and no `url`");
            }
        };
        Ok(RedisSection {
            topology,
            key_prefix: raw.key_prefix,
            health_interval: raw.health_interval,
        })
    }
}

impl RedisSection {
    pub(crate) fn redis_config(&self, mode: RedisMode) -> RedisConfig {
        let mut config = RedisConfig::new(mode);
        if let Some(prefix) = &self.key_prefix {
            config.key_prefix = prefix.clone();
        }
        if let Some(interval) = self.health_interval {
            config.health_interval = interval;
        }
        config
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct SecretsSection {
    #[serde(deserialize_with = "de_duration")]
    cache_ttl: Duration,
    aws: Option<AwsSection>,
    gcp: Option<GcpSection>,
    azure: Option<AzureSection>,
    vault: Option<VaultSection>,
    cyberark: Option<CyberArkSection>,
}

impl Default for SecretsSection {
    fn default() -> Self {
        SecretsSection {
            cache_ttl: Duration::from_secs(300),
            aws: None,
            gcp: None,
            azure: None,
            vault: None,
            cyberark: None,
        }
    }
}

impl SecretsSection {
    pub(crate) fn secrets_config(&self) -> SecretsConfig {
        SecretsConfig {
            cache_ttl: self.cache_ttl,
            aws: self.aws.as_ref().map(|aws| AwsSecretsConfig {
                region: aws.region.clone(),
                role_arn: aws.role_arn.clone(),
                external_id: aws.external_id.clone(),
            }),
            gcp: self.gcp.as_ref().map(|gcp| GcpSecretsConfig {
                service_account_json: gcp.service_account_json.clone(),
            }),
            azure: self.azure.as_ref().map(|azure| AzureSecretsConfig {
                tenant_id: azure.tenant_id.clone(),
                client_id: azure.client_id.clone(),
                client_secret: azure.client_secret.clone(),
            }),
            vault: self.vault.as_ref().map(|vault| VaultConfig {
                addr: vault.addr.clone(),
                namespace: vault.namespace.clone(),
                auth: vault.auth.vault_auth(),
            }),
            cyberark: self.cyberark.as_ref().map(|cyberark| CyberArkConfig {
                url: cyberark.url.clone(),
                account: cyberark.account.clone(),
                login: cyberark.login.clone(),
                api_key: cyberark.api_key.clone(),
            }),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AwsSection {
    region: String,
    #[serde(default)]
    role_arn: Option<String>,
    #[serde(default)]
    external_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GcpSection {
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    service_account_json: Option<SecretRef>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AzureSection {
    #[serde(default)]
    tenant_id: Option<String>,
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    client_secret: Option<SecretRef>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VaultSection {
    #[serde(deserialize_with = "de_url")]
    addr: Url,
    #[serde(default)]
    namespace: Option<String>,
    auth: VaultAuthSection,
}

/// Exactly one of `[secrets.vault.auth.token]`, `[secrets.vault.auth.approle]` or
/// `[secrets.vault.auth.cert]`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum VaultAuthSection {
    Token {
        #[serde(deserialize_with = "de_secret_ref")]
        token: SecretRef,
    },
    #[serde(rename = "approle")]
    AppRole {
        role_id: String,
        #[serde(deserialize_with = "de_secret_ref")]
        secret_id: SecretRef,
        #[serde(default = "default_approle_mount")]
        mount: String,
    },
    Cert {
        cert_pem_path: PathBuf,
        #[serde(deserialize_with = "de_secret_ref")]
        key: SecretRef,
        #[serde(default)]
        role: Option<String>,
        #[serde(default = "default_cert_mount")]
        mount: String,
    },
}

fn default_approle_mount() -> String {
    "approle".to_owned()
}

fn default_cert_mount() -> String {
    "cert".to_owned()
}

impl VaultAuthSection {
    fn vault_auth(&self) -> VaultAuth {
        match self {
            VaultAuthSection::Token { token } => VaultAuth::Token {
                token: token.clone(),
            },
            VaultAuthSection::AppRole {
                role_id,
                secret_id,
                mount,
            } => VaultAuth::AppRole {
                role_id: role_id.clone(),
                secret_id: secret_id.clone(),
                mount: mount.clone(),
            },
            VaultAuthSection::Cert {
                cert_pem_path,
                key,
                role,
                mount,
            } => VaultAuth::Cert {
                cert_pem_path: cert_pem_path.clone(),
                key: key.clone(),
                role: role.clone(),
                mount: mount.clone(),
            },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CyberArkSection {
    #[serde(deserialize_with = "de_url")]
    url: Url,
    account: String,
    login: String,
    #[serde(deserialize_with = "de_secret_ref")]
    api_key: SecretRef,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawKek {
    id: String,
    #[serde(deserialize_with = "de_secret_ref")]
    source: SecretRef,
}

/// The `[[kek]]` list: at least one entry, unique non-empty ids; the first one initializes the
/// active KEK of a new database (D16).
#[derive(Debug, Deserialize)]
#[serde(try_from = "Vec<RawKek>")]
pub(crate) struct Keks {
    first: KekId,
    all: Vec<KekConfig>,
}

impl TryFrom<Vec<RawKek>> for Keks {
    type Error = String;

    fn try_from(raw: Vec<RawKek>) -> Result<Self, Self::Error> {
        let mut all: Vec<KekConfig> = Vec::with_capacity(raw.len());
        for (index, kek) in raw.into_iter().enumerate() {
            if kek.id.is_empty() {
                return Err(format!("kek[{index}].id must not be empty"));
            }
            if all.iter().any(|seen| seen.id.0 == kek.id) {
                return Err(format!("kek[{index}].id `{}` is configured twice", kek.id));
            }
            all.push(KekConfig {
                id: KekId(kek.id),
                source: kek.source,
            });
        }
        let first = all
            .first()
            .map(|kek| kek.id.clone())
            .ok_or_else(|| "at least one [[kek]] is required".to_owned())?;
        Ok(Keks { first, all })
    }
}

impl Keks {
    pub(crate) fn first(&self) -> &KekId {
        &self.first
    }

    pub(crate) fn configs(&self) -> &[KekConfig] {
        &self.all
    }
}

/// The optional seed file (design §8.12): imported once when the database has no import yet.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SeedSection {
    /// Relative paths resolve against the working directory.
    pub(crate) path: Option<PathBuf>,
}

/// `[auth]` (plan Task 23, D29, D35): principal caches, failure throttling, the master key.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct AuthSection {
    #[serde(deserialize_with = "de_duration")]
    cache_ttl: Duration,
    cache_capacity: NonZeroU64,
    #[serde(deserialize_with = "de_duration")]
    negative_ttl: Duration,
    fail_threshold: NonZeroU64,
    break_glass: bool,
    /// Inline (checked when the file is loaded) or a secret reference (checked once resolved,
    /// in the `secrets_kek` step); unset disables bootstrap and break-glass.
    pub(crate) master_key: Option<SecretField>,
}

impl Default for AuthSection {
    fn default() -> Self {
        let defaults = AuthConfig::default();
        let non_zero = |n: u64| NonZeroU64::new(n).unwrap_or(NonZeroU64::MIN);
        AuthSection {
            cache_ttl: defaults.cache_ttl,
            cache_capacity: non_zero(defaults.cache_capacity),
            negative_ttl: defaults.negative_ttl,
            fail_threshold: non_zero(defaults.fail_threshold),
            break_glass: defaults.break_glass,
            master_key: None,
        }
    }
}

impl AuthSection {
    /// The authenticator's configuration with the resolved master key; `config_deadline` is
    /// the reloader's (`config_sync.deadline`).
    pub(crate) fn auth_config(
        &self,
        master_key: Option<SecretValue>,
        config_deadline: Duration,
    ) -> AuthConfig {
        AuthConfig {
            cache_ttl: self.cache_ttl,
            cache_capacity: self.cache_capacity.get(),
            negative_ttl: self.negative_ttl,
            fail_threshold: self.fail_threshold.get(),
            break_glass: self.break_glass,
            config_deadline,
            master_key,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct ConfigSyncSection {
    #[serde(deserialize_with = "de_duration")]
    check_interval: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) deadline: Duration,
}

impl Default for ConfigSyncSection {
    fn default() -> Self {
        let defaults = ReloadConfig::default();
        ConfigSyncSection {
            check_interval: defaults.check_interval,
            deadline: defaults.deadline,
        }
    }
}

impl ConfigSyncSection {
    pub(crate) fn reload_config(&self) -> ReloadConfig {
        ReloadConfig {
            check_interval: self.check_interval,
            deadline: self.deadline,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct RawHeartbeat {
    #[serde(deserialize_with = "de_duration")]
    interval: Duration,
    #[serde(deserialize_with = "de_duration")]
    ttl: Duration,
}

impl Default for RawHeartbeat {
    fn default() -> Self {
        RawHeartbeat {
            interval: Duration::from_secs(15),
            ttl: Duration::from_secs(60),
        }
    }
}

/// Heartbeat period and the TTL after which a silent instance no longer counts (D16).
#[derive(Debug, Deserialize)]
#[serde(try_from = "RawHeartbeat")]
pub(crate) struct HeartbeatSection {
    pub(crate) interval: Duration,
    pub(crate) ttl: Duration,
}

impl Default for HeartbeatSection {
    fn default() -> Self {
        let raw = RawHeartbeat::default();
        HeartbeatSection {
            interval: raw.interval,
            ttl: raw.ttl,
        }
    }
}

impl TryFrom<RawHeartbeat> for HeartbeatSection {
    type Error = &'static str;

    fn try_from(raw: RawHeartbeat) -> Result<Self, Self::Error> {
        if raw.ttl <= raw.interval {
            return Err("ttl must be longer than interval");
        }
        Ok(HeartbeatSection {
            interval: raw.interval,
            ttl: raw.ttl,
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct ReadinessSection {
    #[serde(deserialize_with = "de_duration")]
    pub(crate) probe_interval: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) probe_timeout: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) probe_max_age: Duration,
}

impl Default for ReadinessSection {
    fn default() -> Self {
        ReadinessSection {
            probe_interval: Duration::from_secs(5),
            probe_timeout: Duration::from_secs(2),
            probe_max_age: Duration::from_secs(15),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct RawCatalog {
    refresh_enabled: bool,
    #[serde(deserialize_with = "de_opt_url")]
    refresh_url: Option<Url>,
    #[serde(deserialize_with = "de_duration")]
    refresh_interval: Duration,
    expected_sha256: Option<String>,
    pinned_commit: Option<String>,
    allow_private_cidrs: Vec<Cidr>,
}

impl Default for RawCatalog {
    fn default() -> Self {
        RawCatalog {
            refresh_enabled: false,
            refresh_url: None,
            refresh_interval: Duration::from_secs(6 * 3600),
            expected_sha256: None,
            pinned_commit: None,
            allow_private_cidrs: Vec::new(),
        }
    }
}

/// `refresh` is set only when `refresh_enabled = true`, which requires `refresh_url`.
#[derive(Debug, Default, Deserialize)]
#[serde(try_from = "RawCatalog")]
pub(crate) struct CatalogSection {
    pub(crate) refresh: Option<CatalogRefresh>,
}

#[derive(Debug)]
pub(crate) struct CatalogRefresh {
    url: Url,
    pub(crate) interval: Duration,
    expected_sha256: Option<String>,
    pinned_commit: Option<String>,
    allow_private_cidrs: Vec<IpNet>,
}

impl TryFrom<RawCatalog> for CatalogSection {
    type Error = &'static str;

    fn try_from(raw: RawCatalog) -> Result<Self, Self::Error> {
        if !raw.refresh_enabled {
            return Ok(CatalogSection { refresh: None });
        }
        let url = raw
            .refresh_url
            .ok_or("catalog.refresh_url is required when catalog.refresh_enabled = true")?;
        Ok(CatalogSection {
            refresh: Some(CatalogRefresh {
                url,
                interval: raw.refresh_interval,
                expected_sha256: raw.expected_sha256,
                pinned_commit: raw.pinned_commit,
                allow_private_cidrs: raw.allow_private_cidrs.into_iter().map(|c| c.0).collect(),
            }),
        })
    }
}

#[derive(Debug, Clone)]
struct Cidr(IpNet);

impl<'de> Deserialize<'de> for Cidr {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        IpNet::from_str(&raw)
            .map(Cidr)
            .map_err(|error| de::Error::custom(format!("invalid CIDR: {error}")))
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct HttpSection {
    #[serde(deserialize_with = "de_opt_duration")]
    connect_timeout: Option<Duration>,
    #[serde(deserialize_with = "de_opt_duration")]
    request_timeout: Option<Duration>,
    #[serde(deserialize_with = "de_opt_url")]
    proxy: Option<Url>,
    user_agent: Option<String>,
}

fn parse_secret_ref<E: de::Error>(raw: &str) -> Result<SecretRef, E> {
    SecretRef::from_str(raw)
        .map_err(|error| E::custom(format!("invalid secret reference: {error}")))
}

fn de_secret_ref<'de, D: Deserializer<'de>>(d: D) -> Result<SecretRef, D::Error> {
    parse_secret_ref(&String::deserialize(d)?)
}

fn de_opt_secret_ref<'de, D: Deserializer<'de>>(d: D) -> Result<Option<SecretRef>, D::Error> {
    de_secret_ref(d).map(Some)
}

/// A non-zero humantime duration (`"30s"`, `"6h"`).
fn de_duration<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
    let raw = String::deserialize(d)?;
    // humantime's error quotes the unit it did not recognize, a piece of the value.
    let duration = humantime::parse_duration(&raw)
        .map_err(|_| de::Error::custom("invalid duration (humantime form such as \"30s\")"))?;
    if duration.is_zero() {
        return Err(de::Error::custom("duration must not be zero"));
    }
    Ok(duration)
}

fn de_opt_duration<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
    de_duration(d).map(Some)
}

/// A URL; a malformed one is reported without echoing it (it may embed credentials).
fn de_url<'de, D: Deserializer<'de>>(d: D) -> Result<Url, D::Error> {
    let raw = String::deserialize(d)?;
    Url::parse(&raw).map_err(|error| de::Error::custom(format!("invalid URL: {error}")))
}

fn de_opt_url<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Url>, D::Error> {
    de_url(d).map(Some)
}

fn de_opt_http_url<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Url>, D::Error> {
    let url = de_url(d)?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(de::Error::custom("URL scheme must be http or https"));
    }
    if !url.username().is_empty() || url.password().is_some() || url.query().is_some() {
        return Err(de::Error::custom("URL must not have userinfo or a query"));
    }
    Ok(Some(url))
}

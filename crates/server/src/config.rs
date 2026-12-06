//! The bootstrap configuration (design §8.12): TOML, unknown keys rejected, durations in
//! humantime form. `check-config` and startup share every offline check (syntax, keys, value
//! formats, cross-field rules, outbound clients and the catalog source); only startup builds the
//! secret resolver, which reads backend credentials from the environment (a failure there also
//! exits 2). Errors name the key path and never echo a value.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use http::HeaderValue;
use ipnet::IpNet;
use jiff::SignedDuration;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::inbound::{BodyLimitExemption, InboundConfig};
use litellm_api_http::session::CookieConfig;
use litellm_app::admin::keys::{CLI_LOGIN_DEFAULT_TTL, CLI_LOGIN_MAX_TTL};
use litellm_app::admin::system::SecretBackendTarget;
use litellm_app::admission::backlog::BacklogConfig;
use litellm_app::agents::AgentCallConfig;
use litellm_app::auth::{AuthConfig, MASTER_KEY_MIN_CHARS};
use litellm_app::billing::{
    ConfigError as LeaseConfigError, LeaseSettings, RecoveryConfig, validate as validate_lease,
};
use litellm_app::bridge::{EffortBudgets, EffortTable};
use litellm_app::config::ReloadConfig;
use litellm_app::config::seed::{check_video_deployments, parse_seed, validate};
use litellm_app::identity::sso::same_origin_path;
use litellm_app::inference::{InferenceConfig, LEASE_TTL_BOUND_MULTIPLE, pre_dispatch_bound};
use litellm_app::integrations::LoggingSettings;
use litellm_app::jobs::async_jobs::JobsConfig;
use litellm_app::jobs::{
    DEFAULT_MONTH_MARGIN, DEFAULT_PTU_LOOKBACK_DAYS, DEFAULT_RETENTION_MONTHS, PtuConfigError,
    check_lookback, fence_age,
};
use litellm_app::policy::DraftCache;
use litellm_app::policy::templates::RemoteMode;
use litellm_app::resources::ResourcesConfig;
use litellm_app::responses::ResponsesConfig;
use litellm_app::responses::background::BackgroundConfig;
use litellm_app::session::WsResponsesConfig;
use litellm_app::uploads::{BodyLimits, UploadRoute};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::catalog::beta_headers::MAX_BETA_CATALOG_BYTES;
use litellm_domain::controls::rules::Capability;
use litellm_domain::cost::catalog::MAX_CATALOG_BYTES;
use litellm_domain::ids::OrgId;
use litellm_domain::integrations::IntegrationKind;
use litellm_domain::keys::RotationPolicy;
use litellm_domain::platform::limits::{DEFAULT_PDF_BUFFER_BYTES, DEFAULT_PDF_EXTRACTIONS};
use litellm_domain::platform::search::{DEFAULT_MAX_FALLBACKS, MAX_FALLBACKS_LIMIT};
use litellm_domain::router::retry::RetryPolicy as RouterRetryPolicy;
use litellm_domain::secret_ref::{SecretField, SecretRef};
use litellm_domain::session::limits::SessionLimits;
use litellm_infra_a2a::A2aLimits;
use litellm_infra_catalog::remote::{RefreshSourceConfig, RemoteCatalogSource, RetryPolicy};
use litellm_infra_cloud_auth::aws::is_valid_region;
use litellm_infra_guardrails_local::cel::PolicyCelConfig;
use litellm_infra_http::record::{ExchangeRecorder, RecordConfig};
use litellm_infra_http::{HttpClients, HttpConfig, OrgHostnameTargets, UrlPolicy};
use litellm_infra_postgres::billing::BillingConfig;
use litellm_infra_postgres::durability::Durability;
use litellm_infra_postgres::partitions::DEFAULT_LOCK_TIMEOUT;
use litellm_infra_postgres::pool_watchdog::WatchdogConfig;
use litellm_infra_postgres::pools::{self, PoolSizes, PoolsConfig};
use litellm_infra_prompt_sources::EngineLimits;
use litellm_infra_redis::{RedisConfig, RedisMode, check_url as check_redis_url};
use litellm_infra_secrets::{
    AwsSecretsConfig, AzureSecretsConfig, CyberArkConfig, GcpSecretsConfig, KekConfig,
    SecretsConfig, VaultAuth, VaultConfig,
};
use litellm_infra_telemetry::mapping::{MappingError, PrometheusConfig};
use litellm_infra_telemetry::metrics::DEFAULT_SCRAPE_TIMEOUT;
use litellm_infra_telemetry::otlp::{
    OtlpConfig, OtlpError, OtlpHeaders, OtlpTarget, check_options as check_otlp_options,
};
use litellm_infra_telemetry::sentry::{SentryConfig, SentryDsn};
use litellm_infra_telemetry::{LogConfig, build_subscriber};
use litellm_ports::secrets::KekId;
use litellm_util::error::value_free_de_message;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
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
    #[error(
        "invalid configuration at `billing.lease_ttl`: lease_ttl_below_pre_dispatch_bound: must be at least {LEASE_TTL_BOUND_MULTIPLE} times cache.lookup_timeout + 2 x postgres.admission_statement_timeout"
    )]
    LeaseTtlBelowPreDispatchBound,
    #[error("internal error: forbidden egress range `{range}` does not parse")]
    ForbiddenEgressRangeInvalid { range: &'static str },
}

impl ConfigError {
    /// The `error_kind` startup logs for this error.
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            ConfigError::LeaseTtlBelowPreDispatchBound => "lease_ttl_below_pre_dispatch_bound",
            ConfigError::Read { .. }
            | ConfigError::Invalid { .. }
            | ConfigError::ForbiddenEgressRangeInvalid { .. } => "config_invalid",
        }
    }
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

/// Reads only the `[server]` table of `path`: what the `healthcheck` and `drain` subcommands need.
/// Nothing else in the file is parsed, so an error elsewhere, or a secret reference that is not
/// resolvable here, does not matter to a probe. Errors name the key path and never echo a value.
pub(crate) fn load_server_section(path: &Path) -> Result<ServerSection, ConfigError> {
    let text = std::fs::read_to_string(path).map_err(|error| ConfigError::Read {
        path: path.to_owned(),
        error,
    })?;
    let raw: toml::Table =
        toml::from_str(&text).map_err(|error| toml_error(&text, "<file>".to_owned(), &error))?;
    let server = raw
        .get("server")
        .ok_or_else(|| invalid("server", "the [server] table is missing"))?;
    serde_path_to_error::deserialize(server.clone()).map_err(|error| {
        let path = error.path().to_string();
        let key = if path == "." {
            "server".to_owned()
        } else {
            format!("server.{path}")
        };
        ConfigError::Invalid {
            key,
            line: None,
            reason: value_free_de_message(error.into_inner().message()),
        }
    })
}

/// Reads and checks the seed file at `path` (syntax, payloads, references, and the
/// `failed_job_billing` of its video deployments against the embedded catalog) and returns its text.
/// Errors name the credential or reference at fault and never echo a payload.
pub(crate) fn load_seed(path: &Path) -> Result<String, ConfigError> {
    let bytes = std::fs::read(path)
        .map_err(|error| invalid("seed", format!("cannot read {}: {error}", path.display())))?;
    let text = String::from_utf8(bytes).map_err(|_| invalid("seed", "not UTF-8"))?;
    let document = parse_seed(&text).map_err(|error| invalid("seed", error))?;
    validate(&document).map_err(|error| invalid("seed", error))?;
    let catalog = litellm_infra_catalog::embedded::document()
        .map_err(|error| invalid("seed", format!("the embedded price catalog: {error}")))?;
    check_video_deployments(&document, &catalog).map_err(|error| invalid("seed", error))?;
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
    pub(crate) http: HttpSection,
    #[serde(default)]
    pub(crate) auth: AuthSection,
    #[serde(default)]
    pub(crate) billing: BillingSection,
    #[serde(default)]
    pub(crate) keys: KeysSection,
    #[serde(default)]
    pub(crate) ratelimit: RatelimitSection,
    #[serde(default)]
    pub(crate) inference: InferenceSection,
    #[serde(default)]
    pub(crate) cache: CacheSection,
    #[serde(default)]
    pub(crate) retention: PlatformRetentionSection,
    #[serde(default)]
    pub(crate) admin: AdminSection,
    #[serde(default)]
    pub(crate) request_log: RequestLogSection,
    #[serde(default)]
    pub(crate) rag: RagSection,
    #[serde(default)]
    pub(crate) prompts: PromptsSection,
    #[serde(default)]
    pub(crate) smart_routing: SmartRoutingSection,
    #[serde(default)]
    pub(crate) a2a: A2aSection,
    #[serde(default)]
    pub(crate) search: SearchSection,
    #[serde(default)]
    pub(crate) policy: PolicySection,
    #[serde(default)]
    pub(crate) harness: HarnessSection,
    #[serde(default)]
    pub(crate) ui_plugins: UiPluginsSection,
    #[serde(default)]
    pub(crate) compression: CompressionSection,
    #[serde(default)]
    pub(crate) code_exec: CodeExecSection,
    #[serde(default)]
    pub(crate) sandbox_client: SandboxClientSection,
    #[serde(default)]
    pub(crate) cost_bound: CostBoundSection,
    #[serde(default)]
    pub(crate) guardrails: GuardrailsSection,
    #[serde(default)]
    pub(crate) logging: LoggingSettings,
    #[serde(default)]
    pub(crate) integrations: IntegrationsSection,
    #[serde(default)]
    pub(crate) alerting: AlertingSection,
    #[serde(default)]
    pub(crate) telemetry: TelemetrySection,
    #[serde(default)]
    pub(crate) session: SessionSection,
    #[serde(default)]
    pub(crate) license: LicenseSection,
    #[serde(default)]
    pub(crate) identity: IdentitySection,
    #[serde(default)]
    pub(crate) providers: ProvidersSection,
    #[serde(default)]
    pub(crate) endpoints: EndpointsSection,
    #[serde(default)]
    pub(crate) routing: RoutingSection,
    #[serde(default)]
    pub(crate) oauth: OauthSection,
    #[serde(default)]
    pub(crate) responses: ResponsesSection,
    #[serde(default)]
    pub(crate) router: RouterSection,
    #[serde(default)]
    pub(crate) realtime: RealtimeSection,
    #[serde(default)]
    pub(crate) resources: ResourcesSection,
    #[serde(default)]
    pub(crate) jobs: JobsSection,
    #[serde(default)]
    pub(crate) passthrough: PassthroughSection,
    #[serde(default)]
    pub(crate) uploads: UploadsSection,
    #[serde(default)]
    pub(crate) bridge: BridgeSection,
    #[serde(default)]
    pub(crate) mcp: McpSection,
    #[serde(default)]
    pub(crate) public_catalog: PublicCatalogSection,
    #[serde(default)]
    pub(crate) admin_mcp: AdminMcpSection,
    #[serde(default)]
    pub(crate) tokenizers: TokenizersSection,
    #[serde(default)]
    pub(crate) console: ConsoleSection,
    #[serde(default)]
    pub(crate) system: SystemSection,
}

impl BootstrapConfig {
    /// The outbound client factory; rejects a proxy URL with userinfo.
    pub(crate) fn http_clients(&self) -> Result<HttpClients, ConfigError> {
        let defaults = HttpConfig::default();
        let http = &self.http;
        let org_hostname_targets = http.egress.org_hostname_targets_behind_proxy;
        if org_hostname_targets == OrgHostnameTargets::Refuse && http.proxy.is_none() {
            return Err(invalid(
                "http.egress.org_hostname_targets_behind_proxy",
                "`refuse` requires http.proxy",
            ));
        }
        let clients = HttpClients::new(HttpConfig {
            connect_timeout: http.connect_timeout.unwrap_or(defaults.connect_timeout),
            request_timeout: http.request_timeout.unwrap_or(defaults.request_timeout),
            proxy: http.proxy.clone(),
            org_hostname_targets,
            user_agent: http.user_agent.clone().unwrap_or(defaults.user_agent),
            ..defaults
        })
        .map_err(|error| invalid("http", error))?;
        Ok(match http.record_dir() {
            Some(dir) => clients.with_recorder(ExchangeRecorder::new(RecordConfig {
                dir: dir.to_path_buf(),
            })),
            None => clients,
        })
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

    /// The remote beta header catalog source, when one is configured and the gateway is not
    /// local-only (design §8.23.19).
    pub(crate) fn beta_headers_source(
        &self,
        http: &HttpClients,
    ) -> Result<Option<RemoteCatalogSource>, ConfigError> {
        let section = &self.catalog.beta_headers;
        section
            .url
            .as_ref()
            .map(|url| {
                RemoteCatalogSource::new(
                    http,
                    RefreshSourceConfig {
                        url: url.clone(),
                        expected_sha256: None,
                        pinned_commit: None,
                        allow_private: section.allow_private_cidrs.clone(),
                        max_bytes: MAX_BETA_CATALOG_BYTES,
                        retry: RetryPolicy::default(),
                    },
                )
                .map_err(|error| invalid("catalog.beta_headers", error))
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
        self.billing.check()?;
        self.session.check(self.server.public_base_url())?;
        self.console.check()?;
        self.admin.check()?;
        self.system.check()?;
        if self.retention.body_retention_cap_days == 0 {
            return Err(invalid(
                "retention.body_retention_cap_days",
                "must be at least 1",
            ));
        }
        for (key, days) in [
            (
                "retention.autorouter_baseline_days",
                self.retention.autorouter_baseline_days,
            ),
            (
                "retention.smart_rollup_event_days",
                self.retention.smart_rollup_event_days,
            ),
            (
                "retention.telemetry_report_days",
                self.retention.telemetry_report_days,
            ),
        ] {
            if days == 0 {
                return Err(invalid(key, "must be at least 1"));
            }
        }
        if Duration::from_secs(u64::from(self.retention.smart_rollup_event_days) * 86_400)
            < self.integrations.event_log_retention
        {
            return Err(invalid(
                "retention.smart_rollup_event_days",
                "must not be shorter than integrations.event_log_retention",
            ));
        }
        self.postgres.check()?;
        self.cache.check()?;
        self.request_log.check()?;
        self.license.check()?;
        self.uploads.body_limits()?;
        self.rag.check()?;
        self.prompts.check()?;
        self.smart_routing.check()?;
        self.a2a.check()?;
        self.search.check()?;
        self.policy.check()?;
        self.harness.check(self.server.public_base_url())?;
        self.ui_plugins.check()?;
        self.compression.check()?;
        self.code_exec
            .check(self.sandbox_client.runner().is_some())?;
        self.sandbox_client.check()?;
        self.mcp.check()?;
        self.public_catalog.check()?;
        self.admin_mcp.check()?;
        self.oauth.check()?;
        self.router.check()?;
        self.http.check_record()?;
        self.check_pre_dispatch()?;
        self.check_egress()?;
        self.integrations.check()?;
        self.alerting.check()?;
        self.guardrails.check()?;
        self.telemetry.metrics.check(self.server.listen)?;
        self.telemetry
            .prometheus
            .build()
            .map_err(|error| invalid("telemetry.prometheus", error.to_string()))?;
        self.telemetry.otlp.check()?;
        self.telemetry.sentry.check()?;
        if let Some(SecretField::Inline(token)) = &self.server.drain_token {
            check_drain_token(token)?;
        }
        Ok(())
    }

    /// The `allow_private_cidrs` lists (`http.egress`, the price catalog's refresh and the beta
    /// header catalog's refresh) may not overlap [`FORBIDDEN_EGRESS`]. A range of that list that
    /// does not parse fails every configuration, so a mistyped literal cannot silently drop its
    /// protection.
    fn check_egress(&self) -> Result<(), ConfigError> {
        let egress: Vec<IpNet> = self
            .http
            .egress
            .allow_private_cidrs
            .iter()
            .map(|cidr| cidr.0)
            .collect();
        let price_refresh: &[IpNet] = self
            .catalog
            .refresh
            .as_ref()
            .map_or(&[][..], |refresh| refresh.allow_private_cidrs.as_slice());
        let lists: [(&'static str, &[IpNet]); 3] = [
            ("http.egress.allow_private_cidrs", &egress),
            ("catalog.allow_private_cidrs", price_refresh),
            (
                "catalog.beta_headers.allow_private_cidrs",
                &self.catalog.beta_headers.allow_private_cidrs,
            ),
        ];
        for range in FORBIDDEN_EGRESS {
            let blocked = IpNet::from_str(range)
                .map_err(|_| ConfigError::ForbiddenEgressRangeInvalid { range })?;
            let overlaps =
                |net: &IpNet| net.contains(&blocked.network()) || blocked.contains(&net.network());
            for (key, list) in lists {
                if list.iter().any(overlaps) {
                    return Err(invalid(
                        key,
                        "overlaps link-local, metadata, multicast or unspecified addresses",
                    ));
                }
            }
        }
        Ok(())
    }

    /// `billing.lease_ttl` must be at least [`LEASE_TTL_BOUND_MULTIPLE`] times the longest a request
    /// spends before its dispatch (D11).
    fn check_pre_dispatch(&self) -> Result<(), ConfigError> {
        let bound = pre_dispatch_bound(
            self.cache.lookup_timeout,
            self.postgres.admission_statement_timeout,
        );
        if self.billing.lease_ttl >= bound.saturating_mul(LEASE_TTL_BOUND_MULTIPLE) {
            return Ok(());
        }
        Err(ConfigError::LeaseTtlBelowPreDispatchBound)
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
    /// The token of `/health/drain`, inline or a secret reference; without one the route does not
    /// exist.
    pub(crate) drain_token: Option<SecretField>,
    /// Longest `/health/drain` waits for the work in flight.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) drain_timeout: Duration,
    /// Test hook: the named supervised loop is replaced by one that ends at once, so the
    /// supervisor's reaction (ERROR line, not ready) can be exercised against a real process.
    /// Unset in production; an unknown name is a configuration error.
    #[serde(deserialize_with = "de_fault_end_task")]
    pub(crate) fault_end_task: Option<String>,
    /// Requests per minute and client address that `event_logging` admits.
    #[serde(deserialize_with = "de_event_logging_limit")]
    pub(crate) event_logging_per_minute: NonZeroU32,
    pub(crate) inbound: InboundSection,
    pub(crate) http1: Http1Section,
    pub(crate) http2: Http2Section,
    trusted_proxies: TrustedProxiesSection,
}

impl Default for ServerSection {
    fn default() -> Self {
        ServerSection {
            listen: SocketAddr::from(([0, 0, 0, 0], 4000)),
            public_base_url: None,
            shutdown_grace: Duration::from_secs(30),
            header_read_timeout: Duration::from_secs(10),
            drain_token: None,
            drain_timeout: Duration::from_secs(30),
            fault_end_task: None,
            event_logging_per_minute: NonZeroU32::new(DEFAULT_EVENT_LOGGING_PER_MINUTE)
                .unwrap_or(NonZeroU32::MIN),
            inbound: InboundSection::default(),
            http1: Http1Section::default(),
            http2: Http2Section::default(),
            trusted_proxies: TrustedProxiesSection::default(),
        }
    }
}

impl ServerSection {
    /// The externally visible base URL, when configured.
    pub(crate) fn public_base_url(&self) -> Option<&Url> {
        self.public_base_url.as_ref()
    }

    /// The proxies whose `X-Forwarded-For` entries and identity headers are believed (D4).
    pub(crate) fn trusted_proxies(&self) -> TrustedProxies {
        TrustedProxies {
            cidrs: self.trusted_proxies.cidrs.iter().map(|c| c.0).collect(),
            xff_hops: self.trusted_proxies.xff_hops,
        }
    }
}

/// `[server.trusted_proxies]`: none by default, so the TCP peer is the client.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct TrustedProxiesSection {
    cidrs: Vec<Cidr>,
    #[serde(deserialize_with = "de_xff_hops")]
    xff_hops: u8,
}

impl Default for TrustedProxiesSection {
    fn default() -> Self {
        TrustedProxiesSection {
            cidrs: Vec::new(),
            xff_hops: 1,
        }
    }
}

/// `server.event_logging_per_minute` default and hard cap.
const DEFAULT_EVENT_LOGGING_PER_MINUTE: u32 = 600;
const MAX_EVENT_LOGGING_PER_MINUTE: u32 = 100_000;

fn de_event_logging_limit<'de, D: Deserializer<'de>>(d: D) -> Result<NonZeroU32, D::Error> {
    let limit = NonZeroU32::deserialize(d)?;
    if limit.get() > MAX_EVENT_LOGGING_PER_MINUTE {
        return Err(de::Error::custom(format!(
            "must be at most {MAX_EVENT_LOGGING_PER_MINUTE}"
        )));
    }
    Ok(limit)
}

/// The long-running loops the supervisor watches; the names are the `task` field of its ERROR
/// line and the values `server.fault_end_task` accepts.
pub(crate) const TASK_SCHEDULER: &str = "scheduler";
pub(crate) const TASK_HEARTBEAT: &str = "heartbeat";
pub(crate) const TASK_READINESS_PROBE: &str = "readiness_probe";
pub(crate) const TASK_READINESS_PUBLISHER: &str = "readiness_publisher";
pub(crate) const TASK_CONFIG_WATCHER: &str = "config_watcher";
pub(crate) const TASK_CONFIG_RELOADER: &str = "config_reloader";
pub(crate) const SUPERVISED_TASKS: [&str; 6] = [
    TASK_SCHEDULER,
    TASK_HEARTBEAT,
    TASK_READINESS_PROBE,
    TASK_READINESS_PUBLISHER,
    TASK_CONFIG_WATCHER,
    TASK_CONFIG_RELOADER,
];

fn de_fault_end_task<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    match Option::<String>::deserialize(d)? {
        Some(name) if !SUPERVISED_TASKS.contains(&name.as_str()) => Err(de::Error::custom(
            format!("must be one of: {}", SUPERVISED_TASKS.join(", ")),
        )),
        other => Ok(other),
    }
}

/// Shortest accepted `server.drain_token`.
const DRAIN_TOKEN_MIN_CHARS: usize = 16;
const SERVER_DRAIN_TOKEN: &str = "server.drain_token";

/// The drain token length rule, checked when the file is loaded (inline) or once the reference is
/// resolved; the error never carries the value.
pub(crate) fn check_drain_token(token: &SecretValue) -> Result<(), ConfigError> {
    if token.expose().chars().count() < DRAIN_TOKEN_MIN_CHARS {
        return Err(invalid(
            SERVER_DRAIN_TOKEN,
            format!("must be at least {DRAIN_TOKEN_MIN_CHARS} characters"),
        ));
    }
    Ok(())
}

const MAX_XFF_HOPS: u8 = 8;

fn de_xff_hops<'de, D: Deserializer<'de>>(d: D) -> Result<u8, D::Error> {
    let hops = u8::deserialize(d)?;
    if !(1..=MAX_XFF_HOPS).contains(&hops) {
        return Err(de::Error::custom(format!(
            "must be between 1 and {MAX_XFF_HOPS}"
        )));
    }
    Ok(hops)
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
    /// Longest a request body may stay silent before the read is abandoned.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) body_idle_timeout: Duration,
    /// Longest an authenticated request body may take to arrive in total.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) body_read_timeout: Duration,
    /// The same for the unauthenticated `event_logging` route.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) event_logging_body_timeout: Duration,
    max_concurrency: NonZeroUsize,
    data_plane_cors_origins: Vec<Origin>,
    admin_cors_origins: Vec<Origin>,
}

impl Default for InboundSection {
    fn default() -> Self {
        InboundSection {
            max_body_bytes: NonZeroUsize::new(33_554_432).unwrap_or(NonZeroUsize::MIN),
            body_idle_timeout: Duration::from_secs(30),
            body_read_timeout: Duration::from_secs(120),
            event_logging_body_timeout: Duration::from_secs(5),
            max_concurrency: NonZeroUsize::new(4096).unwrap_or(NonZeroUsize::MIN),
            data_plane_cors_origins: Vec::new(),
            admin_cors_origins: Vec::new(),
        }
    }
}

impl InboundSection {
    pub(crate) fn max_body_bytes(&self) -> usize {
        self.max_body_bytes.get()
    }

    pub(crate) fn inbound_config(&self) -> InboundConfig {
        let origins = |list: &[Origin]| list.iter().map(|origin| origin.0.clone()).collect();
        InboundConfig {
            max_body_bytes: self.max_body_bytes.get(),
            max_concurrency: self.max_concurrency.get(),
            data_plane_cors_origins: origins(&self.data_plane_cors_origins),
            admin_cors_origins: origins(&self.admin_cors_origins),
            body_limit_exemption: BodyLimitExemption::uploads(),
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
    /// `statement_timeout` of the admission pool; bounds the request path before dispatch.
    #[serde(
        default = "default_admission_statement_timeout",
        deserialize_with = "de_duration"
    )]
    pub(crate) admission_statement_timeout: Duration,
    #[serde(default)]
    pools: PoolsSection,
    /// RDS IAM token authentication of every PostgreSQL connection; unset, the URLs carry the
    /// credential ([用户裁定 2026-12-06：ruling 92]).
    #[serde(default)]
    pub(crate) rds_iam: Option<RdsIamSection>,
    #[serde(default)]
    pub(crate) watchdog: WatchdogSection,
}

/// The token lifetime RDS grants; `refresh_before` must leave a token some of it.
const RDS_TOKEN_VALIDITY: Duration = Duration::from_secs(900);

/// `[postgres.rds_iam]`: the AWS identity whose RDS IAM tokens authenticate the connections. The
/// identity is the host's (default chain), optionally with a role assumed on top, as the AWS
/// secret backend takes it; it never comes from environment configuration of this program.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RdsIamSection {
    pub(crate) region: String,
    #[serde(default)]
    pub(crate) role_arn: Option<String>,
    #[serde(default)]
    pub(crate) external_id: Option<String>,
    /// How long before a token expires it is replaced (the reference refreshes 180 s early).
    #[serde(
        default = "default_rds_iam_refresh_before",
        deserialize_with = "de_duration"
    )]
    pub(crate) refresh_before: Duration,
    /// How long a failed refresh waits before it tries again.
    #[serde(
        default = "default_rds_iam_retry_interval",
        deserialize_with = "de_duration"
    )]
    pub(crate) retry_interval: Duration,
}

fn default_rds_iam_refresh_before() -> Duration {
    Duration::from_secs(180)
}

fn default_rds_iam_retry_interval() -> Duration {
    Duration::from_secs(30)
}

/// `[postgres.watchdog]`: the DB health watchdog (the reference's `PRISMA_HEALTH_WATCHDOG_*`
/// defaults: on, every 30 s, 5 s probe timeout, 15 s between rebuilds).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct WatchdogSection {
    pub(crate) enabled: bool,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) interval: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) probe_timeout: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) cooldown: Duration,
}

impl Default for WatchdogSection {
    fn default() -> Self {
        WatchdogSection {
            enabled: true,
            interval: Duration::from_secs(30),
            probe_timeout: Duration::from_secs(5),
            cooldown: Duration::from_secs(15),
        }
    }
}

impl WatchdogSection {
    pub(crate) fn watchdog_config(&self) -> WatchdogConfig {
        WatchdogConfig {
            interval: self.interval,
            probe_timeout: self.probe_timeout,
            cooldown: self.cooldown,
        }
    }
}

fn default_durability() -> Durability {
    Durability::SyncReplicated
}

fn default_admission_statement_timeout() -> Duration {
    Duration::from_secs(2)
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
                logging: pools.logging.get(),
            },
            acquire_timeout: pools.acquire_timeout,
            analytics_statement_timeout: pools.analytics_statement_timeout,
            admission_statement_timeout: self.admission_statement_timeout,
            application_name,
            close_timeout: pools.close_timeout,
        }
    }

    /// The rules of `[postgres.rds_iam]` and `[postgres.watchdog]` that need no secret; the URLs
    /// are checked against RDS IAM authentication once resolved (`pools::check_iam_url`).
    fn check(&self) -> Result<(), ConfigError> {
        if let Some(iam) = &self.rds_iam {
            if !is_valid_region(&iam.region) {
                return Err(invalid(
                    "postgres.rds_iam.region",
                    "must match ^[a-z0-9-]{1,32}$",
                ));
            }
            if iam.role_arn.as_deref().is_some_and(str::is_empty) {
                return Err(invalid("postgres.rds_iam.role_arn", "must not be empty"));
            }
            if iam.external_id.is_some() && iam.role_arn.is_none() {
                return Err(invalid(
                    "postgres.rds_iam.external_id",
                    "needs postgres.rds_iam.role_arn",
                ));
            }
            if iam.refresh_before >= RDS_TOKEN_VALIDITY {
                return Err(invalid(
                    "postgres.rds_iam.refresh_before",
                    "must be shorter than the 15 minute token lifetime",
                ));
            }
        }
        if self.watchdog.probe_timeout >= self.watchdog.interval {
            return Err(invalid(
                "postgres.watchdog.probe_timeout",
                "must be shorter than postgres.watchdog.interval",
            ));
        }
        Ok(())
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
    logging: NonZeroU32,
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
            logging: size(sizes.logging),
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
    /// The configured backends with the canary each one's operator named, for the connection test.
    pub(crate) fn backend_targets(&self) -> Vec<SecretBackendTarget> {
        let target = |name, configured: bool, canary: Option<&Option<SecretRef>>| {
            configured.then(|| SecretBackendTarget {
                name,
                canary: canary.and_then(Clone::clone),
            })
        };
        [
            target(
                "aws",
                self.aws.is_some(),
                self.aws.as_ref().map(|s| &s.health_reference),
            ),
            target(
                "gcp",
                self.gcp.is_some(),
                self.gcp.as_ref().map(|s| &s.health_reference),
            ),
            target(
                "azure",
                self.azure.is_some(),
                self.azure.as_ref().map(|s| &s.health_reference),
            ),
            target(
                "vault",
                self.vault.is_some(),
                self.vault.as_ref().map(|s| &s.health_reference),
            ),
            target(
                "cyberark",
                self.cyberark.is_some(),
                self.cyberark.as_ref().map(|s| &s.health_reference),
            ),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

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
    #[serde(default, deserialize_with = "de_aws_health_reference")]
    health_reference: Option<SecretRef>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GcpSection {
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    service_account_json: Option<SecretRef>,
    #[serde(default, deserialize_with = "de_gcp_health_reference")]
    health_reference: Option<SecretRef>,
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
    #[serde(default, deserialize_with = "de_azure_health_reference")]
    health_reference: Option<SecretRef>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VaultSection {
    #[serde(deserialize_with = "de_url")]
    addr: Url,
    #[serde(default)]
    namespace: Option<String>,
    auth: VaultAuthSection,
    #[serde(default, deserialize_with = "de_vault_health_reference")]
    health_reference: Option<SecretRef>,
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
    #[serde(default, deserialize_with = "de_cyberark_health_reference")]
    health_reference: Option<SecretRef>,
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
    /// Whether break-glass administration with the master key is on (`system/warnings`).
    pub(crate) fn break_glass_enabled(&self) -> bool {
        self.break_glass
    }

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

const BILLING_LEASE_TTL: &str = "billing.lease_ttl";
const BILLING_ACCRUAL_LOOKBACK_DAYS: &str = "billing.accrual_lookback_days";
const BILLING_RECONCILIATION_SLA: &str = "billing.retention.reconciliation_sla";
const BILLING_PARTITION_LOCK_TIMEOUT: &str = "billing.partition_lock_timeout";
const BILLING_PARTITION_STARTUP_ATTEMPTS: &str = "billing.partition_startup_attempts";
const BILLING_PARTITION_STARTUP_BACKOFF: &str = "billing.partition_startup_backoff";
/// Most attempts of one start-up partition `ensure` (ruling 133).
const MAX_PARTITION_STARTUP_ATTEMPTS: u32 = 20;
/// Longest first delay between two start-up partition `ensure` attempts (ruling 133).
const MAX_PARTITION_STARTUP_BACKOFF: Duration = Duration::from_secs(60);
/// Largest `lock_timeout` PostgreSQL accepts, in milliseconds (`INT_MAX`).
const PG_MAX_LOCK_TIMEOUT_MS: u128 = 2_147_483_647;
/// Largest `billing.retention.spend_events`: 100 years.
const MAX_RETENTION_MONTHS: u32 = 1200;
/// Largest `billing.retention.reconciliation_sla`: [`MAX_RETENTION_MONTHS`] humantime months of
/// 30.44 days (2 630 016 s) each, about 100 years. With `lease_ttl` at most this value the fence
/// age `2 × lease_ttl + reconciliation_sla` stays far inside the microsecond range of the SQL
/// interval maths.
const MAX_RECONCILIATION_SLA: Duration =
    Duration::from_secs(MAX_RETENTION_MONTHS as u64 * HUMANTIME_MONTH_SECS);
/// One month as humantime parses `"1month"`.
const HUMANTIME_MONTH_SECS: u64 = 2_630_016;

/// `[billing]` (design §8.7, §8.7.1, §8.16; plan D7–D9, D23, E-T12-1, E-T22-1).
///
/// `lease_ttl` must exceed `pg_failover_rto` (D7). It must also far exceed the time from an
/// admission to its dispatch (E-T21-6): until dispatch nothing renews the lease, and an expired
/// one is cancelled by recovery (the request then fails closed). P2 configures no bound on that
/// window (its steps arrive with the P3 request path and the P5 guardrails), so that rule is
/// documented, not checked.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct BillingSection {
    #[serde(deserialize_with = "de_duration")]
    lease_ttl: Duration,
    #[serde(deserialize_with = "de_duration")]
    pg_failover_rto: Duration,
    #[serde(deserialize_with = "de_duration")]
    recovery_interval: Duration,
    recovery_batch: NonZeroU32,
    /// Maintenance mode (design §8.7, §13.1): new billable calls are refused with 503 `maintenance`,
    /// billing recovery is paused and readiness reports `maintenance`, while the management plane
    /// keeps serving and in-flight settlements finish. Set out of band for a point-in-time restore.
    pub(crate) maintenance: bool,
    /// UTC days a fixed-cost accrual may reach back: the PTU job's lookback and the ledger's
    /// accrual window are this one value (E-T22-1).
    pub(crate) accrual_lookback_days: u32,
    /// `lock_timeout` of the partition DDL transactions (E-T12-1): whole milliseconds, 1 ms to
    /// 2147483647 ms (the PostgreSQL limit).
    #[serde(deserialize_with = "de_duration")]
    pub(crate) partition_lock_timeout: Duration,
    /// Attempts of each start-up partition `ensure` that times out on a lock another instance
    /// holds ([协调方按推荐裁定 2026-12-06：ruling 133]): 1 to 20. Running out of them still fails
    /// the start-up.
    pub(crate) partition_startup_attempts: NonZeroU32,
    /// Delay before the second start-up `ensure` attempt; it doubles per attempt and is jittered
    /// between half and one and a half times (ruling 133): at most 60 s.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) partition_startup_backoff: Duration,
    backlog: BacklogSection,
    pub(crate) retention: RetentionSection,
}

impl Default for BillingSection {
    fn default() -> Self {
        BillingSection {
            lease_ttl: Duration::from_secs(600),
            pg_failover_rto: Duration::from_secs(120),
            recovery_interval: Duration::from_secs(60),
            recovery_batch: NonZeroU32::new(100).unwrap_or(NonZeroU32::MIN),
            maintenance: false,
            accrual_lookback_days: DEFAULT_PTU_LOOKBACK_DAYS,
            partition_lock_timeout: DEFAULT_LOCK_TIMEOUT,
            partition_startup_attempts: NonZeroU32::new(5).unwrap_or(NonZeroU32::MIN),
            partition_startup_backoff: Duration::from_millis(250),
            backlog: BacklogSection::default(),
            retention: RetentionSection::default(),
        }
    }
}

impl BillingSection {
    /// `retention.reconciliation_sla` at most [`MAX_RECONCILIATION_SLA`], and the cross-key rules:
    /// `lease_ttl > pg_failover_rto` (D7), `lease_ttl` at most
    /// `retention.reconciliation_sla` (§8.7: the operations of a crashed holder reach `uncertain`
    /// only when its lease expires, and §8.7.1 sizes the fence on the reconciliation SLA, so a
    /// lease past the SLA would hide them from reconciliation longer than the SLA itself), an
    /// accrual lookback that stays younger than the archive fence age (E-T12-1) and a partition
    /// `lock_timeout` PostgreSQL takes as given (whole milliseconds, 1 ms to `INT_MAX` ms).
    /// Errors name the key, never a value.
    fn check(&self) -> Result<(), ConfigError> {
        let lock_timeout = self.partition_lock_timeout;
        if !lock_timeout.subsec_nanos().is_multiple_of(1_000_000)
            || !(1..=PG_MAX_LOCK_TIMEOUT_MS).contains(&lock_timeout.as_millis())
        {
            return Err(invalid(
                BILLING_PARTITION_LOCK_TIMEOUT,
                "must be a whole number of milliseconds from 1ms to 2147483647ms",
            ));
        }
        if self.partition_startup_attempts.get() > MAX_PARTITION_STARTUP_ATTEMPTS {
            return Err(invalid(
                BILLING_PARTITION_STARTUP_ATTEMPTS,
                "must be 1 to 20",
            ));
        }
        if self.partition_startup_backoff > MAX_PARTITION_STARTUP_BACKOFF {
            return Err(invalid(
                BILLING_PARTITION_STARTUP_BACKOFF,
                "must be at most 60s",
            ));
        }
        validate_lease(&self.lease_settings()).map_err(|error| match error {
            LeaseConfigError::LeaseTtlNotAboveRto { .. } => invalid(
                BILLING_LEASE_TTL,
                "lease_ttl_not_above_rto: must exceed billing.pg_failover_rto",
            ),
        })?;
        if self.retention.reconciliation_sla > MAX_RECONCILIATION_SLA {
            return Err(invalid(
                BILLING_RECONCILIATION_SLA,
                "must be at most 1200 months",
            ));
        }
        if self.lease_ttl > self.retention.reconciliation_sla {
            return Err(invalid(
                BILLING_LEASE_TTL,
                "lease_ttl_above_reconciliation_sla: must not exceed \
                 billing.retention.reconciliation_sla",
            ));
        }
        check_lookback(self.accrual_lookback_days, self.archive_age()?).map_err(|error| {
            let reason = match error {
                PtuConfigError::NoDays => "must be at least 1",
                PtuConfigError::BeyondArchive { .. } => {
                    "one more day than this must stay shorter than the archive fence age \
                     (2 × billing.lease_ttl + billing.retention.reconciliation_sla)"
                }
            };
            invalid(BILLING_ACCRUAL_LOOKBACK_DAYS, reason)
        })
    }

    pub(crate) fn lease_settings(&self) -> LeaseSettings {
        LeaseSettings {
            lease_ttl: self.lease_ttl,
            pg_failover_rto: self.pg_failover_rto,
        }
    }

    /// The ledger's settings: the lease TTL and the accrual window.
    pub(crate) fn billing_config(&self) -> BillingConfig {
        BillingConfig {
            lease_ttl: self.lease_ttl,
            accrual_lookback_days: self.accrual_lookback_days,
        }
    }

    pub(crate) fn recovery_config(&self) -> RecoveryConfig {
        RecoveryConfig {
            interval: self.recovery_interval,
            batch: self.recovery_batch.get(),
            lease_ttl: self.lease_ttl,
            paused: self.maintenance,
        }
    }

    pub(crate) fn backlog_config(&self) -> BacklogConfig {
        let backlog = &self.backlog;
        BacklogConfig {
            org_deployment_threshold: backlog.org_deployment_threshold.get(),
            platform_deployment_threshold: backlog.platform_deployment_threshold.get(),
            refresh: backlog.refresh,
        }
    }

    /// The billing archive's `older_than`: the tombstone fence age
    /// `2 × lease_ttl + reconciliation_sla` (§8.7.1).
    pub(crate) fn archive_age(&self) -> Result<Duration, ConfigError> {
        fence_age(self.lease_ttl, self.retention.reconciliation_sla).ok_or_else(|| {
            invalid(
                BILLING_RECONCILIATION_SLA,
                "the archive fence age overflows",
            )
        })
    }
}

/// `[billing.backlog]` (D9): uncertain-backlog thresholds and the refresh of the in-memory sets.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct BacklogSection {
    org_deployment_threshold: NonZeroU64,
    platform_deployment_threshold: NonZeroU64,
    #[serde(deserialize_with = "de_duration")]
    refresh: Duration,
}

impl Default for BacklogSection {
    fn default() -> Self {
        BacklogSection {
            org_deployment_threshold: NonZeroU64::new(100).unwrap_or(NonZeroU64::MIN),
            platform_deployment_threshold: NonZeroU64::new(1000).unwrap_or(NonZeroU64::MIN),
            refresh: Duration::from_secs(10),
        }
    }
}

/// `[billing.retention]` (D23, E-T12-1): `spend_events` detail retention in whole months, the
/// reconciliation SLA of the archive fence, the optional size cap and its cross-month margin.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct RetentionSection {
    #[serde(deserialize_with = "de_months")]
    pub(crate) spend_events: u32,
    #[serde(deserialize_with = "de_duration")]
    reconciliation_sla: Duration,
    pub(crate) spend_events_max_bytes: Option<NonZeroU64>,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) month_margin: Duration,
}

impl Default for RetentionSection {
    fn default() -> Self {
        RetentionSection {
            spend_events: DEFAULT_RETENTION_MONTHS,
            reconciliation_sla: Duration::from_secs(30 * 86_400),
            spend_events_max_bytes: None,
            month_margin: DEFAULT_MONTH_MARGIN,
        }
    }
}

/// `[keys]` (D27): the rotation grace and the claim window of a pending key, and the lifetime of
/// the keys the CLI login issues.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct KeysSection {
    #[serde(deserialize_with = "de_signed_duration")]
    rotation_grace: SignedDuration,
    #[serde(deserialize_with = "de_signed_duration")]
    claim_window: SignedDuration,
    /// Lifetime of a CLI login key: positive, at most 365 days, never unlimited.
    #[serde(deserialize_with = "de_cli_login_ttl")]
    pub(crate) cli_login_ttl: Duration,
}

impl Default for KeysSection {
    fn default() -> Self {
        let defaults = RotationPolicy::default();
        KeysSection {
            rotation_grace: defaults.grace,
            claim_window: defaults.claim_window,
            cli_login_ttl: CLI_LOGIN_DEFAULT_TTL,
        }
    }
}

fn de_cli_login_ttl<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
    let ttl = de_duration(d)?;
    if ttl.is_zero() || ttl > CLI_LOGIN_MAX_TTL {
        return Err(de::Error::custom("must be positive and at most 365 days"));
    }
    Ok(ttl)
}

impl KeysSection {
    pub(crate) fn rotation_policy(&self) -> RotationPolicy {
        RotationPolicy {
            grace: self.rotation_grace,
            claim_window: self.claim_window,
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
    beta_headers: RawBetaHeaders,
}

/// `[catalog.beta_headers]`: the Anthropic beta header catalog (design §8.23.19).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct RawBetaHeaders {
    /// Only the document embedded in the binary is used (offline mode); no source is built.
    local_only: bool,
    #[serde(deserialize_with = "de_opt_url")]
    refresh_url: Option<Url>,
    /// How often the leader looks at the schedule (the schedule itself is set through the API).
    #[serde(deserialize_with = "de_duration")]
    poll_interval: Duration,
    /// A fetched document listing fewer than this share (per mille) of the active version's
    /// entries is refused.
    min_retained_permille: u32,
    allow_private_cidrs: Vec<Cidr>,
}

impl Default for RawBetaHeaders {
    fn default() -> Self {
        RawBetaHeaders {
            local_only: false,
            refresh_url: None,
            poll_interval: Duration::from_secs(60),
            min_retained_permille: 500,
            allow_private_cidrs: Vec::new(),
        }
    }
}

/// Ranges no `allow_private_cidrs` entry may overlap: link-local and the cloud metadata addresses
/// (IPv4 and IPv6),
/// multicast, and the unspecified network. Loopback and ordinary private networks are allowed.
const FORBIDDEN_EGRESS: [&str; 7] = [
    "169.254.0.0/16",
    "100.100.100.200/32",
    "224.0.0.0/4",
    "0.0.0.0/8",
    "fe80::/10",
    "ff00::/8",
    "fd00:ec2::254/128",
];

impl Default for RawCatalog {
    fn default() -> Self {
        RawCatalog {
            refresh_enabled: false,
            refresh_url: None,
            refresh_interval: Duration::from_secs(6 * 3600),
            expected_sha256: None,
            pinned_commit: None,
            allow_private_cidrs: Vec::new(),
            beta_headers: RawBetaHeaders::default(),
        }
    }
}

/// `refresh` is set only when `refresh_enabled = true`, which requires `refresh_url`.
#[derive(Debug, Default, Deserialize)]
#[serde(try_from = "RawCatalog")]
pub(crate) struct CatalogSection {
    pub(crate) refresh: Option<CatalogRefresh>,
    pub(crate) beta_headers: BetaHeadersSection,
}

/// The beta header catalog's source, poll period and shrink guard.
#[derive(Debug)]
pub(crate) struct BetaHeadersSection {
    url: Option<Url>,
    allow_private_cidrs: Vec<IpNet>,
    pub(crate) poll_interval: Duration,
    pub(crate) min_retained_permille: u32,
}

impl Default for BetaHeadersSection {
    fn default() -> Self {
        let raw = RawBetaHeaders::default();
        BetaHeadersSection {
            url: None,
            allow_private_cidrs: Vec::new(),
            poll_interval: raw.poll_interval,
            min_retained_permille: raw.min_retained_permille,
        }
    }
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
        let beta = raw.beta_headers;
        if beta.poll_interval.is_zero() {
            return Err("catalog.beta_headers.poll_interval must be positive");
        }
        if beta.min_retained_permille > 1000 {
            return Err("catalog.beta_headers.min_retained_permille must be at most 1000");
        }
        let beta_headers = BetaHeadersSection {
            url: beta.refresh_url.filter(|_| !beta.local_only),
            allow_private_cidrs: beta.allow_private_cidrs.into_iter().map(|c| c.0).collect(),
            poll_interval: beta.poll_interval,
            min_retained_permille: beta.min_retained_permille,
        };
        if !raw.refresh_enabled {
            return Ok(CatalogSection {
                refresh: None,
                beta_headers,
            });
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
            beta_headers,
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
pub(crate) struct HttpSection {
    /// Provider exchange recording (design D22); absent means off.
    record: Option<RecordSection>,
    #[serde(deserialize_with = "de_opt_duration")]
    connect_timeout: Option<Duration>,
    #[serde(deserialize_with = "de_opt_duration")]
    request_timeout: Option<Duration>,
    #[serde(deserialize_with = "de_opt_url")]
    proxy: Option<Url>,
    user_agent: Option<String>,
    egress: EgressSection,
}

/// `[http.record]`: where the exchanges of every provider attempt are written. The files carry the
/// outbound request and the upstream answer, credentials redacted at capture.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordSection {
    dir: PathBuf,
}

/// `[http.egress]`: how organization deployments leave the gateway (E-T5-2).
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct EgressSection {
    org_hostname_targets_behind_proxy: OrgHostnameTargets,
    /// Internal networks gateway-wide deployments may reach (an Ollama on the LAN); every other
    /// internal address stays refused.
    allow_private_cidrs: Vec<Cidr>,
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

/// `[ui_plugins]` (design §8.23.21): how long an identity claim of a plugin is good, how much the
/// plugin proxy carries in one request or answer, and the headers that carry keys in this
/// deployment besides the gateway's own (they are never sent on to a plugin).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct UiPluginsSection {
    #[serde(deserialize_with = "de_duration")]
    claim_lifetime: Duration,
    #[serde(deserialize_with = "de_byte_size")]
    max_body_bytes: u64,
    custom_key_headers: Vec<String>,
}

impl Default for UiPluginsSection {
    fn default() -> Self {
        UiPluginsSection {
            claim_lifetime: Duration::from_secs(30),
            max_body_bytes: 10 << 20,
            custom_key_headers: Vec::new(),
        }
    }
}

const MIN_CLAIM_LIFETIME_SECONDS: u64 = 5;
const MAX_CLAIM_LIFETIME_SECONDS: u64 = 300;
const MIN_PROXY_BODY_BYTES: u64 = 1024;
const MAX_PROXY_BODY_BYTES: u64 = 100 << 20;

impl UiPluginsSection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "ui_plugins.claim_lifetime",
            self.claim_lifetime.as_secs(),
            MIN_CLAIM_LIFETIME_SECONDS,
            MAX_CLAIM_LIFETIME_SECONDS,
        )?;
        within(
            "ui_plugins.max_body_bytes",
            self.max_body_bytes,
            MIN_PROXY_BODY_BYTES,
            MAX_PROXY_BODY_BYTES,
        )?;
        for name in &self.custom_key_headers {
            if http::HeaderName::from_bytes(name.as_bytes()).is_err()
                || name.bytes().any(|b| b.is_ascii_uppercase())
            {
                return Err(invalid(
                    "ui_plugins.custom_key_headers",
                    "each entry must be a lowercase HTTP header name",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn claim_lifetime_seconds(&self) -> i64 {
        i64::try_from(self.claim_lifetime.as_secs()).unwrap_or(i64::MAX)
    }

    pub(crate) fn max_body_bytes(&self) -> usize {
        usize::try_from(self.max_body_bytes).unwrap_or(usize::MAX)
    }

    pub(crate) fn custom_key_headers(&self) -> Vec<String> {
        self.custom_key_headers.clone()
    }
}

/// The canary reference of a backend's section: it must be a reference of that backend, so a
/// connection test never reads from another one.
fn health_reference<'de, D: Deserializer<'de>>(
    d: D,
    backend: &'static str,
    belongs: fn(&SecretRef) -> bool,
) -> Result<Option<SecretRef>, D::Error> {
    let reference = de_secret_ref(d)?;
    if belongs(&reference) {
        Ok(Some(reference))
    } else {
        Err(de::Error::custom(format!(
            "health_reference must be a {backend} reference"
        )))
    }
}

fn de_aws_health_reference<'de, D: Deserializer<'de>>(d: D) -> Result<Option<SecretRef>, D::Error> {
    health_reference(d, "aws", |r| {
        matches!(r, SecretRef::AwsSm { .. } | SecretRef::AwsKms { .. })
    })
}

fn de_gcp_health_reference<'de, D: Deserializer<'de>>(d: D) -> Result<Option<SecretRef>, D::Error> {
    health_reference(d, "gcp", |r| {
        matches!(r, SecretRef::GcpSm { .. } | SecretRef::GcpKms { .. })
    })
}

fn de_azure_health_reference<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<SecretRef>, D::Error> {
    health_reference(d, "azure", |r| matches!(r, SecretRef::AzureKv { .. }))
}

fn de_vault_health_reference<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<SecretRef>, D::Error> {
    health_reference(d, "vault", |r| matches!(r, SecretRef::Vault { .. }))
}

fn de_cyberark_health_reference<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<SecretRef>, D::Error> {
    health_reference(d, "cyberark", |r| matches!(r, SecretRef::CyberArk { .. }))
}

/// A non-zero humantime duration (`"30s"`, `"6h"`).
fn de_duration<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
    let duration = de_duration_or_zero(d)?;
    if duration.is_zero() {
        return Err(de::Error::custom("duration must not be zero"));
    }
    Ok(duration)
}

/// A humantime duration that may be zero (`"0s"`), for a key whose range starts at zero.
fn de_duration_or_zero<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
    let raw = String::deserialize(d)?;
    // humantime's error quotes the unit it did not recognize, a piece of the value.
    humantime::parse_duration(&raw)
        .map_err(|_| de::Error::custom("invalid duration (humantime form such as \"30s\")"))
}

fn de_opt_duration<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
    de_duration(d).map(Some)
}

/// A non-zero humantime duration that fits a signed duration.
fn de_signed_duration<'de, D: Deserializer<'de>>(d: D) -> Result<SignedDuration, D::Error> {
    SignedDuration::try_from(de_duration(d)?)
        .map_err(|_| de::Error::custom("duration is too large"))
}

/// A whole number of months from 1 to [`MAX_RETENTION_MONTHS`]: `"13 months"` (or `"1 month"`).
fn de_months<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    let raw = String::deserialize(d)?;
    let invalid =
        || de::Error::custom("invalid month count (1 to 1200, a form such as \"13 months\")");
    let count = raw
        .trim()
        .strip_suffix("months")
        .or_else(|| raw.trim().strip_suffix("month"))
        .ok_or_else(invalid)?;
    match count.trim().parse::<u32>() {
        Ok(months) if (1..=MAX_RETENTION_MONTHS).contains(&months) => Ok(months),
        _ => Err(invalid()),
    }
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

impl HttpSection {
    /// `[http.record] dir` may not be empty: the recorder would write into the working directory.
    fn check_record(&self) -> Result<(), ConfigError> {
        match &self.record {
            Some(record) if record.dir.as_os_str().is_empty() => {
                Err(invalid("http.record.dir", "must not be empty"))
            }
            _ => Ok(()),
        }
    }

    /// The directory provider exchanges are recorded into; `None` while recording is off.
    pub(crate) fn record_dir(&self) -> Option<&Path> {
        self.record.as_ref().map(|record| record.dir.as_path())
    }

    /// The connect timeout of the clients and of the WebSocket dialers.
    pub(crate) fn connect_timeout(&self) -> Duration {
        self.connect_timeout
            .unwrap_or_else(|| HttpConfig::default().connect_timeout)
    }

    /// The URL policy of addresses a client names (OCR documents): public addresses only, never
    /// the configured internal networks, whatever `[http.egress]` allows gateway-wide
    /// deployments.
    pub(crate) fn client_url_policy(&self) -> UrlPolicy {
        UrlPolicy::public_only()
    }

    /// The whole-request timeout of the clients.
    pub(crate) fn request_timeout(&self) -> Duration {
        self.request_timeout
            .unwrap_or_else(|| HttpConfig::default().request_timeout)
    }

    /// A WebSocket connects directly, so a configured proxy makes it refuse gateway-wide targets
    /// instead of bypassing the proxy.
    pub(crate) fn proxy_required(&self) -> bool {
        self.proxy.is_some()
    }

    /// The internal networks gateway-wide destinations may reach (`[http.egress]`).
    pub(crate) fn allow_private_nets(&self) -> Vec<IpNet> {
        self.egress
            .allow_private_cidrs
            .iter()
            .map(|cidr| cidr.0)
            .collect()
    }

    /// The URL policy of gateway-wide deployments: public addresses plus the configured internal
    /// networks.
    pub(crate) fn global_url_policy(&self) -> UrlPolicy {
        UrlPolicy::with_allowed(self.private_networks())
    }

    /// The internal networks `[http.egress]` allows gateway-wide targets to reach.
    pub(crate) fn private_networks(&self) -> Vec<IpNet> {
        self.egress
            .allow_private_cidrs
            .iter()
            .map(|cidr| cidr.0)
            .collect()
    }
}

/// `[ratelimit]` (plan D8, D34).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct RatelimitSection {
    /// Rate limits keep being judged by this instance's counters while Redis is unavailable;
    /// off by default (fail closed). Concurrency permits are always fail closed.
    pub(crate) fail_open: bool,
    /// Also answer with the per-scope `x-ratelimit-<scope>-*` headers.
    pub(crate) per_scope_headers: bool,
}

impl Default for RatelimitSection {
    fn default() -> Self {
        RatelimitSection {
            fail_open: false,
            per_scope_headers: true,
        }
    }
}

/// `[session]` (plan Task 31, D12): the attributes of the console's cookies.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct SessionSection {
    #[serde(deserialize_with = "de_cookie_domain")]
    cookie_domain: Option<String>,
    /// `false` is for plain-http development on this machine only.
    secure: bool,
}

impl Default for SessionSection {
    fn default() -> Self {
        SessionSection {
            cookie_domain: None,
            secure: true,
        }
    }
}

impl SessionSection {
    pub(crate) fn cookies(&self) -> CookieConfig {
        CookieConfig {
            secure: self.secure,
            domain: self.cookie_domain.clone(),
        }
    }

    /// `secure = false` is accepted only for a gateway reached at `http://localhost` or
    /// `http://127.0.0.1`; a gateway whose address is unknown or public must keep cookies Secure.
    fn check(&self, public_base_url: Option<&Url>) -> Result<(), ConfigError> {
        if self.secure {
            return Ok(());
        }
        let local = public_base_url.is_some_and(|url| {
            url.scheme() == "http" && matches!(url.host_str(), Some("localhost" | "127.0.0.1"))
        });
        if local {
            return Ok(());
        }
        Err(invalid(
            "session.secure",
            "false is allowed only when server.public_base_url is http://localhost or http://127.0.0.1",
        ))
    }
}

fn de_cookie_domain<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    let domain = String::deserialize(d)?;
    if domain.is_empty() {
        return Ok(None);
    }
    let well_formed = domain
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
        && !domain.starts_with('.')
        && !domain.ends_with('.');
    if !well_formed {
        return Err(de::Error::custom("must be a host name or empty"));
    }
    Ok(Some(domain))
}

/// `[public_catalog]` (design §8.23.17): the per client address limit of the unauthenticated catalog
/// routes (the model and agent hubs and the reference documents share one window per address; the
/// MCP registry counts its own) and the remote documents the catalog may fetch.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct PublicCatalogSection {
    /// Requests one address may make per window.
    pub(crate) rate_limit_per_window: u32,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) rate_limit_window: Duration,
    /// How many addresses one limiter tracks; a new address is refused while the table is full.
    pub(crate) tracked_addresses: usize,
    /// `true` serves the bundled blog posts and auto-router presets only and never fetches.
    pub(crate) offline: bool,
    /// The docs RSS feed of the blog posts; empty serves the bundled posts only.
    pub(crate) blog_posts_url: String,
    /// The auto-router preset catalog, fetched once per process; empty serves the bundled one.
    pub(crate) autorouter_presets_url: String,
    /// The release-notes RSS feed the latest-release check reads the newest version from; empty
    /// turns the check off.
    pub(crate) release_feed_url: String,
    /// The release list (GitHub releases JSON) the latest-release check counts the minor line
    /// from; empty turns the check off.
    pub(crate) release_notes_url: String,
    /// The longest one remote document fetch may take.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) remote_timeout: Duration,
    /// The largest remote document accepted, in bytes.
    pub(crate) remote_max_bytes: usize,
    /// The largest the public price table may be, serialized; a larger one is answered 503.
    pub(crate) cost_map_max_bytes: usize,
}

impl Default for PublicCatalogSection {
    fn default() -> Self {
        PublicCatalogSection {
            rate_limit_per_window: 60,
            rate_limit_window: Duration::from_secs(60),
            tracked_addresses: 10_000,
            offline: false,
            blog_posts_url: "https://docs.litellm.ai/blog/rss.xml".to_owned(),
            autorouter_presets_url: "https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/proxy/public_endpoints/autorouter_presets.json".to_owned(),
            release_feed_url: "https://docs.litellm.ai/release_notes/rss.xml".to_owned(),
            release_notes_url: "https://api.github.com/repos/BerriAI/litellm/releases?per_page=100"
                .to_owned(),
            remote_timeout: Duration::from_secs(5),
            remote_max_bytes: 4 << 20,
            cost_map_max_bytes: 16 << 20,
        }
    }
}

impl PublicCatalogSection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "public_catalog.rate_limit_per_window",
            self.rate_limit_per_window,
            1,
            1_000_000,
        )?;
        within(
            "public_catalog.tracked_addresses",
            self.tracked_addresses,
            1,
            10_000_000,
        )?;
        within(
            "public_catalog.rate_limit_window",
            self.rate_limit_window.as_secs(),
            1,
            86_400,
        )?;
        within(
            "public_catalog.remote_timeout",
            self.remote_timeout.as_secs(),
            1,
            60,
        )?;
        within(
            "public_catalog.remote_max_bytes",
            self.remote_max_bytes,
            1024,
            64 << 20,
        )?;
        within(
            "public_catalog.cost_map_max_bytes",
            self.cost_map_max_bytes,
            1 << 20,
            256 << 20,
        )?;
        for (key, url) in [
            ("public_catalog.blog_posts_url", &self.blog_posts_url),
            (
                "public_catalog.autorouter_presets_url",
                &self.autorouter_presets_url,
            ),
            ("public_catalog.release_feed_url", &self.release_feed_url),
            ("public_catalog.release_notes_url", &self.release_notes_url),
        ] {
            Self::checked_url(key, url)?;
        }
        Ok(())
    }

    /// The `https` URL `raw` names; `None` when it is empty (no remote document).
    fn checked_url(key: &str, raw: &str) -> Result<Option<url::Url>, ConfigError> {
        if raw.is_empty() {
            return Ok(None);
        }
        let url = url::Url::parse(raw)
            .map_err(|_| invalid(key, "must be an absolute https URL or empty"))?;
        if url.scheme() != "https" || !url.username().is_empty() || url.password().is_some() {
            return Err(invalid(key, "must be an https URL without userinfo"));
        }
        Ok(Some(url))
    }

    /// The remote document at `raw`; `None` when offline or when the URL is empty.
    fn document(
        &self,
        http: &litellm_infra_http::HttpClients,
        key: &str,
        raw: &str,
    ) -> Result<Option<litellm_infra_catalog::public_documents::HttpDocument>, ConfigError> {
        if self.offline {
            return Ok(None);
        }
        match Self::checked_url(key, raw)? {
            None => Ok(None),
            Some(url) => litellm_infra_catalog::public_documents::HttpDocument::new(
                http,
                url,
                self.remote_timeout,
                self.remote_max_bytes,
            )
            .map(Some)
            .map_err(|error| invalid(key, error)),
        }
    }

    /// The remote documents the catalog may fetch: the blog feed and the preset catalog, none when
    /// offline or when the URL is empty.
    pub(crate) fn remote_documents(
        &self,
        http: &litellm_infra_http::HttpClients,
    ) -> Result<
        (
            Option<litellm_infra_catalog::public_documents::HttpDocument>,
            Option<litellm_infra_catalog::public_documents::HttpDocument>,
        ),
        ConfigError,
    > {
        Ok((
            self.document(http, "public_catalog.blog_posts_url", &self.blog_posts_url)?,
            self.document(
                http,
                "public_catalog.autorouter_presets_url",
                &self.autorouter_presets_url,
            )?,
        ))
    }

    /// The two documents of the latest-release check (design §8.23.17), the release feed and the
    /// release list; `None` when offline or when either URL is empty, which turns the check off.
    pub(crate) fn release_documents(
        &self,
        http: &litellm_infra_http::HttpClients,
    ) -> Result<
        Option<
            litellm_app::admin::release_check::ReleaseSources<
                litellm_infra_catalog::public_documents::HttpDocument,
            >,
        >,
        ConfigError,
    > {
        let feed = self.document(
            http,
            "public_catalog.release_feed_url",
            &self.release_feed_url,
        )?;
        let notes = self.document(
            http,
            "public_catalog.release_notes_url",
            &self.release_notes_url,
        )?;
        Ok(feed.zip(notes).map(
            |(feed, notes)| litellm_app::admin::release_check::ReleaseSources {
                feed_base: self
                    .release_feed_url
                    .strip_suffix("rss.xml")
                    .unwrap_or(&self.release_feed_url)
                    .to_owned(),
                feed,
                notes,
            },
        ))
    }

    /// A fresh limiter with the configured window.
    pub(crate) fn limiter(&self) -> litellm_api_http::mcp::public::IpLimiter {
        litellm_api_http::mcp::public::IpLimiter::new(
            litellm_api_http::mcp::public::PublicRateLimit {
                requests: self.rate_limit_per_window,
                window: self.rate_limit_window,
            },
            self.tracked_addresses,
        )
    }
}

/// `[admin_mcp]` (design §8.17.4, ruling 53): the hosted MCP server at `/admin/v1/mcp` that exposes
/// the management API as tools. Off by default; host, origin, protocol and message size follow
/// `[mcp]`. A tool name in `allowed_tools` that the catalog lacks is refused at startup.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct AdminMcpSection {
    pub(crate) enabled: bool,
    /// `true` exposes the read (GET) operations only.
    pub(crate) read_only: bool,
    /// The tools exposed; empty exposes the whole catalog.
    pub(crate) allowed_tools: Vec<String>,
    /// The largest management reply one tool call reads, in bytes.
    pub(crate) max_result_bytes: usize,
}

impl Default for AdminMcpSection {
    fn default() -> Self {
        AdminMcpSection {
            enabled: false,
            read_only: false,
            allowed_tools: Vec::new(),
            max_result_bytes: 1 << 20,
        }
    }
}

impl AdminMcpSection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "admin_mcp.max_result_bytes",
            self.max_result_bytes,
            1024,
            16 << 20,
        )?;
        Ok(())
    }
}

/// `[console]` (plan P10 Task 35, D1, D12, D12b): where the built console is served from and how
/// it reaches a data plane on another origin.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct ConsoleSection {
    /// `false` serves no console routes at all.
    pub(crate) enabled: bool,
    /// The directory `xtask console-build` produced (`console/dist`); empty means not built, and
    /// `/ui` then answers 503 `console_not_built`.
    #[serde(deserialize_with = "de_empty_path")]
    pub(crate) dist_dir: Option<PathBuf>,
    /// Where `GET /` goes.
    pub(crate) root_redirect: String,
    /// The data plane's base URL when it is served from another origin; empty is the same origin.
    pub(crate) data_plane_url: String,
    /// The console that serves the OAuth connection page when it is not the built-in one (plan
    /// P7 OD-1); empty keeps the built-in page. The only place `/authorize/flow` redirects to.
    pub(crate) console_url: String,
    /// Origins of the UI plugins the console may frame.
    pub(crate) frame_origins: Vec<String>,
}

impl Default for ConsoleSection {
    fn default() -> Self {
        ConsoleSection {
            enabled: true,
            dist_dir: None,
            root_redirect: "/ui".to_owned(),
            data_plane_url: String::new(),
            console_url: String::new(),
            frame_origins: Vec::new(),
        }
    }
}

impl ConsoleSection {
    fn check(&self) -> Result<(), ConfigError> {
        if !self.root_redirect.starts_with('/') || self.root_redirect.starts_with("//") {
            return Err(invalid(
                "console.root_redirect",
                "must be a path on this host, starting with a single '/'",
            ));
        }
        let absolute = |url: &str| {
            Url::parse(url)
                .is_ok_and(|u| matches!(u.scheme(), "http" | "https") && u.host().is_some())
        };
        if !self.data_plane_url.is_empty() && !absolute(&self.data_plane_url) {
            return Err(invalid(
                "console.data_plane_url",
                "must be empty or an absolute http(s) URL",
            ));
        }
        let clean = |url: &str| {
            Url::parse(url).is_ok_and(|u| {
                matches!(u.scheme(), "http" | "https")
                    && u.host().is_some()
                    && u.username().is_empty()
                    && u.password().is_none()
                    && u.query().is_none()
                    && u.fragment().is_none()
            })
        };
        if !self.console_url.is_empty() && !clean(&self.console_url) {
            return Err(invalid(
                "console.console_url",
                "must be empty or an absolute http(s) URL without user, query or fragment",
            ));
        }
        if self.frame_origins.iter().any(|origin| !absolute(origin)) {
            return Err(invalid(
                "console.frame_origins",
                "every entry must be an absolute http(s) origin",
            ));
        }
        Ok(())
    }
}

/// `[system]` (plan P10 Task 22, OD-21): facts about the deployment the console shows.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct SystemSection {
    /// The addresses this deployment's outbound traffic leaves from, for customers who allow-list
    /// them (`GET /admin/v1/system/egress-ips`).
    pub(crate) egress_ips: Vec<String>,
}

impl SystemSection {
    fn check(&self) -> Result<(), ConfigError> {
        for ip in &self.egress_ips {
            if ip.parse::<std::net::IpAddr>().is_err() {
                return Err(invalid(
                    "system.egress_ips",
                    "every entry must be an IP address",
                ));
            }
        }
        Ok(())
    }
}

/// `[license]` (plan Task 31, §8.17.6): the one-time import of a license file, given by path or by
/// a secret reference to its content. The database stays the source of truth afterwards.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct LicenseSection {
    #[serde(deserialize_with = "de_empty_path")]
    pub(crate) import_file: Option<PathBuf>,
    #[serde(deserialize_with = "de_empty_secret_ref")]
    pub(crate) import_secret_ref: Option<SecretRef>,
}

impl LicenseSection {
    fn check(&self) -> Result<(), ConfigError> {
        if self.import_file.is_some() && self.import_secret_ref.is_some() {
            return Err(invalid(
                "license.import_secret_ref",
                "set either license.import_file or license.import_secret_ref, not both",
            ));
        }
        Ok(())
    }
}

fn de_empty_path<'de, D: Deserializer<'de>>(d: D) -> Result<Option<PathBuf>, D::Error> {
    let path = String::deserialize(d)?;
    Ok((!path.is_empty()).then(|| PathBuf::from(path)))
}

fn de_empty_secret_ref<'de, D: Deserializer<'de>>(d: D) -> Result<Option<SecretRef>, D::Error> {
    let reference = String::deserialize(d)?;
    if reference.is_empty() {
        return Ok(None);
    }
    SecretRef::from_str(&reference)
        .map(Some)
        .map_err(|_| de::Error::custom("must be a secret:// reference or empty"))
}

/// `[identity]` (plan Task 31).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct IdentitySection {
    /// Where a console login that named no path ends.
    #[serde(deserialize_with = "de_return_path")]
    pub(crate) login_return_default: String,
}

impl Default for IdentitySection {
    fn default() -> Self {
        IdentitySection {
            login_return_default: "/ui".to_owned(),
        }
    }
}

fn de_return_path<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let path = String::deserialize(d)?;
    if !same_origin_path(&path) {
        return Err(de::Error::custom("must be a path of this origin"));
    }
    Ok(path)
}

/// Hard caps of the `[inference]` limits that bound one request's upstream work.
const MAX_EMBEDDINGS_INPUTS: u32 = 8192;
const MAX_PART_CONCURRENCY: usize = 64;
const MAX_SETTLE_RETRIES: u32 = 10;

/// `[inference]` (plan Task 26). One request's upstream concurrency is the number of concurrency
/// permits it holds times `part_concurrency`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct InferenceSection {
    #[serde(deserialize_with = "de_settle_retries")]
    settle_retries: u32,
    #[serde(deserialize_with = "de_embeddings_max_inputs")]
    embeddings_max_inputs: NonZeroU32,
    #[serde(deserialize_with = "de_part_concurrency")]
    part_concurrency: NonZeroUsize,
    /// How many chunks of a streamed part that runs ahead of the one being read are held.
    part_buffer: NonZeroUsize,
    /// How long a write to a client stream may stay blocked before the client counts as gone.
    #[serde(deserialize_with = "de_duration")]
    stream_write_timeout: Duration,
    /// Platform switch of the `fault_injection` control.
    /// Most body bytes the Claude Code gateway telemetry sinks (`/claude_code_gateway/v1/{traces,logs,metrics}`)
    /// read before they answer 413; the body is discarded, never kept.
    claude_code_telemetry_max_bytes: NonZeroUsize,
    allow_fault_injection: bool,
    /// The platform table of capabilities every principal holds (per key and team ones are decided
    /// with plan OD-17); none by default, so the `Capability` controls are refused.
    #[serde(deserialize_with = "de_capabilities")]
    capabilities: BTreeSet<Capability>,
}

impl Default for InferenceSection {
    fn default() -> Self {
        let size = |n: usize| NonZeroUsize::new(n).unwrap_or(NonZeroUsize::MIN);
        InferenceSection {
            settle_retries: 3,
            embeddings_max_inputs: NonZeroU32::new(2048).unwrap_or(NonZeroU32::MIN),
            part_concurrency: size(8),
            part_buffer: size(256),
            stream_write_timeout: Duration::from_secs(30),
            allow_fault_injection: false,
            claude_code_telemetry_max_bytes: size(4_194_304),
            capabilities: BTreeSet::new(),
        }
    }
}

impl InferenceSection {
    pub(crate) fn claude_code_telemetry_max_bytes(&self) -> usize {
        self.claude_code_telemetry_max_bytes.get()
    }

    pub(crate) fn capabilities(&self) -> BTreeSet<Capability> {
        self.capabilities.clone()
    }

    pub(crate) fn inference_config(
        &self,
        estimate_tokenizer: &'static str,
        plugin_policy_version: u64,
    ) -> InferenceConfig {
        InferenceConfig {
            allow_fault_injection: self.allow_fault_injection,
            estimate_tokenizer,
            plugin_policy_version,
            stream_write_timeout: self.stream_write_timeout,
            embeddings_max_inputs: self.embeddings_max_inputs.get(),
            part_concurrency: self.part_concurrency,
            part_buffer: self.part_buffer,
            settle_retries: self.settle_retries,
        }
    }
}

fn de_settle_retries<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    let retries = u32::deserialize(d)?;
    if retries > MAX_SETTLE_RETRIES {
        return Err(de::Error::custom(format!(
            "must be at most {MAX_SETTLE_RETRIES}"
        )));
    }
    Ok(retries)
}

/// A margin above 100 % would make every estimate at least double.
const MAX_ESTIMATE_MARGIN_PERMILLE: u32 = 1000;

fn de_estimate_margin<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    let margin = u32::deserialize(d)?;
    if margin > MAX_ESTIMATE_MARGIN_PERMILLE {
        return Err(de::Error::custom(format!(
            "must be at most {MAX_ESTIMATE_MARGIN_PERMILLE}"
        )));
    }
    Ok(margin)
}

fn de_embeddings_max_inputs<'de, D: Deserializer<'de>>(d: D) -> Result<NonZeroU32, D::Error> {
    let inputs = NonZeroU32::deserialize(d)?;
    if inputs.get() > MAX_EMBEDDINGS_INPUTS {
        return Err(de::Error::custom(format!(
            "must be at most {MAX_EMBEDDINGS_INPUTS}"
        )));
    }
    Ok(inputs)
}

fn de_part_concurrency<'de, D: Deserializer<'de>>(d: D) -> Result<NonZeroUsize, D::Error> {
    let parts = NonZeroUsize::deserialize(d)?;
    if parts.get() > MAX_PART_CONCURRENCY {
        return Err(de::Error::custom(format!(
            "must be at most {MAX_PART_CONCURRENCY}"
        )));
    }
    Ok(parts)
}

fn de_capabilities<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeSet<Capability>, D::Error> {
    Vec::<String>::deserialize(d)?
        .iter()
        .map(|name| name.parse::<Capability>())
        .collect::<Result<_, _>>()
        .map_err(|_| {
            de::Error::custom(
                "unknown capability (mock, deployment_pin, byok_request, redaction_opt_out, transform_debug, semantic_filter_opt_out)",
            )
        })
}

/// `[providers]`: settings of the provider adapters that belong to the process, not to a
/// deployment.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct ProvidersSection {
    pub(crate) anthropic: AnthropicSection,
    /// Refresh the model lists of the deployments whose spec declares `remote_model_info`.
    pub(crate) model_info_refresh: bool,
    /// Directories of `*.toml` provider specs appended to the built-in ones (design §7.4.6); read
    /// at startup and re-read while running.
    pub(crate) spec_dirs: Vec<PathBuf>,
    /// Provider ids (or aliases) switched off (design 13, "功能开关"): their deployments are left
    /// out of the configuration snapshot, so a call to a group that only they serve is refused
    /// before admission and nothing is billed. Every name must be a provider of this build.
    pub(crate) disabled: BTreeSet<String>,
}

impl Default for ProvidersSection {
    fn default() -> Self {
        ProvidersSection {
            anthropic: AnthropicSection::default(),
            model_info_refresh: true,
            spec_dirs: Vec::new(),
            disabled: BTreeSet::new(),
        }
    }
}

/// `[endpoints]`: endpoint families switched off (design 13, "功能开关"). A request to a disabled
/// family is refused with 503 `capability_disabled` before authentication and admission.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct EndpointsSection {
    /// Families to switch off, from the closed set of `EndpointFamily`; an unknown name refuses the file.
    pub(crate) disabled: BTreeSet<litellm_api_http::capability_switch::EndpointFamily>,
}

/// `[routing]`: switches of the routing features (design 13, "功能开关").
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct RoutingSection {
    /// `false` leaves the router profiles (smart routing) out of the configuration snapshot.
    pub(crate) smart_enabled: bool,
}

impl Default for RoutingSection {
    fn default() -> Self {
        RoutingSection {
            smart_enabled: true,
        }
    }
}

/// `[oauth]`: the endpoints of personal provider connections ([用户裁定 2026-12-04：ruling 28]) and
/// the gateway as OAuth authorization server (design §8.10.12, plan P7 Tasks 25 to 28b). The
/// authorization server is served when `server.public_base_url` is set and `signing_keys` is not
/// empty; without either its routes answer 503.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct OauthSection {
    /// Where a GitHub token is exchanged for a Copilot token; GitHub.com when unset.
    pub(crate) copilot_token_url: Option<Url>,
    /// GHE.com hosts (`<name>.ghe.com`) a GitHub Copilot personal connection may be made on besides
    /// GitHub.com ([用户裁定 2026-12-04：ruling 28]); any other host is refused.
    pub(crate) github_enterprise_hosts: Vec<String>,
    /// Ed25519 keys the gateway signs its tokens with, oldest first: the last signs, all verify.
    pub(crate) signing_keys: Vec<OauthSigningKey>,
    /// `host[:port]` or `*.suffix[:port]` of https origins a downstream client may redirect to.
    pub(crate) trusted_redirect_origins: Vec<String>,
    /// Custom scheme callbacks of native clients, compared byte for byte.
    pub(crate) native_callbacks: Vec<String>,
    /// Applications that may present ID-JAG assertions and token exchange subject tokens.
    pub(crate) idjag_apps: Vec<OauthIdJagApp>,
}

/// One entry of `oauth.signing_keys`: the key id and the reference of the PEM private key.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OauthSigningKey {
    pub(crate) kid: String,
    #[serde(deserialize_with = "de_secret_ref")]
    pub(crate) secret_ref: SecretRef,
}

/// One entry of `oauth.idjag_apps`: a registered client id, and the reference of its secret when
/// it authenticates with one.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OauthIdJagApp {
    pub(crate) client_id: String,
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    pub(crate) secret_ref: Option<SecretRef>,
}

impl OauthSection {
    fn check(&self) -> Result<(), ConfigError> {
        let mut kids = BTreeSet::new();
        for key in &self.signing_keys {
            if key.kid.trim().is_empty() || !kids.insert(key.kid.as_str()) {
                return Err(invalid(
                    "oauth.signing_keys",
                    "key ids must be non-empty and unique",
                ));
            }
        }
        if self
            .trusted_redirect_origins
            .iter()
            .any(|origin| litellm_domain::oauth::redirect::OriginPattern::parse(origin).is_none())
        {
            return Err(invalid(
                "oauth.trusted_redirect_origins",
                "must be `host[:port]` or `*.suffix[:port]`",
            ));
        }
        if self
            .native_callbacks
            .iter()
            .any(|uri| uri.trim().is_empty())
        {
            return Err(invalid(
                "oauth.native_callbacks",
                "must not hold an empty entry",
            ));
        }
        let mut apps = BTreeSet::new();
        if self
            .idjag_apps
            .iter()
            .any(|app| app.client_id.trim().is_empty() || !apps.insert(app.client_id.as_str()))
        {
            return Err(invalid(
                "oauth.idjag_apps",
                "client ids must be non-empty and unique",
            ));
        }
        let copilot_url = match &self.copilot_token_url {
            Some(url) => url.clone(),
            None => Url::parse(litellm_infra_cloud_auth::device_flow::COPILOT_TOKEN_URL)
                .map_err(|_| invalid("oauth.copilot_token_url", "must be a url"))?,
        };
        if litellm_infra_cloud_auth::device_flow::PersonalOrigins::new(
            &self.github_enterprise_hosts,
            copilot_url,
        )
        .is_err()
        {
            return Err(invalid(
                "oauth.github_enterprise_hosts",
                "copilot_token_url must be on api.github.com, each host `<name>.ghe.com`",
            ));
        }
        Ok(())
    }
}

/// `[providers.anthropic]` (plan Task 35): the `anthropic-beta` values the gateway may send. An
/// empty list, the default, sends none.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct AnthropicSection {
    #[serde(deserialize_with = "de_betas")]
    pub(crate) betas: BTreeSet<String>,
}

fn de_betas<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeSet<String>, D::Error> {
    let betas = Vec::<String>::deserialize(d)?;
    if let Some(bad) = betas.iter().find(|beta| {
        beta.is_empty()
            || !beta
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
    }) {
        return Err(de::Error::custom(format!(
            "beta `{bad}` must be lowercase letters, digits, `-` and `_`"
        )));
    }
    Ok(betas.into_iter().collect())
}

/// `[cost_bound]` (E-T10-1): the margin added to a `count_tokens` estimate when a call is bounded.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct CostBoundSection {
    #[serde(deserialize_with = "de_estimate_margin")]
    pub(crate) estimate_margin_permille: u32,
}

impl Default for CostBoundSection {
    fn default() -> Self {
        CostBoundSection {
            estimate_margin_permille: 100,
        }
    }
}

/// `[guardrails]` (plan Task 43): the characters one output token of a response is assumed to carry
/// when a guardrail check of the response is bounded, and how long `guardrail_results` partitions
/// are kept after they end. `guardrail_rollups` is kept for ever.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct GuardrailsSection {
    /// `false` leaves every guardrail instance and mount out of the configuration snapshot (design
    /// 13, "功能开关"): calls run without guardrail evaluation. On by default.
    pub(crate) enabled: bool,
    #[serde(deserialize_with = "de_output_chars_per_token")]
    pub(crate) output_chars_per_token: u64,
    #[serde(deserialize_with = "de_results_retention_days")]
    pub(crate) results_retention_days: u32,
    /// The bound on one vendor call of an instance that sets no `timeout_ms` of its own.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) default_timeout: Duration,
    /// How long the sealed originals behind a retrieve tool a guardrail adds are kept at most.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) retrieval_originals_ttl: Duration,
    /// How many times the model may ask for compressed content within one request.
    pub(crate) retrieval_max_reruns: u32,
    /// How long the guardrail plugin may hold a call to answer those requests, reruns included.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) retrieval_timeout: Duration,
}

impl Default for GuardrailsSection {
    fn default() -> Self {
        GuardrailsSection {
            enabled: true,
            output_chars_per_token: DEFAULT_OUTPUT_CHARS_PER_TOKEN,
            results_retention_days: 90,
            default_timeout: Duration::from_secs(10),
            retrieval_originals_ttl: litellm_app::platform::compression::DEFAULT_ORIGINALS_TTL,
            retrieval_max_reruns: litellm_app::guardrails::retrieval::DEFAULT_MAX_RERUNS,
            retrieval_timeout: Duration::from_secs(10 * 60),
        }
    }
}

/// `[integrations]` (plan Task 70): the delivery workers, the event log retention, the bound on
/// events an unlicensed destination holds back, and the hosts global destinations may name.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct IntegrationsSection {
    pub(crate) delivery_slots: NonZeroU32,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) event_log_retention: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) deferred_retention: Duration,
    #[serde(deserialize_with = "de_byte_size")]
    pub(crate) deferred_capacity: u64,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) request_timeout: Duration,
    pub(crate) allowed_hosts: BTreeMap<String, Vec<String>>,
}

impl Default for IntegrationsSection {
    fn default() -> Self {
        IntegrationsSection {
            delivery_slots: NonZeroU32::new(litellm_app::integrations::DEFAULT_SLOTS)
                .unwrap_or(NonZeroU32::MIN),
            event_log_retention: Duration::from_secs(7 * 86_400),
            deferred_retention: Duration::from_secs(7 * 86_400),
            deferred_capacity: 1 << 30,
            request_timeout: Duration::from_secs(30),
            allowed_hosts: BTreeMap::new(),
        }
    }
}

const MAX_DELIVERY_SLOTS: u32 = 1024;
const MAX_INTEGRATION_RETENTION: Duration = Duration::from_secs(365 * 86_400);
const MAX_INTEGRATION_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_DEFERRED_CAPACITY: u64 = 1 << 40;

impl IntegrationsSection {
    fn check(&self) -> Result<(), ConfigError> {
        if self.delivery_slots.get() > MAX_DELIVERY_SLOTS {
            return Err(invalid(
                "integrations.delivery_slots",
                format!("must be at most {MAX_DELIVERY_SLOTS}"),
            ));
        }
        for (key, value) in [
            ("integrations.event_log_retention", self.event_log_retention),
            ("integrations.deferred_retention", self.deferred_retention),
        ] {
            if value > MAX_INTEGRATION_RETENTION {
                return Err(invalid(key, "must be at most 365 days"));
            }
        }
        if self.request_timeout > MAX_INTEGRATION_REQUEST_TIMEOUT {
            return Err(invalid(
                "integrations.request_timeout",
                "must be at most 10 minutes",
            ));
        }
        if self.deferred_capacity > MAX_DEFERRED_CAPACITY {
            return Err(invalid(
                "integrations.deferred_capacity",
                "must be at most 1TiB",
            ));
        }
        self.kind_hosts().map(|_| ())
    }

    /// `allowed_hosts` by kind: a key that names no kind, or an empty host, is refused.
    pub(crate) fn kind_hosts(&self) -> Result<BTreeMap<IntegrationKind, Vec<String>>, ConfigError> {
        let key = "integrations.allowed_hosts";
        let mut hosts = BTreeMap::new();
        for (name, list) in &self.allowed_hosts {
            let kind = IntegrationKind::resolve(name)
                .ok_or_else(|| invalid(key, "names an integration kind that does not exist"))?;
            if list.is_empty() || list.iter().any(|host| host.trim().is_empty()) {
                return Err(invalid(key, "a kind needs at least one non-empty host"));
            }
            hosts.insert(kind, list.clone());
        }
        Ok(hosts)
    }
}

/// `[alerting]` (plan Task 70): the sidecar queue, and whether a deployment that recovers from a
/// cooldown raises a resolved `cooldown_deployment` alert.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct AlertingSection {
    pub(crate) sidecar_queue: NonZeroUsize,
    pub(crate) notify_recovery: bool,
    pub(crate) spend_capture: SpendCaptureSection,
}

impl Default for AlertingSection {
    fn default() -> Self {
        AlertingSection {
            sidecar_queue: NonZeroUsize::new(litellm_app::alerting::SIDECAR_QUEUE)
                .unwrap_or(NonZeroUsize::MIN),
            notify_recovery: false,
            spend_capture: SpendCaptureSection::default(),
        }
    }
}

const MAX_SIDECAR_QUEUE: usize = 100_000;

impl AlertingSection {
    fn check(&self) -> Result<(), ConfigError> {
        if self.sidecar_queue.get() > MAX_SIDECAR_QUEUE {
            return Err(invalid(
                "alerting.sidecar_queue",
                format!("must be at most {MAX_SIDECAR_QUEUE}"),
            ));
        }
        self.spend_capture.check()
    }
}

/// `[alerting.spend_capture]`: the providers whose own bill the daily capture check compares the
/// gateway's captured spend with. A provider without a section is not checked.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct SpendCaptureSection {
    pub(crate) openai: Option<OpenAiBillSection>,
}

/// `[alerting.spend_capture.openai]`: the organization costs endpoint and its admin key. The
/// admin key is a credential of its own, never an inference key.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OpenAiBillSection {
    pub(crate) admin_key: SecretField,
    #[serde(default = "default_costs_endpoint")]
    endpoint: String,
}

fn default_costs_endpoint() -> String {
    litellm_infra_alerting::openai_costs::COSTS_URL.to_owned()
}

impl OpenAiBillSection {
    const ENDPOINT_KEY: &'static str = "alerting.spend_capture.openai.endpoint";

    /// The costs endpoint, checked to be one the admin key may be sent to.
    pub(crate) fn endpoint(&self) -> Result<Url, ConfigError> {
        let url = Url::parse(&self.endpoint)
            .map_err(|_| invalid(Self::ENDPOINT_KEY, "must be an absolute URL"))?;
        litellm_infra_alerting::openai_costs::check_endpoint(&url)
            .map_err(|error| invalid(Self::ENDPOINT_KEY, error))?;
        Ok(url)
    }
}

impl SpendCaptureSection {
    fn check(&self) -> Result<(), ConfigError> {
        let Some(openai) = &self.openai else {
            return Ok(());
        };
        openai.endpoint()?;
        if let SecretField::Inline(key) = &openai.admin_key
            && key.expose().trim().is_empty()
        {
            return Err(invalid(
                "alerting.spend_capture.openai.admin_key",
                "must not be empty",
            ));
        }
        Ok(())
    }
}

/// A byte count as `"512MiB"`: whole number and one of `KiB`, `MiB`, `GiB`, `TiB`.
fn de_byte_size<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let raw = String::deserialize(d)?;
    let invalid = || de::Error::custom("invalid byte size (a form such as \"1GiB\")");
    let text = raw.trim();
    let (digits, shift) = [("KiB", 10u32), ("MiB", 20), ("GiB", 30), ("TiB", 40)]
        .into_iter()
        .find_map(|(unit, shift)| text.strip_suffix(unit).map(|digits| (digits, shift)))
        .ok_or_else(invalid)?;
    let count: u64 = digits.trim().parse().map_err(|_| invalid())?;
    if count == 0 {
        return Err(de::Error::custom("byte size must not be zero"));
    }
    count
        .checked_shl(shift)
        .filter(|bytes| bytes >> shift == count)
        .ok_or_else(invalid)
}

const MAX_GUARDRAIL_TIMEOUT: Duration = Duration::from_secs(300);

impl GuardrailsSection {
    fn check(&self) -> Result<(), ConfigError> {
        if self.default_timeout > MAX_GUARDRAIL_TIMEOUT {
            return Err(invalid(
                "guardrails.default_timeout",
                "must be at most 5 minutes",
            ));
        }
        if self.retrieval_originals_ttl.is_zero() {
            return Err(invalid(
                "guardrails.retrieval_originals_ttl",
                "must not be zero",
            ));
        }
        if self.retrieval_max_reruns == 0 {
            return Err(invalid(
                "guardrails.retrieval_max_reruns",
                "must be at least 1",
            ));
        }
        if self.retrieval_timeout.is_zero() {
            return Err(invalid("guardrails.retrieval_timeout", "must not be zero"));
        }
        Ok(())
    }

    pub(crate) fn retrieval_settings(
        &self,
    ) -> litellm_app::guardrails::retrieval::RetrievalSettings {
        litellm_app::guardrails::retrieval::RetrievalSettings {
            ttl: self.retrieval_originals_ttl,
            max_reruns: self.retrieval_max_reruns,
            timeout: self.retrieval_timeout,
        }
    }
}

fn de_output_chars_per_token<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    bounded(d, MAX_OUTPUT_CHARS_PER_TOKEN, "output_chars_per_token")
}

fn de_results_retention_days<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    bounded(d, MAX_RETENTION_DAYS, "results_retention_days")
}

/// `[guardrails] output_chars_per_token` when unset (user ruling 2026-12-06, ruling 73): the most
/// characters one output token of a response is assumed to carry when a guardrail check of the
/// response is bounded from the output token cap. A value outside 1 to
/// [`MAX_OUTPUT_CHARS_PER_TOKEN`] is refused at startup, never clamped.
const DEFAULT_OUTPUT_CHARS_PER_TOKEN: u64 = 64;
const MAX_OUTPUT_CHARS_PER_TOKEN: u64 = 4096;

/// `[cache]` (plan Task 26, Tasks 36 and 37): the in-process L1, the bound on a lookup, and the
/// optional semantic layer and object store L2.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct CacheSection {
    pub(crate) l1_capacity_bytes: NonZeroU64,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) lookup_timeout: Duration,
    /// Absent: no semantic layer.
    pub(crate) semantic: Option<CacheSemanticSection>,
    /// Absent: Redis is the L2.
    pub(crate) object: Option<CacheObjectSection>,
    /// Absent: every write goes to the Redis L2 at once.
    pub(crate) redis_batch: Option<CacheRedisBatchSection>,
}

impl Default for CacheSection {
    fn default() -> Self {
        CacheSection {
            l1_capacity_bytes: NonZeroU64::new(268_435_456).unwrap_or(NonZeroU64::MIN),
            lookup_timeout: Duration::from_millis(200),
            semantic: None,
            object: None,
            redis_batch: None,
        }
    }
}

impl CacheSection {
    fn check(&self) -> Result<(), ConfigError> {
        if let Some(batch) = &self.redis_batch {
            batch.check(self.object.is_some())?;
        }
        if let Some(semantic) = &self.semantic {
            semantic.check()?;
        }
        if let Some(object) = &self.object {
            object.check()?;
        }
        Ok(())
    }

    /// The write buffer of the Redis L2, when `[cache.redis_batch]` is set (checked at load).
    pub(crate) fn write_batch(&self) -> Option<litellm_infra_redis::WriteBatch> {
        let batch = self.redis_batch.as_ref()?;
        Some(litellm_infra_redis::WriteBatch {
            flush_size: NonZeroUsize::new(batch.flush_size)?,
            flush_interval: batch.flush_interval,
        })
    }
}

/// The most entries one write of the buffer may carry.
const MAX_REDIS_BATCH_FLUSH_SIZE: usize = 10_000;
/// The longest a buffered write may wait.
const MAX_REDIS_BATCH_FLUSH_INTERVAL: Duration = Duration::from_secs(60);

/// `[cache.redis_batch]` (appendix A.3.4 redis batch, ruling 70; the reference's
/// `redis_batch_writing_buffer` and `redis_flush_size`): the Redis L2 buffers its writes in memory
/// and writes them by pipeline when `flush_size` are held, every `flush_interval`, and at shutdown.
/// Every instance must carry the same section: a flush or a delete fences buffered writes for a
/// lifetime derived from `flush_interval`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CacheRedisBatchSection {
    #[serde(default = "default_redis_batch_flush_size")]
    pub(crate) flush_size: usize,
    #[serde(
        default = "default_redis_batch_flush_interval",
        deserialize_with = "de_duration"
    )]
    pub(crate) flush_interval: Duration,
}

fn default_redis_batch_flush_size() -> usize {
    100
}

fn default_redis_batch_flush_interval() -> Duration {
    Duration::from_secs(1)
}

impl CacheRedisBatchSection {
    /// A value out of range is refused, never clamped.
    fn check(&self, object_l2: bool) -> Result<(), ConfigError> {
        if object_l2 {
            return Err(invalid(
                "cache.redis_batch",
                "is only valid when Redis is the L2 (no [cache.object])",
            ));
        }
        if !(1..=MAX_REDIS_BATCH_FLUSH_SIZE).contains(&self.flush_size) {
            return Err(invalid(
                "cache.redis_batch.flush_size",
                format!("must be from 1 to {MAX_REDIS_BATCH_FLUSH_SIZE}"),
            ));
        }
        if self.flush_interval > MAX_REDIS_BATCH_FLUSH_INTERVAL {
            return Err(invalid(
                "cache.redis_batch.flush_interval",
                "must be at most 60s",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SemanticBackendKind {
    Redis,
    Qdrant,
}

/// `[cache.semantic]` (plan Task 36): which backend holds the vectors and the bounds of the layer.
/// The similarity threshold is per model group (`cache_policy.semantic`), never here.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CacheSemanticSection {
    pub(crate) backend: SemanticBackendKind,
    #[serde(default = "default_semantic_entries")]
    pub(crate) max_entries_per_namespace: NonZeroUsize,
    #[serde(default = "default_semantic_query_bytes")]
    pub(crate) max_query_bytes: NonZeroUsize,
    #[serde(default = "default_semantic_payload_bytes")]
    pub(crate) max_payload_bytes: NonZeroUsize,
    #[serde(default = "default_semantic_candidates")]
    pub(crate) candidates: NonZeroUsize,
    #[serde(
        default = "default_semantic_embed_timeout",
        deserialize_with = "de_duration"
    )]
    pub(crate) embed_timeout: Duration,
    /// Keys per `SCAN` step of a team flush (Redis backend).
    #[serde(default = "default_flush_scan_count")]
    pub(crate) flush_scan_count: NonZeroU32,
    /// `SCAN` steps per script call of a team flush (Redis backend).
    #[serde(default = "default_flush_scan_steps")]
    pub(crate) flush_scan_steps: NonZeroU32,
    /// Required with `backend = "qdrant"`, refused otherwise.
    pub(crate) qdrant: Option<CacheQdrantSection>,
}

fn nz(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap_or(NonZeroUsize::MIN)
}

fn default_semantic_entries() -> NonZeroUsize {
    nz(1000)
}

fn default_semantic_query_bytes() -> NonZeroUsize {
    nz(8192)
}

/// Three entries of this size stay under the 1 MiB answer limit of the destination egress.
fn default_semantic_payload_bytes() -> NonZeroUsize {
    nz(196_608)
}

fn default_semantic_candidates() -> NonZeroUsize {
    nz(3)
}

fn default_semantic_embed_timeout() -> Duration {
    Duration::from_secs(3)
}

fn nz32(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).unwrap_or(NonZeroU32::MIN)
}

fn default_flush_scan_count() -> NonZeroU32 {
    nz32(500)
}

fn default_flush_scan_steps() -> NonZeroU32 {
    nz32(20)
}

/// `[cache.semantic.qdrant]`: the server (an origin, no path), the collection and the API key.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CacheQdrantSection {
    #[serde(deserialize_with = "de_url")]
    pub(crate) url: Url,
    pub(crate) collection: String,
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    pub(crate) api_key: Option<SecretRef>,
}

/// An origin without credentials, path, query or fragment.
fn check_origin(key: &str, url: &Url) -> Result<(), ConfigError> {
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err(invalid(key, "must be an http or https URL with a host"));
    }
    if !url.username().is_empty()
        || url.password().is_some()
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(invalid(
            key,
            "must name a server only: no credentials, path, query or fragment",
        ));
    }
    Ok(())
}

fn is_name(text: &str, min: usize, max: usize, allowed: impl Fn(char) -> bool) -> bool {
    (min..=max).contains(&text.len()) && text.chars().all(allowed)
}

impl CacheSemanticSection {
    fn check(&self) -> Result<(), ConfigError> {
        if self.embed_timeout.is_zero() {
            return Err(invalid("cache.semantic.embed_timeout", "must not be zero"));
        }
        match (self.backend, &self.qdrant) {
            (SemanticBackendKind::Qdrant, Some(qdrant)) => {
                check_origin("cache.semantic.qdrant.url", &qdrant.url)?;
                // A search answers `candidates` payloads in base64 within one egress answer.
                let encoded = self.max_payload_bytes.get().div_ceil(3).saturating_mul(4);
                if encoded.saturating_mul(self.candidates.get())
                    > litellm_infra_integrations_core::RESPONSE_LIMIT
                {
                    return Err(invalid(
                        "cache.semantic.max_payload_bytes",
                        "times candidates (base64 encoded) must fit the 1 MiB answer limit of the destination egress with backend = \"qdrant\"",
                    ));
                }
                let name = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
                if !is_name(&qdrant.collection, 1, 64, name) {
                    return Err(invalid(
                        "cache.semantic.qdrant.collection",
                        "must be 1 to 64 letters, digits, `_` or `-`",
                    ));
                }
                Ok(())
            }
            (SemanticBackendKind::Qdrant, None) => Err(invalid(
                "cache.semantic.qdrant",
                "is required with backend = \"qdrant\"",
            )),
            (SemanticBackendKind::Redis, Some(_)) => Err(invalid(
                "cache.semantic.qdrant",
                "is only valid with backend = \"qdrant\"",
            )),
            (SemanticBackendKind::Redis, None) => Ok(()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ObjectBackendKind {
    S3,
    Gcs,
    AzureBlob,
}

/// `[cache.object]` (plan Task 37): an object store as the L2 in place of Redis. Bucket, host and
/// credentials live here and nowhere else: no request or tenant value reaches them. Credentials
/// are `secret://` references; with none given the host's cloud credential chain is used.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CacheObjectSection {
    pub(crate) backend: ObjectBackendKind,
    /// The storage endpoint: an origin, no path.
    #[serde(deserialize_with = "de_url")]
    pub(crate) endpoint: Url,
    /// The bucket (s3, gcs) or the container (azure_blob).
    pub(crate) bucket: String,
    /// s3 only: the region requests are signed for.
    pub(crate) region: Option<String>,
    /// The largest payload stored; at most the 1 MiB answer limit of the destination egress.
    #[serde(default = "default_object_bytes")]
    pub(crate) max_object_bytes: NonZeroUsize,
    /// Names asked of one listing request of a team flush; the object stores answer at most 1000.
    #[serde(default = "default_flush_page_size")]
    pub(crate) flush_page_size: NonZeroUsize,
    /// Listing pages one team flush walks before it stops with an error to be repeated.
    #[serde(default = "default_flush_max_pages")]
    pub(crate) flush_max_pages: NonZeroUsize,
    /// Deletes in flight at once during a team flush.
    #[serde(default = "default_flush_concurrency")]
    pub(crate) flush_concurrency: NonZeroUsize,
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    pub(crate) access_key_id: Option<SecretRef>,
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    pub(crate) secret_access_key: Option<SecretRef>,
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    pub(crate) session_token: Option<SecretRef>,
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    pub(crate) service_account_json: Option<SecretRef>,
    pub(crate) tenant_id: Option<String>,
    pub(crate) client_id: Option<String>,
    #[serde(default, deserialize_with = "de_opt_secret_ref")]
    pub(crate) client_secret: Option<SecretRef>,
}

fn default_object_bytes() -> NonZeroUsize {
    nz(1_048_576)
}

/// The most names one listing request returns on any of the three object stores.
const MAX_LIST_PAGE: usize = 1000;

fn default_flush_page_size() -> NonZeroUsize {
    nz(MAX_LIST_PAGE)
}

fn default_flush_max_pages() -> NonZeroUsize {
    nz(100)
}

fn default_flush_concurrency() -> NonZeroUsize {
    nz(16)
}

impl CacheObjectSection {
    fn check(&self) -> Result<(), ConfigError> {
        check_origin("cache.object.endpoint", &self.endpoint)?;
        if self.flush_page_size.get() > MAX_LIST_PAGE {
            return Err(invalid(
                "cache.object.flush_page_size",
                format!("must not exceed {MAX_LIST_PAGE}, the most a listing answers"),
            ));
        }
        let name = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '.';
        if !is_name(&self.bucket, 3, 63, name) {
            return Err(invalid(
                "cache.object.bucket",
                "must be 3 to 63 lowercase letters, digits, `-` or `.`",
            ));
        }
        if self.max_object_bytes.get() > litellm_infra_integrations_core::RESPONSE_LIMIT {
            return Err(invalid(
                "cache.object.max_object_bytes",
                "must not exceed the 1 MiB answer limit of the destination egress",
            ));
        }
        let s3_keys = [&self.access_key_id, &self.secret_access_key];
        let azure_fields = [
            self.tenant_id.is_some(),
            self.client_id.is_some(),
            self.client_secret.is_some(),
        ];
        let foreign = |present: bool, key: &str, backend: &str| {
            if present {
                Err(invalid(
                    key,
                    format!("is not valid with backend = \"{backend}\""),
                ))
            } else {
                Ok(())
            }
        };
        match self.backend {
            ObjectBackendKind::S3 => {
                match self.region.as_deref() {
                    Some(region) if litellm_infra_cloud_auth::aws::is_valid_region(region) => {}
                    _ => {
                        return Err(invalid(
                            "cache.object.region",
                            "is required with backend = \"s3\" and must be a region name",
                        ));
                    }
                }
                if s3_keys.iter().any(|key| key.is_some())
                    != s3_keys.iter().all(|key| key.is_some())
                {
                    return Err(invalid(
                        "cache.object.access_key_id",
                        "and secret_access_key are given together or not at all",
                    ));
                }
                if self.session_token.is_some() && self.access_key_id.is_none() {
                    return Err(invalid(
                        "cache.object.session_token",
                        "needs access_key_id and secret_access_key",
                    ));
                }
                foreign(
                    self.service_account_json.is_some(),
                    "cache.object.service_account_json",
                    "s3",
                )?;
                foreign(
                    azure_fields.iter().any(|set| *set),
                    "cache.object.tenant_id",
                    "s3",
                )
            }
            ObjectBackendKind::Gcs => {
                foreign(self.region.is_some(), "cache.object.region", "gcs")?;
                foreign(
                    self.access_key_id.is_some()
                        || self.secret_access_key.is_some()
                        || self.session_token.is_some(),
                    "cache.object.access_key_id",
                    "gcs",
                )?;
                foreign(
                    azure_fields.iter().any(|set| *set),
                    "cache.object.tenant_id",
                    "gcs",
                )
            }
            ObjectBackendKind::AzureBlob => {
                foreign(self.region.is_some(), "cache.object.region", "azure_blob")?;
                foreign(
                    self.access_key_id.is_some()
                        || self.secret_access_key.is_some()
                        || self.session_token.is_some()
                        || self.service_account_json.is_some(),
                    "cache.object.access_key_id",
                    "azure_blob",
                )?;
                if azure_fields.iter().any(|set| *set) != azure_fields.iter().all(|set| *set) {
                    return Err(invalid(
                        "cache.object.tenant_id",
                        "tenant_id, client_id and client_secret are given together or not at all",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// `[retention]` (plan P9 Task 4, design §8.26.4): the retention an organization or team that sets
/// none gets, in days. `0` keeps nothing.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct PlatformRetentionSection {
    pub(crate) request_log_days: u32,
    pub(crate) body_days: u32,
    /// The most days a request body may be kept, whatever an organization or team asks for
    /// (design §8.26.4: platform ceiling, default 30).
    pub(crate) body_retention_cap_days: u32,
    /// Days the autorouter baseline observations are kept (design §8.16, §8.24.7).
    pub(crate) autorouter_baseline_days: u32,
    /// Days the folded-event markers of the smart router rollups are kept; at least the event log
    /// retention, or a replayed event would be folded twice.
    pub(crate) smart_rollup_event_days: u32,
    /// Days the product telemetry reports are kept (design §8.23.12, ruling 130).
    pub(crate) telemetry_report_days: u32,
}

impl Default for PlatformRetentionSection {
    fn default() -> Self {
        PlatformRetentionSection {
            request_log_days: 30,
            body_days: 7,
            body_retention_cap_days: 30,
            autorouter_baseline_days: 30,
            smart_rollup_event_days: 30,
            telemetry_report_days: 30,
        }
    }
}

/// `[prompts]` (plan P9 Task 54, design §8.23.1): the bounds of one template render.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct PromptsSection {
    pub(crate) max_instructions: u64,
    pub(crate) max_output_bytes: usize,
    /// How often the leader reads the tracked refs of the prompts whose text lives in an
    /// external source (design §8.23.1: default 5 minutes).
    #[serde(deserialize_with = "de_duration")]
    pub(crate) sync_interval: Duration,
}

impl Default for PromptsSection {
    fn default() -> Self {
        let limits = EngineLimits::default();
        PromptsSection {
            max_instructions: limits.max_instructions,
            max_output_bytes: limits.max_output_bytes,
            sync_interval: Duration::from_secs(300),
        }
    }
}

impl PromptsSection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "prompts.max_instructions",
            self.max_instructions,
            MIN_PROMPT_INSTRUCTIONS,
            MAX_PROMPT_INSTRUCTIONS,
        )?;
        within(
            "prompts.max_output_bytes",
            self.max_output_bytes,
            MIN_PROMPT_OUTPUT_BYTES,
            MAX_PROMPT_OUTPUT_BYTES,
        )?;
        within(
            "prompts.sync_interval",
            self.sync_interval.as_secs(),
            MIN_PROMPT_SYNC_SECONDS,
            MAX_PROMPT_SYNC_SECONDS,
        )
    }

    pub(crate) fn engine_limits(&self) -> EngineLimits {
        EngineLimits {
            max_instructions: self.max_instructions,
            max_output_bytes: self.max_output_bytes,
        }
    }
}

const MIN_PROMPT_INSTRUCTIONS: u64 = 1_000;
const MAX_PROMPT_INSTRUCTIONS: u64 = 10_000_000;
const MIN_PROMPT_OUTPUT_BYTES: usize = 1024;
const MAX_PROMPT_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
const MIN_PROMPT_SYNC_SECONDS: u64 = 30;
const MAX_PROMPT_SYNC_SECONDS: u64 = 86_400;

/// `[smart_routing]` (plan P9 Task 54, design §8.24): the bounds of the router request paths and
/// the lifetime of the session state a router keeps.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct SmartRoutingSection {
    /// How long the semantic router waits for the one embedding of the question; later it routes
    /// to the default target (design §8.24.2).
    #[serde(deserialize_with = "de_duration")]
    pub(crate) semantic_query_timeout: Duration,
    /// How long a profile whose vectors are not computed yet is left alone before the store is
    /// asked again.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) embeddings_pending_recheck: Duration,
    /// How long the adaptive router keeps the cells it read for a profile before it reads them
    /// again; the instances flush their updates every 10 seconds, so more often reads nothing new.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) adaptive_cells_refresh: Duration,
    /// How long the session state of the adaptive and complexity routers is kept after its last
    /// use (design §8.24.3, §8.24.4: 24 hours).
    #[serde(deserialize_with = "de_duration")]
    pub(crate) session_state_ttl: Duration,
    /// How long one routing test (`router-profiles/test-routing`) lets the router take, its
    /// classifier and embedding calls included.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) test_routing_timeout: Duration,
    /// How many shadow evaluation replays one instance runs at once; the rest are shed (design
    /// §8.24.7: 16).
    pub(crate) shadow_eval_concurrency: u32,
    /// How long one call of a shadow evaluation replay (an arm or the judge) may take.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) shadow_eval_call_timeout: Duration,
}

impl Default for SmartRoutingSection {
    fn default() -> Self {
        SmartRoutingSection {
            semantic_query_timeout: Duration::from_secs(3),
            embeddings_pending_recheck: Duration::from_secs(15),
            adaptive_cells_refresh: Duration::from_secs(10),
            session_state_ttl: Duration::from_secs(24 * 3600),
            test_routing_timeout: Duration::from_secs(30),
            shadow_eval_concurrency: 16,
            shadow_eval_call_timeout: Duration::from_secs(60),
        }
    }
}

impl SmartRoutingSection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "smart_routing.semantic_query_timeout",
            self.semantic_query_timeout.as_secs(),
            1,
            60,
        )?;
        within(
            "smart_routing.embeddings_pending_recheck",
            self.embeddings_pending_recheck.as_secs(),
            1,
            3600,
        )?;
        within(
            "smart_routing.adaptive_cells_refresh",
            self.adaptive_cells_refresh.as_secs(),
            1,
            3600,
        )?;
        within(
            "smart_routing.session_state_ttl",
            self.session_state_ttl.as_secs(),
            60,
            30 * 86_400,
        )?;
        within(
            "smart_routing.test_routing_timeout",
            self.test_routing_timeout.as_secs(),
            1,
            120,
        )?;
        within(
            "smart_routing.shadow_eval_concurrency",
            u64::from(self.shadow_eval_concurrency),
            1,
            256,
        )?;
        within(
            "smart_routing.shadow_eval_call_timeout",
            self.shadow_eval_call_timeout.as_secs(),
            1,
            600,
        )
    }
}

/// `[search]` (design §8.23.9): how a search call is repeated after a failure that cost nothing, and
/// the most fallbacks one search tool may list (user ruling 2026-12-04). Retry counts are per error
/// class (`rate_limited`, `timeout`, `server`, `overloaded`, `connection`; a class left out is not
/// retried, `auth` is never retried by a search), the backoff doubles from `base_ms` up to
/// `max_ms`, and the defaults are the router's own. A tool write that lists more fallbacks than
/// `max_fallbacks` is refused, never shortened.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct SearchSection {
    retry: RouterRetryPolicy,
    max_fallbacks: usize,
}

impl Default for SearchSection {
    fn default() -> Self {
        SearchSection {
            retry: RouterRetryPolicy::default(),
            max_fallbacks: DEFAULT_MAX_FALLBACKS,
        }
    }
}

impl SearchSection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "search.retry.base_ms",
            self.retry.base_ms,
            MIN_SEARCH_RETRY_MS,
            MAX_SEARCH_RETRY_MS,
        )?;
        within(
            "search.retry.max_ms",
            self.retry.max_ms,
            self.retry.base_ms.max(MIN_SEARCH_RETRY_MS),
            MAX_SEARCH_RETRY_MS,
        )?;
        self.retry.per_class.iter().try_for_each(|(class, count)| {
            within(
                &format!("search.retry.per_class.{}", class.name()),
                *count,
                0,
                MAX_SEARCH_RETRIES,
            )
        })?;
        within(
            "search.max_fallbacks",
            self.max_fallbacks,
            0,
            MAX_FALLBACKS_LIMIT,
        )
    }

    pub(crate) fn retry(&self) -> RouterRetryPolicy {
        self.retry.clone()
    }

    pub(crate) fn max_fallbacks(&self) -> usize {
        self.max_fallbacks
    }
}

const MIN_SEARCH_RETRY_MS: u64 = 1;
const MAX_SEARCH_RETRY_MS: u64 = 60_000;
const MAX_SEARCH_RETRIES: u32 = 10;

/// `[a2a]` (plan P9 Task 54, design §8.23.7): the bounds of the agent-to-agent routes. The routes
/// need `server.public_base_url`, which the agent cards name; without it they are not mounted.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct A2aSection {
    #[serde(deserialize_with = "de_duration")]
    forward_timeout: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) sse_keepalive: Duration,
    response_max_bytes: usize,
    /// How long the budget account of an agent session may go untouched before it is closed.
    #[serde(deserialize_with = "de_duration")]
    session_ttl: Duration,
}

impl Default for A2aSection {
    fn default() -> Self {
        A2aSection {
            forward_timeout: AgentCallConfig::default().forward_timeout,
            sse_keepalive: Duration::from_secs(15),
            response_max_bytes: A2aLimits::default().response_bytes,
            session_ttl: Duration::from_secs(DEFAULT_A2A_SESSION_TTL_SECONDS),
        }
    }
}

impl A2aSection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "a2a.forward_timeout",
            self.forward_timeout.as_secs(),
            MIN_A2A_SECONDS,
            MAX_A2A_FORWARD_SECONDS,
        )?;
        within(
            "a2a.sse_keepalive",
            self.sse_keepalive.as_secs(),
            MIN_A2A_SECONDS,
            MAX_A2A_KEEPALIVE_SECONDS,
        )?;
        within(
            "a2a.response_max_bytes",
            self.response_max_bytes,
            MIN_A2A_RESPONSE_BYTES,
            MAX_A2A_RESPONSE_BYTES,
        )?;
        within(
            "a2a.session_ttl",
            self.session_ttl.as_secs(),
            MIN_A2A_SESSION_TTL_SECONDS,
            MAX_A2A_SESSION_TTL_SECONDS,
        )
    }

    pub(crate) fn session_ttl(&self) -> Duration {
        self.session_ttl
    }

    pub(crate) fn call_config(&self) -> AgentCallConfig {
        AgentCallConfig {
            forward_timeout: self.forward_timeout,
            ..AgentCallConfig::default()
        }
    }

    pub(crate) fn limits(&self) -> A2aLimits {
        A2aLimits {
            response_bytes: self.response_max_bytes,
            ..A2aLimits::default()
        }
    }
}

const MIN_A2A_SECONDS: u64 = 1;
const MAX_A2A_FORWARD_SECONDS: u64 = 3600;
const MAX_A2A_KEEPALIVE_SECONDS: u64 = 300;
const MIN_A2A_RESPONSE_BYTES: usize = 1024 * 1024;
const MAX_A2A_RESPONSE_BYTES: usize = 256 * 1024 * 1024;
/// The legacy per-session budget counter expired after one hour.
const DEFAULT_A2A_SESSION_TTL_SECONDS: u64 = 3600;
const MIN_A2A_SESSION_TTL_SECONDS: u64 = 60;
const MAX_A2A_SESSION_TTL_SECONDS: u64 = 30 * 86_400;

/// `[harness]` (plan P9 Task 25, design §8.23.6): how the gateway reaches the sandbox runner. Without
/// `runner_url` there is no runner, so the harness API is not mounted and no session is reaped.
/// The CLIs a session runs call back into `server.public_base_url`, so it is required with a runner.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct HarnessSection {
    #[serde(deserialize_with = "de_opt_http_url")]
    runner_url: Option<Url>,
    #[serde(deserialize_with = "de_empty_path")]
    runner_ca_file: Option<PathBuf>,
    #[serde(deserialize_with = "de_empty_path")]
    client_cert_file: Option<PathBuf>,
    client_key: Option<SecretField>,
    signing_key: Option<SecretField>,
    signing_key_id: Option<String>,
    #[serde(deserialize_with = "de_empty_path")]
    envelope_public_key_file: Option<PathBuf>,
    #[serde(deserialize_with = "de_duration")]
    request_timeout: Duration,
    #[serde(deserialize_with = "de_opt_duration")]
    heartbeat_timeout: Option<Duration>,
    #[serde(deserialize_with = "de_opt_duration")]
    session_ttl: Option<Duration>,
}

impl Default for HarnessSection {
    fn default() -> Self {
        HarnessSection {
            runner_url: None,
            runner_ca_file: None,
            client_cert_file: None,
            client_key: None,
            signing_key: None,
            signing_key_id: None,
            envelope_public_key_file: None,
            request_timeout: Duration::from_secs(30),
            heartbeat_timeout: None,
            session_ttl: None,
        }
    }
}

/// The files and secrets that make up the mTLS identity, the request token key and the envelope
/// key of the runner client, with the runner's address.
pub(crate) struct RunnerSettings<'a> {
    pub(crate) url: &'a Url,
    pub(crate) ca_file: &'a Path,
    pub(crate) cert_file: &'a Path,
    pub(crate) client_key: &'a SecretField,
    pub(crate) signing_key: &'a SecretField,
    pub(crate) signing_key_id: Option<&'a str>,
    pub(crate) envelope_public_key_file: &'a Path,
    pub(crate) request_timeout: Duration,
}

impl HarnessSection {
    fn check(&self, public_base_url: Option<&Url>) -> Result<(), ConfigError> {
        let Some(url) = &self.runner_url else {
            return Ok(());
        };
        if url.scheme() != "https" {
            return Err(invalid(
                "harness.runner_url",
                "the runner is reached over mTLS, so the scheme must be https",
            ));
        }
        if public_base_url.is_none() {
            return Err(invalid(
                "harness.runner_url",
                "needs server.public_base_url, the address the session CLIs call back",
            ));
        }
        let required = [
            ("harness.runner_ca_file", self.runner_ca_file.is_some()),
            ("harness.client_cert_file", self.client_cert_file.is_some()),
            ("harness.client_key", self.client_key.is_some()),
            ("harness.signing_key", self.signing_key.is_some()),
            (
                "harness.envelope_public_key_file",
                self.envelope_public_key_file.is_some(),
            ),
        ];
        if let Some((key, _)) = required.into_iter().find(|(_, set)| !set) {
            return Err(invalid(key, "is required with harness.runner_url"));
        }
        within(
            "harness.request_timeout",
            self.request_timeout.as_secs(),
            MIN_HARNESS_SECONDS,
            MAX_HARNESS_REQUEST_SECONDS,
        )?;
        if let Some(timeout) = self.heartbeat_timeout {
            within(
                "harness.heartbeat_timeout",
                timeout.as_secs(),
                MIN_HARNESS_SECONDS,
                MAX_HARNESS_REQUEST_SECONDS,
            )?;
        }
        if let Some(ttl) = self.session_ttl {
            within(
                "harness.session_ttl",
                ttl.as_secs(),
                MIN_HARNESS_TTL_SECONDS,
                MAX_HARNESS_TTL_SECONDS,
            )?;
        }
        Ok(())
    }

    /// The runner connection settings; `None` without `harness.runner_url`.
    pub(crate) fn runner(&self) -> Option<RunnerSettings<'_>> {
        Some(RunnerSettings {
            url: self.runner_url.as_ref()?,
            ca_file: self.runner_ca_file.as_deref()?,
            cert_file: self.client_cert_file.as_deref()?,
            client_key: self.client_key.as_ref()?,
            signing_key: self.signing_key.as_ref()?,
            signing_key_id: self.signing_key_id.as_deref(),
            envelope_public_key_file: self.envelope_public_key_file.as_deref()?,
            request_timeout: self.request_timeout,
        })
    }

    pub(crate) fn heartbeat_timeout(&self) -> Option<Duration> {
        self.heartbeat_timeout
    }

    pub(crate) fn session_ttl(&self) -> Option<Duration> {
        self.session_ttl
    }
}

const MIN_HARNESS_SECONDS: u64 = 5;
const MAX_HARNESS_REQUEST_SECONDS: u64 = 3600;
const MIN_HARNESS_TTL_SECONDS: u64 = 60;
const MAX_HARNESS_TTL_SECONDS: u64 = 7 * 24 * 3600;

/// `[sandbox_client]` (plan P7 Task 36, design §8.10.13): how the gateway reaches the sandbox
/// runner for stdio MCP servers. Without `runner_url` stdio servers cannot start: their
/// `transport_available` is false and a call answers 503 `stdio_runner_unavailable`; the gateway
/// never runs a process itself. The connection is mTLS plus a signed request token, like the
/// harness runner's.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct SandboxClientSection {
    #[serde(deserialize_with = "de_opt_http_url")]
    runner_url: Option<Url>,
    #[serde(deserialize_with = "de_empty_path")]
    runner_ca_file: Option<PathBuf>,
    #[serde(deserialize_with = "de_empty_path")]
    client_cert_file: Option<PathBuf>,
    client_key: Option<SecretField>,
    signing_key: Option<SecretField>,
    signing_key_id: Option<String>,
    #[serde(deserialize_with = "de_empty_path")]
    envelope_public_key_file: Option<PathBuf>,
    #[serde(deserialize_with = "de_duration")]
    request_timeout: Duration,
    /// How many stdio instance connections the gateway keeps, and how long an unused one lives.
    max_pooled: u64,
    #[serde(deserialize_with = "de_duration")]
    idle_ttl: Duration,
    /// What a stdio spec may name: the commands it may run (none by default, so no spec is
    /// accepted) and the ceilings of the resources it may ask for.
    allowed_commands: Vec<String>,
    max_cpu_millis: u32,
    max_memory_mib: u32,
    max_pids: u32,
    max_tmp_disk_mib: u32,
    #[serde(deserialize_with = "de_duration")]
    max_lifetime: Duration,
    #[serde(deserialize_with = "de_duration")]
    max_idle_ttl: Duration,
}

impl Default for SandboxClientSection {
    fn default() -> Self {
        SandboxClientSection {
            runner_url: None,
            runner_ca_file: None,
            client_cert_file: None,
            client_key: None,
            signing_key: None,
            signing_key_id: None,
            envelope_public_key_file: None,
            request_timeout: Duration::from_secs(30),
            max_pooled: 256,
            idle_ttl: Duration::from_secs(300),
            allowed_commands: Vec::new(),
            max_cpu_millis: 2000,
            max_memory_mib: 1024,
            max_pids: 256,
            max_tmp_disk_mib: 512,
            max_lifetime: Duration::from_secs(24 * 3600),
            max_idle_ttl: Duration::from_secs(3600),
        }
    }
}

const MAX_SANDBOX_POOLED: u64 = 100_000;

impl SandboxClientSection {
    fn check(&self) -> Result<(), ConfigError> {
        let Some(url) = &self.runner_url else {
            return Ok(());
        };
        if url.scheme() != "https" {
            return Err(invalid(
                "sandbox_client.runner_url",
                "the runner is reached over mTLS, so the scheme must be https",
            ));
        }
        let required = [
            (
                "sandbox_client.runner_ca_file",
                self.runner_ca_file.is_some(),
            ),
            (
                "sandbox_client.client_cert_file",
                self.client_cert_file.is_some(),
            ),
            ("sandbox_client.client_key", self.client_key.is_some()),
            ("sandbox_client.signing_key", self.signing_key.is_some()),
            (
                "sandbox_client.envelope_public_key_file",
                self.envelope_public_key_file.is_some(),
            ),
        ];
        if let Some((key, _)) = required.into_iter().find(|(_, set)| !set) {
            return Err(invalid(key, "is required with sandbox_client.runner_url"));
        }
        within(
            "sandbox_client.request_timeout",
            self.request_timeout.as_secs(),
            MIN_HARNESS_SECONDS,
            MAX_HARNESS_REQUEST_SECONDS,
        )?;
        within(
            "sandbox_client.max_pooled",
            self.max_pooled,
            1,
            MAX_SANDBOX_POOLED,
        )?;
        within(
            "sandbox_client.idle_ttl",
            self.idle_ttl.as_secs(),
            MIN_HARNESS_SECONDS,
            MAX_HARNESS_TTL_SECONDS,
        )?;
        if self
            .allowed_commands
            .iter()
            .any(|command| command.trim().is_empty())
        {
            return Err(invalid(
                "sandbox_client.allowed_commands",
                "must not hold an empty entry",
            ));
        }
        Ok(())
    }

    /// The runner connection settings; `None` without `sandbox_client.runner_url`.
    pub(crate) fn runner(&self) -> Option<RunnerSettings<'_>> {
        Some(RunnerSettings {
            url: self.runner_url.as_ref()?,
            ca_file: self.runner_ca_file.as_deref()?,
            cert_file: self.client_cert_file.as_deref()?,
            client_key: self.client_key.as_ref()?,
            signing_key: self.signing_key.as_ref()?,
            signing_key_id: self.signing_key_id.as_deref(),
            envelope_public_key_file: self.envelope_public_key_file.as_deref()?,
            request_timeout: self.request_timeout,
        })
    }

    pub(crate) fn max_pooled(&self) -> u64 {
        self.max_pooled
    }

    /// The commands and resource ceilings a stdio spec is checked against when it is created.
    pub(crate) fn spec_limits(&self) -> litellm_app::mcp::stdio_specs::StdioSpecLimits {
        litellm_app::mcp::stdio_specs::StdioSpecLimits {
            allowed_commands: self.allowed_commands.clone(),
            max_resources: litellm_domain::mcp::stdio::Resources {
                cpu_millis: self.max_cpu_millis,
                memory_mib: self.max_memory_mib,
                pids: self.max_pids,
                tmp_disk_mib: self.max_tmp_disk_mib,
                max_lifetime: self.max_lifetime,
                idle_ttl: self.max_idle_ttl,
            },
        }
    }

    pub(crate) fn idle_ttl(&self) -> Duration {
        self.idle_ttl
    }

    pub(crate) fn request_timeout(&self) -> Duration {
        self.request_timeout
    }
}

/// `[rag]` (plan P9 Task 54, design §8.23.8): how PDF text is extracted for a RAG ingest.
/// `pdf_worker_path` names the `litellm-pdf-worker` program; with it a parse runs in a child that
/// is killed when the time is up, without it the parse runs in a thread of the gateway that
/// cannot be interrupted, so only the concurrency limits bound a hostile document.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct RagSection {
    pub(crate) pdf_buffer_limit: u64,
    pub(crate) pdf_max_concurrent: usize,
    pub(crate) pdf_max_concurrent_per_org: usize,
    #[serde(deserialize_with = "de_empty_path")]
    pub(crate) pdf_worker_path: Option<PathBuf>,
    pub(crate) pdf_worker_memory_mib: u64,
    pub(crate) pdf_worker_cpu_seconds: u64,
    /// The worker refuses to parse when the kernel cannot apply its landlock sandbox; `false`
    /// lets it run without one (design §8.23.8).
    pub(crate) pdf_worker_require_sandbox: bool,
    pub(crate) query_default_top_k: u32,
    pub(crate) query_max_top_k: u32,
    pub(crate) query_default_top_n: u32,
    pub(crate) query_context_max_bytes: usize,
    pub(crate) query_context_max_chunks: usize,
    pub(crate) query_rerank_max_bytes: usize,
    pub(crate) query_rerank_timeout_seconds: u64,
    pub(crate) pdf_max_pages: usize,
    pub(crate) pdf_max_chars: usize,
    pub(crate) pdf_timeout_seconds: u64,
    pub(crate) ocr_timeout_seconds: u64,
}

impl Default for RagSection {
    fn default() -> Self {
        RagSection {
            pdf_buffer_limit: DEFAULT_PDF_BUFFER_BYTES,
            pdf_max_concurrent: DEFAULT_PDF_EXTRACTIONS,
            pdf_max_concurrent_per_org: 1,
            pdf_worker_path: None,
            pdf_worker_memory_mib: 1024,
            pdf_worker_cpu_seconds: 30,
            pdf_worker_require_sandbox: true,
            query_default_top_k: 10,
            query_max_top_k: 100,
            query_default_top_n: 5,
            query_context_max_bytes: 32 * 1024,
            query_context_max_chunks: 20,
            query_rerank_max_bytes: 256 * 1024,
            query_rerank_timeout_seconds: 30,
            pdf_max_pages: 5000,
            pdf_max_chars: 50_000_000,
            pdf_timeout_seconds: 60,
            ocr_timeout_seconds: 300,
        }
    }
}

impl RagSection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "rag.pdf_buffer_limit",
            self.pdf_buffer_limit,
            MIN_PDF_BUFFER_BYTES,
            MAX_PDF_BUFFER_BYTES,
        )?;
        within(
            "rag.pdf_max_concurrent",
            self.pdf_max_concurrent,
            1,
            MAX_PDF_CONCURRENT,
        )?;
        within(
            "rag.pdf_max_concurrent_per_org",
            self.pdf_max_concurrent_per_org,
            1,
            self.pdf_max_concurrent,
        )?;
        within(
            "rag.pdf_worker_memory_mib",
            self.pdf_worker_memory_mib,
            MIN_PDF_WORKER_MEMORY_MIB,
            MAX_PDF_WORKER_MEMORY_MIB,
        )?;
        within(
            "rag.pdf_worker_cpu_seconds",
            self.pdf_worker_cpu_seconds,
            1,
            MAX_PDF_WORKER_CPU_SECONDS,
        )?;
        within(
            "rag.query_max_top_k",
            self.query_max_top_k,
            1,
            MAX_RAG_TOP_K,
        )?;
        within(
            "rag.query_default_top_k",
            self.query_default_top_k,
            1,
            self.query_max_top_k,
        )?;
        within(
            "rag.query_default_top_n",
            self.query_default_top_n,
            1,
            self.query_max_top_k,
        )?;
        within(
            "rag.query_context_max_bytes",
            self.query_context_max_bytes,
            1024,
            MAX_RAG_CONTEXT_BYTES,
        )?;
        within(
            "rag.query_context_max_chunks",
            self.query_context_max_chunks,
            1,
            MAX_RAG_CHUNKS,
        )?;
        within(
            "rag.query_rerank_max_bytes",
            self.query_rerank_max_bytes,
            1024,
            MAX_RAG_CONTEXT_BYTES,
        )?;
        within(
            "rag.query_rerank_timeout_seconds",
            self.query_rerank_timeout_seconds,
            1,
            MAX_RAG_RERANK_TIMEOUT_SECONDS,
        )?;
        within(
            "rag.pdf_max_pages",
            self.pdf_max_pages,
            1,
            MAX_RAG_PDF_PAGES,
        )?;
        within(
            "rag.pdf_max_chars",
            self.pdf_max_chars,
            1,
            MAX_RAG_PDF_CHARS,
        )?;
        within(
            "rag.pdf_timeout_seconds",
            self.pdf_timeout_seconds,
            1,
            MAX_RAG_RERANK_TIMEOUT_SECONDS,
        )?;
        within(
            "rag.ocr_timeout_seconds",
            self.ocr_timeout_seconds,
            1,
            MAX_RAG_RERANK_TIMEOUT_SECONDS,
        )?;
        match &self.pdf_worker_path {
            Some(path) if !path.is_file() => Err(invalid(
                "rag.pdf_worker_path",
                "is not a file; build `litellm-pdf-worker` and name it, or leave the key empty",
            )),
            _ => Ok(()),
        }
    }

    /// The bounds of a RAG query as the pipeline checks them.
    pub(crate) fn query_limits(&self) -> litellm_app::inference::rag::RagQueryLimits {
        litellm_app::inference::rag::RagQueryLimits {
            default_top_k: self.query_default_top_k,
            max_top_k: self.query_max_top_k,
            default_top_n: self.query_default_top_n,
            context_max_bytes: self.query_context_max_bytes,
            context_max_chunks: self.query_context_max_chunks,
            rerank_max_bytes: self.query_rerank_max_bytes,
            rerank_timeout: Duration::from_secs(self.query_rerank_timeout_seconds),
        }
    }

    /// The bounds of an ingest as the service checks them.
    pub(crate) fn ingest_limits(&self) -> litellm_app::inference::rag::IngestLimits {
        litellm_app::inference::rag::IngestLimits::new(
            self.pdf_buffer_limit,
            (self.pdf_max_pages, self.pdf_max_chars),
            (
                Duration::from_secs(self.pdf_timeout_seconds),
                Duration::from_secs(self.ocr_timeout_seconds),
            ),
        )
    }

    pub(crate) fn isolation(&self) -> &'static str {
        match self.pdf_worker_path {
            Some(_) => "worker_process",
            None => "in_process",
        }
    }

    /// What the worker does when the kernel cannot apply its sandbox.
    pub(crate) fn pdf_worker_sandbox(&self) -> litellm_infra_documents::SandboxMode {
        if self.pdf_worker_require_sandbox {
            litellm_infra_documents::SandboxMode::Required
        } else {
            litellm_infra_documents::SandboxMode::BestEffort
        }
    }
}

const MIN_PDF_BUFFER_BYTES: u64 = 1024 * 1024;
const MAX_PDF_BUFFER_BYTES: u64 = 512 * 1024 * 1024;
const MAX_PDF_CONCURRENT: usize = 64;
const MIN_PDF_WORKER_MEMORY_MIB: u64 = 64;
const MAX_PDF_WORKER_MEMORY_MIB: u64 = 16 * 1024;
const MAX_PDF_WORKER_CPU_SECONDS: u64 = 600;
const MAX_RAG_TOP_K: u32 = 1000;
const MAX_RAG_CHUNKS: usize = 1000;
const MAX_RAG_PDF_PAGES: usize = 100_000;
const MAX_RAG_PDF_CHARS: usize = 1_000_000_000;
const MAX_RAG_CONTEXT_BYTES: usize = 4 * 1024 * 1024;
const MAX_RAG_RERANK_TIMEOUT_SECONDS: u64 = 300;

fn within<T: PartialOrd + fmt::Display + Copy>(
    key: &str,
    value: T,
    min: T,
    max: T,
) -> Result<(), ConfigError> {
    if value < min || value > max {
        return Err(invalid(
            key,
            format_args!("must be between {min} and {max}"),
        ));
    }
    Ok(())
}

/// `[compression]` (design §8.23.10): the `compression_interception` plugin. It compresses an
/// over-long `/v1/messages` conversation by relevance and keeps the dropped messages sealed in
/// Redis for the model to read back.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct CompressionSection {
    pub(crate) enabled: bool,
    /// Input tokens above which a `/v1/messages` request is compressed.
    pub(crate) trigger_tokens: u64,
    /// Tokens to keep; seven tenths of the trigger when unset.
    pub(crate) target_tokens: Option<u64>,
    /// How long the sealed originals are kept at most.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) originals_ttl: Duration,
    /// How many times the model may ask for dropped content within one request.
    pub(crate) max_reruns: u32,
    /// The model group that embeds messages for relevance next to BM25; unset scores by BM25 only.
    pub(crate) embedding_model: Option<String>,
    /// How long one embedding call may take.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) embed_timeout: Duration,
    /// How long the plugin may hold a call, reruns included.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) timeout: Duration,
}

impl Default for CompressionSection {
    fn default() -> Self {
        CompressionSection {
            enabled: false,
            trigger_tokens: litellm_app::platform::compression::DEFAULT_TRIGGER_TOKENS,
            target_tokens: None,
            originals_ttl: litellm_app::platform::compression::DEFAULT_ORIGINALS_TTL,
            max_reruns: litellm_app::platform::compression::DEFAULT_MAX_RERUNS,
            embedding_model: None,
            embed_timeout: Duration::from_secs(10),
            timeout: Duration::from_secs(10 * 60),
        }
    }
}

impl CompressionSection {
    pub(crate) fn settings(
        &self,
    ) -> Result<litellm_app::platform::compression::CompressionConfig, ConfigError> {
        litellm_app::platform::compression::CompressionConfig::new(
            self.trigger_tokens,
            self.target_tokens,
            self.originals_ttl,
            self.max_reruns,
        )
        .map_err(|error| invalid("compression", error))
    }

    fn check(&self) -> Result<(), ConfigError> {
        self.settings()?;
        if self.embedding_model.as_deref().is_some_and(str::is_empty) {
            return Err(invalid(
                "compression.embedding_model",
                "must not be empty when set",
            ));
        }
        Ok(())
    }
}

const MAX_CODE_EXEC_ROUNDS: u32 = 100;
const CODE_EXEC_ROUND_MARGIN: Duration = Duration::from_secs(120);

/// `[code_exec]` (design §8.23.4, §8.23.6): code the model writes runs in the sandbox runner of
/// `[sandbox_client]`, never in the gateway. `skills` turns on the `litellm_skills` plugin and
/// `code_interpreter` the interception of the Responses `code_interpreter` tool; each needs the
/// runner connection and the sandbox profile that carries the price of a second of execution.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct CodeExecSection {
    pub(crate) skills: bool,
    pub(crate) code_interpreter: bool,
    /// The runner's code execution backend (`local`, `e2b` or `opensandbox`).
    pub(crate) backend: String,
    /// The sandbox profile (id) executions are priced and budgeted under.
    pub(crate) profile: Option<String>,
    pub(crate) max_rounds: u32,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) round_timeout: Duration,
    pub(crate) allow_network: bool,
    /// The most files, and the largest file in bytes, one execution may hand back.
    pub(crate) max_files: usize,
    pub(crate) max_file_bytes: usize,
}

impl Default for CodeExecSection {
    fn default() -> Self {
        CodeExecSection {
            skills: false,
            code_interpreter: false,
            backend: "local".to_owned(),
            profile: None,
            max_rounds: litellm_app::sandbox::code_exec::DEFAULT_MAX_ROUNDS,
            round_timeout: litellm_app::sandbox::code_exec::DEFAULT_ROUND_TIMEOUT,
            allow_network: false,
            max_files: 64,
            max_file_bytes: 10 * 1024 * 1024,
        }
    }
}

impl CodeExecSection {
    pub(crate) fn enabled(&self) -> bool {
        self.skills || self.code_interpreter
    }

    pub(crate) fn settings(
        &self,
    ) -> Result<litellm_app::sandbox::code_exec::CodeExecConfig, ConfigError> {
        within(
            "code_exec.max_rounds",
            self.max_rounds,
            1,
            MAX_CODE_EXEC_ROUNDS,
        )?;
        within("code_exec.max_files", self.max_files, 1, 1_000)?;
        within(
            "code_exec.max_file_bytes",
            self.max_file_bytes,
            1,
            64 * 1024 * 1024,
        )?;
        litellm_app::sandbox::code_exec::CodeExecConfig::new(
            self.backend.clone(),
            self.max_rounds,
            self.round_timeout,
            self.allow_network,
        )
        .map(|config| config.with_output_caps(self.max_files, self.max_file_bytes))
        .map_err(|error| invalid("code_exec", error))
    }

    /// The sandbox profile executions run under, `None` when not configured.
    pub(crate) fn profile(
        &self,
    ) -> Result<Option<litellm_domain::ids::SandboxProfileId>, ConfigError> {
        self.profile
            .as_deref()
            .map(|text| {
                text.parse()
                    .map_err(|_| invalid("code_exec.profile", "must be a sandbox profile id"))
            })
            .transpose()
    }

    /// How long the plugins may hold a call: every round at its timeout, plus the model call after
    /// it.
    pub(crate) fn plugin_timeout(&self) -> Duration {
        (self.round_timeout + CODE_EXEC_ROUND_MARGIN).saturating_mul(self.max_rounds)
    }

    fn check(&self, runner_configured: bool) -> Result<(), ConfigError> {
        self.settings()?;
        let profile = self.profile()?;
        if self.enabled() && !runner_configured {
            return Err(invalid(
                "code_exec",
                "needs the runner connection of [sandbox_client]",
            ));
        }
        if self.enabled() && profile.is_none() {
            return Err(invalid(
                "code_exec.profile",
                "is required: executions are billed in sandbox seconds under that profile",
            ));
        }
        Ok(())
    }
}

/// `[telemetry]`: the dedicated metrics port (plan Task 32, D2, D30).
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct TelemetrySection {
    pub(crate) metrics: MetricsSection,
    pub(crate) prometheus: PrometheusSection,
    pub(crate) otlp: OtlpSection,
    pub(crate) sentry: SentrySection,
}

/// `[telemetry.prometheus]`: the tenant labels of the request counters, off by default (plan
/// Task 34, design §8.19.7). `request_id` is refused in every setting.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct PrometheusSection {
    pub(crate) tenant_labels: Vec<String>,
    pub(crate) max_series_per_metric: usize,
    /// `[telemetry.prometheus.metrics.<name>] labels = [...]`: a subset of `tenant_labels` for one
    /// request counter.
    pub(crate) metrics: BTreeMap<String, PrometheusMetricSection>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PrometheusMetricSection {
    pub(crate) labels: Vec<String>,
}

impl Default for PrometheusSection {
    fn default() -> Self {
        PrometheusSection {
            tenant_labels: Vec::new(),
            max_series_per_metric: PrometheusConfig::default().max_series_per_metric(),
            metrics: BTreeMap::new(),
        }
    }
}

impl PrometheusSection {
    pub(crate) fn build(&self) -> Result<PrometheusConfig, MappingError> {
        let per_metric = self
            .metrics
            .iter()
            .map(|(name, section)| (name.clone(), section.labels.clone()))
            .collect();
        PrometheusConfig::new(&self.tenant_labels, self.max_series_per_metric, &per_metric)
    }
}

/// `[telemetry.metrics]`: where `/metrics`, `/health/live` and `/health/ready` are served apart
/// from the data and admin port, and how the port is protected. A reference is empty when unset.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct MetricsSection {
    pub(crate) listen: SocketAddr,
    #[serde(deserialize_with = "de_unset_secret_ref")]
    pub(crate) bearer_token_ref: Option<SecretRef>,
    #[serde(deserialize_with = "de_unset_secret_ref")]
    pub(crate) tls_cert_ref: Option<SecretRef>,
    #[serde(deserialize_with = "de_unset_secret_ref")]
    pub(crate) tls_key_ref: Option<SecretRef>,
    pub(crate) allow_plaintext: bool,
    /// Organizations whose private resources keep their own label values on the metrics.
    pub(crate) org_whitelist: Vec<OrgId>,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) scrape_timeout: Duration,
}

impl Default for MetricsSection {
    fn default() -> Self {
        MetricsSection {
            listen: SocketAddr::from(([127, 0, 0, 1], 9464)),
            bearer_token_ref: None,
            tls_cert_ref: None,
            tls_key_ref: None,
            allow_plaintext: false,
            org_whitelist: Vec::new(),
            scrape_timeout: DEFAULT_SCRAPE_TIMEOUT,
        }
    }
}

/// Shortest accepted `telemetry.metrics.bearer_token_ref` value.
const METRICS_TOKEN_MIN_CHARS: usize = 16;
const METRICS_BEARER_TOKEN: &str = "telemetry.metrics.bearer_token_ref";
const METRICS_TLS_CERT: &str = "telemetry.metrics.tls_cert_ref";
const METRICS_TLS_KEY: &str = "telemetry.metrics.tls_key_ref";

/// The metrics token length rule, checked once the reference is resolved; the error never
/// carries the value.
pub(crate) fn check_metrics_token(token: &SecretValue) -> Result<(), ConfigError> {
    if token.expose().chars().count() < METRICS_TOKEN_MIN_CHARS {
        return Err(invalid(
            METRICS_BEARER_TOKEN,
            format!("must resolve to at least {METRICS_TOKEN_MIN_CHARS} characters"),
        ));
    }
    Ok(())
}

impl MetricsSection {
    /// A listener open beyond the loopback needs a token and TLS, or the operator's explicit
    /// word that the network in between is trusted (D30).
    fn check(&self, main_listen: SocketAddr) -> Result<(), ConfigError> {
        if self.listen == main_listen {
            return Err(invalid(
                "telemetry.metrics.listen",
                "must differ from server.listen",
            ));
        }
        match (&self.tls_cert_ref, &self.tls_key_ref) {
            (Some(_), None) => return Err(invalid(METRICS_TLS_KEY, "required with tls_cert_ref")),
            (None, Some(_)) => return Err(invalid(METRICS_TLS_CERT, "required with tls_key_ref")),
            _ => {}
        }
        if self.listen.ip().is_loopback() {
            return Ok(());
        }
        if self.bearer_token_ref.is_none() {
            return Err(invalid(
                METRICS_BEARER_TOKEN,
                "required when telemetry.metrics.listen is not a loopback address",
            ));
        }
        if self.tls_cert_ref.is_none() && !self.allow_plaintext {
            return Err(invalid(
                METRICS_TLS_CERT,
                "required (with tls_key_ref) when telemetry.metrics.listen is not a loopback \
                 address, unless telemetry.metrics.allow_plaintext = true",
            ));
        }
        Ok(())
    }
}

/// A `secret://` reference, or an empty string for none.
fn de_unset_secret_ref<'de, D: Deserializer<'de>>(d: D) -> Result<Option<SecretRef>, D::Error> {
    let raw = String::deserialize(d)?;
    if raw.is_empty() {
        return Ok(None);
    }
    parse_secret_ref(&raw).map(Some)
}

/// `[telemetry.otlp]`: the platform trace export (plan Task 36, design §8.19.7). The exporter is
/// off while `endpoint` is empty. `headers` values are secrets, inline or `secret://`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct OtlpSection {
    endpoint: String,
    protocol: String,
    headers: BTreeMap<String, SecretField>,
    service_name: String,
    environment: String,
    metrics: bool,
    events: bool,
}

impl Default for OtlpSection {
    fn default() -> Self {
        OtlpSection {
            endpoint: String::new(),
            protocol: "http/protobuf".to_owned(),
            headers: BTreeMap::new(),
            service_name: "litellm".to_owned(),
            environment: "production".to_owned(),
            metrics: false,
            events: false,
        }
    }
}

impl OtlpSection {
    /// Whether an OTLP endpoint is configured (`GET /admin/v1/system/dependencies`).
    pub(crate) fn configured(&self) -> bool {
        !self.endpoint.is_empty()
    }
}

fn otlp_invalid(error: &OtlpError) -> ConfigError {
    let key = match error {
        OtlpError::Endpoint => "telemetry.otlp.endpoint",
        OtlpError::Protocol | OtlpError::UnsupportedTransport => "telemetry.otlp.protocol",
        OtlpError::UnsupportedSignal("metrics") => "telemetry.otlp.metrics",
        OtlpError::UnsupportedSignal(_) => "telemetry.otlp.events",
        OtlpError::Header => "telemetry.otlp.headers",
        OtlpError::Resource => "telemetry.otlp.service_name",
    };
    invalid(key, error)
}

impl OtlpSection {
    pub(crate) fn headers(&self) -> &BTreeMap<String, SecretField> {
        &self.headers
    }

    /// The checked target, `None` while no endpoint is set. The protocol and the signals are
    /// checked either way, so a `grpc` setting is refused even when the exporter is off.
    fn target(&self) -> Result<Option<OtlpTarget>, ConfigError> {
        if self.endpoint.is_empty() {
            check_otlp_options(&self.protocol, self.metrics, self.events)
                .map_err(|error| otlp_invalid(&error))?;
            return Ok(None);
        }
        OtlpTarget::parse(&self.endpoint, &self.protocol, self.metrics, self.events)
            .map(Some)
            .map_err(|error| otlp_invalid(&error))
    }

    /// The exporter configuration once the header values are resolved.
    pub(crate) fn config(&self, headers: OtlpHeaders) -> Result<Option<OtlpConfig>, ConfigError> {
        let Some(target) = self.target()? else {
            return Ok(None);
        };
        OtlpConfig::new(target, headers, &self.service_name, &self.environment)
            .map(Some)
            .map_err(|error| otlp_invalid(&error))
    }

    fn check(&self) -> Result<(), ConfigError> {
        if self.target()?.is_none() && !self.headers.is_empty() {
            return Err(invalid(
                "telemetry.otlp.endpoint",
                "required when telemetry.otlp.headers is set",
            ));
        }
        for (name, source) in &self.headers {
            let value = match source {
                SecretField::Inline(value) => value.clone(),
                SecretField::Reference(_) => SecretValue::new(String::new()),
            };
            OtlpHeaders::new([(name.clone(), value)]).map_err(|error| otlp_invalid(&error))?;
        }
        self.config(OtlpHeaders::default()).map(|_| ())
    }
}

/// `[telemetry.sentry]`: error reporting (plan Task 36), off while `dsn` is unset or empty.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct SentrySection {
    dsn: Option<SecretField>,
    environment: String,
}

impl Default for SentrySection {
    fn default() -> Self {
        SentrySection {
            dsn: None,
            environment: "production".to_owned(),
        }
    }
}

impl SentrySection {
    /// The DSN source; an empty inline value counts as unset.
    pub(crate) fn dsn(&self) -> Option<&SecretField> {
        match &self.dsn {
            Some(SecretField::Inline(value)) if value.expose().is_empty() => None,
            other => other.as_ref(),
        }
    }

    /// The client configuration once the DSN is resolved; the error never carries the DSN.
    pub(crate) fn config(&self, dsn: &SecretValue) -> Result<SentryConfig, ConfigError> {
        let dsn = SentryDsn::parse(dsn).map_err(|error| invalid("telemetry.sentry.dsn", error))?;
        Ok(SentryConfig::new(dsn, &self.environment))
    }

    fn check(&self) -> Result<(), ConfigError> {
        if self.environment.is_empty() {
            return Err(invalid("telemetry.sentry.environment", "must not be empty"));
        }
        match self.dsn() {
            Some(SecretField::Inline(dsn)) => self.config(dsn).map(|_| ()),
            _ => Ok(()),
        }
    }
}

const MAX_BACKGROUND_EXECUTIONS: usize = 100_000;
const MAX_RETENTION_DAYS: u32 = 3650;
const MAX_ITEM_GRACE_HOURS: u32 = 24 * 365;
const MAX_EVENT_BATCH_MS: u64 = 60_000;
const MAX_EVENT_BATCH_SIZE: usize = 10_000;
const MAX_SESSION_MINUTES: u64 = 24 * 60;
const MAX_RESOURCE_CACHE_SECONDS: u64 = 3600;
const MAX_RECONCILE_MINUTES: u64 = 24 * 60;
const MAX_POLL_LEASE_MINUTES: u64 = 60;
const MAX_RUN_INPUT_TTL_SECONDS: u64 = 24 * 3600;
const ACL_CACHE_TTL: Duration = Duration::from_secs(30);

fn bounded<'de, D, T>(d: D, max: T, name: &'static str) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + PartialOrd + Copy + fmt::Display + Default,
{
    let value = T::deserialize(d)?;
    if value <= T::default() || value > max {
        return Err(de::Error::custom(format!(
            "{name} must be between 1 and {max}"
        )));
    }
    Ok(value)
}

/// `[responses]` (plan Task 27): stored Responses, background execution and the WebSocket
/// Responses session.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct ResponsesSection {
    #[serde(deserialize_with = "de_background_executions")]
    max_background_executions: usize,
    #[serde(deserialize_with = "de_retention_days")]
    retention_default_days: u32,
    #[serde(deserialize_with = "de_item_grace_hours")]
    item_sweep_grace_hours: u32,
    #[serde(deserialize_with = "de_ws_session_limit")]
    ws_session_limit_seconds: u64,
    #[serde(deserialize_with = "de_event_batch_ms")]
    background_event_batch_ms: u64,
    #[serde(deserialize_with = "de_event_batch_size")]
    background_event_batch_size: usize,
}

impl Default for ResponsesSection {
    fn default() -> Self {
        let defaults = ResponsesConfig::default();
        ResponsesSection {
            max_background_executions: defaults.background.max_executions,
            retention_default_days: 30,
            item_sweep_grace_hours: 24,
            ws_session_limit_seconds: 3600,
            background_event_batch_ms: 250,
            background_event_batch_size: defaults.background.flush_batch,
        }
    }
}

fn de_background_executions<'de, D: Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    bounded(d, MAX_BACKGROUND_EXECUTIONS, "max_background_executions")
}

fn de_retention_days<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    bounded(d, MAX_RETENTION_DAYS, "retention_default_days")
}

fn de_item_grace_hours<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    bounded(d, MAX_ITEM_GRACE_HOURS, "item_sweep_grace_hours")
}

fn de_event_batch_ms<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    bounded(d, MAX_EVENT_BATCH_MS, "background_event_batch_ms")
}

fn de_event_batch_size<'de, D: Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    bounded(d, MAX_EVENT_BATCH_SIZE, "background_event_batch_size")
}

/// The seconds a WebSocket Responses session may last, 60 to 7200 (design §8.15).
fn de_ws_session_limit<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let seconds = u64::deserialize(d)?;
    WsResponsesConfig::new(Duration::from_secs(seconds), Duration::from_secs(1))
        .map(|_| seconds)
        .ok_or_else(|| de::Error::custom("ws_session_limit_seconds must be between 60 and 7200"))
}

impl ResponsesSection {
    pub(crate) fn responses_config(&self) -> ResponsesConfig {
        let defaults = ResponsesConfig::default();
        ResponsesConfig {
            default_retention: SignedDuration::from_hours(
                i64::from(self.retention_default_days).saturating_mul(24),
            ),
            background: BackgroundConfig {
                max_executions: self.max_background_executions,
                flush_interval: Duration::from_millis(self.background_event_batch_ms),
                flush_batch: self.background_event_batch_size,
                ..defaults.background
            },
            ..defaults
        }
    }

    /// The idle limit of the session stays at its default; only the total duration is a key.
    pub(crate) fn ws_responses(&self) -> WsResponsesConfig {
        WsResponsesConfig::new(
            Duration::from_secs(self.ws_session_limit_seconds),
            WS_RESPONSES_IDLE,
        )
        .unwrap_or_default()
    }

    pub(crate) fn item_grace(&self) -> Duration {
        Duration::from_secs(u64::from(self.item_sweep_grace_hours).saturating_mul(3600))
    }
}

const WS_RESPONSES_IDLE: Duration = Duration::from_secs(600);

/// `[realtime]` (plan Task 27, OD-6): the limits of a realtime session. `max_turns = 0` means no
/// limit.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct RealtimeSection {
    #[serde(deserialize_with = "de_session_minutes")]
    max_session_minutes: u64,
    #[serde(deserialize_with = "de_session_minutes")]
    idle_minutes: u64,
    #[serde(deserialize_with = "de_session_minutes")]
    max_turn_window_minutes: u64,
    max_turns: u32,
}

impl Default for RealtimeSection {
    fn default() -> Self {
        RealtimeSection {
            max_session_minutes: 60,
            idle_minutes: 10,
            max_turn_window_minutes: 5,
            max_turns: 1000,
        }
    }
}

fn de_session_minutes<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    bounded(d, MAX_SESSION_MINUTES, "minutes")
}

impl RealtimeSection {
    pub(crate) fn session_limits(&self) -> SessionLimits {
        let minutes = |m: u64| Duration::from_secs(m.saturating_mul(60));
        SessionLimits {
            max_total: minutes(self.max_session_minutes),
            idle: minutes(self.idle_minutes),
            max_turns: (self.max_turns != 0).then_some(self.max_turns),
            max_turn_window: minutes(self.max_turn_window_minutes),
        }
    }
}

/// `[resources]` (plan Task 27): the managed resource cache and the compensation loop.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct ResourcesSection {
    #[serde(deserialize_with = "de_resource_cache_seconds")]
    cache_ttl_seconds: u64,
    #[serde(deserialize_with = "de_reconcile_minutes")]
    reconcile_interval_minutes: u64,
    #[serde(deserialize_with = "de_no_deleter_minutes")]
    no_deleter_timeout_minutes: u64,
    /// The price of one GB of vector store storage for one day, as a decimal string. Without it
    /// the storage meter has no rate and charges nothing (it logs each resource it could not
    /// charge).
    #[serde(deserialize_with = "de_opt_price")]
    vector_store_gb_day_price: Option<Decimal>,
}

impl Default for ResourcesSection {
    fn default() -> Self {
        ResourcesSection {
            cache_ttl_seconds: 30,
            reconcile_interval_minutes: 5,
            no_deleter_timeout_minutes: 15,
            vector_store_gb_day_price: None,
        }
    }
}

fn de_opt_price<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Decimal>, D::Error> {
    let raw = String::deserialize(d)?;
    match raw.parse::<Decimal>() {
        Ok(price) if !price.is_sign_negative() => Ok(Some(price)),
        _ => Err(de::Error::custom(
            "must be a non-negative decimal such as \"0.10\"",
        )),
    }
}

fn de_resource_cache_seconds<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    bounded(d, MAX_RESOURCE_CACHE_SECONDS, "cache_ttl_seconds")
}

fn de_reconcile_minutes<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    bounded(d, MAX_RECONCILE_MINUTES, "reconcile_interval_minutes")
}

fn de_no_deleter_minutes<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    bounded(d, MAX_RECONCILE_MINUTES, "no_deleter_timeout_minutes")
}

impl ResourcesSection {
    pub(crate) fn vector_store_gb_day_price(&self) -> Option<Decimal> {
        self.vector_store_gb_day_price
    }

    pub(crate) fn resources_config(&self) -> ResourcesConfig {
        ResourcesConfig {
            cache_ttl: Duration::from_secs(self.cache_ttl_seconds),
            reconcile_interval: Duration::from_secs(
                self.reconcile_interval_minutes.saturating_mul(60),
            ),
            no_deleter_timeout: Duration::from_secs(
                self.no_deleter_timeout_minutes.saturating_mul(60),
            ),
            ..ResourcesConfig::default()
        }
    }
}

/// `[jobs]` (plan Task 27): the asynchronous provider jobs.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct JobsSection {
    #[serde(deserialize_with = "de_poll_lease_minutes")]
    poll_lease_minutes: u64,
    /// How long an assistants run that stopped for tool outputs waits for them, in seconds (1 to
    /// 86400), unless the provider expires the run first.
    #[serde(deserialize_with = "de_run_input_ttl")]
    assistants_run_input_ttl: u64,
}

impl Default for JobsSection {
    fn default() -> Self {
        JobsSection {
            poll_lease_minutes: 2,
            assistants_run_input_ttl: JobsConfig::default().assistants_run_input_ttl.as_secs(),
        }
    }
}

fn de_poll_lease_minutes<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    bounded(d, MAX_POLL_LEASE_MINUTES, "poll_lease_minutes")
}

fn de_run_input_ttl<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    bounded(d, MAX_RUN_INPUT_TTL_SECONDS, "assistants_run_input_ttl")
}

impl JobsSection {
    pub(crate) fn jobs_config(&self) -> JobsConfig {
        JobsConfig {
            poll_lease: Duration::from_secs(self.poll_lease_minutes.saturating_mul(60)),
            assistants_run_input_ttl: Duration::from_secs(self.assistants_run_input_ttl),
            ..JobsConfig::default()
        }
    }
}

/// `[passthrough]` (plan Task 27): the HTTP and WebSocket passthrough.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct PassthroughSection {
    /// A built-in route beats a configured endpoint inside the same wildcard prefix.
    builtin_routes_first: bool,
    /// Requests per minute and source address of an endpoint that needs no key.
    anonymous_per_minute: NonZeroU32,
    /// How often the route table is read again from the registry, in seconds (1 to 3600): a
    /// write by another instance reaches this one within it.
    #[serde(deserialize_with = "de_route_reload_seconds")]
    route_reload_seconds: u64,
}

impl Default for PassthroughSection {
    fn default() -> Self {
        PassthroughSection {
            builtin_routes_first: false,
            anonymous_per_minute: NonZeroU32::new(60).unwrap_or(NonZeroU32::MIN),
            route_reload_seconds: 30,
        }
    }
}

impl PassthroughSection {
    pub(crate) fn builtin_routes_first(&self) -> bool {
        self.builtin_routes_first
    }

    pub(crate) fn anonymous_per_minute(&self) -> u64 {
        u64::from(self.anonymous_per_minute.get())
    }

    pub(crate) fn route_reload_interval(&self) -> Duration {
        Duration::from_secs(self.route_reload_seconds)
    }

    pub(crate) fn acl_cache_ttl(&self) -> Duration {
        ACL_CACHE_TTL
    }
}

/// `[uploads]` (plan Task 27, design §8.18.2): the body limit table. A route listed in
/// `file_bytes` has that many bytes per file instead of the table's default.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct UploadsSection {
    #[serde(deserialize_with = "de_duration")]
    idle_timeout: Duration,
    #[serde(deserialize_with = "de_duration")]
    total_timeout: Duration,
    file_bytes: UploadFileBytes,
}

impl Default for UploadsSection {
    fn default() -> Self {
        let defaults = BodyLimits::default();
        UploadsSection {
            idle_timeout: defaults.idle_timeout,
            total_timeout: defaults.total_timeout,
            file_bytes: UploadFileBytes::default(),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct UploadFileBytes {
    files_create: Option<NonZeroU64>,
    files_batch: Option<NonZeroU64>,
    audio_transcription: Option<NonZeroU64>,
    audio_translation: Option<NonZeroU64>,
    image_edit: Option<NonZeroU64>,
    image_variation: Option<NonZeroU64>,
    ocr: Option<NonZeroU64>,
    rag_ingest: Option<NonZeroU64>,
    videos: Option<NonZeroU64>,
    container_files: Option<NonZeroU64>,
    vector_store_files: Option<NonZeroU64>,
    passthrough: Option<NonZeroU64>,
}

impl UploadFileBytes {
    fn routes(&self) -> [(UploadRoute, Option<NonZeroU64>); 12] {
        [
            (UploadRoute::FilesCreate, self.files_create),
            (UploadRoute::FilesBatch, self.files_batch),
            (UploadRoute::AudioTranscription, self.audio_transcription),
            (UploadRoute::AudioTranslation, self.audio_translation),
            (UploadRoute::ImageEdit, self.image_edit),
            (UploadRoute::ImageVariation, self.image_variation),
            (UploadRoute::Ocr, self.ocr),
            (UploadRoute::RagIngest, self.rag_ingest),
            (UploadRoute::Videos, self.videos),
            (UploadRoute::ContainerFiles, self.container_files),
            (UploadRoute::VectorStoreFiles, self.vector_store_files),
            (UploadRoute::Passthrough, self.passthrough),
        ]
    }
}

impl UploadsSection {
    /// The table the file said, set as the platform operator the bootstrap file belongs to.
    pub(crate) fn body_limits(&self) -> Result<BodyLimits, ConfigError> {
        let operator = Subject {
            caller: Caller::MasterKey,
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        };
        let mut limits = BodyLimits::default();
        limits.idle_timeout = self.idle_timeout;
        limits.total_timeout = self.total_timeout;
        for (route, bytes) in self.file_bytes.routes() {
            if let Some(bytes) = bytes {
                limits
                    .set_route(&operator, route, bytes.get())
                    .map_err(|error| invalid("uploads.file_bytes", error))?;
            }
        }
        Ok(limits)
    }
}

fn de_route_reload_seconds<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    bounded(d, 3600, "route_reload_seconds")
}

/// `[bridge]` (design §7.1, §7.5): how reasoning effort tiers and thinking budgets convert when a
/// call goes through a protocol bridge. `effort_budgets` are the thinking tokens of
/// `[minimal, low, medium, high, xhigh]`, positive and non-decreasing; `models` overrides them
/// per upstream model id. Without the section the reference gateway's tiers apply.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct BridgeSection {
    #[serde(deserialize_with = "de_default_budgets")]
    pub(crate) effort_budgets: Option<EffortBudgets>,
    #[serde(deserialize_with = "de_model_budgets")]
    pub(crate) models: BTreeMap<String, EffortBudgets>,
}

/// `[mcp]` (design §8.10.5, plan P7 Task 40): the downstream MCP surface. Hosts and origins are
/// allowlists, so an unset list admits nobody, and every limit has a floor and a ceiling so that a
/// typo cannot switch a protection off.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct McpSection {
    /// `Host` authorities (`host` or `host:port`) the MCP routes answer to.
    pub(crate) allowed_hosts: Vec<String>,
    /// Browser origins (`scheme://host[:port]`) that may call the MCP routes.
    pub(crate) allowed_origins: Vec<String>,
    /// The protocol versions announced; every known version when empty.
    pub(crate) protocol_versions: Vec<String>,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) session_idle_timeout: Duration,
    pub(crate) per_owner_session_cap: u32,
    pub(crate) replay_window_secs: u64,
    pub(crate) replay_max_events: u32,
    /// Ranges whose servers are reachable only from them (`network_exposure = internal_only`).
    pub(crate) internal_cidrs: Vec<String>,
    /// Client applications allowed to connect; every client when empty.
    pub(crate) allowed_clients: Vec<String>,
    /// What a member sees of the management API: `restricted` or `view_all`.
    pub(crate) user_management_mode: String,
    pub(crate) public_registry: McpPublicRegistry,
    pub(crate) tool_prefix_separator: String,
    pub(crate) use_short_prefix: bool,
    pub(crate) max_message_bytes: usize,
    pub(crate) max_sse_event_bytes: usize,
    pub(crate) page_cap: u32,
    pub(crate) bridge_max_rounds: u32,
    /// How often every server is probed (design §8.16, default 5 minutes).
    #[serde(deserialize_with = "de_duration")]
    pub(crate) health_check_interval: Duration,
    /// How often the stored OpenAPI documents are fetched again from their addresses.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) openapi_refresh_interval: Duration,

    /// How long a tool vector of the semantic tool filter stays in the embedding index after its
    /// last write.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) semantic_filter_index_ttl: Duration,
    /// How many vectors of one organization and embedding group a query reads back from the index.
    pub(crate) semantic_filter_fetch_limit: usize,
    /// The longest `x-litellm-semantic-filter-tools` response header value.
    pub(crate) semantic_filter_tools_header_max: usize,
    /// The longest time an upstream keeps the gateway's JWK Set before it reads it again. A retired
    /// `jwt_signer` key stays published for the longest token lifetime plus this time (design
    /// §8.10.9 E-JWT-4). Zero is allowed: an upstream that does not cache the set.
    #[serde(deserialize_with = "de_duration_or_zero")]
    pub(crate) jwt_signer_jwks_cache: Duration,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct McpPublicRegistry {
    pub(crate) enabled: bool,
}

impl Default for McpSection {
    fn default() -> Self {
        McpSection {
            allowed_hosts: Vec::new(),
            allowed_origins: Vec::new(),
            protocol_versions: Vec::new(),
            session_idle_timeout: Duration::from_secs(30 * 60),
            per_owner_session_cap: 100,
            replay_window_secs: 300,
            replay_max_events: 1000,
            internal_cidrs: Vec::new(),
            allowed_clients: Vec::new(),
            user_management_mode: "restricted".to_owned(),
            public_registry: McpPublicRegistry::default(),
            tool_prefix_separator: "-".to_owned(),
            use_short_prefix: false,
            max_message_bytes: 4 << 20,
            max_sse_event_bytes: 4 << 20,
            page_cap: 100,
            bridge_max_rounds: 10,
            health_check_interval: Duration::from_secs(5 * 60),
            openapi_refresh_interval: Duration::from_secs(60 * 60),
            semantic_filter_index_ttl: Duration::from_secs(24 * 60 * 60),
            semantic_filter_fetch_limit: 1000,
            semantic_filter_tools_header_max: 150,
            jwt_signer_jwks_cache: Duration::from_secs(10 * 60),
        }
    }
}

const MCP_PROTOCOL_VERSIONS: [&str; 5] = [
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
    "2025-11-25",
    "2026-07-28",
];

impl McpSection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "mcp.per_owner_session_cap",
            self.per_owner_session_cap,
            1,
            100_000,
        )?;
        within("mcp.replay_window_secs", self.replay_window_secs, 1, 86_400)?;
        within(
            "mcp.replay_max_events",
            self.replay_max_events,
            1,
            1_000_000,
        )?;
        within(
            "mcp.max_message_bytes",
            self.max_message_bytes,
            1024,
            1 << 30,
        )?;
        within(
            "mcp.max_sse_event_bytes",
            self.max_sse_event_bytes,
            1024,
            1 << 30,
        )?;
        within("mcp.page_cap", self.page_cap, 1, 10_000)?;
        within("mcp.bridge_max_rounds", self.bridge_max_rounds, 1, 100)?;
        within(
            "mcp.health_check_interval",
            self.health_check_interval.as_secs(),
            30,
            86_400,
        )?;
        within(
            "mcp.openapi_refresh_interval",
            self.openapi_refresh_interval.as_secs(),
            60,
            604_800,
        )?;
        within(
            "mcp.semantic_filter_fetch_limit",
            self.semantic_filter_fetch_limit,
            1,
            100_000,
        )?;
        within(
            "mcp.semantic_filter_tools_header_max",
            self.semantic_filter_tools_header_max,
            1,
            8192,
        )?;
        within(
            "mcp.jwt_signer_jwks_cache",
            self.jwt_signer_jwks_cache.as_secs(),
            0,
            604_800,
        )?;
        if self.semantic_filter_index_ttl.is_zero() {
            return Err(invalid(
                "mcp.semantic_filter_index_ttl",
                "must be greater than zero",
            ));
        }
        for (key, list) in [
            ("mcp.allowed_hosts", &self.allowed_hosts),
            ("mcp.allowed_origins", &self.allowed_origins),
            ("mcp.allowed_clients", &self.allowed_clients),
        ] {
            if list.iter().any(|entry| entry.trim().is_empty()) {
                return Err(invalid(key, "must not hold an empty entry"));
            }
        }
        if self
            .protocol_versions
            .iter()
            .any(|version| !MCP_PROTOCOL_VERSIONS.contains(&version.as_str()))
        {
            return Err(invalid(
                "mcp.protocol_versions",
                "names a protocol version that is not known",
            ));
        }
        if self
            .internal_cidrs
            .iter()
            .any(|cidr| cidr.parse::<ipnet::IpNet>().is_err())
        {
            return Err(invalid("mcp.internal_cidrs", "must hold CIDR ranges"));
        }
        if !matches!(
            self.user_management_mode.as_str(),
            "restricted" | "view_all"
        ) {
            return Err(invalid(
                "mcp.user_management_mode",
                "must be `restricted` or `view_all`",
            ));
        }
        let mut separator = self.tool_prefix_separator.chars();
        match (separator.next(), separator.next()) {
            (Some(c), None) if litellm_domain::mcp::name::PrefixSep::new(c).is_some() => {}
            _ => {
                return Err(invalid(
                    "mcp.tool_prefix_separator",
                    "must be one ASCII punctuation character",
                ));
            }
        }
        Ok(())
    }
}

/// `[tokenizers]` (plan P5 Task 6): where the pinned Hugging Face `tokenizer.json` files are read from.
/// A pinned tokenizer whose file is missing or does not match its SHA-256 is not served.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TokenizersSection {
    pub(crate) dir: Option<PathBuf>,
}

impl BridgeSection {
    pub(crate) fn effort_table(&self) -> EffortTable {
        EffortTable::new(self.effort_budgets.unwrap_or_default(), self.models.clone())
    }
}

fn budgets_of<E: de::Error>(raw: [u32; 5]) -> Result<EffortBudgets, E> {
    EffortBudgets::new(raw).map_err(E::custom)
}

fn de_default_budgets<'de, D: Deserializer<'de>>(d: D) -> Result<Option<EffortBudgets>, D::Error> {
    Option::<[u32; 5]>::deserialize(d)?
        .map(budgets_of)
        .transpose()
}

fn de_model_budgets<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, EffortBudgets>, D::Error> {
    BTreeMap::<String, [u32; 5]>::deserialize(d)?
        .into_iter()
        .map(|(model, raw)| Ok((model, budgets_of(raw)?)))
        .collect()
}

/// `[admin]` (plan P10 Tasks 6 and 9, design §8.11): the management API's per-principal rate
/// limits and the size bound of its bulk requests.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct AdminSection {
    pub(crate) rate_limit: AdminRateLimitSection,
    pub(crate) limits: AdminLimitsSection,
}

impl AdminSection {
    fn check(&self) -> Result<(), ConfigError> {
        for (key, value) in [
            (
                "admin.rate_limit.read_per_min",
                self.rate_limit.read_per_min,
            ),
            (
                "admin.rate_limit.write_per_min",
                self.rate_limit.write_per_min,
            ),
            (
                "admin.rate_limit.expensive_per_min",
                self.rate_limit.expensive_per_min,
            ),
            (
                "admin.rate_limit.invitation_per_min",
                self.rate_limit.invitation_per_min,
            ),
        ] {
            if value == 0 {
                return Err(invalid(key, "must be at least 1"));
            }
        }
        if self.limits.bulk_max_items == 0 {
            return Err(invalid("admin.limits.bulk_max_items", "must be at least 1"));
        }
        if self.limits.export_max_rows == 0 {
            return Err(invalid(
                "admin.limits.export_max_rows",
                "must be at least 1",
            ));
        }
        Ok(())
    }
}

/// `[admin.rate_limit]`: management calls per minute per principal, by class.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct AdminRateLimitSection {
    pub(crate) read_per_min: u64,
    pub(crate) write_per_min: u64,
    pub(crate) expensive_per_min: u64,
    pub(crate) invitation_per_min: u64,
}

impl Default for AdminRateLimitSection {
    fn default() -> Self {
        AdminRateLimitSection {
            read_per_min: 600,
            write_per_min: 120,
            expensive_per_min: 10,
            invitation_per_min: 30,
        }
    }
}

/// `[admin.limits]`: the most items one bulk request may carry, and `export_max_rows`, the most
/// rollup rows one spend export may hold; more ends the export as `failed` with
/// `row_cap_exceeded` (design §8.11 exports, OD-7).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct AdminLimitsSection {
    pub(crate) bulk_max_items: usize,
    pub(crate) export_max_rows: u64,
}

impl Default for AdminLimitsSection {
    fn default() -> Self {
        AdminLimitsSection {
            bulk_max_items: 100,
            export_max_rows: 5_000_000,
        }
    }
}

/// `[request_log]` (design §8.26.3, §8.26.4, §8.16): the queue and writer of the request log, the
/// limit of failed-authentication details, the redaction pattern limits, and the retention of the
/// log tables that no setting overrides.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct RequestLogSection {
    /// Master switch; off, no request is logged and no log job runs.
    pub(crate) enabled: bool,
    pub(crate) queue_capacity: usize,
    pub(crate) batch_rows: usize,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) batch_interval: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) rollup_interval: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) statement_timeout: Duration,
    pub(crate) write_retries: u32,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) retry_backoff: Duration,
    /// Writes failing for this long raise `request_log_write_failing`.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) alert_after: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) shutdown_grace: Duration,
    /// Failed-authentication detail rows per instance per second.
    pub(crate) auth_failure_per_second: u32,
    /// Failed-authentication detail rows per client IP per minute.
    pub(crate) auth_failure_per_ip_per_minute: u32,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) policy_refresh: Duration,
    /// Most extra redaction patterns a policy may carry, and the longest one in characters.
    pub(crate) max_redaction_patterns: usize,
    pub(crate) max_redaction_pattern_chars: usize,
    /// `statement_timeout` of the management reads (list, detail, analytics).
    #[serde(deserialize_with = "de_duration")]
    pub(crate) query_statement_timeout: Duration,
    /// Days the rollup tables and the health checks are kept.
    pub(crate) rollup_days: u32,
    pub(crate) health_check_days: u32,
    /// The system warning "request logs are being dropped" (design §8.26.6) fires when more than
    /// `drop_warning_threshold` records were dropped within the last `drop_warning_window`.
    #[serde(deserialize_with = "de_duration")]
    pub(crate) drop_warning_window: Duration,
    pub(crate) drop_warning_threshold: u64,
    /// Most spans one `GET /v1/traces/{trace_id}` returns.
    pub(crate) trace_max_spans: u32,
}

impl Default for RequestLogSection {
    fn default() -> Self {
        RequestLogSection {
            enabled: true,
            queue_capacity: 50_000,
            batch_rows: 2_000,
            batch_interval: Duration::from_millis(500),
            rollup_interval: Duration::from_secs(10),
            statement_timeout: Duration::from_secs(5),
            write_retries: 3,
            retry_backoff: Duration::from_millis(200),
            alert_after: Duration::from_secs(60),
            shutdown_grace: Duration::from_secs(10),
            auth_failure_per_second: 50,
            auth_failure_per_ip_per_minute: 20,
            policy_refresh: Duration::from_secs(30),
            max_redaction_patterns: 50,
            max_redaction_pattern_chars: 500,
            query_statement_timeout: Duration::from_secs(10),
            rollup_days: 400,
            health_check_days: 90,
            drop_warning_window: Duration::from_secs(300),
            drop_warning_threshold: 0,
            trace_max_spans: 1_000,
        }
    }
}

impl RequestLogSection {
    fn check(&self) -> Result<(), ConfigError> {
        for (key, value) in [
            ("request_log.queue_capacity", self.queue_capacity),
            ("request_log.batch_rows", self.batch_rows),
            (
                "request_log.max_redaction_patterns",
                self.max_redaction_patterns,
            ),
            (
                "request_log.max_redaction_pattern_chars",
                self.max_redaction_pattern_chars,
            ),
        ] {
            if value == 0 {
                return Err(invalid(key, "must be at least 1"));
            }
        }
        for (key, value) in [
            (
                "request_log.auth_failure_per_second",
                self.auth_failure_per_second,
            ),
            (
                "request_log.auth_failure_per_ip_per_minute",
                self.auth_failure_per_ip_per_minute,
            ),
            ("request_log.rollup_days", self.rollup_days),
            ("request_log.trace_max_spans", self.trace_max_spans),
            ("request_log.health_check_days", self.health_check_days),
        ] {
            if value == 0 {
                return Err(invalid(key, "must be at least 1"));
            }
        }
        if self.drop_warning_window.is_zero() {
            return Err(invalid(
                "request_log.drop_warning_window",
                "must be greater than zero",
            ));
        }
        if self.batch_interval > self.shutdown_grace {
            return Err(invalid(
                "request_log.batch_interval",
                "must not exceed request_log.shutdown_grace",
            ));
        }
        Ok(())
    }

    pub(crate) fn pattern_limits(&self) -> litellm_domain::request_log::PatternLimits {
        litellm_domain::request_log::PatternLimits {
            max_patterns: self.max_redaction_patterns,
            max_pattern_chars: self.max_redaction_pattern_chars,
        }
    }

    pub(crate) fn writer(&self) -> litellm_infra_postgres::request_log::WriterConfig {
        litellm_infra_postgres::request_log::WriterConfig {
            batch_interval: self.batch_interval,
            batch_rows: self.batch_rows,
            rollup_interval: self.rollup_interval,
            statement_timeout: self.statement_timeout,
            retries: self.write_retries,
            backoff_base: self.retry_backoff,
            alert_after: self.alert_after,
            shutdown_grace: self.shutdown_grace,
        }
    }
}

const MAX_QUEUE_LEN: usize = 100_000;
const MAX_QUEUE_TTL_SECONDS: u64 = 24 * 3600;
const MAX_QUEUE_POLL_MS: u64 = 60_000;
const MAX_BUDGET_REFRESH_MS: u64 = 600_000;

/// `[router]` (design §8.24.8): the request priority queue, the refresh of the provider budget
/// windows and tag routing.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct RouterSection {
    queue_max_len: usize,
    queue_max_per_principal: usize,
    queue_member_ttl_seconds: u64,
    queue_poll_ms: u64,
    queue_default_priority: u8,
    budget_window_refresh_ms: u64,
    tag_routing_enabled: bool,
    tag_filtering_match_any: bool,
    tag_routing_prefix: Option<String>,
}

impl Default for RouterSection {
    fn default() -> Self {
        RouterSection {
            queue_max_len: 1000,
            queue_max_per_principal: 100,
            queue_member_ttl_seconds: 900,
            queue_poll_ms: 50,
            queue_default_priority: 0,
            budget_window_refresh_ms: 1000,
            tag_routing_enabled: false,
            tag_filtering_match_any: true,
            tag_routing_prefix: None,
        }
    }
}

/// `[policy]` (plan P9 Task 54, design §8.23.2): the draft cache of the policy resolver, the CEL
/// condition limits, the model calls of the template helpers and the optional remote template
/// list, read again every `templates_refresh_interval`. Without `templates_url` the built-in
/// templates are served; `templates_offline` keeps them even with a URL.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct PolicySection {
    draft_cache_capacity: u64,
    #[serde(deserialize_with = "de_duration")]
    draft_cache_ttl: Duration,
    #[serde(deserialize_with = "de_duration")]
    cel_deadline: Duration,
    cel_max_in_flight: usize,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) assist_timeout: Duration,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) enrich_keepalive: Duration,
    #[serde(deserialize_with = "de_opt_http_url")]
    templates_url: Option<Url>,
    #[serde(deserialize_with = "de_duration")]
    templates_timeout: Duration,
    templates_offline: bool,
    #[serde(deserialize_with = "de_duration")]
    pub(crate) templates_refresh_interval: Duration,
}

impl Default for PolicySection {
    fn default() -> Self {
        PolicySection {
            draft_cache_capacity: 1024,
            draft_cache_ttl: Duration::from_secs(30),
            cel_deadline: PolicyCelConfig::default().hard_deadline,
            cel_max_in_flight: PolicyCelConfig::default().max_in_flight,
            assist_timeout: Duration::from_secs(60),
            enrich_keepalive: Duration::from_secs(15),
            templates_url: None,
            templates_timeout: Duration::from_secs(10),
            templates_offline: false,
            templates_refresh_interval: Duration::from_secs(3600),
        }
    }
}

impl RouterSection {
    fn check(&self) -> Result<(), ConfigError> {
        let within = |key: &str, value: u64, max: u64| {
            if value == 0 || value > max {
                Err(invalid(key, format!("must be between 1 and {max}")))
            } else {
                Ok(())
            }
        };
        within(
            "router.queue_max_len",
            self.queue_max_len as u64,
            MAX_QUEUE_LEN as u64,
        )?;
        within(
            "router.queue_max_per_principal",
            self.queue_max_per_principal as u64,
            self.queue_max_len as u64,
        )?;
        within(
            "router.queue_member_ttl_seconds",
            self.queue_member_ttl_seconds,
            MAX_QUEUE_TTL_SECONDS,
        )?;
        within(
            "router.queue_poll_ms",
            self.queue_poll_ms,
            MAX_QUEUE_POLL_MS,
        )?;
        within(
            "router.budget_window_refresh_ms",
            self.budget_window_refresh_ms,
            MAX_BUDGET_REFRESH_MS,
        )?;
        if self
            .tag_routing_prefix
            .as_deref()
            .is_some_and(str::is_empty)
        {
            return Err(invalid("router.tag_routing_prefix", "must not be empty"));
        }
        Ok(())
    }

    pub(crate) fn queue_limits(&self) -> litellm_domain::router::priority_queue::QueueLimits {
        litellm_domain::router::priority_queue::QueueLimits {
            max_len: self.queue_max_len,
            max_per_principal: self.queue_max_per_principal,
            member_ttl: Duration::from_secs(self.queue_member_ttl_seconds),
            poll: Duration::from_millis(self.queue_poll_ms),
            default_priority: self.queue_default_priority,
        }
    }

    pub(crate) fn budget_refresh(&self) -> Duration {
        Duration::from_millis(self.budget_window_refresh_ms)
    }

    pub(crate) fn tag_routing(&self) -> litellm_domain::router::tag_filter::TagCfg {
        litellm_domain::router::tag_filter::TagCfg {
            router_enabled: self.tag_routing_enabled,
            match_any: self.tag_filtering_match_any,
            prefix: self.tag_routing_prefix.clone(),
        }
    }
}

impl PolicySection {
    fn check(&self) -> Result<(), ConfigError> {
        within(
            "policy.draft_cache_capacity",
            self.draft_cache_capacity,
            1,
            1_000_000,
        )?;
        within("policy.cel_max_in_flight", self.cel_max_in_flight, 1, 4096)?;
        within(
            "policy.assist_timeout",
            self.assist_timeout.as_secs(),
            1,
            600,
        )?;
        within(
            "policy.enrich_keepalive",
            self.enrich_keepalive.as_secs(),
            1,
            300,
        )?;
        within(
            "policy.templates_timeout",
            self.templates_timeout.as_secs(),
            1,
            120,
        )?;
        within(
            "policy.templates_refresh_interval",
            self.templates_refresh_interval.as_secs(),
            60,
            30 * 86_400,
        )
    }

    pub(crate) fn draft_cache(&self) -> DraftCache {
        DraftCache {
            capacity: self.draft_cache_capacity,
            ttl: self.draft_cache_ttl,
        }
    }

    pub(crate) fn cel(&self) -> PolicyCelConfig {
        PolicyCelConfig {
            hard_deadline: self.cel_deadline,
            max_in_flight: self.cel_max_in_flight,
        }
    }

    /// The remote template list and its timeout, when one is configured.
    pub(crate) fn templates_source(&self) -> Option<(&Url, Duration, RemoteMode)> {
        self.templates_url.as_ref().map(|url| {
            let mode = if self.templates_offline {
                RemoteMode::Offline
            } else {
                RemoteMode::Refresh
            };
            (url, self.templates_timeout, mode)
        })
    }
}

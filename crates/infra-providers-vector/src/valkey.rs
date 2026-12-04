//! Valkey (and Redis Stack) vector search over the Redis protocol: one `FT.SEARCH <index>
//! "*=>[KNN k @<vector field> $vec AS vector_distance]" PARAMS 2 vec <f32 little-endian bytes>
//! RETURN 2 <text field> vector_distance LIMIT 0 k DIALECT 2`, as the Python reference sends it.
//! The score of a hit is `1 - vector_distance`, the hits are ordered by it client-side (the
//! search engine refuses to sort on the KNN alias) and the document key is both the file id and
//! the file name.
//!
//! The endpoint is the deployment's `redis://host[:port]` (6379 by default); the host is judged
//! the way an HTTP host is (every IPv4 spelling normalised), every address it resolves to must
//! pass the deployment's address policy (an organization's deployment reaches public addresses
//! only), and the gateway connects to the checked address itself, so no second lookup can lead
//! elsewhere. The credential is the server's password. Only the commands in [`ALLOWED_COMMANDS`]
//! are ever issued. `rediss://` (TLS) is not served: the workspace's Redis client is built without
//! TLS, so such a deployment is refused as misconfigured (DESIGN-GAP).

use std::net::{IpAddr, SocketAddr};
use std::time::Instant;

use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_http::{PolicyViolation, UrlPolicy};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by};
use litellm_infra_providers_core::error::transport_error;
use litellm_infra_providers_core::search_only_vector_store;
use litellm_infra_providers_core::vector_search::{
    MAX_RESPONSE_BYTES, capabilities, checked_vector, hit, malformed, max_results, misconfigured,
    named_param, only, page, reference_name, refused, search_usage, vector_required,
};
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, DeploymentView, FrozenRequest, Provider, ProviderId,
    ProviderResourceRef, ResolvedCredentials, UnaryResult, UpstreamError, VectorQuery,
};
use litellm_protocol::vector_stores::{SearchRequest, SearchResponse, SearchResult};
use litellm_util::secret::SecretValue;
use redis::{ConnectionAddr, ErrorKind, IntoConnectionInfo, RedisConnectionInfo, RedisError};
use url::{Host, Url};

use crate::VectorDeps;

pub const PROVIDER_ID: &str = "valkey";
/// Deployment parameter: the hash field holding the text (default `text`).
pub const PARAM_TEXT_FIELD: &str = "valkey_text_field";
/// Deployment parameter: the vector field searched (default `embedding`).
pub const PARAM_EMBEDDING_FIELD: &str = "valkey_embedding_field";
/// The only commands the adapter issues.
pub const ALLOWED_COMMANDS: [&str; 1] = [SEARCH_COMMAND];
/// The name the password travels under in the deployment's credential.
pub const PASSWORD: &str = "password";
const SEARCH_COMMAND: &str = "FT.SEARCH";
const SCHEME: &str = "redis";
const DEFAULT_PORT: u16 = 6379;
const DEFAULT_TEXT_FIELD: &str = "text";
const DEFAULT_EMBEDDING_FIELD: &str = "embedding";
const DISTANCE_FIELD: &str = "vector_distance";

/// The Valkey vector store adapter.
pub struct ValkeyAdapter {
    global_policy: UrlPolicy,
}

impl ValkeyAdapter {
    pub fn new(deps: &VectorDeps) -> ValkeyAdapter {
        ValkeyAdapter {
            global_policy: deps.global_policy.clone(),
        }
    }
}

/// The command `name`, issued only when it is in [`ALLOWED_COMMANDS`].
fn command(name: &str) -> Result<redis::Cmd, UpstreamError> {
    if ALLOWED_COMMANDS.contains(&name) {
        Ok(redis::cmd(name))
    } else {
        tracing::error!(command = name, "valkey_command_refused");
        Err(refused())
    }
}

/// A field name that is safe inside the KNN expression: ASCII letters, digits and `_`.
fn plain_field(name: &str) -> Result<&str, UpstreamError> {
    let plain = !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
    if plain {
        Ok(name)
    } else {
        Err(misconfigured("valkey field name"))
    }
}

fn policy_refused(violation: PolicyViolation) -> UpstreamError {
    tracing::warn!(%violation, "valkey_address_refused");
    transport_error(&violation.into())
}

fn unreachable() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Connection,
        ..refused()
    }
}

/// The server's password of the deployment's credential; `None` when it has none. A credential
/// of another kind is refused.
fn password_of(credentials: &ResolvedCredentials) -> Result<Option<&SecretValue>, UpstreamError> {
    match credentials {
        ResolvedCredentials::None => Ok(None),
        ResolvedCredentials::Query { name, value } if name == PASSWORD => Ok(Some(value)),
        _ => {
            tracing::error!("vector_store_credential_kind_refused");
            Err(UpstreamError {
                class: UpstreamErrorClass::Auth,
                ..refused()
            })
        }
    }
}

impl ValkeyAdapter {
    /// The address connected to: the deployment's `redis://host[:port]`, every address the host
    /// resolves to checked by the deployment's address policy, the first one used.
    async fn target(&self, d: &DeploymentView<'_>) -> Result<SocketAddr, UpstreamError> {
        let base = d.base_url;
        let plain = base.scheme() == SCHEME
            && base.username().is_empty()
            && base.password().is_none()
            && base.query().is_none()
            && base.fragment().is_none()
            && matches!(base.path(), "" | "/");
        let host = base.host_str().filter(|_| plain);
        let Some(host) = host else {
            return Err(misconfigured("valkey endpoint"));
        };
        let port = base.port().unwrap_or(DEFAULT_PORT);
        let judged = Url::parse(&format!("http://{host}:{port}/"))
            .map_err(|_| misconfigured("valkey endpoint"))?;
        let policy = match d.row.owner_org {
            None => self.global_policy.clone(),
            Some(_) => UrlPolicy::public_only(),
        };
        policy.check_url(&judged).map_err(policy_refused)?;
        let addresses: Vec<SocketAddr> = match judged.host() {
            Some(Host::Ipv4(ip)) => vec![SocketAddr::new(IpAddr::V4(ip), port)],
            Some(Host::Ipv6(ip)) => vec![SocketAddr::new(IpAddr::V6(ip), port)],
            Some(Host::Domain(name)) => tokio::net::lookup_host((name, port))
                .await
                .map_err(|_| unreachable())?
                .collect(),
            None => Vec::new(),
        };
        for address in &addresses {
            policy.check_ip(address.ip()).map_err(policy_refused)?;
        }
        addresses.first().copied().ok_or_else(unreachable)
    }
}

/// A Redis failure: an authentication failure is the credential's, a failure to connect was not
/// sent, the rest happened after the command went out.
fn redis_failure(error: &RedisError, sent: bool) -> UpstreamError {
    let class = if matches!(error.kind(), ErrorKind::AuthenticationFailed) {
        UpstreamErrorClass::Auth
    } else if sent {
        UpstreamErrorClass::Server
    } else {
        UpstreamErrorClass::Connection
    };
    tracing::warn!(%error, sent, "valkey_search_failed");
    UpstreamError {
        class,
        sent,
        ..refused()
    }
}

fn text_of(value: &redis::Value) -> Option<String> {
    match value {
        redis::Value::BulkString(bytes) => String::from_utf8(bytes.clone()).ok(),
        redis::Value::SimpleString(text) => Some(text.clone()),
        redis::Value::VerbatimString { text, .. } => Some(text.clone()),
        _ => None,
    }
}

/// One document of the reply: its key and its returned fields.
fn document(
    key: &redis::Value,
    fields: &redis::Value,
    text_field: &str,
) -> Option<(f64, SearchResult)> {
    let key = text_of(key)?;
    let redis::Value::Array(fields) = fields else {
        return None;
    };
    let mut text = None;
    let mut distance = None;
    for pair in fields.chunks(2) {
        let [name, value] = pair else {
            return None;
        };
        let name = text_of(name)?;
        if name == text_field {
            text = Some(text_of(value)?);
        } else if name == DISTANCE_FIELD {
            distance = text_of(value)?.parse::<f64>().ok();
        }
    }
    let score = 1.0 - distance.filter(|distance| distance.is_finite())?;
    let found = hit(
        Some(key.clone()),
        Some(key),
        Some(score),
        Some(text.unwrap_or_default()),
        None,
    );
    Some((score, found))
}

/// The `FT.SEARCH` reply (`[total, key, [field, value, …], …]`) as a search page ordered by
/// score; any other shape, or more text than an answer may hold, fails closed.
fn answer_of(
    reply: &redis::Value,
    query: &str,
    text_field: &str,
) -> Result<SearchResponse, UpstreamError> {
    let unreadable = || {
        tracing::warn!(provider = PROVIDER_ID, "vector_store_answer_unreadable");
        malformed()
    };
    let redis::Value::Array(items) = reply else {
        return Err(unreadable());
    };
    let Some((redis::Value::Int(_), documents)) = items.split_first() else {
        return Err(unreadable());
    };
    let mut found = Vec::new();
    let mut bytes = 0_usize;
    for pair in documents.chunks(2) {
        let [key, fields] = pair else {
            return Err(unreadable());
        };
        let (score, result) = document(key, fields, text_field).ok_or_else(unreadable)?;
        bytes = bytes.saturating_add(serde_json::to_vec(&result).map_or(usize::MAX, |b| b.len()));
        if bytes > MAX_RESPONSE_BYTES {
            return Err(unreadable());
        }
        found.push((score, result));
    }
    found.sort_by(|(a, _), (b, _)| b.total_cmp(a));
    Ok(page(query, found.into_iter().map(|(_, result)| result).collect()))
}

impl ValkeyAdapter {
    async fn search(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, VectorQuery>,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let index = reference_name(store)?;
        let d = call.deployment;
        let request: &SearchRequest = &call.request.request;
        only(request, &[], &[])?;
        let k = max_results(request)?;
        let vector = checked_vector(&call.request.vector)?;
        let text_field =
            plain_field(named_param(d, PARAM_TEXT_FIELD)?.unwrap_or(DEFAULT_TEXT_FIELD))?;
        let embedding_field =
            plain_field(named_param(d, PARAM_EMBEDDING_FIELD)?.unwrap_or(DEFAULT_EMBEDDING_FIELD))?;
        let password = password_of(call.credentials)?;
        let address = self.target(d).await?;
        let mut settings = RedisConnectionInfo::default().set_skip_set_lib_name();
        if let Some(password) = password {
            settings = settings.set_password(password.expose());
        }
        let info = ConnectionAddr::Tcp(address.ip().to_string(), address.port())
            .into_connection_info()
            .map_err(|error| redis_failure(&error, false))?
            .set_redis_settings(settings);
        let client = redis::Client::open(info).map_err(|error| redis_failure(&error, false))?;
        let packed: Vec<u8> = vector.iter().flat_map(|value| value.to_le_bytes()).collect();
        let mut search = command(SEARCH_COMMAND)?;
        search
            .arg(index)
            .arg(format!("*=>[KNN {k} @{embedding_field} $vec AS {DISTANCE_FIELD}]"))
            .arg("PARAMS")
            .arg(2)
            .arg("vec")
            .arg(packed)
            .arg("RETURN")
            .arg(2)
            .arg(text_field)
            .arg(DISTANCE_FIELD)
            .arg("LIMIT")
            .arg(0)
            .arg(k)
            .arg("DIALECT")
            .arg(2);
        let deadline = attempt_deadline(
            Instant::now(),
            call.timeouts.total_non_stream,
            call.request_budget,
        );
        let reply = complete_by(
            async {
                let mut connection = client
                    .get_multiplexed_async_connection()
                    .await
                    .map_err(|error| redis_failure(&error, false))?;
                search
                    .query_async::<redis::Value>(&mut connection)
                    .await
                    .map_err(|error| redis_failure(&error, true))
            },
            deadline,
        )
        .await?;
        Ok((answer_of(&reply, &call.request.text, text_field)?, search_usage()))
    }
}

impl Provider for ValkeyAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        capabilities()
    }

    /// The key is the server's password.
    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        (!key.expose().is_empty()).then(|| ResolvedCredentials::Query {
            name: PASSWORD.to_owned(),
            value: SecretValue::new(key.expose()),
        })
    }
}

impl CostBoundProvider for ValkeyAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        crate::bound(d, req, price)
    }
}

search_only_vector_store!(ValkeyAdapter, embeds: true, required: &[], {
    fn searches_by_vector(&self) -> bool {
        true
    }

    fn search_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, SearchRequest>,
    ) -> UnaryResult<'a, SearchResponse> {
        vector_required()
    }

    fn search_vector_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, VectorQuery>,
    ) -> UnaryResult<'a, SearchResponse> {
        Box::pin(self.search(store, call))
    }
});

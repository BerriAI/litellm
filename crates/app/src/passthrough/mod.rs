//! HTTP passthrough (design §8.18.9): a request to a configured path is forwarded to the
//! endpoint's target with the gateway's credential injected and the caller's stripped. The call
//! has the Call lifecycle (authorize, admit, dispatch, settle) but no provider port: the target
//! is a URL, the egress is [`PassthroughUpstream`].

mod config;
mod forward;
mod routes;

use std::collections::BTreeSet;
use std::net::IpAddr;
use std::ops::Range;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::billing::{ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::meter::{InputUnit, Meter};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CredentialId, DeploymentId, ModelGroupId, OrgId, PassthroughEndpointId, RequestId,
};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::{Money, Quantity};
use litellm_domain::passthrough::acl::{PassthroughRouteAcl, permits};
use litellm_domain::passthrough::headers::{ProviderHeaderDecl, request_headers, response_headers};
use litellm_domain::passthrough::route::{HttpMethod, PassthroughRoute, suffix_of};
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::ratelimit::LimitCheck;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::billing::OperationKey;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::limits::{AuthFailureScope, RateLimiter};
use litellm_ports::passthrough::{
    EndpointAuth, FaultKind, PassthroughCredentials, PassthroughRepo, PassthroughUpstream,
    UpstreamFault, UpstreamRequest, UpstreamResponse, UpstreamScope,
};
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use url::Url;

use crate::admission::{AdmissionShape, CallPlan, PlannedOp};
use crate::auth::{AuthError, Principal};
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::inference::CallAdmission;
use crate::resources::{IdRewriter, ManagedResourceService};
use forward::{Charge, End, Forward, Ledger};

pub use config::{ConfigError, PassthroughConfigService, validate};
pub use litellm_ports::passthrough::EndpointAuth as Auth;
pub use routes::{Audience, Hit, RouteTable};

const GATEWAY_ID_MARK: &[u8] = b"-lgw_";
const ULID_LEN: usize = 26;
const MAX_PREFIX: usize = 16;
const MAX_REFERENCED_IDS: usize = 100;
const COST_HEADER: &str = "x-litellm-response-cost";
const TOKENS_HEADER: &str = "x-litellm-total-tokens";
const UNBOUNDABLE: Unboundable = Unboundable {
    unit: "passthrough_request",
    reason: "max_cost_per_request_missing",
};

/// A passthrough is counted in the request rate and takes a concurrency permit; it is judged
/// by the endpoint, not by a model group.
pub const PASSTHROUGH_SHAPE: AdmissionShape = AdmissionShape {
    counts_rpm: true,
    counts_tpm: false,
    counts_concurrency: true,
    billable: true,
    checks_model_access: false,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlatCost {
    pub per_request: Decimal,
    pub max_per_request: Option<Decimal>,
}

/// Where a passthrough request goes and under which rules.
#[derive(Debug, Clone)]
pub struct PassthroughTarget {
    pub id: PassthroughEndpointId,
    pub org: Option<OrgId>,
    pub route: PassthroughRoute,
    pub base: Url,
    pub credential: Option<CredentialId>,
    pub auth: EndpointAuth,
    pub cost: FlatCost,
    pub has_parser: bool,
    pub body_limit: usize,
    pub allow_streaming: bool,
    pub allowed_headers: BTreeSet<String>,
    pub provider_headers: ProviderHeaderDecl,
    /// The deployment a provider passthrough serves; the managed resources of a request are
    /// translated to its bindings. A configured endpoint has none and accepts no resource id.
    pub deployment: Option<DeploymentId>,
    /// The response fields that carry a resource id; one that is not of the request is withheld.
    pub response_id_fields: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassthroughConfig {
    pub default_body_limit: usize,
    pub builtin_routes_first: bool,
    pub acl_cache_ttl: Duration,
    pub settle_retries: u32,
}

pub enum Caller<'a> {
    Keyed(&'a Principal),
    Anonymous(IpAddr),
}

pub struct PassthroughRequest {
    pub method: HttpMethod,
    pub path: String,
    pub query: Option<String>,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
    pub request_id: RequestId,
    pub cancel: CancellationToken,
}

pub enum PassthroughBody {
    Complete(Bytes),
    Stream(BoxStream<'static, Result<Bytes, std::io::Error>>),
}

pub struct PassthroughResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub ratelimit: Option<RateLimitHeaders>,
    pub body: PassthroughBody,
}

impl std::fmt::Debug for PassthroughResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PassthroughResponse")
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnonymousVerdict {
    Admit,
    Limited { retry_after: Option<Duration> },
    Unavailable,
}

/// The per-IP request throttle of the endpoints that need no key.
pub trait AnonymousGate: Send + Sync {
    fn check(&self, ip: IpAddr) -> BoxFuture<'_, AnonymousVerdict>;
}

pub struct AnonymousThrottle<L: RateLimiter> {
    limiter: Arc<L>,
    per_minute: u64,
}

impl<L: RateLimiter> AnonymousThrottle<L> {
    pub fn new(limiter: Arc<L>, per_minute: u64) -> AnonymousThrottle<L> {
        AnonymousThrottle {
            limiter,
            per_minute,
        }
    }
}

impl<L: RateLimiter + 'static> AnonymousGate for AnonymousThrottle<L> {
    fn check(&self, ip: IpAddr) -> BoxFuture<'_, AnonymousVerdict> {
        Box::pin(async move {
            let scope = AuthFailureScope::PassthroughIp(ip);
            match self.limiter.hit_counter(&scope, self.per_minute).await {
                Ok(LimitCheck::Admit) => AnonymousVerdict::Admit,
                Ok(LimitCheck::LimitIsZero) => AnonymousVerdict::Limited { retry_after: None },
                Ok(LimitCheck::Rejected { retry_after_ms }) => AnonymousVerdict::Limited {
                    retry_after: retry_after_ms.map(Duration::from_millis),
                },
                Err(error) => {
                    tracing::warn!(%error, "the passthrough throttle is unavailable, refusing");
                    AnonymousVerdict::Unavailable
                }
            }
        })
    }
}

pub struct PassthroughParts {
    pub repo: Arc<dyn PassthroughRepo>,
    pub upstream: Arc<dyn PassthroughUpstream>,
    pub credentials: Arc<dyn PassthroughCredentials>,
    pub admission: Arc<dyn CallAdmission>,
    pub resources: Arc<ManagedResourceService>,
    pub snapshot: SnapshotHandle,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    pub gate: Arc<dyn AnonymousGate>,
    pub table: Arc<RouteTable>,
    pub tasks: TaskTracker,
    pub cfg: PassthroughConfig,
}

pub struct PassthroughService {
    p: PassthroughParts,
    acls: moka::future::Cache<ApiKeyId, Arc<PassthroughRouteAcl>>,
}

struct Prepared {
    url: Url,
    body: Bytes,
    headers: litellm_domain::passthrough::headers::UpstreamHeaders,
    credential_query: Option<(String, SecretValue)>,
    rewriter: Option<IdRewriter>,
}

fn is_gateway_id_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// The gateway ids a text holds, with where they stand. An id is `<prefix>-lgw_<ULID>` and
/// stands alone (no identifier character next to it).
fn gateway_ids(text: &[u8]) -> Vec<(Range<usize>, ManagedId)> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(offset) = text.get(from..).and_then(|rest| {
        rest.windows(GATEWAY_ID_MARK.len())
            .position(|w| w == GATEWAY_ID_MARK)
    }) {
        let mark = from + offset;
        from = mark + GATEWAY_ID_MARK.len();
        let mut start = mark;
        while start > 0
            && mark - start < MAX_PREFIX
            && text.get(start - 1).is_some_and(u8::is_ascii_lowercase)
        {
            start -= 1;
        }
        let end = from + ULID_LEN;
        let bounded = start == 0 || text.get(start - 1).is_none_or(|b| !is_gateway_id_char(*b));
        let closed = text.get(end).is_none_or(|b| !is_gateway_id_char(*b));
        if !bounded || !closed {
            continue;
        }
        if let Some(id) = text
            .get(start..end)
            .and_then(|c| std::str::from_utf8(c).ok())
            .and_then(|s| ManagedId::parse(s).ok())
        {
            found.push((start..end, id));
        }
    }
    found
}

fn replace_ids(
    text: &[u8],
    found: &[(Range<usize>, ManagedId)],
    mut with: impl FnMut(&ManagedId) -> Vec<u8>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut at = 0;
    for (range, id) in found {
        out.extend_from_slice(text.get(at..range.start).unwrap_or_default());
        out.extend_from_slice(&with(id));
        at = range.end;
    }
    out.extend_from_slice(text.get(at..).unwrap_or_default());
    out
}

fn encode_component(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            out.push(b);
        } else {
            out.extend_from_slice(format!("%{b:02X}").as_bytes());
        }
    }
    out
}

fn json_escaped(text: &str) -> Vec<u8> {
    let quoted = serde_json::to_string(text).unwrap_or_default();
    quoted
        .strip_prefix('"')
        .and_then(|q| q.strip_suffix('"'))
        .unwrap_or_default()
        .as_bytes()
        .to_vec()
}

fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn is_json(headers: &[(String, String)]) -> bool {
    header(headers, "content-type").is_some_and(|ct| {
        let media = ct
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        media == "application/json" || media.ends_with("+json")
    })
}

fn is_event_stream(headers: &[(String, String)]) -> bool {
    header(headers, "content-type")
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"))
}

fn wants_stream(req: &PassthroughRequest) -> bool {
    if header(&req.headers, "accept")
        .is_some_and(|a| a.to_ascii_lowercase().contains("text/event-stream"))
    {
        return true;
    }
    is_json(&req.headers)
        && req.body.windows(8).any(|w| w == b"\"stream\"")
        && serde_json::from_slice::<Value>(&req.body)
            .ok()
            .and_then(|v| v.get("stream").and_then(Value::as_bool))
            .unwrap_or(false)
}

fn reported_charge(headers: &[(String, String)], max: Option<Decimal>) -> Option<Money> {
    let cost = header(headers, COST_HEADER);
    let tokens = header(headers, TOKENS_HEADER);
    if cost.is_none() && tokens.is_none() {
        return None;
    }
    let amount = cost
        .and_then(|raw| Decimal::from_str(raw.trim()).ok())
        .filter(|d| !d.is_sign_negative() || d.is_zero())
        .map_or(Decimal::ZERO, |d| max.map_or(d, |m| d.min(m)));
    Some(Money::new(amount))
}

fn upstream_error(fault: UpstreamFault) -> AppError {
    let class = match fault.kind {
        FaultKind::Timeout => UpstreamErrorClass::Timeout,
        FaultKind::Policy | FaultKind::Connect | FaultKind::Request | FaultKind::Transport => {
            UpstreamErrorClass::Connection
        }
    };
    tracing::warn!(event = "passthrough_upstream_failed", kind = ?fault.kind, sent = fault.sent);
    AppError::Upstream(UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: fault.sent,
    })
}

fn bad_gateway(status: u16) -> AppError {
    AppError::Upstream(UpstreamError {
        class: UpstreamErrorClass::Server,
        status: Some(status),
        provider_code: None,
        retry_after: None,
        sent: true,
    })
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

fn origin_of(url: &Url) -> String {
    format!(
        "{}://{}:{}",
        url.scheme(),
        url.host_str().unwrap_or_default(),
        url.port_or_known_default().unwrap_or_default()
    )
}

/// The target with the caller's path and query below it. The origin never changes.
fn upstream_url(
    base: &Url,
    suffix: &[u8],
    query: Option<&[u8]>,
    skip_param: Option<&str>,
) -> Result<Url, AppError> {
    let mut url = base.clone();
    let suffix = std::str::from_utf8(suffix).map_err(|_| invalid("the path is not valid"))?;
    let path = format!("{}{}", base.path().trim_end_matches('/'), suffix);
    url.set_path(&path);
    url.set_fragment(None);
    let query = query
        .map(|q| String::from_utf8_lossy(q).into_owned())
        .map(|q| {
            q.split('&')
                .filter(|pair| !pair.is_empty())
                .filter(|pair| {
                    let key = pair.split_once('=').map_or(*pair, |(k, _)| k);
                    skip_param != Some(key)
                })
                .collect::<Vec<_>>()
                .join("&")
        })
        .filter(|q| !q.is_empty());
    url.set_query(query.as_deref());
    if url.origin() != base.origin() {
        return Err(AppError::Internal("the target origin changed"));
    }
    Ok(url)
}

impl PassthroughService {
    pub fn new(p: PassthroughParts) -> PassthroughService {
        let acls = moka::future::Cache::builder()
            .time_to_live(p.cfg.acl_cache_ttl)
            .max_capacity(100_000)
            .build();
        PassthroughService { p, acls }
    }

    pub fn table(&self) -> &Arc<RouteTable> {
        &self.p.table
    }

    async fn acl_of(&self, key: ApiKeyId) -> Result<Arc<PassthroughRouteAcl>, AppError> {
        if let Some(acl) = self.acls.get(&key).await {
            return Ok(acl);
        }
        let acl = self
            .p
            .repo
            .key_acl(key)
            .await
            .map_err(|error| {
                tracing::error!(event = "passthrough_acl_unavailable", %error);
                AppError::Admission(crate::admission::AdmissionFailure::PersistenceUnavailable)
            })?
            .ok_or(AppError::Auth(AuthError::Forbidden))?;
        let acl = Arc::new(acl);
        self.acls.insert(key, Arc::clone(&acl)).await;
        Ok(acl)
    }

    async fn authorize(
        &self,
        caller: &Caller<'_>,
        target: &PassthroughTarget,
    ) -> Result<(), AppError> {
        match caller {
            Caller::Keyed(principal) => {
                if target.org.is_some_and(|org| org != principal.org) {
                    return Err(AppError::NotFound);
                }
                if let Some(key) = principal.key {
                    let acl = self.acl_of(key).await?;
                    if !permits(&acl, &target.route.path) {
                        return Err(AppError::Auth(AuthError::Forbidden));
                    }
                }
                Ok(())
            }
            Caller::Anonymous(ip) => {
                if target.auth != EndpointAuth::None {
                    return Err(AppError::Auth(AuthError::Unauthenticated));
                }
                match self.p.gate.check(*ip).await {
                    AnonymousVerdict::Admit => Ok(()),
                    AnonymousVerdict::Limited { retry_after } => {
                        Err(AppError::EdgeRateLimited { retry_after })
                    }
                    AnonymousVerdict::Unavailable => Err(AppError::LimiterUnavailable),
                }
            }
        }
    }

    async fn injected(
        &self,
        target: &PassthroughTarget,
    ) -> Result<(Vec<(String, SecretValue)>, Option<(String, SecretValue)>), AppError> {
        let Some(credential) = target.credential else {
            return Ok((Vec::new(), None));
        };
        let resolved = self
            .p
            .credentials
            .resolve(target.org, credential, &origin_of(&target.base))
            .await
            .map_err(|refusal| {
                tracing::error!(event = "passthrough_credential_refused", endpoint = %target.id, %refusal);
                AppError::Internal("the endpoint credential is unavailable")
            })?;
        match resolved {
            ResolvedCredentials::Header { name, value } => {
                Ok((vec![(name.as_str().to_owned(), value)], None))
            }
            ResolvedCredentials::Query { name, value } => Ok((Vec::new(), Some((name, value)))),
            _ => Err(AppError::Internal(
                "the endpoint credential cannot be injected",
            )),
        }
    }

    /// The managed resources the request names, judged for the caller, and the request text with
    /// their provider ids.
    async fn translate(
        &self,
        caller: &Caller<'_>,
        target: &PassthroughTarget,
        req: &PassthroughRequest,
        suffix: &str,
    ) -> Result<(Vec<u8>, Option<Vec<u8>>, Bytes, Option<IdRewriter>), AppError> {
        let query = req.query.as_deref().map(str::as_bytes);
        let Caller::Keyed(principal) = caller else {
            return Ok((
                suffix.as_bytes().to_vec(),
                query.map(<[u8]>::to_vec),
                req.body.clone(),
                None,
            ));
        };
        let in_path = gateway_ids(suffix.as_bytes());
        let in_query = query.map(gateway_ids).unwrap_or_default();
        let in_body = gateway_ids(&req.body);
        let named: BTreeSet<String> = in_path
            .iter()
            .chain(&in_query)
            .chain(&in_body)
            .map(|(_, id)| id.as_str().to_owned())
            .collect();
        if named.is_empty() {
            return Ok((
                suffix.as_bytes().to_vec(),
                query.map(<[u8]>::to_vec),
                req.body.clone(),
                None,
            ));
        }
        if named.len() > MAX_REFERENCED_IDS {
            return Err(invalid("the request names too many resources"));
        }
        let deployment = target
            .deployment
            .ok_or_else(|| invalid("this endpoint does not accept resource ids"))?;
        let refs = self
            .p
            .resources
            .resolve_refs(&named.into_iter().collect::<Vec<_>>(), principal)
            .await?;
        if !refs.allows(deployment) {
            return Err(AppError::NotFound);
        }
        let rewriter = refs.rewriter_for(deployment);
        let provider_text = |id: &ManagedId, encode: bool, json: bool| -> Vec<u8> {
            match rewriter.to_provider(id.as_str()) {
                Ok(provider) if encode => encode_component(provider.expose()),
                Ok(provider) if json => json_escaped(provider.expose()),
                Ok(provider) => provider.expose().as_bytes().to_vec(),
                Err(_) => id.as_str().as_bytes().to_vec(),
            }
        };
        let path = replace_ids(suffix.as_bytes(), &in_path, |id| {
            provider_text(id, true, false)
        });
        let query = query.map(|q| replace_ids(q, &in_query, |id| provider_text(id, true, false)));
        let json = is_json(&req.headers);
        let body = replace_ids(&req.body, &in_body, |id| provider_text(id, false, json));
        Ok((path, query, Bytes::from(body), Some(rewriter)))
    }

    async fn prepare(
        &self,
        caller: &Caller<'_>,
        target: &PassthroughTarget,
        req: &PassthroughRequest,
        suffix: &str,
    ) -> Result<Prepared, AppError> {
        if !target.allow_streaming && wants_stream(req) {
            return Err(invalid("streaming is not enabled for this endpoint"));
        }
        let (path, query, body, rewriter) = self.translate(caller, target, req, suffix).await?;
        let (injected, credential_query) = self.injected(target).await?;
        let skip = credential_query.as_ref().map(|(name, _)| name.as_str());
        let url = upstream_url(&target.base, &path, query.as_deref(), skip)?;
        let headers = request_headers(
            &req.headers,
            &target.provider_headers,
            &target.allowed_headers,
            &injected,
            body.len(),
        );
        Ok(Prepared {
            url,
            body,
            headers,
            credential_query,
            rewriter,
        })
    }

    fn version(&self) -> Result<PriceVersion, AppError> {
        let snapshot = self.p.snapshot.load();
        let catalog = snapshot
            .global
            .active_catalog
            .as_ref()
            .ok_or(AppError::Admission(
                crate::admission::AdmissionFailure::NotReady,
            ))?;
        Ok(PriceVersion {
            catalog: catalog.id,
            overrides: OverridesRevision(snapshot.global.overrides_revision),
        })
    }

    fn plan(
        &self,
        target: &PassthroughTarget,
        key: OperationKey,
        version: PriceVersion,
    ) -> CallPlan {
        let cost = &target.cost;
        let (amount, unboundable) = match (target.has_parser, cost.max_per_request) {
            (true, None) => (Decimal::ZERO, Some(UNBOUNDABLE)),
            (true, Some(max)) => (max, None),
            (false, max) => (cost.per_request.max(max.unwrap_or_default()), None),
        };
        let request_meter = Meter::Input(InputUnit::Request);
        CallPlan {
            admit_effects: Vec::new(),
            served_group: ModelGroupId::new(target.id.ulid()),
            deployment: None,
            provider: None,
            tags: Vec::new(),
            requested_class: None,
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            input: InputTokens {
                uncached: 0,
                cache_read: 0,
            },
            max_output: 0,
            unboundable,
            n: 1,
            ops: vec![PlannedOp {
                key,
                role: OperationRole::Primary,
                parent: None,
                origin: UsageOrigin::User,
                resource: ResourceRef::Passthrough(target.id),
                contract: SettlementContract::Metered,
                charge: ChargePolicy::Billable,
                bound: UpperBound {
                    amount: Money::new(amount),
                    units: [(request_meter, Quantity::from_u64(1))].into(),
                    price_version: version,
                },
            }],
        }
    }

    async fn admit(
        &self,
        principal: &Principal,
        target: &PassthroughTarget,
        req: &PassthroughRequest,
    ) -> Result<(Ledger, RateLimitHeaders), AppError> {
        let version = self.version()?;
        let key = OperationKey {
            request_id: req.request_id,
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        };
        let plan = self.plan(target, key, version);
        let mut ticket = self
            .p
            .admission
            .admit(principal, PASSTHROUGH_SHAPE, plan)
            .await?;
        let op = ticket
            .operations()
            .iter()
            .find(|op| op.key == key)
            .cloned()
            .ok_or(AppError::Internal(
                "the passthrough operation was not admitted",
            ))?;
        if req.cancel.is_cancelled() {
            self.p.admission.abandon(ticket).await;
            return Err(AppError::Cancelled);
        }
        if let Err(error) = self.p.admission.dispatch(&mut ticket, &[key]).await {
            self.p.admission.abandon(ticket).await;
            return Err(error.into());
        }
        let headers = ticket.headers().clone();
        Ok((
            Ledger {
                admission: Arc::clone(&self.p.admission),
                ticket,
                op,
                version,
                endpoint: target.id,
                retries: self.p.cfg.settle_retries,
            },
            headers,
        ))
    }

    /// Serves one request of `target`.
    pub async fn call(
        &self,
        caller: Caller<'_>,
        target: &PassthroughTarget,
        req: PassthroughRequest,
    ) -> Result<PassthroughResponse, AppError> {
        let suffix = suffix_of(&target.route, &req.path).map_err(|_| AppError::NotFound)?;
        if req.body.len() > target.body_limit {
            return Err(AppError::PayloadTooLarge {
                limit_bytes: target.body_limit,
            });
        }
        self.authorize(&caller, target).await?;
        let prepared = self.prepare(&caller, target, &req, suffix).await?;
        let (ledger, ratelimit) = match &caller {
            Caller::Keyed(principal) => {
                let (ledger, headers) = self.admit(principal, target, &req).await?;
                (Some(ledger), Some(headers))
            }
            Caller::Anonymous(_) => (None, None),
        };
        let flat = Charge::Flat(Money::new(target.cost.per_request));
        let Prepared {
            url,
            body,
            headers,
            credential_query,
            rewriter,
        } = prepared;
        let request = UpstreamRequest {
            method: req.method,
            url,
            headers,
            credential_query,
            body,
            scope: if target.org.is_some() {
                UpstreamScope::Org
            } else {
                UpstreamScope::Global
            },
            bind_origin: target.credential.is_some(),
            endpoint: target.id,
        };
        let sent = tokio::select! {
            result = self.p.upstream.send(request) => Some(result),
            () = req.cancel.cancelled() => None,
        };
        match sent {
            Some(Ok(response)) => {
                self.respond(response, target, ledger, ratelimit, rewriter, flat)
                    .await
            }
            Some(Err(fault)) => {
                let end = if fault.sent {
                    End::Unknown
                } else {
                    End::NotInvoked
                };
                settle_now(ledger, end, flat).await;
                Err(upstream_error(fault))
            }
            None => {
                settle_now(ledger, End::Unknown, flat).await;
                Err(AppError::Cancelled)
            }
        }
    }

    async fn respond(
        &self,
        response: UpstreamResponse,
        target: &PassthroughTarget,
        ledger: Option<Ledger>,
        ratelimit: Option<RateLimitHeaders>,
        rewriter: Option<IdRewriter>,
        flat: Charge,
    ) -> Result<PassthroughResponse, AppError> {
        let UpstreamResponse {
            status,
            headers,
            body,
        } = response;
        let charge =
            reported_charge(&headers, target.cost.max_per_request).map_or(flat, Charge::Reported);
        if !target.allow_streaming && is_event_stream(&headers) {
            drop(body);
            settle_now(ledger, End::Unknown, charge).await;
            return Err(bad_gateway(status));
        }
        let out_headers = response_headers(&headers);
        let error_status = status >= 400;
        let rewriter = rewriter.filter(|_| is_json(&headers));
        let body = match rewriter {
            Some(rewriter) => {
                let bytes = self.buffered(body, target, status, &rewriter).await;
                match bytes {
                    Ok(bytes) => {
                        let end = if error_status {
                            End::UpstreamError
                        } else {
                            End::Completed
                        };
                        settle_now(ledger, end, charge).await;
                        PassthroughBody::Complete(bytes)
                    }
                    Err(error) => {
                        settle_now(ledger, End::Unknown, charge).await;
                        return Err(error);
                    }
                }
            }
            None => PassthroughBody::Stream(
                Forward::new(body, ledger, charge, error_status, self.p.tasks.clone()).boxed(),
            ),
        };
        Ok(PassthroughResponse {
            status,
            headers: out_headers,
            ratelimit,
            body,
        })
    }

    async fn buffered(
        &self,
        mut body: BoxStream<'static, Result<Bytes, UpstreamFault>>,
        target: &PassthroughTarget,
        status: u16,
        rewriter: &IdRewriter,
    ) -> Result<Bytes, AppError> {
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(upstream_error)?;
            if buf.len().saturating_add(chunk.len()) > target.body_limit {
                return Err(bad_gateway(status));
            }
            buf.extend_from_slice(&chunk);
        }
        let Ok(mut value) = serde_json::from_slice::<Value>(&buf) else {
            return Ok(Bytes::from(buf));
        };
        let fields: Vec<&str> = target
            .response_id_fields
            .iter()
            .map(String::as_str)
            .collect();
        rewriter.rewrite_response(&mut value, &fields);
        serde_json::to_vec(&value)
            .map(Bytes::from)
            .map_err(|_| AppError::Internal("response encoding"))
    }
}

async fn settle_now(ledger: Option<Ledger>, end: End, charge: Charge) {
    if let Some(ledger) = ledger {
        ledger.settle(end, charge).await;
    }
}

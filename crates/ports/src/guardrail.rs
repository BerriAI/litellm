//! Guardrail driver port (§8.20.1): one check interface for every vendor and local rule.

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{DriverFailure, GuardrailStatus};
use litellm_domain::guardrails::input::{GuardrailInput, InlineImage, RequestFacts};
use litellm_domain::guardrails::mounts::{MountCandidate, MountSource};
use litellm_domain::guardrails::retrieve::RetrieveTool;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{
    ApiKeyId, ContentFilterListId, GuardrailId, ModelGroupId, OrgId, ProjectId, RequestId, TeamId,
};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::platform::policy::pipeline::Pipeline;
use litellm_domain::usage::GuardrailUnitName;
use litellm_util::secret::SecretValue;

use crate::config::{GuardrailConfigRow, MountScope};
use crate::egress::Egress;
use crate::idempotency::IdempotencyKey;
use crate::integration::{ConfigError, RepoError, Visibility};
use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModeSet(u8);

fn bit(mode: Mode) -> u8 {
    match mode {
        Mode::PreCall => 1,
        Mode::PostCall => 1 << 1,
        Mode::DuringCall => 1 << 2,
        Mode::LoggingOnly => 1 << 3,
        Mode::PreMcpCall => 1 << 4,
        Mode::DuringMcpCall => 1 << 5,
        Mode::PostMcpCall => 1 << 6,
        Mode::RealtimeInputTranscription => 1 << 7,
    }
}

impl ModeSet {
    pub fn of(modes: &[Mode]) -> ModeSet {
        ModeSet(modes.iter().fold(0, |set, mode| set | bit(*mode)))
    }

    pub fn contains(self, mode: Mode) -> bool {
        self.0 & bit(mode) != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Capabilities {
    pub block: bool,
    pub mask: bool,
    pub modify: bool,
    pub route: bool,
    pub flag: bool,
    pub reversible_mask: bool,
    pub stream_incremental: bool,
    /// Asks the gateway to offer the model a retrieve tool for the texts it shortens
    /// (`GuardrailEdits::retrieval`).
    pub adds_tools: bool,
}

/// A guardrail instance with its secrets opened. `Debug` prints secret names only.
#[derive(Clone)]
pub struct ResolvedGuardrail {
    pub id: GuardrailId,
    pub driver: String,
    pub config: serde_json::Value,
    pub secrets: BTreeMap<String, SecretValue>,
}

impl fmt::Debug for ResolvedGuardrail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedGuardrail")
            .field("id", &self.id)
            .field("driver", &self.driver)
            .field("config", &self.config)
            .field("secrets", &self.secrets.keys().collect::<Vec<_>>())
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCallRequest {
    pub system: Option<String>,
    pub user: String,
    pub max_output_tokens: Option<u32>,
}

/// A model call whose user turn is images only: the model answers about what it sees under
/// `system`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageCallRequest {
    pub system: Option<String>,
    pub images: Vec<InlineImage>,
    pub max_output_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCallReply {
    pub text: String,
    pub tokens_in: u64,
    pub tokens_out: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbedReply {
    pub vectors: Vec<Vec<f32>>,
    pub tokens_in: u64,
}

/// One yes/no question put to a decisions model about a text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredicateQuestion {
    pub name: String,
    pub instructions: String,
}

/// The answers to the questions of one decisions call, in the order they were asked. A question
/// whose answer is not a probability between 0 and 1 for that same question is `None`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecideReply {
    pub probabilities: Vec<Option<f64>>,
    pub tokens_in: u64,
    pub tokens_out: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ModelCallError {
    #[error("model group unavailable")]
    Unavailable,
    #[error("model call timed out")]
    Timeout,
    #[error("model call rejected")]
    Rejected,
}

/// How LLM-backed drivers reach a model: through the gateway's own routing and billing, never
/// through an unmetered client.
pub trait ModelCaller: Send + Sync {
    fn call<'a>(
        &'a self,
        group: &'a str,
        req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>>;

    /// A chat call whose user turn is the images of `req`, answered in text. A caller that has
    /// no multimodal route refuses.
    fn call_with_images<'a>(
        &'a self,
        _group: &'a str,
        _req: ImageCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }

    /// One embedding per input, in order. A caller that has no embedding route refuses.
    fn embed<'a>(
        &'a self,
        _group: &'a str,
        _inputs: Vec<String>,
    ) -> BoxFuture<'a, Result<EmbedReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }

    /// The answers of a decisions model to `questions` about `text`. A caller that has no
    /// decisions route refuses.
    fn decide<'a>(
        &'a self,
        _group: &'a str,
        _text: String,
        _questions: Vec<PredicateQuestion>,
    ) -> BoxFuture<'a, Result<DecideReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }
}

/// The units a vendor bills one check for: a count per started `per_unit` characters of the
/// inspected text, or per image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitBasis {
    Chars { per_unit: NonZeroU64 },
    Images,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitRule {
    pub unit: GuardrailUnitName,
    pub basis: UnitBasis,
}

/// How a driver that costs money is metered. The catalog entry `provider`/`model` (mode
/// `guardrail`) prices the units. `free_on_failure` is the driver's contract that a check that
/// failed was not billed. A driver that calls models declares a `Metering` (with no `units` when
/// the model calls are its only cost) so that its `pre_call` check runs after admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Metering {
    pub provider: String,
    pub model: String,
    pub units: Vec<UnitRule>,
    pub in_spend: bool,
    pub free_on_failure: bool,
    /// Prices per unit laid over the catalog's, everywhere the check is priced. A driver states
    /// here only a price its contract fixes (a free tier's explicit 0.0, ruling 14); the runner
    /// lays the instance's config `price_override` (design §8.20.5) over it, so the override wins.
    pub unit_prices: BTreeMap<GuardrailUnitName, litellm_domain::money::UnitPrice>,
}

/// Why a driver states that its checks cost the tenant nothing (ruling 120).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unmetered {
    /// The check runs inside the gateway; no vendor is called.
    InProcess,
    /// The vendor does not charge for the call (a free API, stated by its pricing page).
    FreeVendorApi,
    /// The operator bears the vendor's charge under its own contract or its own deployment of the
    /// vendor's service, as ruling 68 is for vector-store ingest; nothing is billed to tenants.
    OperatorBorne,
}

/// What a driver states a check costs: metered catalog units, or why it is unmetered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriverMetering {
    Metered(Metering),
    Unmetered(Unmetered),
}

impl DriverMetering {
    /// The metering of a check that costs money; `None` for one stated unmetered.
    pub fn metered(self) -> Option<Metering> {
        match self {
            DriverMetering::Metered(metering) => Some(metering),
            DriverMetering::Unmetered(_) => None,
        }
    }
}

/// The units one check was billed, reported by the driver from the vendor's answer, and whether
/// the runner handed the check to the driver at all.
#[derive(Debug, Default)]
pub struct UnitMeter {
    units: Mutex<BTreeMap<GuardrailUnitName, u64>>,
    called: AtomicBool,
}

impl UnitMeter {
    pub fn report(&self, unit: GuardrailUnitName, count: u64) {
        let mut units = self.units.lock().unwrap_or_else(PoisonError::into_inner);
        let total = units.entry(unit).or_default();
        *total = total.saturating_add(count);
    }

    pub fn take(&self) -> BTreeMap<GuardrailUnitName, u64> {
        std::mem::take(&mut *self.units.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub fn mark_called(&self) {
        self.called.store(true, Ordering::Release);
    }

    pub fn called(&self) -> bool {
        self.called.load(Ordering::Acquire)
    }
}

/// The longest token a [`PiiVault`] hands out, so a stream that holds this many characters back
/// can always find a token split across chunks.
pub const MAX_TOKEN_CHARS: usize = 72;
const VAULT_MAX_ENTRIES: usize = 10_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum VaultError {
    #[error("the vault holds as many tokens as one request may have")]
    Full,
    #[error("the entity name does not make a token the stream can hold back")]
    TokenTooLong,
}

/// A stretch of text that is a vault token, and the value the request had there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultSpan {
    pub start: usize,
    pub end: usize,
    pub original: String,
}

#[derive(Default)]
struct VaultState {
    by_token: BTreeMap<String, String>,
    by_entity: BTreeMap<String, BTreeMap<String, String>>,
    session: Option<String>,
}

/// What a request was masked with, so its response can be restored: token to the original text.
/// One vault belongs to one request and is shared by its pre call, post call and stream
/// checks. It lives in memory only: `Debug` prints a count, and nothing in it reaches a log, a
/// verdict row or a metric.
#[derive(Clone, Default)]
pub struct PiiVault(Arc<Mutex<VaultState>>);

impl fmt::Debug for PiiVault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PiiVault")
            .field("tokens", &self.state().by_token.len())
            .finish()
    }
}

impl PiiVault {
    fn state(&self) -> std::sync::MutexGuard<'_, VaultState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The token for `original` found as `entity`: the same text under the same entity always
    /// gets the same token, a new one gets the next number.
    pub fn token_for(&self, entity: &str, original: &str) -> Result<String, VaultError> {
        let mut state = self.state();
        if let Some(token) = state
            .by_entity
            .get(entity)
            .and_then(|originals| originals.get(original))
        {
            return Ok(token.clone());
        }
        if state.by_token.len() >= VAULT_MAX_ENTRIES {
            return Err(VaultError::Full);
        }
        let token = format!("<{entity}_{}>", state.by_token.len() + 1);
        if entity.is_empty() || token.chars().count() > MAX_TOKEN_CHARS {
            return Err(VaultError::TokenTooLong);
        }
        state.by_token.insert(token.clone(), original.to_owned());
        state
            .by_entity
            .entry(entity.to_owned())
            .or_default()
            .insert(original.to_owned(), token.clone());
        Ok(token)
    }

    pub fn is_empty(&self) -> bool {
        self.state().by_token.is_empty()
    }

    /// The id under which a vendor that keeps the token mapping itself holds this request's
    /// values: minted at the first call, unguessable, never taken from the caller, and the same
    /// for the pre call, post call and stream checks of the request.
    pub fn session_id(&self) -> String {
        self.state()
            .session
            .get_or_insert_with(|| format!("litellm-{}-{}", ulid::Ulid::new(), ulid::Ulid::new()))
            .clone()
    }

    /// The id [`PiiVault::session_id`] minted, or `None` while no check of this request has
    /// stored anything at a vendor.
    pub fn minted_session_id(&self) -> Option<String> {
        self.state().session.clone()
    }

    /// The tokens in `window`, leftmost first and the longest where several start together;
    /// a token that overlaps an earlier one is dropped.
    pub fn spans(&self, window: &str) -> Vec<VaultSpan> {
        let state = self.state();
        let mut found: Vec<VaultSpan> = state
            .by_token
            .iter()
            .flat_map(|(token, original)| {
                window
                    .match_indices(token.as_str())
                    .map(|(start, hit)| VaultSpan {
                        start,
                        end: start + hit.len(),
                        original: original.clone(),
                    })
            })
            .collect();
        drop(state);
        found.sort_by_key(|span| (span.start, std::cmp::Reverse(span.end)));
        let mut last_end = 0;
        found.retain(|span| {
            let keep = span.start >= last_end;
            if keep {
                last_end = span.end;
            }
            keep
        });
        found
    }

    /// `text` with every token put back to the value the request had.
    pub fn restore(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut at = 0;
        for span in self.spans(text) {
            out.push_str(text.get(at..span.start).unwrap_or_default());
            out.push_str(&span.original);
            at = span.end;
        }
        out.push_str(text.get(at..).unwrap_or_default());
        out
    }
}

pub struct GuardrailCx<'a> {
    pub cfg: &'a ResolvedGuardrail,
    pub mode: Mode,
    pub input: &'a GuardrailInput,
    pub request: &'a RequestFacts,
    pub now: jiff::Timestamp,
    pub egress: &'a dyn Egress,
    pub models: &'a dyn ModelCaller,
    pub units: &'a UnitMeter,
    pub vault: &'a PiiVault,
}

pub trait GuardrailDriver: Send + Sync {
    fn name(&self) -> &'static str;

    fn supported_modes(&self) -> ModeSet;

    fn capabilities(&self) -> Capabilities;

    /// The most characters of input the driver judges in bounded time when the instance sets no
    /// `max_input_chars`; a larger input follows the instance's `on_oversize` (fail closed by
    /// default). `None` leaves the input unbounded.
    fn default_max_input_chars(&self) -> Option<usize> {
        None
    }

    /// What a check of the instance costs. Every driver states it, there is no default, so a new
    /// driver is never silently unbilled (ruling 120): a per-unit priced vendor meters catalog
    /// units, any other driver says why it is unmetered.
    fn metering(&self, cfg: &ResolvedGuardrail) -> DriverMetering;

    /// Whether the instance masks the request into the request's [`PiiVault`] and puts the values
    /// back in the response, instead of checking the response.
    fn restores(&self, _cfg: &ResolvedGuardrail) -> bool {
        false
    }

    /// The retrieve tool the instance asks the gateway to offer for the texts it shortens, when it
    /// is configured to and its driver declares `adds_tools`.
    fn retrieve_tool(&self, _cfg: &ResolvedGuardrail) -> Option<RetrieveTool> {
        None
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>>;

    fn validate<'a>(&'a self, cfg: &'a ResolvedGuardrail)
    -> BoxFuture<'a, Result<(), ConfigError>>;
}

/// The request facts a policy attachment can match on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResolveCtx {
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
    pub key: Option<ApiKeyId>,
    pub model_group: Option<ModelGroupId>,
    pub tags: Vec<String>,
    pub policy: PolicyFacts,
}

/// What the policy engine reads of a request beyond the entities it names (§8.23.2).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PolicyFacts {
    pub key_alias: Option<String>,
    pub model: Option<String>,
    pub route: Option<String>,
    pub metadata: serde_json::Map<String, serde_json::Value>,
    /// The policies attached directly to the caller's key, project, team and user.
    pub direct: Vec<String>,
    /// The `policies` of the request body.
    pub requested: Vec<String>,
    /// Whether the caller holds `policy:test`, which a `policy_<uuid>` entry needs.
    pub may_test: bool,
}

/// A policy's pipeline with the guardrails its steps name, by name. A name that is not in the
/// configuration is absent: its step cannot run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelinePlan {
    pub policy: String,
    pub pipeline: Pipeline,
    pub guardrails: BTreeMap<String, GuardrailId>,
}

/// One policy that applies to a request: why it applies, and the guardrails it mounts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyAttachment {
    pub policy: String,
    pub via: String,
    pub mounts: Vec<MountCandidate>,
    pub pipeline: Option<PipelinePlan>,
}

/// Why the policies of a request cannot be collected. No variant carries request content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PolicyFailure {
    #[error("a policy that applies cannot be resolved")]
    Unresolvable,
    #[error("the request names a policy that does not exist")]
    UnknownPolicy,
    #[error("a policy version can only be named by a caller that may test policies")]
    TestForbidden,
    #[error("feature `{}` requires a license", feature.id())]
    LicenseRequired { feature: FeatureId },
}

pub trait PolicySource: Send + Sync {
    fn attachments<'a>(
        &'a self,
        ctx: &'a ResolveCtx,
    ) -> BoxFuture<'a, Result<Vec<PolicyAttachment>, PolicyFailure>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RoutePinError {
    #[error("route pin store unavailable")]
    Unavailable,
    #[error("route pin is corrupt")]
    Corrupt,
}

/// The model group a `Route` verdict pinned a session to (§8.20.3 `sticky_session_routing`).
/// Keys are per organization, so one tenant's session id never reaches another's pin.
pub trait RoutePins: Send + Sync {
    fn get<'a>(
        &'a self,
        org: OrgId,
        session: &'a str,
    ) -> BoxFuture<'a, Result<Option<ModelGroupId>, RoutePinError>>;

    fn set<'a>(
        &'a self,
        org: OrgId,
        session: &'a str,
        group: ModelGroupId,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), RoutePinError>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailCreateOutcome {
    Created,
    /// The idempotency key was used before with the same request: nothing was written.
    Replayed(GuardrailId),
}

/// Where the management side of guardrail instances reads and writes (§8.22.6). Every write is one
/// transaction that carries its audit record and bumps the configuration revision of the
/// instance's scope, so the data plane sees it.
pub trait GuardrailAdminRepo: Send + Sync {
    fn by_id(
        &self,
        id: GuardrailId,
    ) -> BoxFuture<'_, Result<Option<GuardrailConfigRow>, RepoError>>;

    /// Instances in id order after `after`, narrowed to what `visible` can reach; the caller
    /// still authorizes each row.
    fn page<'a>(
        &'a self,
        visible: &'a Visibility,
        after: Option<GuardrailId>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<GuardrailConfigRow>, RepoError>>;

    /// `Conflict` when the name is taken in the owner's namespace. With an idempotency key the
    /// key's record is taken in the same transaction: the same request answers `Replayed`
    /// without writing, another request is `IdempotencyMismatch`.
    fn create_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a GuardrailConfigRow,
        idem: Option<&'a IdempotencyKey>,
    ) -> BoxFuture<'a, Result<GuardrailCreateOutcome, RepoError>>;

    /// Replaces the row when the stored version is `row.version` and stores `row.version + 1`;
    /// `Conflict` when the version moved or the name is taken.
    fn update_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        action: &'static str,
        row: &'a GuardrailConfigRow,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn delete_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a GuardrailConfigRow,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn mounts(&self, id: GuardrailId) -> BoxFuture<'_, Result<Vec<MountScope>, RepoError>>;

    fn replace_mounts_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a GuardrailConfigRow,
        scopes: &'a [MountScope],
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// The organization of the entity a mount names, read from the stored rows: `None` when the
    /// entity does not exist, `Some(None)` for a gateway-wide model group or deployment.
    fn mount_owner(
        &self,
        scope: MountScope,
    ) -> BoxFuture<'_, Result<Option<Option<OrgId>>, RepoError>>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContentFilterListRow {
    pub id: ContentFilterListId,
    pub owner_org: Option<OrgId>,
    pub kind: String,
    pub name: String,
    pub content: Vec<u8>,
    pub sha256: String,
}

/// Where uploaded blocked-word and category files are kept (§8.22.6). A write is one
/// transaction that carries its audit record.
pub trait ContentFilterListRepo: Send + Sync {
    fn by_id(
        &self,
        id: ContentFilterListId,
    ) -> BoxFuture<'_, Result<Option<ContentFilterListRow>, RepoError>>;

    /// Lists in id order after `after`, narrowed to what `visible` can reach; the caller still
    /// authorizes each row.
    fn page<'a>(
        &'a self,
        visible: &'a Visibility,
        after: Option<ContentFilterListId>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<ContentFilterListRow>, RepoError>>;

    fn create_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a ContentFilterListRow,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn delete_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a ContentFilterListRow,
    ) -> BoxFuture<'a, Result<(), RepoError>>;
}

/// The files that ship with the gateway: content filter categories, policy templates and the
/// airline list. Read only.
pub trait ContentFilterCatalog: Send + Sync {
    fn categories(&self) -> Vec<&'static str>;
    fn category(&self, name: &str) -> Option<&'static str>;
    fn templates(&self) -> Vec<&'static str>;
    fn template(&self, name: &str) -> Option<&'static str>;
    fn major_airlines(&self) -> &'static str;
    /// Whether `text` is a category file the content filter driver would load.
    fn check_category(&self, name: &str, text: &str) -> Result<(), String>;
}

/// Inclusive day range of a usage read; a missing end means the default window of the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UsageWindow {
    pub from: Option<jiff::civil::Date>,
    pub to: Option<jiff::civil::Date>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UsageTotals {
    pub count: u64,
    pub duration_ms_sum: u64,
    pub score_sum: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UsageBucket {
    pub guardrail: GuardrailId,
    pub decision: String,
    pub totals: UsageTotals,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UsageDayBucket {
    pub day: jiff::civil::Date,
    pub decision: String,
    pub totals: UsageTotals,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResultLogRow {
    pub created_micros: i64,
    pub request_id: RequestId,
    pub guardrail: GuardrailId,
    pub mode: String,
    pub status: String,
    pub duration_ms: u32,
    pub cost: String,
    pub org: OrgId,
    pub team: Option<TeamId>,
}

/// Position after the last row of a log page, in the order of the primary key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResultLogCursor {
    pub created_micros: i64,
    pub request_id: RequestId,
    pub guardrail: GuardrailId,
    pub mode: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResultLogFilter {
    pub guardrail: Option<GuardrailId>,
    pub request: Option<RequestId>,
}

/// Reads of the guardrail rollups and results, narrowed to the organizations `visible` reaches.
pub trait GuardrailUsageRepo: Send + Sync {
    fn overview<'a>(
        &'a self,
        visible: &'a Visibility,
        window: UsageWindow,
    ) -> BoxFuture<'a, Result<Vec<UsageBucket>, RepoError>>;

    fn daily<'a>(
        &'a self,
        visible: &'a Visibility,
        guardrail: GuardrailId,
        window: UsageWindow,
    ) -> BoxFuture<'a, Result<Vec<UsageDayBucket>, RepoError>>;

    fn results<'a>(
        &'a self,
        visible: &'a Visibility,
        filter: &'a ResultLogFilter,
        window: UsageWindow,
        after: Option<&'a ResultLogCursor>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<ResultLogRow>, RepoError>>;
}

/// What one guardrail check of one request ended with. It carries ids, the status, billed units
/// and the mount sources, never the checked text or what the check found in it.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardrailVerdict {
    pub request: RequestId,
    pub guardrail: GuardrailId,
    pub mode: Mode,
    pub status: GuardrailStatus,
    pub took_ms: u64,
    pub units: BTreeMap<String, u64>,
    pub sources: Vec<MountSource>,
    pub score: Option<f64>,
    pub org: OrgId,
    pub team: TeamId,
}

impl GuardrailVerdict {
    /// The metadata of the `guardrail_verdict` event row; `at_micros` is when the check ended.
    pub fn to_metadata(&self, at_micros: i64) -> serde_json::Value {
        serde_json::json!({
            "request_id": self.request.ulid().to_string(),
            "guardrail_id": self.guardrail.ulid().to_string(),
            "mode": self.mode.name(),
            "status": self.status.as_str(),
            "duration_ms": self.took_ms,
            "units": self.units,
            "sources": self.sources.iter().map(MountSource::as_str).collect::<Vec<_>>(),
            "score": self.score,
            "at_micros": at_micros,
        })
    }

    /// Reads a verdict back from event metadata, with the organization and team of the event
    /// row. `None` when the metadata is not a verdict this version wrote.
    pub fn from_metadata(
        metadata: &serde_json::Value,
        org: OrgId,
        team: TeamId,
    ) -> Option<(GuardrailVerdict, i64)> {
        let text = |key: &str| metadata.get(key)?.as_str();
        let verdict = GuardrailVerdict {
            request: RequestId::from_ulid(text("request_id")?.parse().ok()?),
            guardrail: GuardrailId::new(text("guardrail_id")?.parse().ok()?),
            mode: text("mode")?.parse().ok()?,
            status: text("status")?.parse().ok()?,
            took_ms: metadata.get("duration_ms")?.as_u64()?,
            units: metadata
                .get("units")?
                .as_object()?
                .iter()
                .map(|(unit, count)| Some((unit.clone(), count.as_u64()?)))
                .collect::<Option<_>>()?,
            sources: metadata
                .get("sources")?
                .as_array()?
                .iter()
                .map(|source| source.as_str()?.parse().ok())
                .collect::<Option<_>>()?,
            score: metadata.get("score").and_then(serde_json::Value::as_f64),
            org,
            team,
        };
        Some((verdict, metadata.get("at_micros")?.as_i64()?))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("guardrail verdict was not written: {0}")]
pub struct VerdictWriteError(pub String);

/// Records a verdict after the request it belongs to has settled. Usage is best-effort: the
/// write is not part of the settlement transaction, so a crash between the two loses the row
/// and billing stays the atomic record of what a check cost.
pub trait GuardrailVerdictWriter: Send + Sync {
    fn write<'a>(
        &'a self,
        verdict: &'a GuardrailVerdict,
    ) -> BoxFuture<'a, Result<(), VerdictWriteError>>;
}

/// Stores the verdicts the `guardrail_logging` consumer reads from the event log: one
/// `guardrail_results` row each and the `guardrail_rollups` counters, in one transaction.
pub trait GuardrailResultSink: Send + Sync {
    fn store<'a>(
        &'a self,
        verdicts: &'a [(GuardrailVerdict, i64)],
    ) -> BoxFuture<'a, Result<(), RepoError>>;
}

//! Price overrides, cost adjustments and the cost estimate of the management API (design §8.8,
//! §8.11.4).
//!
//! The price override versions are one document for the whole gateway. A gateway-wide entry changes
//! what every tenant is billed for the model, so writes of those and of cost adjustments are the
//! platform's (`pricing:write` checked at a global target). An organization administrator writes
//! entries of its own organization only: they price that organization's private deployments, never
//! a platform deployment, so an organization cannot lower what it pays on platform models; another
//! organization's entries do not exist for it. The estimate prices usage under a catalog version
//! and an override revision, with the cost adjustment that applies, and writes nothing; any
//! signed-in caller may ask.

use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::cost::apply::{CostBreakdown, PricingContext, apply};
use litellm_domain::cost::backfill::{
    CostAdjustments, ORG_PRICES_KEY, parse_model_prices, parse_org_prices,
};
use litellm_domain::cost::lower::lower_override_entry;
use litellm_domain::cost::price::Markup;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, EventId, ModelGroupId, OrgId, TeamId};
use litellm_domain::usage::Usage;
use litellm_ports::catalog::{CatalogStore, CatalogStoreError, DocKind};
use litellm_ports::clock::{Clock, IdGen};
pub use litellm_ports::pricing_admin::{
    AdjustmentTarget, CostAdjustment, CostAdjustmentPatch, OverrideDocument,
};
use litellm_ports::pricing_admin::{
    CostAdjustmentRepo, EntryChange, NewCostAdjustment, PriceOverrideRepo, PricingAdminError,
};
use litellm_ports::prompt_cache::ObservationScope;
use litellm_ports::tenancy::Actor;
use rust_decimal::Decimal;
use serde_json::{Map, Value};
use std::sync::Arc;
use ulid::Ulid;

use super::failure::{AdminFailure, FieldError};
use super::tenancy::audit_entry;
use crate::inference::PromptCacheObservations;

/// The entries the sandbox profile prices live under; the sandbox writer owns them.
const RESERVED_KEY_PREFIX: &str = "sandbox_profile/";
const MAX_KEY_BYTES: usize = 200;
const MAX_PROVIDER_BYTES: usize = 64;

pub(crate) fn field(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

/// How a repository error reaches the API; a persistence failure is logged and never leaves.
pub(super) fn pricing_failure(error: PricingAdminError) -> AdminFailure {
    match error {
        PricingAdminError::NotFound => AdminFailure::NotFound,
        PricingAdminError::AlreadyExists => field("key", "an entry of this key exists already"),
        PricingAdminError::VersionConflict
        | PricingAdminError::NotActive
        | PricingAdminError::NoPrevious => AdminFailure::VersionConflict,
        PricingAdminError::Invalid { path, reason } => field(path, &reason),
        PricingAdminError::KindMismatch => field("doc_kind", "the version is of another kind"),
        PricingAdminError::Persistence(cause) => {
            tracing::error!(%cause, "a pricing read or write failed");
            AdminFailure::Persistence
        }
    }
}

/// The platform-wide permission to read or write prices: checked at a global target, which no
/// organization-scoped grant reaches.
pub(crate) fn permit_global(actor: &Actor, action: Action) -> Result<(), AdminFailure> {
    match authorize(&actor.subject, &action, &Target::default()) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(AdminFailure::Forbidden),
    }
}

/// The permission to read or write the price overrides of `org`, or the gateway-wide ones when
/// `None`. An organization the caller cannot read prices of does not exist for it (404 on every
/// verb); one it can read but not write is refused.
fn permit_scope(actor: &Actor, action: Action, org: Option<OrgId>) -> Result<(), AdminFailure> {
    let Some(org) = org else {
        return permit_global(actor, action);
    };
    let target = Target {
        org: Some(org),
        ..Target::default()
    };
    let allowed =
        |action: &Action| matches!(authorize(&actor.subject, action, &target), Decision::Allow);
    if !allowed(&Action::Read(AdminResource::Pricing)) {
        return Err(AdminFailure::NotFound);
    }
    if allowed(&action) {
        Ok(())
    } else {
        Err(AdminFailure::Forbidden)
    }
}

fn valid_key(key: &str) -> Result<(), AdminFailure> {
    if key.is_empty() || key.len() > MAX_KEY_BYTES || key.chars().any(char::is_control) {
        return Err(field(
            "key",
            "must be 1 to 200 characters without control characters",
        ));
    }
    if key.starts_with(RESERVED_KEY_PREFIX) {
        return Err(field(
            "key",
            "the prefix is reserved for sandbox profile prices",
        ));
    }
    Ok(())
}

/// An entry is accepted only when it lowers as a catalog entry does: a price field that does not
/// parse never reaches the document, where it would price nothing.
fn check_entry(fields: &Map<String, Value>) -> Result<(), String> {
    if fields.is_empty() {
        return Err("the entry has no price field".to_owned());
    }
    lower_override_entry(fields)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

fn valid_provider(provider: &str) -> bool {
    !provider.is_empty()
        && provider.len() <= MAX_PROVIDER_BYTES
        && provider.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-')
        })
}

fn check_rates(margin: Decimal, discount: Decimal) -> Result<(), AdminFailure> {
    if margin.is_sign_negative() {
        return Err(field("margin", "must not be negative"));
    }
    if discount.is_sign_negative() || discount >= Decimal::ONE {
        return Err(field("discount", "must be at least 0 and below 1"));
    }
    Ok(())
}

/// A cost adjustment as a caller states it.
#[derive(Debug, Clone, PartialEq)]
pub struct AdjustmentDraft {
    pub provider: Option<String>,
    pub model_group: Option<ModelGroupId>,
    pub margin: Decimal,
    pub discount: Decimal,
    pub effective_from: jiff::Timestamp,
    pub effective_to: Option<jiff::Timestamp>,
}

/// One entry of the override document as listed.
#[derive(Debug, Clone, PartialEq)]
pub struct OverrideEntry {
    pub key: String,
    pub price: Map<String, Value>,
}

/// A page of override entries from the newest revision.
#[derive(Debug, Clone, PartialEq)]
pub struct OverridePage {
    pub revision: u64,
    pub items: Vec<OverrideEntry>,
}

/// The price version a caller asks the estimate to use instead of the newest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestedVersion {
    pub catalog: Option<CatalogVersionId>,
    pub overrides: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EstimateRequest {
    /// The catalog name of the model, or its name under `provider`.
    pub model: String,
    pub provider: Option<String>,
    pub usage: Usage,
    pub at: Option<jiff::Timestamp>,
    pub version: RequestedVersion,
    /// The model group the call would go to; a cost adjustment of the group applies when set.
    pub model_group: Option<ModelGroupId>,
    /// Prices a private deployment of this organization, under its own price overrides; the
    /// caller must be able to read the organization's prices.
    pub org: Option<OrgId>,
    /// Predicts the prompt-cache state of the request from what the provider reported for it.
    pub cache_prediction: Option<CachePredictionAsk>,
}

/// The request whose Anthropic prompt-cache prefix a prediction is asked for. The observations
/// are the owner team's: the estimate's `org` and this `team` are the key scope, and the caller
/// must be able to read the prices of both.
#[derive(Debug, Clone, PartialEq)]
pub struct CachePredictionAsk {
    pub team: TeamId,
    pub deployment: DeploymentId,
    /// The native Anthropic messages request the next call would send.
    pub request: Value,
}

/// What the observations say about the cache of a deployment for the asked request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachePrediction {
    /// The input tokens expected to be read from the cache; `0` without a live observation.
    pub cached_tokens_expected: u64,
    /// When the observed cache entry expires; `None` without a live observation.
    pub expires_at_ms: Option<i64>,
    pub deployment: DeploymentId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    pub breakdown: CostBreakdown,
    pub price_version: PriceVersion,
    /// The cost adjustment the amounts carry, when one applies.
    pub adjustment: Option<Markup>,
    /// Present when a prediction was asked for and the observations could be read; the priced
    /// usage then has the expected cached tokens moved from uncached input to cache reads.
    pub cache_prediction: Option<CachePrediction>,
}

/// Price overrides, cost adjustments and the estimate.
pub struct PricingAdmin<O, A, S, C, G> {
    overrides: O,
    adjustments: A,
    store: S,
    clock: C,
    ids: G,
    prompt_cache: Option<Arc<PromptCacheObservations>>,
}

impl<O, A, S, C, G> PricingAdmin<O, A, S, C, G>
where
    O: PriceOverrideRepo,
    A: CostAdjustmentRepo,
    S: CatalogStore,
    C: Clock,
    G: IdGen,
{
    pub fn new(overrides: O, adjustments: A, store: S, clock: C, ids: G) -> Self {
        Self {
            overrides,
            adjustments,
            store,
            clock,
            ids,
            prompt_cache: None,
        }
    }

    /// Reads the prompt-cache observations a prediction is made from.
    pub fn with_prompt_cache(mut self, observations: Arc<PromptCacheObservations>) -> Self {
        self.prompt_cache = Some(observations);
        self
    }

    fn audit(&self, actor: &Actor) -> litellm_ports::tenancy::AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    /// The entries of the newest revision after `after` (by key), at most `limit`.
    pub async fn list_overrides(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        after: Option<&str>,
        limit: usize,
    ) -> Result<OverridePage, AdminFailure> {
        permit_scope(actor, Action::Read(AdminResource::Pricing), org)?;
        let document = self.overrides.latest().await.map_err(pricing_failure)?;
        let entries = match org {
            None => document.content.get("model_price_overrides"),
            Some(org) => document
                .content
                .get(ORG_PRICES_KEY)
                .and_then(|orgs| orgs.get(org.to_string())),
        };
        let mut items: Vec<OverrideEntry> = entries
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .filter(|(key, _)| !key.starts_with(RESERVED_KEY_PREFIX))
            .filter(|(key, _)| after.is_none_or(|after| key.as_str() > after))
            .filter_map(|(key, value)| {
                value.as_object().map(|price| OverrideEntry {
                    key: key.clone(),
                    price: price.clone(),
                })
            })
            .collect();
        items.sort_by(|a, b| a.key.cmp(&b.key));
        items.truncate(limit);
        Ok(OverridePage {
            revision: document.revision,
            items,
        })
    }

    /// Adds the entry `key`; returns the revision it was published in.
    pub async fn create_override(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: &str,
        price: Map<String, Value>,
    ) -> Result<u64, AdminFailure> {
        permit_scope(actor, Action::Write(AdminResource::Pricing), org)?;
        valid_key(key)?;
        self.check_org_target(org, key).await?;
        self.overrides
            .change_entry(
                &self.audit(actor),
                org,
                key,
                EntryChange::Create(price),
                &check_entry,
            )
            .await
            .map_err(pricing_failure)
    }

    /// Sets fields of the entry `key` (`null` removes one); returns the revision published.
    pub async fn update_override(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: &str,
        fields: Map<String, Value>,
    ) -> Result<u64, AdminFailure> {
        permit_scope(actor, Action::Write(AdminResource::Pricing), org)?;
        valid_key(key)?;
        if fields.is_empty() {
            return Err(field("price", "names no field to change"));
        }
        self.overrides
            .change_entry(
                &self.audit(actor),
                org,
                key,
                EntryChange::Merge(fields),
                &check_entry,
            )
            .await
            .map_err(pricing_failure)
    }

    /// Removes the entry `key`; returns the revision published. The model is unpriced again unless
    /// the catalog prices it, and an unpriced model is refused at admission.
    pub async fn delete_override(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: &str,
    ) -> Result<u64, AdminFailure> {
        permit_scope(actor, Action::Write(AdminResource::Pricing), org)?;
        valid_key(key)?;
        self.overrides
            .change_entry(
                &self.audit(actor),
                org,
                key,
                EntryChange::Remove,
                &check_entry,
            )
            .await
            .map_err(pricing_failure)
    }

    /// An organization's entry prices the organization's own private deployments only: a model
    /// none of them serves has nothing the entry could price, and the entry is refused.
    async fn check_org_target(&self, org: Option<OrgId>, key: &str) -> Result<(), AdminFailure> {
        let Some(org) = org else {
            return Ok(());
        };
        if self
            .overrides
            .org_deployment_priced_by(org, key)
            .await
            .map_err(pricing_failure)?
        {
            Ok(())
        } else {
            Err(field(
                "key",
                "the organization has no private deployment of this model",
            ))
        }
    }

    pub async fn list_adjustments(
        &self,
        actor: &Actor,
        after: Option<Ulid>,
        limit: u32,
    ) -> Result<Vec<CostAdjustment>, AdminFailure> {
        permit_global(actor, Action::Read(AdminResource::Pricing))?;
        self.adjustments
            .list(after, limit)
            .await
            .map_err(pricing_failure)
    }

    pub async fn get_adjustment(
        &self,
        actor: &Actor,
        id: Ulid,
    ) -> Result<CostAdjustment, AdminFailure> {
        permit_global(actor, Action::Read(AdminResource::Pricing))?;
        self.adjustments
            .get(id)
            .await
            .map_err(pricing_failure)?
            .ok_or(AdminFailure::NotFound)
    }

    pub async fn create_adjustment(
        &self,
        actor: &Actor,
        draft: AdjustmentDraft,
    ) -> Result<CostAdjustment, AdminFailure> {
        permit_global(actor, Action::Write(AdminResource::Pricing))?;
        let target = match (draft.provider, draft.model_group) {
            (Some(provider), None) if valid_provider(&provider) => {
                AdjustmentTarget::Provider(provider)
            }
            (Some(_), None) => {
                return Err(field(
                    "provider",
                    "must be 1 to 64 lowercase letters, digits, `_`, `.` or `-`",
                ));
            }
            (None, Some(group)) => AdjustmentTarget::ModelGroup(group),
            _ => {
                return Err(field(
                    "provider",
                    "exactly one of `provider` and `model_group_id` is required",
                ));
            }
        };
        check_rates(draft.margin, draft.discount)?;
        if draft
            .effective_to
            .is_some_and(|to| to <= draft.effective_from)
        {
            return Err(field("effective_to", "must be after `effective_from`"));
        }
        let new = NewCostAdjustment {
            id: self.ids.ulid(),
            target,
            margin: draft.margin,
            discount: draft.discount,
            effective_from: draft.effective_from,
            effective_to: draft.effective_to,
            created_by: actor.audit_id.clone(),
        };
        self.adjustments
            .create(&self.audit(actor), &new)
            .await
            .map_err(pricing_failure)
    }

    pub async fn update_adjustment(
        &self,
        actor: &Actor,
        id: Ulid,
        expected_version: u64,
        patch: CostAdjustmentPatch,
    ) -> Result<CostAdjustment, AdminFailure> {
        permit_global(actor, Action::Write(AdminResource::Pricing))?;
        if let Some(margin) = patch.margin
            && margin.is_sign_negative()
        {
            return Err(field("margin", "must not be negative"));
        }
        if let Some(discount) = patch.discount
            && (discount.is_sign_negative() || discount >= Decimal::ONE)
        {
            return Err(field("discount", "must be at least 0 and below 1"));
        }
        self.adjustments
            .update(&self.audit(actor), id, expected_version, &patch)
            .await
            .map_err(pricing_failure)
    }

    pub async fn delete_adjustment(&self, actor: &Actor, id: Ulid) -> Result<(), AdminFailure> {
        permit_global(actor, Action::Write(AdminResource::Pricing))?;
        self.adjustments
            .delete(&self.audit(actor), id)
            .await
            .map_err(pricing_failure)
    }

    /// Prices `request.usage` under the requested (default: newest) price version. Writes
    /// nothing. A model neither the catalog nor an override prices is refused, never priced at 0.
    pub async fn estimate(
        &self,
        actor: &Actor,
        request: EstimateRequest,
    ) -> Result<Estimate, AdminFailure> {
        if request.org.is_some() {
            permit_scope(actor, Action::Read(AdminResource::Pricing), request.org)?;
        }
        let (usage, cache_prediction) = self.predicted_usage(actor, &request).await?;
        let catalog = match request.version.catalog {
            Some(id) => id,
            None => {
                self.store
                    .active(DocKind::PriceCatalog)
                    .await
                    .map_err(store_failure)?
                    .ok_or_else(|| field("price_version", "no price catalog is active"))?
                    .id
            }
        };
        let (revision, content) = match request.version.overrides {
            Some(revision) => {
                let content = self
                    .overrides
                    .at_revision(revision)
                    .await
                    .map_err(pricing_failure)?
                    .ok_or_else(|| field("price_version.overrides_revision", "no such revision"))?;
                (revision, content)
            }
            None => {
                let latest = self.overrides.latest().await.map_err(pricing_failure)?;
                (latest.revision, latest.content)
            }
        };
        let document = self
            .store
            .load_document(catalog)
            .await
            .map_err(|error| match error {
                CatalogStoreError::NotFound(_) => field(
                    "price_version.catalog_version_id",
                    "no such catalog version",
                ),
                other => store_failure(other),
            })?;
        let overrides = parse_model_prices(&content).map_err(|error| {
            tracing::error!(%error, revision, "a stored price override version is unreadable");
            AdminFailure::Persistence
        })?;
        let mut priced = document.with_price_overrides(&overrides.prices);
        if let Some(org) = request.org {
            let held = parse_org_prices(&content).map_err(|error| {
                tracing::error!(%error, revision, "a stored price override version is unreadable");
                AdminFailure::Persistence
            })?;
            if let Some(own) = held.get(&org) {
                priced = priced.with_price_overrides(&own.prices);
            }
        }
        let adjustments = CostAdjustments::parse(&content).map_err(|error| {
            tracing::error!(%error, revision, "a stored price override version is unreadable");
            AdminFailure::Persistence
        })?;
        let entry = priced
            .entry(&request.model)
            .or_else(|| {
                request
                    .provider
                    .as_deref()
                    .and_then(|provider| priced.entry(&format!("{provider}/{}", request.model)))
            })
            .ok_or_else(|| field("model", "the model is not priced"))?;
        let price_version = PriceVersion {
            catalog,
            overrides: OverridesRevision(revision),
        };
        let context = PricingContext {
            at: request.at.unwrap_or_else(|| self.clock.now()),
            explicit_cache: false,
            price_version,
        };
        // The provider settlement would bill under: the one asked for, else the one serving the
        // model in the group, else the catalog's.
        // A named group is looked up for its owner first: a private group the caller cannot read
        // is as absent as one that does not exist, and nothing of it is learnt.
        let served = match request.model_group {
            Some(group) => {
                let serving = self
                    .overrides
                    .group_serving(group, &request.model)
                    .await
                    .map_err(pricing_failure)?
                    .ok_or(AdminFailure::NotFound)?;
                if serving.owner.is_some() {
                    permit_scope(actor, Action::Read(AdminResource::Pricing), serving.owner)?;
                }
                serving.provider.filter(|_| request.provider.is_none())
            }
            None => None,
        };
        let provider = request
            .provider
            .as_deref()
            .or(served.as_deref())
            .or(entry.capabilities.provider.as_deref());
        let adjustment = provider
            .and_then(|provider| adjustments.resolve(provider, request.model_group, context.at));
        let entry = match adjustment.clone() {
            Some(markup) => entry.clone().with_markup(markup),
            None => entry.clone(),
        };
        let breakdown = apply(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &context,
        )
        .map_err(|error| field("usage", &error.to_string()))?;
        Ok(Estimate {
            breakdown,
            price_version,
            adjustment,
            cache_prediction,
        })
    }

    /// `request.usage`, with the cached tokens the observations expect moved from uncached input
    /// to cache reads when a prediction is asked for. A store that cannot answer is no
    /// prediction (`None`): the estimate is still the cold one.
    async fn predicted_usage(
        &self,
        actor: &Actor,
        request: &EstimateRequest,
    ) -> Result<(Usage, Option<CachePrediction>), AdminFailure> {
        let Some(ask) = &request.cache_prediction else {
            return Ok((request.usage.clone(), None));
        };
        let org = request.org.ok_or_else(|| {
            field(
                "predict_cache",
                "needs org_id: the observations belong to a team of an organization",
            )
        })?;
        let target = Target {
            org: Some(org),
            team: Some(ask.team),
            ..Target::default()
        };
        let readable = authorize(
            &actor.subject,
            &Action::Read(AdminResource::Pricing),
            &target,
        );
        if !matches!(readable, Decision::Allow) {
            return Err(AdminFailure::NotFound);
        }
        let Some(observations) = &self.prompt_cache else {
            return Ok((request.usage.clone(), None));
        };
        let scope = ObservationScope {
            org,
            team: ask.team,
            deployment: ask.deployment,
        };
        let now_ms = self.clock.now().as_millisecond();
        let observed = match observations.predict(&scope, &ask.request, now_ms).await {
            Ok(observed) => observed,
            Err(error) => {
                tracing::warn!(event = "prompt_cache_prediction_unavailable", %error);
                return Ok((request.usage.clone(), None));
            }
        };
        let mut usage = request.usage.clone();
        let Some(live) = observed else {
            let cold = CachePrediction {
                cached_tokens_expected: 0,
                expires_at_ms: None,
                deployment: ask.deployment,
            };
            return Ok((usage, Some(cold)));
        };
        let cached = live.cached_tokens.min(usage.input_uncached);
        usage.input_uncached -= cached;
        usage.cache_read = usage.cache_read.saturating_add(cached);
        let prediction = CachePrediction {
            cached_tokens_expected: cached,
            expires_at_ms: Some(live.expires_at_ms),
            deployment: ask.deployment,
        };
        Ok((usage, Some(prediction)))
    }
}

pub(crate) fn store_failure(error: CatalogStoreError) -> AdminFailure {
    tracing::error!(%error, "the catalog store failed");
    AdminFailure::Persistence
}

/// What the HTTP layer needs from pricing.
pub trait PricingFlows: Send + Sync + 'static {
    fn list_overrides(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        after: Option<&str>,
        limit: usize,
    ) -> impl std::future::Future<Output = Result<OverridePage, AdminFailure>> + Send;

    fn create_override(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: &str,
        price: Map<String, Value>,
    ) -> impl std::future::Future<Output = Result<u64, AdminFailure>> + Send;

    fn update_override(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: &str,
        fields: Map<String, Value>,
    ) -> impl std::future::Future<Output = Result<u64, AdminFailure>> + Send;

    fn delete_override(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: &str,
    ) -> impl std::future::Future<Output = Result<u64, AdminFailure>> + Send;

    fn list_adjustments(
        &self,
        actor: &Actor,
        after: Option<Ulid>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<CostAdjustment>, AdminFailure>> + Send;

    fn get_adjustment(
        &self,
        actor: &Actor,
        id: Ulid,
    ) -> impl std::future::Future<Output = Result<CostAdjustment, AdminFailure>> + Send;

    fn create_adjustment(
        &self,
        actor: &Actor,
        draft: AdjustmentDraft,
    ) -> impl std::future::Future<Output = Result<CostAdjustment, AdminFailure>> + Send;

    fn update_adjustment(
        &self,
        actor: &Actor,
        id: Ulid,
        expected_version: u64,
        patch: CostAdjustmentPatch,
    ) -> impl std::future::Future<Output = Result<CostAdjustment, AdminFailure>> + Send;

    fn delete_adjustment(
        &self,
        actor: &Actor,
        id: Ulid,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;

    fn estimate(
        &self,
        actor: &Actor,
        request: EstimateRequest,
    ) -> impl std::future::Future<Output = Result<Estimate, AdminFailure>> + Send;
}

impl<O, A, S, C, G> PricingFlows for PricingAdmin<O, A, S, C, G>
where
    O: PriceOverrideRepo + 'static,
    A: CostAdjustmentRepo + 'static,
    S: CatalogStore + 'static,
    C: Clock + 'static,
    G: IdGen + 'static,
{
    async fn list_overrides(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        after: Option<&str>,
        limit: usize,
    ) -> Result<OverridePage, AdminFailure> {
        PricingAdmin::list_overrides(self, actor, org, after, limit).await
    }

    async fn create_override(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: &str,
        price: Map<String, Value>,
    ) -> Result<u64, AdminFailure> {
        PricingAdmin::create_override(self, actor, org, key, price).await
    }

    async fn update_override(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: &str,
        fields: Map<String, Value>,
    ) -> Result<u64, AdminFailure> {
        PricingAdmin::update_override(self, actor, org, key, fields).await
    }

    async fn delete_override(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        key: &str,
    ) -> Result<u64, AdminFailure> {
        PricingAdmin::delete_override(self, actor, org, key).await
    }

    async fn list_adjustments(
        &self,
        actor: &Actor,
        after: Option<Ulid>,
        limit: u32,
    ) -> Result<Vec<CostAdjustment>, AdminFailure> {
        PricingAdmin::list_adjustments(self, actor, after, limit).await
    }

    async fn get_adjustment(
        &self,
        actor: &Actor,
        id: Ulid,
    ) -> Result<CostAdjustment, AdminFailure> {
        PricingAdmin::get_adjustment(self, actor, id).await
    }

    async fn create_adjustment(
        &self,
        actor: &Actor,
        draft: AdjustmentDraft,
    ) -> Result<CostAdjustment, AdminFailure> {
        PricingAdmin::create_adjustment(self, actor, draft).await
    }

    async fn update_adjustment(
        &self,
        actor: &Actor,
        id: Ulid,
        expected_version: u64,
        patch: CostAdjustmentPatch,
    ) -> Result<CostAdjustment, AdminFailure> {
        PricingAdmin::update_adjustment(self, actor, id, expected_version, patch).await
    }

    async fn delete_adjustment(&self, actor: &Actor, id: Ulid) -> Result<(), AdminFailure> {
        PricingAdmin::delete_adjustment(self, actor, id).await
    }

    async fn estimate(
        &self,
        actor: &Actor,
        request: EstimateRequest,
    ) -> Result<Estimate, AdminFailure> {
        PricingAdmin::estimate(self, actor, request).await
    }
}

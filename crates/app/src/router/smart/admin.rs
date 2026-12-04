//! Management of the router profiles (design §8.24.1, §8.11.4): who may write which profile and
//! every rule a profile must satisfy before it is stored.
//!
//! A gateway-wide profile is the platform's: it is authorized against a target without an
//! organization, which no organization role reaches, and it may only point at gateway-wide model
//! groups. An organization's profile is its administrator's and may point at the organization's
//! own groups and at the gateway-wide groups granted to the whole organization.

use std::collections::BTreeMap;

use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::admission::models::{ModelGroupKind, Resolution};
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use std::collections::BTreeSet;

use litellm_domain::ids::{EventId, OrgId, RequestId, RouterProfileId, TeamId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::GatedConfig;
use litellm_domain::smart_routing::ConfigIssue;
use litellm_domain::smart_routing::complexity::rubric::{self, PromptPreview};
use litellm_domain::smart_routing::profile::{
    ClassificationRubric, ComplexityTier, DEFAULT_CLASSIFIER_CONTEXT_WINDOW_SIZE, GroupKinds,
    RouterKind, RouterProfileConfig, ValidateCtx, validate,
};
use litellm_domain::smart_routing::tiers::TierDefinitions;
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey, IdempotencyLedger};
use litellm_ports::license::LicenseRepo;
use litellm_ports::provider::Protocol;
pub use litellm_ports::router_profiles::ProfileRow;
use litellm_ports::router_profiles::{
    ProfileDraft, ProfileVisibility, RouterProfileAdminRepo, RouterProfileStoreError,
};
use litellm_ports::tenancy::{Actor, LimitTarget, TenancyError, TenancyRepo};
use serde_json::{Value, json};

use crate::admin::failure::{AdminFailure, FieldError};
use crate::admin::idempotent::{principal_id, request_digest};
use crate::admin::tenancy::audit_entry;
use crate::auth::{AuthError, DryRunSeats, resolve_requested_model};
use crate::license::{Gate, GatedObject, LicenseError};
use crate::platform::allowed;
use crate::router::group_row;

use super::hook::{SmartFailure, SmartRequest, SmartRouting};
use tokio_util::sync::CancellationToken;

const MAX_NAME_CHARS: usize = 128;
const MAX_TAGS: usize = 32;
const MAX_TAG_CHARS: usize = 64;

/// What a create writes; `config` is the kind's own document, checked here.
#[derive(Debug, Clone)]
pub struct ProfileSpec {
    pub org: Option<OrgId>,
    pub name: String,
    pub kind: RouterKind,
    pub config: Value,
    pub default_target: Option<String>,
    pub tags: Vec<String>,
}

/// The fields of a profile a PATCH changes; `None` leaves a field alone, the inner `None` of the
/// default target clears it. The owner and the kind never change.
#[derive(Debug, Clone, Default)]
pub struct ProfilePatch {
    pub name: Option<String>,
    pub config: Option<Value>,
    pub default_target: Option<Option<String>>,
    pub tags: Option<Vec<String>>,
}

/// What a create answered.
#[derive(Debug, Clone, PartialEq)]
pub enum Created {
    New(Box<ProfileRow>),
    /// The same request already ran: what it answered.
    Replay(Value),
}

/// A profile as the API shows it.
pub fn profile_json(row: &ProfileRow) -> Value {
    let d = &row.draft;
    let config = d.config.to_stored().unwrap_or_else(|error| {
        tracing::error!(%error, profile = %row.id, "a router profile did not serialize");
        Value::Null
    });
    json!({
        "id": row.id,
        "org_id": d.org,
        "name": d.name,
        "kind": d.kind().name(),
        "config": config,
        "default_target": d.default_target,
        "tags": d.tags,
        "version": row.version,
    })
}

/// The broken rules as the API shows them.
pub fn issues_json(issues: &[ConfigIssue]) -> Value {
    json!({
        "valid": issues.is_empty(),
        "issues": issues
            .iter()
            .map(|issue| json!({"path": issue.path, "code": issue.code.name()}))
            .collect::<Vec<_>>(),
    })
}

/// What the prompt preview of the dashboard is asked for (`classifier-prompt`).
#[derive(Debug, Clone, Default)]
pub struct ClassifierPromptQuery {
    pub tier_definitions: Option<TierDefinitions>,
    pub tier_labels: BTreeMap<ComplexityTier, String>,
    pub classification_rubric: Option<ClassificationRubric>,
    /// The router's `classifier_context_window_size`; absent means the profile default.
    pub context_window_size: Option<u32>,
    pub classification_prompt: Option<String>,
    pub classification_examples: Option<String>,
}

/// The system prompt an LLM classifier with these settings sends. It reads nothing of the
/// gateway and needs only an authenticated caller: the text is the operator's own sections laid
/// over the shipped rubric. A rule the labels or sections break is a field error; an operator's
/// text is never echoed into the error.
pub fn classifier_prompt(query: &ClassifierPromptQuery) -> Result<String, AdminFailure> {
    rubric::preview_prompt(&PromptPreview {
        tier_definitions: query.tier_definitions.as_ref(),
        tier_labels: &query.tier_labels,
        classification_rubric: query.classification_rubric,
        context_window_size: query
            .context_window_size
            .unwrap_or(DEFAULT_CLASSIFIER_CONTEXT_WINDOW_SIZE),
        classification_prompt: query.classification_prompt.as_deref(),
        classification_examples: query.classification_examples.as_deref(),
    })
    .map_err(|issues| AdminFailure::Validation {
        fields: issues
            .iter()
            .map(|issue| FieldError {
                path: issue.path.clone(),
                reason: issue.code.name().to_owned(),
            })
            .collect(),
    })
}

fn store_failure(error: RouterProfileStoreError) -> AdminFailure {
    match error {
        RouterProfileStoreError::Duplicate => AdminFailure::Conflict,
        RouterProfileStoreError::Conflict => AdminFailure::VersionConflict,
        RouterProfileStoreError::NotFound => AdminFailure::NotFound,
        RouterProfileStoreError::InUse(count) => AdminFailure::CascadeConflict {
            kind: "model_groups".to_owned(),
            count,
        },
        RouterProfileStoreError::Db(detail) | RouterProfileStoreError::Corrupt(detail) => {
            tracing::error!(%detail, "router profile storage failed");
            AdminFailure::Persistence
        }
    }
}

fn invalid(issues: &[ConfigIssue]) -> AdminFailure {
    AdminFailure::Validation {
        fields: issues
            .iter()
            .map(|issue| FieldError {
                path: issue.path.clone(),
                reason: issue.code.name().to_owned(),
            })
            .collect(),
    }
}

fn field(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

/// The name and the tags of a profile.
fn check_labels(name: &str, tags: &[String]) -> Result<(), AdminFailure> {
    if name.trim().is_empty() || name.chars().count() > MAX_NAME_CHARS {
        return Err(field("name", "must be 1 to 128 characters"));
    }
    if tags.len() > MAX_TAGS {
        return Err(field("tags", "may hold at most 32 tags"));
    }
    for (i, tag) in tags.iter().enumerate() {
        if tag.trim().is_empty() || tag.chars().count() > MAX_TAG_CHARS {
            return Err(field(&format!("tags[{i}]"), "must be 1 to 64 characters"));
        }
    }
    Ok(())
}

/// The kind of every model group a profile may point at, by name.
struct UsableGroups(BTreeMap<String, ModelGroupKind>);

impl GroupKinds for UsableGroups {
    fn kind_of(&self, name: &str) -> Option<ModelGroupKind> {
        self.0.get(name).copied()
    }
}

fn digest_of(spec: &ProfileSpec) -> [u8; 32] {
    request_digest(
        "router-profiles-create",
        None,
        &json!({
            "org_id": spec.org,
            "name": spec.name,
            "kind": spec.kind.name(),
            "config": spec.config,
            "default_target": spec.default_target,
            "tags": spec.tags,
        }),
    )
}

/// The management use cases of the profiles.
pub struct RouterProfileAdmin<R, I, G, L> {
    repo: R,
    idempotency: I,
    ids: G,
    gate: Gate<L, G>,
}

impl<R, I, G, L> RouterProfileAdmin<R, I, G, L>
where
    R: RouterProfileAdminRepo,
    I: IdempotencyLedger,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    pub fn new(repo: R, idempotency: I, ids: G, gate: Gate<L, G>) -> Self {
        Self {
            repo,
            idempotency,
            ids,
            gate,
        }
    }

    /// The `auto_router` license gate (§8.17.4 table A): without the license a profile may not
    /// start using a capability it did not use before; the defaults and a profile that uses fewer
    /// capabilities pass. `before` is what the stored profile used (nothing for a create).
    async fn gate_capabilities(
        &self,
        actor: &Actor,
        before: BTreeSet<&'static str>,
        after: &RouterProfileConfig,
        name: &str,
        org: Option<OrgId>,
    ) -> Result<(), AdminFailure> {
        let used = after.licensed_capabilities();
        if used.is_empty() {
            return Ok(());
        }
        let names = |set: BTreeSet<&'static str>| {
            GatedConfig::Names(set.into_iter().map(str::to_owned).collect())
        };
        let object = GatedObject {
            kind: "router_profile",
            id: name.to_owned(),
            org,
        };
        self.gate
            .check_write(
                actor,
                FeatureId::AutoRouter,
                Some(&names(before)),
                Some(&names(used)),
                &object,
            )
            .await
            .map(|_| ())
            .map_err(|error| match error {
                LicenseError::LicenseRequired { feature } => AdminFailure::LicenseRequired {
                    feature: feature.id().to_owned(),
                },
                other => {
                    tracing::error!(error = %other, "the license gate failed");
                    AdminFailure::Persistence
                }
            })
    }

    /// A write to a missing profile and to one the caller cannot see are both refused alike,
    /// except for a caller who may write everywhere (D3).
    fn write_denied(actor: &Actor) -> AdminFailure {
        if allowed(actor, Action::Write(AdminResource::RouterProfiles), None) {
            AdminFailure::NotFound
        } else {
            AdminFailure::Forbidden
        }
    }

    async fn load_for_write(
        &self,
        actor: &Actor,
        id: RouterProfileId,
    ) -> Result<ProfileRow, AdminFailure> {
        let row = match self.repo.get(id).await {
            Ok(row) => row,
            Err(RouterProfileStoreError::NotFound) => return Err(Self::write_denied(actor)),
            Err(other) => return Err(store_failure(other)),
        };
        if allowed(
            actor,
            Action::Write(AdminResource::RouterProfiles),
            row.draft.org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::Forbidden)
        }
    }

    /// Every rule `config` of `kind` breaks for an owner `org`, against the groups the owner may
    /// point at. A document of the wrong shape is one broken rule at its path.
    async fn issues(
        &self,
        org: Option<OrgId>,
        kind: RouterKind,
        config: Value,
        default_target: Option<&str>,
    ) -> Result<(Option<RouterProfileConfig>, Vec<ConfigIssue>), AdminFailure> {
        let parsed = match RouterProfileConfig::from_stored(kind, config) {
            Ok(parsed) => parsed,
            Err(issue) => return Ok((None, vec![issue])),
        };
        let groups = UsableGroups(
            self.repo
                .usable_groups(org)
                .await
                .map_err(store_failure)?
                .into_iter()
                .collect(),
        );
        let ctx = ValidateCtx {
            default_target,
            groups: Some(&groups),
        };
        let issues = validate(&parsed, &ctx).err().unwrap_or_default();
        Ok((Some(parsed), issues))
    }

    /// The checked configuration, or the rules it breaks as a validation failure.
    async fn checked(
        &self,
        org: Option<OrgId>,
        kind: RouterKind,
        config: Value,
        default_target: Option<&str>,
    ) -> Result<RouterProfileConfig, AdminFailure> {
        match self.issues(org, kind, config, default_target).await? {
            (Some(parsed), issues) if issues.is_empty() => Ok(parsed),
            (_, issues) => Err(invalid(&issues)),
        }
    }

    /// The rules a profile of `org` would break, without writing anything (`routing:write` at the
    /// owner).
    pub async fn validate(
        &self,
        actor: &Actor,
        spec: ProfileSpec,
    ) -> Result<Vec<ConfigIssue>, AdminFailure> {
        if !allowed(
            actor,
            Action::Write(AdminResource::RouterProfiles),
            spec.org,
        ) {
            return Err(AdminFailure::Forbidden);
        }
        let (_, issues) = self
            .issues(
                spec.org,
                spec.kind,
                spec.config,
                spec.default_target.as_deref(),
            )
            .await?;
        Ok(issues)
    }

    /// The profile `id`, if the caller may read it; a missing one and one the caller cannot see
    /// are the same `NotFound` (D3).
    pub async fn get(
        &self,
        actor: &Actor,
        id: RouterProfileId,
    ) -> Result<ProfileRow, AdminFailure> {
        let row = self.repo.get(id).await.map_err(store_failure)?;
        if allowed(
            actor,
            Action::Read(AdminResource::RouterProfiles),
            row.draft.org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    /// The profiles the caller may read, ordered by id after `after`.
    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<RouterProfileId>,
        limit: u32,
    ) -> Result<Vec<ProfileRow>, AdminFailure> {
        let visible = match visible_scope(&actor.subject, AdminResource::RouterProfiles) {
            VisibleScope::Platform => ProfileVisibility::All,
            VisibleScope::Orgs(orgs) => ProfileVisibility::Orgs(orgs.into_iter().collect()),
            VisibleScope::Scoped { orgs, .. } if !orgs.is_empty() => {
                ProfileVisibility::Orgs(orgs.into_iter().collect())
            }
            _ => return Err(AdminFailure::Forbidden),
        };
        self.repo
            .list(&visible, after, limit)
            .await
            .map_err(store_failure)
    }

    /// Creates the profile `spec` describes (its `org` is the owner) under the caller's
    /// idempotency key.
    pub async fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        spec: ProfileSpec,
    ) -> Result<Created, AdminFailure> {
        if !allowed(
            actor,
            Action::Write(AdminResource::RouterProfiles),
            spec.org,
        ) {
            return Err(AdminFailure::Forbidden);
        }
        check_labels(&spec.name, &spec.tags)?;
        let digest = digest_of(&spec);
        let config = self
            .checked(
                spec.org,
                spec.kind,
                spec.config,
                spec.default_target.as_deref(),
            )
            .await?;
        self.gate_capabilities(actor, BTreeSet::new(), &config, &spec.name, spec.org)
            .await?;
        let draft = ProfileDraft {
            org: spec.org,
            name: spec.name,
            config,
            default_target: spec.default_target,
            tags: spec.tags,
        };
        let record = IdempotencyKey {
            principal_id: principal_id(actor),
            key: idem_key.to_owned(),
            request_sha256: digest,
        };
        match self.idempotency.begin(&record).await {
            Err(error) => {
                tracing::error!(%error, "the idempotency claim of a profile create failed");
                return Err(AdminFailure::Persistence);
            }
            Ok(IdemOutcome::Fresh) => {}
            Ok(IdemOutcome::Mismatch) => return Err(AdminFailure::IdempotencyMismatch),
            Ok(IdemOutcome::Replay { status: 0, .. }) => {
                return Err(AdminFailure::IdempotencyInProgress);
            }
            Ok(IdemOutcome::Replay {
                body: Some(body), ..
            }) => return Ok(Created::Replay(body)),
            Ok(IdemOutcome::Replay { body: None, .. }) => return Err(AdminFailure::Persistence),
        }
        let id = RouterProfileId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        match self.repo.create(&audit, id, &draft).await {
            Ok(row) => {
                if let Err(error) = self
                    .idempotency
                    .complete(&record, 201, &profile_json(&row))
                    .await
                {
                    tracing::error!(%error, "the idempotency record of a profile create was not completed");
                }
                Ok(Created::New(Box::new(row)))
            }
            Err(error) => {
                if let Err(release) = self.idempotency.abandon(&record).await {
                    tracing::error!(error = %release, "an idempotency record could not be released");
                }
                Err(store_failure(error))
            }
        }
    }

    /// Changes the profile `id` at `expected_version`.
    pub async fn update(
        &self,
        actor: &Actor,
        id: RouterProfileId,
        expected_version: u64,
        patch: ProfilePatch,
    ) -> Result<ProfileRow, AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let kind = current.draft.kind();
        let name = patch.name.unwrap_or(current.draft.name);
        let tags = patch.tags.unwrap_or(current.draft.tags);
        let default_target = patch.default_target.unwrap_or(current.draft.default_target);
        check_labels(&name, &tags)?;
        let stored = match patch.config {
            Some(config) => config,
            None => current.draft.config.to_stored().map_err(|error| {
                tracing::error!(%error, profile = %id, "a router profile did not serialize");
                AdminFailure::Persistence
            })?,
        };
        let config = self
            .checked(current.draft.org, kind, stored, default_target.as_deref())
            .await?;
        self.gate_capabilities(
            actor,
            current.draft.config.licensed_capabilities(),
            &config,
            &name,
            current.draft.org,
        )
        .await?;
        let draft = ProfileDraft {
            org: current.draft.org,
            name,
            config,
            default_target,
            tags,
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .update(&audit, id, expected_version, &draft)
            .await
            .map_err(store_failure)
    }

    /// Deletes the profile `id` while no model group uses it; at `expected_version` when the
    /// caller names one.
    pub async fn delete(
        &self,
        actor: &Actor,
        id: RouterProfileId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        let version = expected_version.unwrap_or(current.version);
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .delete(&audit, id, current.draft.org, version)
            .await
            .map_err(store_failure)
    }
}

/// What the HTTP layer needs from the profile use cases.
pub trait RouterProfileFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        after: Option<RouterProfileId>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<ProfileRow>, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: RouterProfileId,
    ) -> impl std::future::Future<Output = Result<ProfileRow, AdminFailure>> + Send;

    fn validate(
        &self,
        actor: &Actor,
        spec: ProfileSpec,
    ) -> impl std::future::Future<Output = Result<Vec<ConfigIssue>, AdminFailure>> + Send;

    fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        spec: ProfileSpec,
    ) -> impl std::future::Future<Output = Result<Created, AdminFailure>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: RouterProfileId,
        expected_version: u64,
        patch: ProfilePatch,
    ) -> impl std::future::Future<Output = Result<ProfileRow, AdminFailure>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: RouterProfileId,
        expected_version: Option<u64>,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;
}

impl<R, I, G, L> RouterProfileFlows for RouterProfileAdmin<R, I, G, L>
where
    R: RouterProfileAdminRepo + 'static,
    I: IdempotencyLedger + 'static,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    async fn list(
        &self,
        actor: &Actor,
        after: Option<RouterProfileId>,
        limit: u32,
    ) -> Result<Vec<ProfileRow>, AdminFailure> {
        RouterProfileAdmin::list(self, actor, after, limit).await
    }

    async fn get(&self, actor: &Actor, id: RouterProfileId) -> Result<ProfileRow, AdminFailure> {
        RouterProfileAdmin::get(self, actor, id).await
    }

    async fn validate(
        &self,
        actor: &Actor,
        spec: ProfileSpec,
    ) -> Result<Vec<ConfigIssue>, AdminFailure> {
        RouterProfileAdmin::validate(self, actor, spec).await
    }

    async fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        spec: ProfileSpec,
    ) -> Result<Created, AdminFailure> {
        RouterProfileAdmin::create(self, actor, idem_key, spec).await
    }

    async fn update(
        &self,
        actor: &Actor,
        id: RouterProfileId,
        expected_version: u64,
        patch: ProfilePatch,
    ) -> Result<ProfileRow, AdminFailure> {
        RouterProfileAdmin::update(self, actor, id, expected_version, patch).await
    }

    async fn delete(
        &self,
        actor: &Actor,
        id: RouterProfileId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        RouterProfileAdmin::delete(self, actor, id, expected_version).await
    }
}

/// What a routing test asks: the router group by the name a request would use, the team the test
/// is made as, and the request in the shape of a chat body.
#[derive(Debug, Clone)]
pub struct RoutingTestQuery {
    pub router: String,
    pub team: TeamId,
    pub body: Value,
}

/// Whether the team `at` names is inside what `actor` may see of teams. It decides whose seat the
/// test is billed to: a caller never tests as a team it cannot see. Whether the caller may run a
/// test there is [`may_test`].
fn team_visible(actor: &Actor, at: &Target) -> bool {
    match visible_scope(&actor.subject, AdminResource::Teams) {
        VisibleScope::Platform => true,
        VisibleScope::Orgs(orgs) => at.org.is_some_and(|org| orgs.contains(&org)),
        VisibleScope::Teams(teams) => at.team.is_some_and(|team| teams.contains(&team)),
        VisibleScope::Scoped { orgs, teams, .. } => {
            at.org.is_some_and(|org| orgs.contains(&org))
                || at.team.is_some_and(|team| teams.contains(&team))
        }
        VisibleScope::Projects(_) | VisibleScope::Own { .. } | VisibleScope::Nothing => false,
    }
}

/// Whether `actor` holds the routing test right at `at`: an org admin in its organization, a team
/// admin in its own team (user ruling 2026-12-03), a platform admin everywhere.
fn may_test(actor: &Actor, at: &Target) -> bool {
    matches!(
        authorize(
            &actor.subject,
            &Action::Test(AdminResource::RouterProfiles),
            at
        ),
        Decision::Allow
    )
}

fn seat_failure(error: AuthError) -> AdminFailure {
    match error {
        AuthError::Forbidden | AuthError::Unauthenticated => AdminFailure::Forbidden,
        other => {
            tracing::error!(error = %other, "the routing test has no seat");
            AdminFailure::Persistence
        }
    }
}

fn smart_failure(failure: SmartFailure) -> AdminFailure {
    match failure {
        SmartFailure::TargetForbidden => AdminFailure::Forbidden,
        SmartFailure::Unavailable => AdminFailure::StateConflict {
            reason: "the router cannot route now",
        },
    }
}

/// The use case behind `POST /admin/v1/router-profiles/test-routing` (design §8.24.5): the
/// router decides for one request, as a team the caller may act in, and nothing is sent to the
/// target. The classifier and embedding calls of the router are real sub-calls of the team's
/// principal: admitted, limited and billed to it like any other.
pub struct RouterRoutingTest<S, T, G> {
    seats: S,
    tenancy: T,
    smart: Arc<dyn SmartRouting>,
    ids: G,
    timeout: Duration,
}

impl<S, T, G> RouterRoutingTest<S, T, G>
where
    S: DryRunSeats,
    T: TenancyRepo,
    G: IdGen,
{
    pub fn new(
        seats: S,
        tenancy: T,
        smart: Arc<dyn SmartRouting>,
        ids: G,
        timeout: Duration,
    ) -> Self {
        Self {
            seats,
            tenancy,
            smart,
            ids,
            timeout,
        }
    }

    /// Where the request would be routed. Every refusal before the router runs is the same
    /// `Forbidden` for a team the caller may not act in, whether or not the team exists.
    pub async fn test_routing(
        &self,
        actor: &Actor,
        query: RoutingTestQuery,
    ) -> Result<Value, AdminFailure> {
        if super::params::messages_of(&query.body).is_empty() {
            return Err(field("messages", "must hold at least one message"));
        }
        let at = match self
            .tenancy
            .load_target(LimitTarget::Team(query.team))
            .await
        {
            Ok(at) => at,
            Err(TenancyError::NotFound) => return Err(AdminFailure::Forbidden),
            Err(error) => {
                tracing::error!(%error, "the team of a routing test does not load");
                return Err(AdminFailure::Persistence);
            }
        };
        if !team_visible(actor, &at) || !may_test(actor, &at) {
            return Err(AdminFailure::Forbidden);
        }
        let seat = self
            .seats
            .seat(actor, query.team)
            .await
            .map_err(seat_failure)?;
        let router =
            match resolve_requested_model(&seat.snapshot, &seat.principal, &query.router) {
                Resolution::Resolved(resolved) => {
                    group_row(&seat.snapshot, &seat.principal, resolved.group)
                        .filter(|row| row.kind == ModelGroupKind::SmartRouter)
                }
                _ => None,
            }
            .ok_or(AdminFailure::NotFound)?;
        // The router is bound to the team's organization before the request-supplied team is
        // used in a target: another organization's router answers like a missing one.
        if router.owner_org.is_some() && router.owner_org != at.org {
            return Err(AdminFailure::NotFound);
        }
        // A gateway-wide router has no owner organization; it is tested in the team's
        // organization, the one the check above bound an owned router to.
        let router_at = Target {
            org: router.owner_org.or(at.org),
            team: Some(query.team),
            ..Target::default()
        };
        if !may_test(actor, &router_at) {
            return Err(AdminFailure::Forbidden);
        }
        self.smart
            .candidates(&seat.snapshot, &seat.principal, router)
            .map_err(smart_failure)?;
        let cancel = CancellationToken::new();
        let outcome = self
            .smart
            .route(SmartRequest {
                snapshot: &seat.snapshot,
                principal: &seat.principal,
                router,
                protocol: Protocol::Chat,
                caller_max_tokens: super::params::callers_output_cap(&query.body),
                body: &query.body,
                tags: &[],
                session_id: None,
                headers: &[],
                request_id: RequestId::from_ulid(self.ids.ulid()),
                cancel: &cancel,
                deadline: Instant::now() + self.timeout,
                dry_run: true,
            })
            .await
            .map_err(smart_failure)?;
        let routed = group_row(&seat.snapshot, &seat.principal, outcome.target.group)
            .map(|row| row.name.clone())
            .ok_or(AdminFailure::Forbidden)?;
        Ok(json!({
            "router": router.name,
            "routed_model": routed,
            "routing_decision": outcome.decision,
        }))
    }
}

/// What the HTTP layer needs from the routing test.
pub trait RoutingTestFlows: Send + Sync + 'static {
    fn test_routing(
        &self,
        actor: &Actor,
        query: RoutingTestQuery,
    ) -> impl std::future::Future<Output = Result<Value, AdminFailure>> + Send;
}

impl<S, T, G> RoutingTestFlows for RouterRoutingTest<S, T, G>
where
    S: DryRunSeats,
    T: TenancyRepo + 'static,
    G: IdGen + 'static,
{
    async fn test_routing(
        &self,
        actor: &Actor,
        query: RoutingTestQuery,
    ) -> Result<Value, AdminFailure> {
        RouterRoutingTest::test_routing(self, actor, query).await
    }
}

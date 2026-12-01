//! Typed settings and the console's branding images (design §8.11.9; plan P10 Task 33, D18).
//!
//! Every namespace has a fixed shape; a value that does not match is refused, not stored. Writes
//! are platform-only, except the request log policy, which an organization or a team may override
//! when the override only tightens it (`put_override`); every other namespace refuses overrides.

use litellm_domain::admin::settings::{
    AssetRefusal, HubSettings, ObservabilitySettings, PricingSettings, ReleaseCheckSettings,
    RequestLoggingSettings, RoutingDefaults, UiSettings, WebsearchInterceptionSettings,
    check_asset,
};
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EventId, OrgId, TeamId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::GatedConfig;
use litellm_domain::request_log::PatternLimits;
use litellm_ports::clock::IdGen;
use litellm_ports::license::LicenseRepo;
use litellm_ports::settings::SettingsRepo;
pub use litellm_ports::settings::{AssetKind, StoredAsset};
use litellm_ports::tenancy::Actor;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::failure::{AdminFailure, FieldError};
use super::scope::failure;
use super::tenancy::audit_entry;
use crate::license::{Gate, GatedObject, LicenseError};

/// The namespaces of the `settings` table that the API serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Namespace {
    Pricing,
    RoutingDefaults,
    RequestLogging,
    WebsearchInterception,
    Observability,
    ReleaseCheck,
    UiSettings,
    Hub,
}

impl Namespace {
    pub fn parse(name: &str) -> Option<Namespace> {
        Some(match name {
            "pricing" => Namespace::Pricing,
            "routing-defaults" => Namespace::RoutingDefaults,
            "request-logging" => Namespace::RequestLogging,
            "websearch-interception" => Namespace::WebsearchInterception,
            "observability" => Namespace::Observability,
            "release-check" => Namespace::ReleaseCheck,
            "ui-settings" => Namespace::UiSettings,
            "hub" => Namespace::Hub,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Namespace::Pricing => "pricing",
            Namespace::RoutingDefaults => "routing-defaults",
            Namespace::RequestLogging => "request-logging",
            Namespace::WebsearchInterception => "websearch-interception",
            Namespace::Observability => "observability",
            Namespace::ReleaseCheck => "release-check",
            Namespace::UiSettings => "ui-settings",
            Namespace::Hub => "hub",
        }
    }

    /// A write changes how requests are handled, so it enters the configuration snapshot.
    pub fn affects_requests(self) -> bool {
        matches!(
            self,
            Namespace::Pricing
                | Namespace::RoutingDefaults
                | Namespace::RequestLogging
                | Namespace::WebsearchInterception
        )
    }

    fn resource(self) -> AdminResource {
        match self {
            Namespace::UiSettings | Namespace::Hub => AdminResource::UiSettings,
            _ => AdminResource::Settings,
        }
    }
}

fn typed<T: DeserializeOwned + Serialize>(
    value: &Value,
    validate: impl Fn(&T) -> Result<(), litellm_domain::admin::settings::SettingsError>,
) -> Result<Value, AdminFailure> {
    let parsed: T =
        serde_json::from_value(value.clone()).map_err(|e| AdminFailure::InvalidRequest {
            reason: e.to_string(),
        })?;
    validate(&parsed).map_err(|e| AdminFailure::Validation {
        fields: vec![FieldError {
            path: e.path.to_owned(),
            reason: e.reason.to_owned(),
        }],
    })?;
    serde_json::to_value(parsed).map_err(|e| AdminFailure::InvalidRequest {
        reason: e.to_string(),
    })
}

/// The value as it will be stored: parsed into its namespace's type and validated. Namespaces
/// without a typed shape yet take a JSON object and nothing else.
pub fn validated(
    ns: Namespace,
    value: &Value,
    retention_cap_days: u32,
    patterns: &PatternLimits,
) -> Result<Value, AdminFailure> {
    match ns {
        Namespace::Pricing => typed::<PricingSettings>(value, |_| Ok(())),
        Namespace::Observability => {
            typed::<ObservabilitySettings>(value, ObservabilitySettings::validate)
        }
        Namespace::ReleaseCheck => {
            typed::<ReleaseCheckSettings>(value, ReleaseCheckSettings::validate)
        }
        Namespace::UiSettings => typed::<UiSettings>(value, UiSettings::validate),
        Namespace::Hub => typed::<HubSettings>(value, HubSettings::validate),
        Namespace::RoutingDefaults => typed::<RoutingDefaults>(value, RoutingDefaults::validate),
        Namespace::RequestLogging => {
            typed::<RequestLoggingSettings>(value, |s| s.validate(retention_cap_days, patterns))
        }
        Namespace::WebsearchInterception => {
            typed::<WebsearchInterceptionSettings>(value, WebsearchInterceptionSettings::validate)
        }
    }
}

/// The fingerprint of the branding part of a `ui-settings` value (theme, navigation, page access,
/// banner); `None` for the defaults, which is what restoring the defaults writes.
fn branding_digest(value: &Value) -> Option<[u8; 32]> {
    let parsed: UiSettings = serde_json::from_value(value.clone()).ok()?;
    if parsed.theme.is_none()
        && parsed.banner.is_none()
        && parsed.nav_visibility.is_empty()
        && parsed.page_access.is_empty()
    {
        return None;
    }
    let canonical = serde_json::json!([
        parsed.theme,
        parsed.nav_visibility,
        parsed.page_access,
        parsed.banner
    ]);
    Some(Sha256::digest(canonical.to_string().as_bytes()).into())
}

/// A setting as read: its value and version.
#[derive(Debug, Clone, PartialEq)]
pub struct SettingView {
    pub value: Value,
    pub version: u64,
}

/// Settings and branding for the management API.
pub struct SettingsAdmin<S, G, L> {
    repo: S,
    ids: G,
    gate: Gate<L, G>,
    /// The platform ceiling of `request-logging.body_retention_days` (`[retention]`).
    retention_cap_days: u32,
    /// `[request_log]` limits of the extra redaction patterns.
    pattern_limits: PatternLimits,
}

impl<S: SettingsRepo, G: IdGen + 'static, L: LicenseRepo + 'static> SettingsAdmin<S, G, L> {
    pub fn new(
        repo: S,
        ids: G,
        gate: Gate<L, G>,
        retention_cap_days: u32,
        pattern_limits: PatternLimits,
    ) -> Self {
        Self {
            repo,
            ids,
            gate,
            retention_cap_days,
            pattern_limits,
        }
    }

    /// Branding (theme, navigation, page access, banner, logo, favicon) is the `ui_customization`
    /// feature: without the license a first or wider customization is refused, restoring the
    /// defaults and narrowing pass (fail closed).
    async fn gate_branding(
        &self,
        actor: &Actor,
        object: &str,
        before: Option<[u8; 32]>,
        after: Option<[u8; 32]>,
    ) -> Result<(), AdminFailure> {
        let object = GatedObject {
            kind: "ui_branding",
            id: object.to_owned(),
            org: None,
        };
        let before = before.map(GatedConfig::Opaque);
        let after = after.map(GatedConfig::Opaque);
        self.gate
            .check_write(
                actor,
                FeatureId::UiCustomization,
                before.as_ref(),
                after.as_ref(),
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

    fn permit(actor: &Actor, action: Action) -> Result<(), AdminFailure> {
        match authorize(&actor.subject, &action, &Target::default()) {
            Decision::Allow => Ok(()),
            Decision::Deny(_) => Err(AdminFailure::Forbidden),
        }
    }

    pub async fn get(&self, actor: &Actor, ns: Namespace) -> Result<SettingView, AdminFailure> {
        Self::permit(actor, Action::Read(ns.resource()))?;
        self.repo
            .get(ns.name(), None, None)
            .await
            .map_err(failure)?
            .map(|row| SettingView {
                value: row.value,
                version: row.version,
            })
            .ok_or(AdminFailure::NotFound)
    }

    /// Creates the setting (`expected_version = None`) or replaces it at `expected_version`; a
    /// setting that exists needs the version (`PreconditionRequired`).
    pub async fn put(
        &self,
        actor: &Actor,
        ns: Namespace,
        value: &Value,
        expected_version: Option<u64>,
    ) -> Result<SettingView, AdminFailure> {
        Self::permit(actor, Action::Write(ns.resource()))?;
        let value = validated(ns, value, self.retention_cap_days, &self.pattern_limits)?;
        let current = self
            .repo
            .get(ns.name(), None, None)
            .await
            .map_err(failure)?;
        if ns == Namespace::UiSettings {
            let before = current.as_ref().and_then(|row| branding_digest(&row.value));
            self.gate_branding(actor, ns.name(), before, branding_digest(&value))
                .await?;
        }
        let expected = match (current, expected_version) {
            (Some(_), None) => return Err(AdminFailure::PreconditionRequired),
            (Some(_), Some(version)) => Some(version),
            (None, _) => None,
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .put(
                &audit,
                ns.name(),
                None,
                None,
                &value,
                expected,
                ns.affects_requests(),
            )
            .await
            .map(|version| SettingView { value, version })
            .map_err(|error| match error {
                litellm_ports::tenancy::TenancyError::Conflict(_) => AdminFailure::VersionConflict,
                other => failure(other),
            })
    }

    /// The authorization target of an override of `org` (and `team` inside it). A team must
    /// belong to the organization named with it; the check reads the team's row, never trusts
    /// the request.
    async fn override_target(
        &self,
        org: OrgId,
        team: Option<TeamId>,
    ) -> Result<Target, AdminFailure> {
        if let Some(team) = team {
            let owner = self.repo.team_org(team).await.map_err(failure)?;
            if owner != Some(org) {
                return Err(AdminFailure::NotFound);
            }
        }
        Ok(Target {
            org: Some(org),
            team,
            ..Target::default()
        })
    }

    /// The override of `org` (or of `team` inside it) of the request log policy.
    pub async fn get_override(
        &self,
        actor: &Actor,
        ns: Namespace,
        org: OrgId,
        team: Option<TeamId>,
    ) -> Result<SettingView, AdminFailure> {
        if ns != Namespace::RequestLogging {
            return Err(AdminFailure::NotFound);
        }
        let target = self.override_target(org, team).await?;
        match authorize(&actor.subject, &Action::Read(ns.resource()), &target) {
            Decision::Allow => {}
            Decision::Deny(_) => return Err(AdminFailure::Forbidden),
        }
        self.repo
            .get(ns.name(), Some(org), team)
            .await
            .map_err(failure)?
            .map(|row| SettingView {
                value: row.value,
                version: row.version,
            })
            .ok_or(AdminFailure::NotFound)
    }

    /// Sets the override of `org` (or of `team` inside it) of the request log policy. An override
    /// may only tighten: shorter retention, less body capture, fewer successes logged. One that
    /// loosens anything of the layer above it (the platform value, and for a team the effective
    /// value of its organization) is refused with the field named, never clamped.
    pub async fn put_override(
        &self,
        actor: &Actor,
        ns: Namespace,
        org: OrgId,
        team: Option<TeamId>,
        value: &Value,
        expected_version: Option<u64>,
    ) -> Result<SettingView, AdminFailure> {
        if ns != Namespace::RequestLogging {
            return Err(AdminFailure::NotFound);
        }
        let target = self.override_target(org, team).await?;
        match authorize(&actor.subject, &Action::Write(ns.resource()), &target) {
            Decision::Allow => {}
            Decision::Deny(_) => return Err(AdminFailure::Forbidden),
        }
        let value = validated(ns, value, self.retention_cap_days, &self.pattern_limits)?;
        let candidate: RequestLoggingSettings =
            serde_json::from_value(value.clone()).map_err(|e| AdminFailure::InvalidRequest {
                reason: e.to_string(),
            })?;
        let above = self.layer_above(org, team).await?;
        if let Some(field) = candidate.loosens(&above) {
            return Err(AdminFailure::Validation {
                fields: vec![FieldError {
                    path: field.to_owned(),
                    reason: "an override may only tighten the policy above it".to_owned(),
                }],
            });
        }
        let current = self
            .repo
            .get(ns.name(), Some(org), team)
            .await
            .map_err(failure)?;
        let expected = match (current, expected_version) {
            (Some(_), None) => return Err(AdminFailure::PreconditionRequired),
            (Some(_), Some(version)) => Some(version),
            (None, _) => None,
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .put(
                &audit,
                ns.name(),
                Some(org),
                team,
                &value,
                expected,
                ns.affects_requests(),
            )
            .await
            .map(|version| SettingView { value, version })
            .map_err(|error| match error {
                litellm_ports::tenancy::TenancyError::Conflict(_) => AdminFailure::VersionConflict,
                other => failure(other),
            })
    }

    /// The policy an override of `org` (or of `team`) has to stay inside: the platform value,
    /// tightened by the organization's override for a team's.
    async fn layer_above(
        &self,
        org: OrgId,
        team: Option<TeamId>,
    ) -> Result<RequestLoggingSettings, AdminFailure> {
        let read = |org: Option<OrgId>, team: Option<TeamId>| async move {
            let row = self
                .repo
                .get(Namespace::RequestLogging.name(), org, team)
                .await
                .map_err(failure)?;
            row.map(|r| {
                serde_json::from_value::<RequestLoggingSettings>(r.value).map_err(|e| {
                    tracing::error!(error = %e, "a stored request-logging setting is unreadable");
                    AdminFailure::Persistence
                })
            })
            .transpose()
        };
        let platform = read(None, None).await?.unwrap_or_default();
        match team {
            None => Ok(platform),
            Some(_) => {
                let org_layer = read(Some(org), None).await?;
                Ok(RequestLoggingSettings::tighten(
                    &platform,
                    org_layer.as_ref(),
                    None,
                ))
            }
        }
    }

    /// Stores a logo or favicon: platform only, a bitmap by its magic number, at most 512 KiB.
    pub async fn upload_asset(
        &self,
        actor: &Actor,
        kind: AssetKind,
        bytes: Vec<u8>,
    ) -> Result<(), AdminFailure> {
        Self::permit(actor, Action::Write(AdminResource::UiSettings))?;
        let image = check_asset(&bytes).map_err(|refusal| match refusal {
            AssetRefusal::TooLarge => AdminFailure::PayloadTooLarge,
            AssetRefusal::UnsupportedType => AdminFailure::UnsupportedMediaType,
        })?;
        let digest = Sha256::digest(&bytes);
        let before = self
            .repo
            .asset(kind)
            .await
            .map_err(failure)?
            .map(|existing| Sha256::digest(&existing.bytes).into());
        self.gate_branding(actor, kind.name(), before, Some(digest.into()))
            .await?;
        let etag = format!(
            "\"{}\"",
            digest
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        let asset = StoredAsset {
            content_type: image.content_type().to_owned(),
            bytes,
            etag,
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .put_asset(&audit, kind, &asset)
            .await
            .map_err(failure)
    }

    /// The public image (`/ui/v1/logo`, `/ui/v1/favicon`): no caller, no authorization.
    pub async fn public_asset(&self, kind: AssetKind) -> Result<Option<StoredAsset>, AdminFailure> {
        self.repo.asset(kind).await.map_err(failure)
    }
}

/// What the HTTP layer needs from settings and branding.
pub trait SettingsFlows: Send + Sync + 'static {
    fn get(
        &self,
        actor: &Actor,
        ns: Namespace,
    ) -> impl std::future::Future<Output = Result<SettingView, AdminFailure>> + Send;

    fn put(
        &self,
        actor: &Actor,
        ns: Namespace,
        value: &Value,
        expected_version: Option<u64>,
    ) -> impl std::future::Future<Output = Result<SettingView, AdminFailure>> + Send;

    fn get_override(
        &self,
        actor: &Actor,
        ns: Namespace,
        org: OrgId,
        team: Option<TeamId>,
    ) -> impl std::future::Future<Output = Result<SettingView, AdminFailure>> + Send;

    fn put_override(
        &self,
        actor: &Actor,
        ns: Namespace,
        org: OrgId,
        team: Option<TeamId>,
        value: &Value,
        expected_version: Option<u64>,
    ) -> impl std::future::Future<Output = Result<SettingView, AdminFailure>> + Send;

    fn upload_asset(
        &self,
        actor: &Actor,
        kind: AssetKind,
        bytes: Vec<u8>,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;

    fn public_asset(
        &self,
        kind: AssetKind,
    ) -> impl std::future::Future<Output = Result<Option<StoredAsset>, AdminFailure>> + Send;
}

impl<S: SettingsRepo + 'static, G: IdGen + 'static, L: LicenseRepo + 'static> SettingsFlows
    for SettingsAdmin<S, G, L>
{
    async fn get(&self, actor: &Actor, ns: Namespace) -> Result<SettingView, AdminFailure> {
        SettingsAdmin::get(self, actor, ns).await
    }

    async fn put(
        &self,
        actor: &Actor,
        ns: Namespace,
        value: &Value,
        expected_version: Option<u64>,
    ) -> Result<SettingView, AdminFailure> {
        SettingsAdmin::put(self, actor, ns, value, expected_version).await
    }

    async fn get_override(
        &self,
        actor: &Actor,
        ns: Namespace,
        org: OrgId,
        team: Option<TeamId>,
    ) -> Result<SettingView, AdminFailure> {
        SettingsAdmin::get_override(self, actor, ns, org, team).await
    }

    async fn put_override(
        &self,
        actor: &Actor,
        ns: Namespace,
        org: OrgId,
        team: Option<TeamId>,
        value: &Value,
        expected_version: Option<u64>,
    ) -> Result<SettingView, AdminFailure> {
        SettingsAdmin::put_override(self, actor, ns, org, team, value, expected_version).await
    }

    async fn upload_asset(
        &self,
        actor: &Actor,
        kind: AssetKind,
        bytes: Vec<u8>,
    ) -> Result<(), AdminFailure> {
        SettingsAdmin::upload_asset(self, actor, kind, bytes).await
    }

    async fn public_asset(&self, kind: AssetKind) -> Result<Option<StoredAsset>, AdminFailure> {
        SettingsAdmin::public_asset(self, kind).await
    }
}

//! Typed settings and the console's branding images (design §8.11.9; plan P10 Task 33, D18).
//!
//! Every namespace has a fixed shape; a value that does not match is refused, not stored. Writes
//! are platform-only for now: organization overrides need the tightening check of the request log
//! policy, which is not written yet, so they fail closed (`Forbidden`).

use litellm_domain::admin::settings::{
    AssetRefusal, HubSettings, ObservabilitySettings, PricingSettings, ReleaseCheckSettings,
    UiSettings, check_asset,
};
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::EventId;
use litellm_ports::clock::IdGen;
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
pub fn validated(ns: Namespace, value: &Value) -> Result<Value, AdminFailure> {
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
        Namespace::RoutingDefaults
        | Namespace::RequestLogging
        | Namespace::WebsearchInterception => {
            if value.is_object() {
                Ok(value.clone())
            } else {
                Err(AdminFailure::InvalidRequest {
                    reason: "the value must be a JSON object".to_owned(),
                })
            }
        }
    }
}

/// A setting as read: its value and version.
#[derive(Debug, Clone, PartialEq)]
pub struct SettingView {
    pub value: Value,
    pub version: u64,
}

/// Settings and branding for the management API.
pub struct SettingsAdmin<S, G> {
    repo: S,
    ids: G,
}

impl<S: SettingsRepo, G: IdGen> SettingsAdmin<S, G> {
    pub fn new(repo: S, ids: G) -> Self {
        Self { repo, ids }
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
    ) -> Result<u64, AdminFailure> {
        Self::permit(actor, Action::Write(ns.resource()))?;
        let value = validated(ns, value)?;
        let current = self
            .repo
            .get(ns.name(), None, None)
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
                None,
                None,
                &value,
                expected,
                ns.affects_requests(),
            )
            .await
            .map_err(|error| match error {
                litellm_ports::tenancy::TenancyError::Conflict(_) => AdminFailure::VersionConflict,
                other => failure(other),
            })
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
    ) -> impl std::future::Future<Output = Result<u64, AdminFailure>> + Send;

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

impl<S: SettingsRepo + 'static, G: IdGen + 'static> SettingsFlows for SettingsAdmin<S, G> {
    async fn get(&self, actor: &Actor, ns: Namespace) -> Result<SettingView, AdminFailure> {
        SettingsAdmin::get(self, actor, ns).await
    }

    async fn put(
        &self,
        actor: &Actor,
        ns: Namespace,
        value: &Value,
        expected_version: Option<u64>,
    ) -> Result<u64, AdminFailure> {
        SettingsAdmin::put(self, actor, ns, value, expected_version).await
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

//! Typed settings namespaces and the console's branding images (design §8.11.9; plan P10 Task
//! 33, D18). Every namespace is a struct that refuses unknown fields and validates its bounds;
//! nothing here is free-form.

use serde::{Deserialize, Serialize};

use crate::authz::Role;
use crate::limits::LimitPolicy;

/// The most a logo or favicon may weigh.
pub const MAX_ASSET_BYTES: usize = 512 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PricingSettings {
    /// Refuse a request for a model that has no price instead of serving it unmetered.
    pub block_requests_without_pricing: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservabilitySettings {
    /// A link template with a `{trace_id}` placeholder, `https` only.
    pub trace_url_template: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseCheckSettings {
    /// Whether the console may ask for the latest release. The documents it reads are the
    /// bootstrap `[public_catalog]` URLs, never a stored value (design §8.23.17).
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiSettings {
    /// `light` or `dark`; unset, the console keeps the browser's own scheme.
    pub theme: Option<String>,
    pub nav_visibility: Vec<String>,
    pub page_access: Vec<String>,
    pub banner: Option<String>,
    pub default_language: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HubSettings {
    pub public_catalog: bool,
    pub introduction: Option<String>,
    pub useful_links: Vec<String>,
}

/// Why a settings value is refused; `path` names the field.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{path}: {reason}")]
pub struct SettingsError {
    pub path: &'static str,
    pub reason: &'static str,
}

fn https(url: &str) -> bool {
    url.strip_prefix("https://").is_some_and(|rest| {
        !rest.is_empty() && !rest.starts_with('/') && !rest.contains(char::is_whitespace)
    })
}

impl ObservabilitySettings {
    pub fn validate(&self) -> Result<(), SettingsError> {
        match &self.trace_url_template {
            Some(template) if !https(template) || !template.contains("{trace_id}") => {
                Err(SettingsError {
                    path: "trace_url_template",
                    reason: "must be an https URL containing {trace_id}",
                })
            }
            _ => Ok(()),
        }
    }
}

const MAX_BANNER: usize = 500;
const MAX_LIST: usize = 100;
const LANGUAGES: [&str; 1] = ["en"];
/// The console themes: an allowlist; any other value is refused, never mapped to a default.
const THEMES: [&str; 2] = ["light", "dark"];

impl UiSettings {
    pub fn validate(&self) -> Result<(), SettingsError> {
        if self
            .theme
            .as_deref()
            .is_some_and(|theme| !THEMES.contains(&theme))
        {
            return Err(SettingsError {
                path: "theme",
                reason: "must be light or dark",
            });
        }
        if !LANGUAGES.contains(&self.default_language.as_str()) {
            return Err(SettingsError {
                path: "default_language",
                reason: "is not a language the console ships",
            });
        }
        if self
            .banner
            .as_ref()
            .is_some_and(|b| b.chars().count() > MAX_BANNER)
        {
            return Err(SettingsError {
                path: "banner",
                reason: "is longer than 500 characters",
            });
        }
        if self.nav_visibility.len() > MAX_LIST || self.page_access.len() > MAX_LIST {
            return Err(SettingsError {
                path: "nav_visibility",
                reason: "has too many entries",
            });
        }
        Ok(())
    }
}

impl HubSettings {
    pub fn validate(&self) -> Result<(), SettingsError> {
        if self.useful_links.len() > MAX_LIST || !self.useful_links.iter().all(|l| https(l)) {
            return Err(SettingsError {
                path: "useful_links",
                reason: "must be at most 100 https URLs",
            });
        }
        Ok(())
    }
}

const MAX_MODELS: usize = 1000;
const MAX_MODEL_NAME: usize = 256;

/// What a new team starts with when its creator states nothing (`tenant-defaults.team`, design
/// §8.11.2): its limit policy and its own model allowlist (empty: it inherits the organization's).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TenantDefaultsTeam {
    pub limit_policy: Option<LimitPolicy>,
    pub allowed_models: Vec<String>,
}

/// What a new user starts with (`tenant-defaults.user`): the platform role it is created with when
/// its creator states none. Only `platform_viewer` may be a default (a default must not grant billing or admin rights to everyone); a user holds no
/// limit policy or model list of its own (its keys, teams and memberships do).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TenantDefaultsUser {
    pub platform_role: Option<String>,
}

/// The ceilings an organization sets for what its teams may start with.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OrgBounds {
    pub limit_policy: Option<LimitPolicy>,
    pub allowed_models: Vec<String>,
}

/// A team's limit policy and model list stay inside the organization's: a limit the organization
/// sets must be matched or tightened, and a non-empty model list must be a subset of a non-empty
/// organization allowlist. Both the write of a default and the creation of a team refuse here.
pub fn check_within_org(
    policy: Option<&LimitPolicy>,
    models: &[String],
    bounds: &OrgBounds,
) -> Result<(), SettingsError> {
    if let (Some(own), Some(parent)) = (policy, bounds.limit_policy.as_ref())
        && !own.within(parent)
    {
        return Err(SettingsError {
            path: "limit_policy",
            reason: "is wider than the organization's limit policy",
        });
    }
    if !bounds.allowed_models.is_empty()
        && models.iter().any(|m| !bounds.allowed_models.contains(m))
    {
        return Err(SettingsError {
            path: "allowed_models",
            reason: "lists a model the organization does not allow",
        });
    }
    Ok(())
}

impl TenantDefaultsTeam {
    pub fn validate(&self) -> Result<(), SettingsError> {
        if self
            .limit_policy
            .as_ref()
            .is_some_and(|p| p.validate().is_err())
        {
            return Err(SettingsError {
                path: "limit_policy",
                reason: "is not a valid limit policy",
            });
        }
        validate_models(&self.allowed_models)
    }
}

/// A model list as a team stores it: bounded, no empty or oversized names.
pub fn validate_models(models: &[String]) -> Result<(), SettingsError> {
    if models.len() > MAX_MODELS
        || models
            .iter()
            .any(|m| m.is_empty() || m.chars().count() > MAX_MODEL_NAME)
    {
        return Err(SettingsError {
            path: "allowed_models",
            reason: "must be at most 1000 names of 1 to 256 characters",
        });
    }
    Ok(())
}

impl TenantDefaultsUser {
    pub fn validate(&self) -> Result<(), SettingsError> {
        self.role().map(|_| ())
    }

    /// The default platform role: `platform_viewer` or none. A default never grants an administrative
    /// or spend-reading platform role (`platform_admin`, `billing_admin`) to every new user.
    pub fn role(&self) -> Result<Option<Role>, SettingsError> {
        let Some(name) = &self.platform_role else {
            return Ok(None);
        };
        match name.parse::<Role>() {
            Ok(role @ Role::PlatformViewer) => Ok(Some(role)),
            _ => Err(SettingsError {
                path: "platform_role",
                reason: "is `platform_viewer` or absent",
            }),
        }
    }
}

/// The bitmap formats a branding image may be; the kind comes from the bytes, never from the
/// client's content type. SVG is not among them: an image served from the console's own origin
/// must not be able to carry script.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageKind {
    Png,
    Jpeg,
    Webp,
    Ico,
}

impl ImageKind {
    /// The kind of `bytes` by magic number, or `None` for anything else.
    pub fn sniff(bytes: &[u8]) -> Option<ImageKind> {
        if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
            Some(ImageKind::Png)
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(ImageKind::Jpeg)
        } else if bytes.len() >= 12
            && bytes.starts_with(b"RIFF")
            && bytes.get(8..12) == Some(b"WEBP")
        {
            Some(ImageKind::Webp)
        } else if bytes.starts_with(&[0, 0, 1, 0]) {
            Some(ImageKind::Ico)
        } else {
            None
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            ImageKind::Png => "image/png",
            ImageKind::Jpeg => "image/jpeg",
            ImageKind::Webp => "image/webp",
            ImageKind::Ico => "image/x-icon",
        }
    }
}

/// Why an upload is refused: too large (413) or not a bitmap of the allowed kinds (415).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetRefusal {
    TooLarge,
    UnsupportedType,
}

/// Checks an upload and returns its kind.
pub fn check_asset(bytes: &[u8]) -> Result<ImageKind, AssetRefusal> {
    if bytes.len() > MAX_ASSET_BYTES {
        return Err(AssetRefusal::TooLarge);
    }
    ImageKind::sniff(bytes).ok_or(AssetRefusal::UnsupportedType)
}

use crate::router::policy::{CooldownPolicy, RoutingPolicy, TimeoutPolicy};
use crate::router::{fallback::FallbackPolicy, retry::RetryPolicy, strategy::Strategy};

/// The global routing defaults (`routing-defaults`, design §8.11.4): the policy, retries,
/// cooldown, timeouts and global fallbacks a model group inherits when it sets none of its own.
/// Every field is optional in the request and takes the router's default.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoutingDefaults {
    pub strategy: Strategy,
    pub retry: RetryPolicy,
    pub fallbacks: FallbackPolicy,
    pub cooldown: CooldownPolicy,
    pub timeouts: TimeoutPolicy,
}

impl RoutingDefaults {
    /// The defaults as the policy of a group with nothing else set.
    pub fn as_policy(&self) -> RoutingPolicy {
        RoutingPolicy {
            strategy: self.strategy,
            retry: self.retry.clone(),
            fallbacks: self.fallbacks.clone(),
            cooldown: self.cooldown.clone(),
            timeouts: self.timeouts,
            ..RoutingPolicy::default()
        }
    }

    /// The defaults hold only types that validate themselves when read; nothing is left to check
    /// here, and the method exists so every namespace validates the same way.
    pub fn validate(&self) -> Result<(), SettingsError> {
        Ok(())
    }
}

/// When a request body is kept (`request-logging.body_mode`, design §8.26.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyMode {
    None,
    ErrorsOnly,
    All,
}

/// Redaction beyond the built-in secret rules, which are always on.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RedactionSettings {
    pub extra_patterns: Vec<String>,
    pub use_guardrail_mask: bool,
}

/// The request log policy (`request-logging`, design §8.26.4): privacy first, body off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RequestLoggingSettings {
    pub body_mode: BodyMode,
    pub body_retention_days: u32,
    pub max_body_bytes: u32,
    pub redaction: RedactionSettings,
    pub store_upstream_request: bool,
    pub success_sample_rate: f64,
}

impl Default for RequestLoggingSettings {
    fn default() -> RequestLoggingSettings {
        RequestLoggingSettings {
            body_mode: BodyMode::None,
            body_retention_days: 7,
            max_body_bytes: 64 * 1024,
            redaction: RedactionSettings::default(),
            store_upstream_request: false,
            success_sample_rate: 1.0,
        }
    }
}

const MAX_BODY_BYTES_CEILING: u32 = 1024 * 1024;

impl RequestLoggingSettings {
    pub fn validate(
        &self,
        retention_cap_days: u32,
        limits: &crate::request_log::retention::PatternLimits,
    ) -> Result<(), SettingsError> {
        if !(1..=retention_cap_days).contains(&self.body_retention_days) {
            return Err(SettingsError {
                path: "body_retention_days",
                reason: "must be at least 1 and at most the platform ceiling",
            });
        }
        if !(1..=MAX_BODY_BYTES_CEILING).contains(&self.max_body_bytes) {
            return Err(SettingsError {
                path: "max_body_bytes",
                reason: "must be between 1 byte and 1 MiB",
            });
        }
        if !(0.0..=1.0).contains(&self.success_sample_rate) || self.success_sample_rate.is_nan() {
            return Err(SettingsError {
                path: "success_sample_rate",
                reason: "must be between 0 and 1",
            });
        }
        if crate::request_log::retention::check_patterns(&self.redaction.extra_patterns, limits)
            .is_err()
        {
            return Err(SettingsError {
                path: "redaction.extra_patterns",
                reason: "too many patterns, a pattern too long, or one that does not compile within the size limit",
            });
        }
        Ok(())
    }
}

/// Web search interception (`websearch-interception`): which providers' tool calls the gateway
/// answers itself, and with which search tool (§8.23.9). The design names the namespace and
/// leaves the fields to the legacy settings, `enabled_providers` and `search_tool_name`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WebsearchInterceptionSettings {
    pub enabled: bool,
    pub enabled_providers: Vec<String>,
    pub search_tool_name: Option<String>,
}

impl WebsearchInterceptionSettings {
    pub fn validate(&self) -> Result<(), SettingsError> {
        if self.enabled_providers.len() > MAX_LIST
            || self
                .enabled_providers
                .iter()
                .any(|p| p.is_empty() || p.len() > 64)
        {
            return Err(SettingsError {
                path: "enabled_providers",
                reason: "at most 100 provider names of 1 to 64 bytes",
            });
        }
        match (&self.search_tool_name, self.enabled) {
            (None, true) => Err(SettingsError {
                path: "search_tool_name",
                reason: "is required when interception is enabled",
            }),
            (Some(name), _) if name.is_empty() || name.len() > 128 => Err(SettingsError {
                path: "search_tool_name",
                reason: "must be 1 to 128 bytes",
            }),
            _ => Ok(()),
        }
    }
}

/// The `claude-code-marketplace` namespace (design §8.23.16): whether `marketplace.json` refuses an
/// anonymous reader and a key sent in the query string. The platform row applies everywhere; an
/// organization may switch it on for its own keys and never off when the platform has it on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaudeCodeMarketplaceSettings {
    pub auth_required: bool,
}

impl ClaudeCodeMarketplaceSettings {
    /// The organization's value or the platform's: either one being on makes it required.
    pub fn effective(
        platform: ClaudeCodeMarketplaceSettings,
        org: Option<ClaudeCodeMarketplaceSettings>,
    ) -> ClaudeCodeMarketplaceSettings {
        ClaudeCodeMarketplaceSettings {
            auth_required: platform.auth_required || org.is_some_and(|org| org.auth_required),
        }
    }

    /// Whether an override of `self` loosens the platform value `above`.
    pub fn loosens(&self, above: &ClaudeCodeMarketplaceSettings) -> bool {
        above.auth_required && !self.auth_required
    }
}

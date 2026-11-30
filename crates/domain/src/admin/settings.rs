//! Typed settings namespaces and the console's branding images (design §8.11.9; plan P10 Task
//! 33, D18). Every namespace is a struct that refuses unknown fields and validates its bounds;
//! nothing here is free-form.

use serde::{Deserialize, Serialize};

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
    pub enabled: bool,
    pub url: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiSettings {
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

impl ReleaseCheckSettings {
    pub fn validate(&self) -> Result<(), SettingsError> {
        match (&self.url, self.enabled) {
            (Some(url), _) if !https(url) => Err(SettingsError {
                path: "url",
                reason: "must be an https URL",
            }),
            (None, true) => Err(SettingsError {
                path: "url",
                reason: "is required when the check is enabled",
            }),
            _ => Ok(()),
        }
    }
}

const MAX_BANNER: usize = 500;
const MAX_LIST: usize = 100;
const LANGUAGES: [&str; 1] = ["en"];

impl UiSettings {
    pub fn validate(&self) -> Result<(), SettingsError> {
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

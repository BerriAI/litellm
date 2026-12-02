//! The Claude Code plugin marketplace rules (design §8.23.16): what a plugin name and a plugin
//! manifest must look like. The gateway keeps metadata and a source reference only; it never
//! fetches or hosts plugin files, so nothing here reads a source.

use serde_json::Value;

/// Why a plugin name or manifest is refused. No variant carries the offending text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ManifestIssue {
    #[error(
        "the plugin name must be kebab-case: lower case letters and digits joined by single hyphens"
    )]
    Name,
    #[error("the manifest must be a JSON object")]
    NotObject,
    #[error("the manifest has no `source` object")]
    NoSource,
    #[error("the source kind must be github, url, git-subdir or archive")]
    SourceKind,
    #[error("the source lacks a required text field")]
    SourceField,
    #[error("an archive source must be an https address")]
    ArchiveNotHttps,
    #[error("the archive sha256 must be 64 hexadecimal digits")]
    ArchiveDigest,
    #[error("`installation_preference` must be available, auto_install or required")]
    Preference,
    #[error("an installation preference needs an archive source")]
    PreferenceNeedsArchive,
    #[error("auto_install and required need the archive sha256")]
    PreferenceNeedsDigest,
}

const NAME_MAX_CHARS: usize = 128;

/// Kebab-case: `[a-z0-9]+(-[a-z0-9]+)*`.
pub fn validate_name(name: &str) -> Result<(), ManifestIssue> {
    let well_formed = !name.is_empty()
        && name.len() <= NAME_MAX_CHARS
        && name.split('-').all(|part| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        });
    if well_formed {
        Ok(())
    } else {
        Err(ManifestIssue::Name)
    }
}

fn text<'a>(source: &'a Value, field: &str) -> Option<&'a str> {
    source
        .get(field)
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
}

fn require(source: &Value, fields: &[&str]) -> Result<(), ManifestIssue> {
    if fields.iter().all(|field| text(source, field).is_some()) {
        Ok(())
    } else {
        Err(ManifestIssue::SourceField)
    }
}

/// Validates a manifest: `source` is github (`repo`), url (`url`), git-subdir (`url`, `path`) or
/// archive (https `url`, optional `sha256`). `installation_preference` (when present) is one of
/// available, auto_install, required, needs an archive source, and the two self-installing values
/// also need the archive digest.
pub fn validate_manifest(manifest: &Value) -> Result<(), ManifestIssue> {
    let object = manifest.as_object().ok_or(ManifestIssue::NotObject)?;
    let source = object
        .get("source")
        .filter(|source| source.is_object())
        .ok_or(ManifestIssue::NoSource)?;
    let kind = text(source, "source").ok_or(ManifestIssue::SourceKind)?;
    let digest = match kind {
        "github" => {
            require(source, &["repo"])?;
            None
        }
        "url" => {
            require(source, &["url"])?;
            None
        }
        "git-subdir" => {
            require(source, &["url", "path"])?;
            None
        }
        "archive" => {
            require(source, &["url"])?;
            let https = text(source, "url").is_some_and(|url| {
                url::Url::parse(url).is_ok_and(|parsed| parsed.scheme() == "https")
            });
            if !https {
                return Err(ManifestIssue::ArchiveNotHttps);
            }
            match source.get("sha256") {
                None | Some(Value::Null) => None,
                Some(Value::String(sha))
                    if sha.len() == 64 && sha.bytes().all(|byte| byte.is_ascii_hexdigit()) =>
                {
                    Some(sha.as_str())
                }
                Some(_) => return Err(ManifestIssue::ArchiveDigest),
            }
        }
        _ => return Err(ManifestIssue::SourceKind),
    };
    match object.get("installation_preference") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(preference)) => {
            let self_installing = match preference.as_str() {
                "available" => false,
                "auto_install" | "required" => true,
                _ => return Err(ManifestIssue::Preference),
            };
            if kind != "archive" {
                return Err(ManifestIssue::PreferenceNeedsArchive);
            }
            if self_installing && digest.is_none() {
                return Err(ManifestIssue::PreferenceNeedsDigest);
            }
            Ok(())
        }
        Some(_) => Err(ManifestIssue::Preference),
    }
}

/// Whether a plugin named `name` passes the allowed lists of a reader's layers (its key, project
/// and team). A layer with an empty list does not restrict; every layer with entries must name the
/// plugin, so the lists intersect.
pub fn allowed_by_layers(name: &str, layers: &[&[String]]) -> bool {
    layers
        .iter()
        .filter(|list| !list.is_empty())
        .all(|list| list.iter().any(|allowed| allowed == name))
}

/// The marketplace entry of a plugin: its name and source, its version and description when it
/// has them, the optional presentation fields of the manifest, and `installationPreference` when
/// the manifest sets one. A manifest without a `source` object has no entry.
pub fn marketplace_entry(
    name: &str,
    plugin_version: Option<&str>,
    description: Option<&str>,
    manifest: &Value,
) -> Option<Value> {
    let source = manifest.get("source").filter(|source| source.is_object())?;
    let mut entry = serde_json::Map::new();
    entry.insert("name".to_owned(), Value::String(name.to_owned()));
    entry.insert("source".to_owned(), source.clone());
    if let Some(version) = plugin_version {
        entry.insert("version".to_owned(), Value::String(version.to_owned()));
    }
    if let Some(description) = description {
        entry.insert(
            "description".to_owned(),
            Value::String(description.to_owned()),
        );
    }
    for field in ["author", "homepage", "keywords", "category"] {
        if let Some(value) = manifest.get(field).filter(|value| !value.is_null()) {
            entry.insert(field.to_owned(), value.clone());
        }
    }
    if let Some(preference) = manifest
        .get("installation_preference")
        .filter(|value| value.is_string())
    {
        entry.insert("installationPreference".to_owned(), preference.clone());
    }
    Some(Value::Object(entry))
}

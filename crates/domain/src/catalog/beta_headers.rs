//! The Anthropic beta header catalog (design §8.23.19): which `anthropic-beta` values each
//! provider accepts, under which name and where they may travel. The document is the one the
//! reference keeps in `anthropic_beta_headers_config.json`:
//!
//! * `<provider>`: an object `beta -> provider name | null` (`null`: the provider does not accept
//!   the beta);
//! * `<provider>_header_only`: betas the provider accepts only as the `anthropic-beta` HTTP
//!   header, never in the `anthropic_beta` body field; it overlays `<provider>` for the header;
//! * `provider_aliases`: `alias -> provider`;
//! * `description`: free text.
//!
//! A beta the provider column does not name is dropped (allowlist).

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::cost::catalog::content_sha256;

/// Largest document accepted.
pub const MAX_BETA_CATALOG_BYTES: usize = 1024 * 1024;

const DESCRIPTION: &str = "description";
const ALIASES: &str = "provider_aliases";
const HEADER_ONLY_SUFFIX: &str = "_header_only";
/// Providers whose column a usable document holds at least one of (the reference's check).
const KNOWN_PROVIDERS: [&str; 5] = [
    "anthropic",
    "azure_ai",
    "bedrock",
    "bedrock_converse",
    "vertex_ai",
];

/// Where a beta of a request goes, as decided by the catalog for one provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placement {
    /// Sent as the `anthropic-beta` header only.
    Header,
    /// May also travel in the `anthropic_beta` body field.
    Body,
    /// Dropped: unknown to the provider or marked unsupported.
    Strip,
    /// Sent under another name.
    Mapped(String),
}

/// Why a document is refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogIssue {
    #[error("the document is larger than {MAX_BETA_CATALOG_BYTES} bytes")]
    TooLarge,
    #[error("the document is not valid JSON")]
    NotJson,
    #[error("the document is not a JSON object")]
    NotAnObject,
    #[error("the document names none of the known providers")]
    NoProvider,
    #[error("column `{0}` is not an object of beta -> name or null")]
    BadColumn(String),
    #[error("`{beta}` of column `{column}` is not a valid beta or provider name")]
    BadName { column: String, beta: String },
    #[error("column `{0}` has no provider column")]
    OrphanHeaderOnly(String),
    #[error("alias `{0}` is not a string naming a provider column")]
    BadAlias(String),
    #[error("`{0}` is not a known member of the document")]
    UnknownMember(String),
}

/// A parsed, validated catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Catalog {
    providers: BTreeMap<String, BTreeMap<String, Option<String>>>,
    header_only: BTreeMap<String, BTreeMap<String, Option<String>>>,
    aliases: BTreeMap<String, String>,
    content_sha256: String,
}

fn valid_name(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 128
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn column_of(name: &str, value: &Value) -> Result<BTreeMap<String, Option<String>>, CatalogIssue> {
    let object = value
        .as_object()
        .ok_or_else(|| CatalogIssue::BadColumn(name.to_owned()))?;
    object
        .iter()
        .map(|(beta, mapped)| {
            let bad = || CatalogIssue::BadName {
                column: name.to_owned(),
                beta: beta.clone(),
            };
            if !valid_name(beta) {
                return Err(bad());
            }
            match mapped {
                Value::Null => Ok((beta.clone(), None)),
                Value::String(text) if valid_name(text) => Ok((beta.clone(), Some(text.clone()))),
                Value::String(_) => Err(bad()),
                _ => Err(CatalogIssue::BadColumn(name.to_owned())),
            }
        })
        .collect()
}

fn aliases_of(value: &Value) -> Result<BTreeMap<String, String>, CatalogIssue> {
    let object = value
        .as_object()
        .ok_or_else(|| CatalogIssue::BadAlias(ALIASES.to_owned()))?;
    object
        .iter()
        .map(|(alias, target)| {
            target
                .as_str()
                .filter(|_| valid_name(alias))
                .map(|target| (alias.clone(), target.to_owned()))
                .ok_or_else(|| CatalogIssue::BadAlias(alias.clone()))
        })
        .collect()
}

/// Parses and validates `raw`.
pub fn parse(raw: &[u8]) -> Result<Catalog, CatalogIssue> {
    if raw.len() > MAX_BETA_CATALOG_BYTES {
        return Err(CatalogIssue::TooLarge);
    }
    let value: Value = serde_json::from_slice(raw).map_err(|_| CatalogIssue::NotJson)?;
    let Value::Object(members) = value else {
        return Err(CatalogIssue::NotAnObject);
    };
    classify(&members, content_sha256(raw))
}

fn classify(members: &Map<String, Value>, digest: String) -> Result<Catalog, CatalogIssue> {
    let mut providers = BTreeMap::new();
    let mut header_only = BTreeMap::new();
    let mut aliases = BTreeMap::new();
    for (name, value) in members {
        if name == DESCRIPTION {
            if !value.is_string() {
                return Err(CatalogIssue::UnknownMember(name.clone()));
            }
        } else if name == ALIASES {
            aliases = aliases_of(value)?;
        } else if let Some(provider) = name.strip_suffix(HEADER_ONLY_SUFFIX) {
            header_only.insert(provider.to_owned(), column_of(name, value)?);
        } else if valid_name(name) {
            providers.insert(name.clone(), column_of(name, value)?);
        } else {
            return Err(CatalogIssue::UnknownMember(name.clone()));
        }
    }
    if !KNOWN_PROVIDERS
        .iter()
        .any(|known| providers.contains_key(*known))
    {
        return Err(CatalogIssue::NoProvider);
    }
    for provider in header_only.keys() {
        if !providers.contains_key(provider) {
            return Err(CatalogIssue::OrphanHeaderOnly(format!(
                "{provider}{HEADER_ONLY_SUFFIX}"
            )));
        }
    }
    if let Some((alias, _)) = aliases
        .iter()
        .find(|(_, target)| !providers.contains_key(*target))
    {
        return Err(CatalogIssue::BadAlias(alias.clone()));
    }
    Ok(Catalog {
        providers,
        header_only,
        aliases,
        content_sha256: digest,
    })
}

impl Catalog {
    pub fn content_sha256(&self) -> &str {
        &self.content_sha256
    }

    /// Betas listed over all provider columns (what the integrity check compares).
    pub fn entry_count(&self) -> usize {
        self.providers.values().map(BTreeMap::len).sum()
    }

    /// A summary stored with the version.
    pub fn load_report(&self) -> Value {
        serde_json::json!({
            "providers": self.providers.len(),
            "entries": self.entry_count(),
        })
    }

    fn provider_of<'a>(&'a self, provider: &'a str) -> &'a str {
        self.aliases.get(provider).map_or(provider, String::as_str)
    }
}

/// How `header` is handled for `provider` (an alias is resolved first). A provider or beta the
/// catalog does not name is stripped.
pub fn resolve(catalog: &Catalog, provider: &str, header: &str) -> Placement {
    let provider = catalog.provider_of(provider);
    let header = header.trim();
    let mapped_as = |mapped: &String| {
        if mapped == header {
            None
        } else {
            Some(Placement::Mapped(mapped.clone()))
        }
    };
    let header_only = catalog
        .header_only
        .get(provider)
        .and_then(|column| column.get(header));
    match header_only {
        Some(Some(mapped)) => mapped_as(mapped).unwrap_or(Placement::Header),
        Some(None) => Placement::Strip,
        None => match catalog
            .providers
            .get(provider)
            .and_then(|column| column.get(header))
        {
            Some(Some(mapped)) => mapped_as(mapped).unwrap_or(Placement::Body),
            _ => Placement::Strip,
        },
    }
}

/// The names a beta is sent under for one provider, per place it may travel (the reference's
/// `header` and `body` placements of `anthropic_beta_headers_manager.py`). `None` for a place the
/// provider does not accept the beta in.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Placed {
    /// In the `anthropic-beta` HTTP header: the provider column overlaid by `<provider>_header_only`.
    pub header: Option<String>,
    /// In the `anthropic_beta` body field: the provider column without the header-only betas.
    pub body: Option<String>,
}

/// Where `beta` may travel for `provider` (an alias is resolved first), and under which name. A
/// provider or beta the catalog does not name travels nowhere.
pub fn place(catalog: &Catalog, provider: &str, beta: &str) -> Placed {
    let provider = catalog.provider_of(provider);
    let beta = beta.trim();
    let header_only = catalog.header_only.get(provider);
    let column = catalog
        .providers
        .get(provider)
        .and_then(|column| column.get(beta))
        .cloned()
        .flatten();
    match header_only.and_then(|only| only.get(beta)) {
        Some(mapped) => Placed {
            header: mapped.clone(),
            body: None,
        },
        None => Placed {
            header: column.clone(),
            body: column,
        },
    }
}

/// The shrink guard of a refresh: a document that lists fewer than `min_retained_permille` of the
/// previous version's entries is refused.
pub fn check_integrity(
    catalog: &Catalog,
    previous_entries: Option<usize>,
    min_retained_permille: u32,
) -> Result<(), IntegrityError> {
    let loaded = catalog.entry_count();
    if let Some(previous) = previous_entries {
        let kept = u64::try_from(loaded)
            .unwrap_or(u64::MAX)
            .saturating_mul(1000);
        let needed = u64::try_from(previous)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::from(min_retained_permille));
        if kept < needed {
            return Err(IntegrityError::ShrankTooMuch { previous, loaded });
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IntegrityError {
    #[error("the catalog shrank from {previous} to {loaded} entries")]
    ShrankTooMuch { previous: usize, loaded: usize },
}

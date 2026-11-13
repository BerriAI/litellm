//! The built-in `generic_api` templates: the callbacks the old gateway shipped as JSON presets
//! (sample_callback, rubrik, sumologic, qualifire_eval, ramp), with every header variable now a
//! `{{secrets.NAME}}` placeholder. A preset never carries a secret, and an endpoint that used to
//! come from an environment variable is left to the destination's own configuration.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use http::HeaderName;
use litellm_domain::integrations::{EventKind, Template, is_secret_name};
use litellm_infra_integrations_core::destination::header;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::config::{LogFormat, kinds_of};

const SOURCE: &str = include_str!("../presets.toml");

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PresetError {
    #[error("no such preset")]
    Unknown,
    #[error("the built-in preset table is invalid")]
    Table,
}

/// The name of a preset in the built-in table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresetName(&'static str);

impl PresetName {
    pub fn as_str(&self) -> &'static str {
        self.0
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    name: String,
    endpoint: Option<String>,
    event_kinds: Option<Vec<String>>,
    log_format: Option<LogFormat>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default)]
    secrets: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    preset: Vec<Wire>,
}

#[derive(Debug)]
pub struct Preset {
    name: String,
    endpoint: Option<String>,
    event_kinds: Option<BTreeSet<EventKind>>,
    log_format: Option<LogFormat>,
    headers: Vec<(HeaderName, Template)>,
    raw_headers: BTreeMap<String, String>,
    secrets: Vec<String>,
}

impl Preset {
    pub fn name(&'static self) -> PresetName {
        PresetName(self.name.as_str())
    }

    pub fn endpoint(&self) -> Option<&str> {
        self.endpoint.as_deref()
    }

    pub fn event_kinds(&self) -> Option<&BTreeSet<EventKind>> {
        self.event_kinds.as_ref()
    }

    pub fn log_format(&self) -> Option<LogFormat> {
        self.log_format
    }

    pub fn headers(&self) -> &[(HeaderName, Template)] {
        &self.headers
    }

    pub fn secrets(&self) -> &[String] {
        &self.secrets
    }
}

fn preset_of(wire: Wire) -> Result<Preset, PresetError> {
    let table = PresetError::Table;
    let named = !wire.name.is_empty()
        && wire
            .name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'_');
    if !named {
        return Err(table);
    }
    if let Some(endpoint) = &wire.endpoint {
        let url = Url::parse(endpoint).map_err(|_| table)?;
        if url.scheme() != "https" {
            return Err(table);
        }
    }
    let event_kinds = match &wire.event_kinds {
        Some(names) => Some(kinds_of(names).filter(|set| !set.is_empty()).ok_or(table)?),
        None => None,
    };
    let headers = wire
        .headers
        .iter()
        .map(|(name, value)| header(name, value).map_err(|_| table))
        .collect::<Result<Vec<_>, _>>()?;
    let referenced: BTreeSet<&str> = headers
        .iter()
        .flat_map(|(_, template)| template.secret_names())
        .collect();
    let declared: BTreeSet<&str> = wire.secrets.iter().map(String::as_str).collect();
    if referenced != declared || !wire.secrets.iter().all(|name| is_secret_name(name)) {
        return Err(table);
    }
    Ok(Preset {
        name: wire.name,
        endpoint: wire.endpoint,
        event_kinds,
        log_format: wire.log_format,
        headers,
        raw_headers: wire.headers,
        secrets: wire.secrets,
    })
}

fn load() -> Result<Vec<Preset>, PresetError> {
    let file: File = toml::from_str(SOURCE).map_err(|_| PresetError::Table)?;
    let presets = file
        .preset
        .into_iter()
        .map(preset_of)
        .collect::<Result<Vec<_>, _>>()?;
    let names: BTreeSet<&str> = presets.iter().map(|preset| preset.name.as_str()).collect();
    if names.len() != presets.len() {
        return Err(PresetError::Table);
    }
    Ok(presets)
}

static TABLE: LazyLock<Result<Vec<Preset>, PresetError>> = LazyLock::new(load);

fn table() -> Result<&'static [Preset], PresetError> {
    TABLE.as_deref().map_err(|error| *error)
}

pub fn lookup(name: &str) -> Result<&'static Preset, PresetError> {
    table()?
        .iter()
        .find(|preset| preset.name == name)
        .ok_or(PresetError::Unknown)
}

pub fn names() -> Result<Vec<&'static str>, PresetError> {
    Ok(table()?.iter().map(|preset| preset.name.as_str()).collect())
}

/// A preset as a ready-to-store destination configuration: its endpoint (when it has one),
/// header templates, event kinds and log format, plus the names of the credential secrets the
/// headers expect. It holds placeholders only, never a secret.
#[derive(Debug, Clone, PartialEq)]
pub struct PresetTemplate {
    pub name: PresetName,
    pub config: Value,
    pub required_secrets: Vec<String>,
}

pub fn import(name: &str) -> Result<PresetTemplate, PresetError> {
    let preset = lookup(name)?;
    let mut config = Map::new();
    config.insert("template".to_owned(), json!(preset.name));
    if let Some(endpoint) = &preset.endpoint {
        config.insert("endpoint".to_owned(), json!(endpoint));
    }
    if !preset.raw_headers.is_empty() {
        config.insert("headers".to_owned(), json!(preset.raw_headers));
    }
    if let Some(kinds) = &preset.event_kinds {
        let names: Vec<&str> = kinds.iter().map(EventKind::as_str).collect();
        config.insert("event_kinds".to_owned(), json!(names));
    }
    if let Some(format) = preset.log_format {
        config.insert("log_format".to_owned(), json!(format.as_str()));
    }
    Ok(PresetTemplate {
        name: preset.name(),
        config: Value::Object(config),
        required_secrets: preset.secrets.clone(),
    })
}

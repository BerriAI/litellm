//! `xtask gen-integrations`: validates the driver manifests and writes what is derived from
//! them, so a registered name exists in exactly one hand-written place.
//!
//! Guardrails: `domain::guardrails::driver_kind` (every registered name) and, as soon as one
//! `owner = "p8"` driver is listed, the server's registry composition.
//!
//! Integrations: `domain::integrations::kind_gen` (the kinds, their metadata and the legacy
//! name table), the configuration schema of every kind (`schemas/` and the table the schema
//! checker embeds) and, as soon as one block names a driver, the server's registry composition.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::str::FromStr;

use litellm_domain::guardrails::Mode;
use litellm_domain::integrations::EventKind;
use litellm_domain::license::feature::FeatureId;
use serde::Deserialize;
use serde_json::Value;

use crate::XtaskError;

pub const GUARDRAIL_MANIFEST: &str = "crates/infra-guardrails-core/manifest.toml";
pub const DRIVER_KIND_PATH: &str = "crates/domain/src/guardrails/driver_kind.rs";
pub const SERVER_REGISTRY_PATH: &str = "crates/server/src/guardrail_registry_gen.rs";

const CAPABILITIES: [&str; 8] = [
    "block",
    "mask",
    "modify",
    "route",
    "flag",
    "reversible_mask",
    "stream_incremental",
    "adds_tools",
];
const INSPECTS: [&str; 7] = [
    "texts",
    "images",
    "tools",
    "tool_calls",
    "structured_messages",
    "mcp_args",
    "files",
];
const DATA_CATEGORIES: [&str; 5] = ["content", "images", "tools", "identity", "headers"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Owner {
    P7,
    P8,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriverEntry {
    pub id: String,
    pub owner: Owner,
    #[serde(rename = "crate")]
    pub crate_name: Option<String>,
    pub driver: Option<String>,
    pub aliases: Vec<String>,
    pub legacy_names: Vec<String>,
    pub supported_modes: Vec<String>,
    pub inspects: Vec<String>,
    pub capabilities: Vec<String>,
    pub cost_units: Vec<String>,
    pub config_schema: String,
    pub secrets: Vec<String>,
    pub request_overridable: Vec<String>,
    pub data_categories: Vec<String>,
    #[serde(default)]
    pub license_feature: Option<String>,
    #[serde(default)]
    pub default_api_base: Option<String>,
    /// The driver this entry is a preset of: its own registered name and license feature, the
    /// behaviour of the driver it names.
    #[serde(default)]
    pub preset_of: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub driver: Vec<DriverEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedFile {
    pub path: &'static str,
    pub content: String,
}

fn invalid(entry: &str, why: &str) -> XtaskError {
    XtaskError::Manifest(format!("driver `{entry}`: {why}"))
}

fn check_subset(
    entry: &str,
    field: &str,
    got: &[String],
    allowed: &[&str],
) -> Result<(), XtaskError> {
    match got.iter().find(|value| !allowed.contains(&value.as_str())) {
        Some(value) => Err(invalid(entry, &format!("unknown {field} `{value}`"))),
        None => Ok(()),
    }
}

fn valid_id(id: &str) -> bool {
    let mut chars = id.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && chars
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-' | '/'))
}

fn check_entry(e: &DriverEntry) -> Result<(), XtaskError> {
    let id = e.id.as_str();
    if !valid_id(id) {
        return Err(invalid(
            id,
            "id must be lowercase letters, digits and `_-/`",
        ));
    }
    let modes: Vec<&str> = Mode::ALL.iter().map(|mode| mode.name()).collect();
    check_subset(id, "mode", &e.supported_modes, &modes)?;
    check_subset(id, "capability", &e.capabilities, &CAPABILITIES)?;
    check_subset(id, "inspects", &e.inspects, &INSPECTS)?;
    check_subset(id, "data category", &e.data_categories, &DATA_CATEGORIES)?;
    if let Some(feature) = &e.license_feature
        && FeatureId::from_str(feature).is_err()
    {
        return Err(invalid(id, &format!("unknown license feature `{feature}`")));
    }
    if let Some(base) = &e.default_api_base
        && !url::Url::parse(base).is_ok_and(|url| matches!(url.scheme(), "http" | "https"))
    {
        return Err(invalid(id, "default_api_base must be an http or https URL"));
    }
    match (e.owner, &e.crate_name, &e.driver) {
        (Owner::P8, Some(_), Some(_)) if !e.supported_modes.is_empty() => Ok(()),
        (Owner::P8, _, _) => Err(invalid(
            id,
            "a p8 driver needs `crate`, `driver` and at least one supported mode",
        )),
        (Owner::P7, None, None) => Ok(()),
        (Owner::P7, _, _) => Err(invalid(id, "a p7 driver only reserves the name")),
    }
}

fn variant_of(id: &str) -> String {
    id.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(|word| {
            let mut chars = word.chars();
            chars
                .next()
                .map(|first| first.to_ascii_uppercase().to_string() + chars.as_str())
                .unwrap_or_default()
        })
        .collect()
}

fn check_preset(entry: &DriverEntry, all: &[DriverEntry]) -> Result<(), XtaskError> {
    let Some(base) = &entry.preset_of else {
        return Ok(());
    };
    if entry.license_feature.is_none() {
        return Err(invalid(
            &entry.id,
            "a preset exists to carry its own license feature",
        ));
    }
    match all.iter().find(|other| &other.id == base) {
        Some(target) if target.preset_of.is_none() => Ok(()),
        Some(_) => Err(invalid(
            &entry.id,
            "a preset cannot be a preset of a preset",
        )),
        None => Err(invalid(
            &entry.id,
            &format!("preset_of `{base}` is not a registered driver"),
        )),
    }
}

pub fn parse_manifest(src: &str) -> Result<Manifest, XtaskError> {
    let manifest: Manifest =
        toml::from_str(src).map_err(|err| XtaskError::Manifest(err.to_string()))?;
    let mut names = BTreeSet::new();
    let mut variants = BTreeSet::new();
    for entry in &manifest.driver {
        check_entry(entry)?;
        for name in std::iter::once(&entry.id)
            .chain(&entry.aliases)
            .chain(&entry.legacy_names)
        {
            if !names.insert(name.as_str()) {
                return Err(invalid(
                    &entry.id,
                    &format!("name `{name}` is registered twice"),
                ));
            }
        }
        if !variants.insert(variant_of(&entry.id)) {
            return Err(invalid(
                &entry.id,
                "id collides with another driver's enum variant",
            ));
        }
    }
    for entry in &manifest.driver {
        check_preset(entry, &manifest.driver)?;
    }
    Ok(manifest)
}

fn render_driver_kind(m: &Manifest) -> String {
    let variants: Vec<(String, &DriverEntry)> = m
        .driver
        .iter()
        .map(|entry| (variant_of(&entry.id), entry))
        .collect();
    let mut out = String::new();
    out.push_str(concat!(
        "//! Registered guardrail driver names (§8.20.10). @generated by `xtask gen-integrations`\n",
        "//! from crates/infra-guardrails-core/manifest.toml. Do not edit.\n\n",
        "use crate::integrations::consent::DataCategory;\n",
        "use crate::license::feature::FeatureId;\n\n",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]\n",
        "pub enum DriverKind {\n",
    ));
    for (variant, _) in &variants {
        out.push_str(&format!("    {variant},\n"));
    }
    out.push_str(&format!(
        "}}\n\nimpl DriverKind {{\n    pub const ALL: [DriverKind; {}] = [\n",
        variants.len()
    ));
    for (variant, _) in &variants {
        out.push_str(&format!("        DriverKind::{variant},\n"));
    }
    out.push_str("    ];\n\n    pub fn name(self) -> &'static str {\n        match self {\n");
    for (variant, entry) in &variants {
        out.push_str(&format!(
            "            DriverKind::{variant} => \"{}\",\n",
            entry.id
        ));
    }
    out.push_str(
        "        }\n    }\n\n    pub fn from_name(name: &str) -> Option<DriverKind> {\n        match name {\n",
    );
    for (variant, entry) in &variants {
        for name in std::iter::once(&entry.id)
            .chain(&entry.aliases)
            .chain(&entry.legacy_names)
        {
            out.push_str(&format!(
                "            \"{name}\" => Some(DriverKind::{variant}),\n"
            ));
        }
    }
    out.push_str("            _ => None,\n        }\n    }\n\n");
    out.push_str(
        "    pub fn data_categories(self) -> &'static [DataCategory] {\n        match self {\n",
    );
    for (variant, entry) in &variants {
        let items: Vec<String> = entry
            .data_categories
            .iter()
            .map(|category| format!("DataCategory::{}", variant_of(category)))
            .collect();
        out.push_str(&format!(
            "            DriverKind::{variant} => &[{}],\n",
            items.join(", ")
        ));
    }
    out.push_str(
        "        }\n    }\n\n    pub fn request_overridable(self) -> &'static [&'static str] {\n        match self {\n",
    );
    for (variant, entry) in &variants {
        let items: Vec<String> = entry
            .request_overridable
            .iter()
            .map(|key| format!("\"{key}\""))
            .collect();
        out.push_str(&format!(
            "            DriverKind::{variant} => &[{}],\n",
            items.join(", ")
        ));
    }
    out.push_str(
        "        }\n    }\n\n    pub fn license_feature(self) -> Option<FeatureId> {\n        match self {\n",
    );
    for (variant, entry) in &variants {
        match &entry.license_feature {
            Some(feature) => out.push_str(&format!(
                "            DriverKind::{variant} => Some(FeatureId::{}),\n",
                variant_of(feature)
            )),
            None => out.push_str(&format!("            DriverKind::{variant} => None,\n")),
        }
    }
    out.push_str(
        "        }\n    }\n\n    pub fn default_api_base(self) -> Option<&'static str> {\n        match self {\n",
    );
    for (variant, entry) in &variants {
        match &entry.default_api_base {
            Some(base) => out.push_str(&format!(
                "            DriverKind::{variant} => Some(\"{base}\"),\n"
            )),
            None => out.push_str(&format!("            DriverKind::{variant} => None,\n")),
        }
    }
    out.push_str("        }\n    }\n}\n");
    out
}

fn render_server_registry(m: &Manifest) -> Option<String> {
    let owned: Vec<&DriverEntry> = m
        .driver
        .iter()
        .filter(|entry| entry.owner == Owner::P8)
        .collect();
    if owned.is_empty() {
        return None;
    }
    let mut out = String::from(concat!(
        "//! The guardrail registry composition root. @generated by `xtask gen-integrations`\n",
        "//! from crates/infra-guardrails-core/manifest.toml. Do not edit.\n\n",
        "use std::sync::Arc;\n\n",
        "use litellm_infra_guardrails_core::{DuplicateDriverName, StaticGuardrailRegistry};\n\n",
        "pub fn guardrail_registry() -> Result<StaticGuardrailRegistry, DuplicateDriverName> {\n",
        "    let registry = StaticGuardrailRegistry::new();\n",
    ));
    for entry in owned {
        let names: Vec<String> = std::iter::once(&entry.id)
            .chain(&entry.aliases)
            .chain(&entry.legacy_names)
            .map(|name| format!("\"{name}\""))
            .collect();
        let crate_ident = entry
            .crate_name
            .as_deref()
            .unwrap_or_default()
            .replace('-', "_");
        out.push_str(&format!(
            "    let registry = registry.register(&[{}], Arc::new(litellm_{crate_ident}::{}::new()))?;\n",
            names.join(", "),
            entry.driver.as_deref().unwrap_or_default(),
        ));
    }
    out.push_str("    Ok(registry)\n}\n");
    Some(out)
}

pub fn render(m: &Manifest) -> Vec<GeneratedFile> {
    let mut files = vec![GeneratedFile {
        path: DRIVER_KIND_PATH,
        content: render_driver_kind(m),
    }];
    if let Some(content) = render_server_registry(m) {
        files.push(GeneratedFile {
            path: SERVER_REGISTRY_PATH,
            content,
        });
    }
    files
}

fn rustfmt(root: &Path, src: &str) -> Result<String, XtaskError> {
    let mut child = Command::new("rustfmt")
        .args(["--edition", "2024"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(src.as_bytes())?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(XtaskError::Command {
            program: "rustfmt",
            status: output.status.code().unwrap_or(-1),
            stderr: String::from_utf8(output.stderr)?,
        });
    }
    Ok(String::from_utf8(output.stdout)?)
}

pub const INTEGRATION_MANIFEST: &str = "crates/infra-integrations-core/manifest.toml";
pub const LEGACY_OWNERS: &str = "crates/infra-integrations-core/legacy_owners.toml";
pub const LEGACY_NAMES: &str = "tests/test_suite/fixtures/integrations/legacy_names.toml";
pub const KIND_GEN_PATH: &str = "crates/domain/src/integrations/kind_gen.rs";
pub const REGISTRY_GEN_PATH: &str = "crates/server/src/registry_gen.rs";
pub const SCHEMA_TABLE_GEN_PATH: &str = "crates/infra-integrations-core/src/schema_table_gen.rs";
pub const SCHEMA_DIR: &str = "crates/infra-integrations-core/schemas";
const SCHEMA_SUFFIX: &str = ".schema.json";
const SCHEMA_DRAFT: &str = "https://json-schema.org/draft/2020-12/schema";

const SCHEMA_KEYWORDS: [&str; 7] = [
    "type",
    "properties",
    "additionalProperties",
    "items",
    "enum",
    "required",
    "description",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Family {
    Tracing,
    Logs,
    Sinks,
    Metrics,
    Finops,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Delivery {
    Event,
    Scheduled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ContentNeed {
    Never,
    Optional,
    Required,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScopeName {
    Global,
    Org,
    Team,
    Key,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    pub max_events: u32,
    pub max_bytes: String,
    pub max_linger: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntegrationEntry {
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub family: Family,
    #[serde(rename = "crate")]
    pub crate_name: Option<String>,
    pub driver: Option<String>,
    pub delivery: Delivery,
    pub consumes: Vec<String>,
    pub requires_content: ContentNeed,
    pub scopes: Vec<ScopeName>,
    pub feature: String,
    pub config_schema: String,
    #[serde(default)]
    pub secrets: Vec<String>,
    pub batch: Option<Batch>,
    #[serde(default)]
    pub legacy_names: Vec<String>,
    pub legacy_source: Option<String>,
    pub schema: toml::Table,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntegrationManifest {
    pub integration: Vec<IntegrationEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OwnerKind {
    Elsewhere,
    NotApplicable,
    Rejected,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwnerGroup {
    pub kind: OwnerKind,
    pub to: Option<String>,
    pub reason: Option<String>,
    pub names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DottedPath {
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyOwners {
    pub dotted_path: DottedPath,
    pub owner: Vec<OwnerGroup>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyNames {
    pub literal: Vec<String>,
    pub outside_literal: Vec<String>,
    pub table_names: Vec<String>,
}

impl LegacyNames {
    pub fn all(&self) -> impl Iterator<Item = &String> {
        self.literal
            .iter()
            .chain(&self.outside_literal)
            .chain(&self.table_names)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedText {
    pub path: String,
    pub content: String,
}

fn bad(entry: &str, why: &str) -> XtaskError {
    XtaskError::Manifest(format!("integration `{entry}`: {why}"))
}

fn valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn names_of(entry: &IntegrationEntry) -> BTreeSet<&str> {
    std::iter::once(&entry.id)
        .chain(&entry.aliases)
        .chain(&entry.legacy_names)
        .map(String::as_str)
        .collect()
}

/// `Some(None)` for `core`, `Some(Some(feature))` for a known feature id, `None` otherwise.
pub fn feature_of(name: &str) -> Option<Option<FeatureId>> {
    match name {
        "core" => Some(None),
        other => FeatureId::from_str(other).ok().map(Some),
    }
}

fn check_unique<'a>(
    entry: &str,
    field: &str,
    values: impl IntoIterator<Item = &'a String>,
) -> Result<(), XtaskError> {
    let mut seen = BTreeSet::new();
    for value in values {
        if !valid_name(value) {
            return Err(bad(
                entry,
                &format!("{field} `{value}` must be lowercase letters, digits and `_`"),
            ));
        }
        if !seen.insert(value.as_str()) {
            return Err(bad(entry, &format!("{field} `{value}` is listed twice")));
        }
    }
    Ok(())
}

fn parse_bytes(text: &str) -> Option<u64> {
    let split = text.find(|c: char| !c.is_ascii_digit())?;
    let (digits, unit) = text.split_at(split);
    let factor: u64 = match unit {
        "B" => 1,
        "KiB" => 1 << 10,
        "MiB" => 1 << 20,
        "GiB" => 1 << 30,
        _ => return None,
    };
    digits.parse::<u64>().ok()?.checked_mul(factor)
}

fn check_batch(id: &str, batch: &Batch) -> Result<(), XtaskError> {
    let bytes = parse_bytes(&batch.max_bytes).filter(|bytes| *bytes > 0);
    let linger = humantime::parse_duration(&batch.max_linger).ok();
    if batch.max_events == 0 || bytes.is_none() || linger.is_none_or(|d| d.is_zero()) {
        return Err(bad(
            id,
            "batch needs max_events > 0, max_bytes like `4MiB` and max_linger like `5s`",
        ));
    }
    Ok(())
}

fn driver_shape(driver: &str) -> bool {
    driver.split_once("::").is_some_and(|(module, ty)| {
        valid_name(module)
            && ty.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && ty.chars().all(|c| c.is_ascii_alphanumeric())
    })
}

fn json_of(table: &toml::Table) -> Result<Value, XtaskError> {
    serde_json::to_value(table).map_err(|err| XtaskError::Manifest(format!("schema: {err}")))
}

fn child(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_owned()
    } else {
        format!("{path}.{key}")
    }
}

fn check_schema(id: &str, node: &Value, path: &str) -> Result<(), XtaskError> {
    let at = if path.is_empty() { "<root>" } else { path };
    let Some(map) = node.as_object() else {
        return Err(bad(id, &format!("schema at `{at}` must be a table")));
    };
    if let Some(key) = map
        .keys()
        .find(|key| !SCHEMA_KEYWORDS.contains(&key.as_str()))
    {
        return Err(bad(
            id,
            &format!("schema keyword `{key}` at `{at}` is not supported"),
        ));
    }
    let kind = map.get("type").and_then(Value::as_str).unwrap_or_default();
    let allowed: &[&str] = match kind {
        "object" => &[
            "type",
            "properties",
            "additionalProperties",
            "required",
            "description",
        ],
        "array" => &["type", "items", "description"],
        "string" => &["type", "enum", "description"],
        "integer" | "number" | "boolean" => &["type", "description"],
        _ => return Err(bad(id, &format!("schema at `{at}` needs a supported type"))),
    };
    if let Some(key) = map.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(bad(
            id,
            &format!("schema keyword `{key}` at `{at}` does not apply to type {kind}"),
        ));
    }
    if path.is_empty() && kind != "object" {
        return Err(bad(id, "the schema root must be an object"));
    }
    match kind {
        "object" => check_object_schema(id, map, path, at),
        "array" => match map.get("items") {
            Some(items) => check_schema(id, items, &format!("{path}[]")),
            None => Err(bad(id, &format!("array schema at `{at}` needs items"))),
        },
        "string" => check_enum(id, map.get("enum"), at),
        _ => Ok(()),
    }
}

fn check_enum(id: &str, values: Option<&Value>, at: &str) -> Result<(), XtaskError> {
    let Some(values) = values else {
        return Ok(());
    };
    let strings = values
        .as_array()
        .filter(|list| !list.is_empty() && list.iter().all(Value::is_string));
    match strings {
        Some(_) => Ok(()),
        None => Err(bad(
            id,
            &format!("enum at `{at}` must be a non-empty list of strings"),
        )),
    }
}

fn check_object_schema(
    id: &str,
    map: &serde_json::Map<String, Value>,
    path: &str,
    at: &str,
) -> Result<(), XtaskError> {
    match map.get("additionalProperties") {
        Some(Value::Bool(false)) => {}
        Some(extra @ Value::Object(_)) => check_schema(id, extra, &format!("{path}{{}}"))?,
        _ => {
            return Err(bad(
                id,
                &format!(
                    "object schema at `{at}` must close additionalProperties (false or a schema)"
                ),
            ));
        }
    }
    let empty = serde_json::Map::new();
    let properties = match map.get("properties") {
        None => &empty,
        Some(value) => value
            .as_object()
            .ok_or_else(|| bad(id, &format!("properties at `{at}` must be a table")))?,
    };
    for (name, node) in properties {
        check_schema(id, node, &child(path, name))?;
    }
    let Some(required) = map.get("required") else {
        return Ok(());
    };
    let names = required
        .as_array()
        .and_then(|list| list.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
        .ok_or_else(|| bad(id, &format!("required at `{at}` must be a list of names")))?;
    match names.iter().find(|name| !properties.contains_key(**name)) {
        Some(name) => Err(bad(
            id,
            &format!("required `{name}` at `{at}` is not a declared property"),
        )),
        None => Ok(()),
    }
}

fn check_event_kinds(id: &str, kinds: &[String]) -> Result<(), XtaskError> {
    let mut seen = BTreeSet::new();
    for kind in kinds {
        if EventKind::from_str(kind).is_err() {
            return Err(bad(id, &format!("unknown event kind `{kind}`")));
        }
        if !seen.insert(kind.as_str()) {
            return Err(bad(id, &format!("event kind `{kind}` is listed twice")));
        }
    }
    Ok(())
}

fn check_driver(entry: &IntegrationEntry) -> Result<(), XtaskError> {
    match (&entry.crate_name, &entry.driver) {
        (None, None) => Ok(()),
        (Some(krate), Some(driver))
            if krate.starts_with("infra-integrations-")
                && krate != "infra-integrations-core"
                && driver_shape(driver) =>
        {
            Ok(())
        }
        _ => Err(bad(
            &entry.id,
            "`crate` (an infra-integrations family crate) and `driver` (`module::Type`) are set together or not at all",
        )),
    }
}

fn check_integration(entry: &IntegrationEntry) -> Result<(), XtaskError> {
    let id = entry.id.as_str();
    if !valid_name(id) {
        return Err(bad(id, "id must be lowercase letters, digits and `_`"));
    }
    check_unique(id, "alias", &entry.aliases)?;
    if entry.aliases.contains(&entry.id) {
        return Err(bad(id, "an alias repeats the id"));
    }
    check_unique(id, "legacy name", &entry.legacy_names)?;
    check_unique(id, "secret", &entry.secrets)?;
    if feature_of(&entry.feature).is_none() {
        return Err(bad(
            id,
            &format!(
                "feature `{}` is not `core` or a known feature id",
                entry.feature
            ),
        ));
    }
    if entry.consumes.is_empty() {
        return Err(bad(id, "consumes needs at least one event kind"));
    }
    check_event_kinds(id, &entry.consumes)?;
    if entry.scopes.is_empty() {
        return Err(bad(id, "scopes needs at least one scope"));
    }
    check_driver(entry)?;
    let name = entry.config_schema.as_str();
    if !name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        || !name.chars().all(|c| c.is_ascii_alphanumeric())
    {
        return Err(bad(id, "config_schema must be a CamelCase type name"));
    }
    if let Some(batch) = &entry.batch {
        check_batch(id, batch)?;
    }
    check_schema(id, &json_of(&entry.schema)?, "")
}

pub fn parse_integration_manifest(src: &str) -> Result<IntegrationManifest, XtaskError> {
    let manifest: IntegrationManifest =
        toml::from_str(src).map_err(|err| XtaskError::Manifest(err.to_string()))?;
    let mut owner_of: BTreeMap<&str, &str> = BTreeMap::new();
    let mut variants = BTreeSet::new();
    for entry in &manifest.integration {
        check_integration(entry)?;
        for name in names_of(entry) {
            if let Some(other) = owner_of.insert(name, entry.id.as_str()) {
                return Err(bad(
                    &entry.id,
                    &format!("name `{name}` is registered twice (also by `{other}`)"),
                ));
            }
        }
        if !variants.insert(variant_of(&entry.id)) {
            return Err(bad(
                &entry.id,
                "id collides with another integration's enum variant",
            ));
        }
    }
    Ok(manifest)
}

pub fn parse_legacy_owners(src: &str) -> Result<LegacyOwners, XtaskError> {
    let owners: LegacyOwners =
        toml::from_str(src).map_err(|err| XtaskError::Manifest(err.to_string()))?;
    let mut seen = BTreeSet::new();
    for group in &owners.owner {
        let described = match group.kind {
            OwnerKind::Elsewhere => group.to.as_deref().is_some_and(|to| !to.is_empty()),
            OwnerKind::NotApplicable | OwnerKind::Rejected => group
                .reason
                .as_deref()
                .is_some_and(|reason| !reason.is_empty()),
        };
        if !described {
            return Err(XtaskError::Manifest(format!(
                "legacy owner group {:?}: `elsewhere` needs `to`, the other kinds need `reason`",
                group.names
            )));
        }
        if let Some(name) = group.names.iter().find(|name| !seen.insert(name.as_str())) {
            return Err(XtaskError::Manifest(format!(
                "legacy name `{name}` has two owners in legacy_owners.toml"
            )));
        }
    }
    Ok(owners)
}

pub fn parse_legacy_names(src: &str) -> Result<LegacyNames, XtaskError> {
    toml::from_str(src).map_err(|err| XtaskError::Manifest(err.to_string()))
}

/// Every legacy name resolves to exactly one owner: a manifest block or an explicit entry of
/// `legacy_owners.toml`. A missing name fails generation, a doubly owned name too.
pub fn check_legacy_names(
    manifest: &IntegrationManifest,
    owners: &LegacyOwners,
    names: &LegacyNames,
) -> Result<(), XtaskError> {
    let in_manifest: BTreeSet<&str> = manifest.integration.iter().flat_map(names_of).collect();
    let in_owners: BTreeSet<&str> = owners
        .owner
        .iter()
        .flat_map(|group| group.names.iter().map(String::as_str))
        .collect();
    if let Some(name) = in_manifest.intersection(&in_owners).next() {
        return Err(XtaskError::Manifest(format!(
            "legacy name `{name}` is owned by a manifest block and listed in legacy_owners.toml"
        )));
    }
    let missing: Vec<&str> = names
        .all()
        .map(String::as_str)
        .filter(|name| !in_manifest.contains(name) && !in_owners.contains(name))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(XtaskError::Manifest(format!(
        "legacy names without a driver or an owner: {}",
        missing.join(", ")
    )))
}

fn lit(text: &str) -> String {
    format!("{text:?}")
}

fn or_pattern<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> String {
    names
        .into_iter()
        .map(|name| lit(name.as_ref()))
        .collect::<Vec<_>>()
        .join(" | ")
}

fn feature_expr(entry: &IntegrationEntry) -> String {
    match feature_of(&entry.feature) {
        Some(Some(feature)) => format!("Some(FeatureId::{feature:?})"),
        _ => "None".to_owned(),
    }
}

fn kind_arms(manifest: &IntegrationManifest, arm: impl Fn(&IntegrationEntry) -> String) -> String {
    manifest
        .integration
        .iter()
        .map(|entry| {
            format!(
                "            IntegrationKind::{} => {},\n",
                variant_of(&entry.id),
                arm(entry)
            )
        })
        .collect()
}

fn legacy_target_arms(manifest: &IntegrationManifest, owners: &LegacyOwners) -> String {
    let mut arms = String::new();
    for entry in &manifest.integration {
        arms.push_str(&format!(
            "        {} => Some(LegacyTarget::Driver(IntegrationKind::{})),\n",
            or_pattern(names_of(entry)),
            variant_of(&entry.id)
        ));
    }
    for group in &owners.owner {
        let text = |value: &Option<String>| lit(value.as_deref().unwrap_or_default());
        let target = match group.kind {
            OwnerKind::Elsewhere => format!("Elsewhere({})", text(&group.to)),
            OwnerKind::NotApplicable => format!("NotApplicable({})", text(&group.reason)),
            OwnerKind::Rejected => format!("Rejected({})", text(&group.reason)),
        };
        arms.push_str(&format!(
            "        {} => Some(LegacyTarget::{target}),\n",
            or_pattern(&group.names)
        ));
    }
    arms.push_str(&format!(
        "        other if other.contains('.') => Some(LegacyTarget::Rejected({})),\n        _ => None,\n",
        lit(&owners.dotted_path.reason)
    ));
    arms
}

const KIND_HEAD: &str = concat!(
    "//! The destination kinds the gateway ships (§8.19.6). @generated by `xtask gen-integrations`\n",
    "//! from crates/infra-integrations-core/manifest.toml and legacy_owners.toml. Do not edit.\n\n",
    "use crate::license::feature::FeatureId;\n\n",
    "#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]\n",
    "pub enum IntegrationKind {\n",
);

const KIND_SUPPORT_TYPES: &str = concat!(
    "#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]\n",
    "pub enum IntegrationFamily {\n    Tracing,\n    Logs,\n    Sinks,\n    Metrics,\n    Finops,\n}\n\n",
    "#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]\n",
    "pub enum DeliveryMode {\n    Event,\n    Scheduled,\n}\n\n",
    "#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]\n",
    "pub enum ScopeLevel {\n    Global,\n    Org,\n    Team,\n    Key,\n}\n\n",
    "/// Where a name of the old system lands.\n",
    "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n",
    "pub enum LegacyTarget {\n",
    "    Driver(IntegrationKind),\n    Elsewhere(&'static str),\n",
    "    NotApplicable(&'static str),\n    Rejected(&'static str),\n}\n\n",
);

fn render_kind(manifest: &IntegrationManifest, owners: &LegacyOwners) -> String {
    let entries = &manifest.integration;
    let variants: Vec<String> = entries.iter().map(|entry| variant_of(&entry.id)).collect();
    let controlled: Vec<String> = entries
        .iter()
        .filter(|entry| feature_expr(entry) != "None")
        .map(|entry| format!("IntegrationKind::{},", variant_of(&entry.id)))
        .collect();
    let mut out = String::from(KIND_HEAD);
    for variant in &variants {
        out.push_str(&format!("    {variant},\n"));
    }
    out.push_str("}\n\npersisted_names!(IntegrationKind, id, {\n");
    for entry in entries {
        out.push_str(&format!(
            "    {} => {},\n",
            variant_of(&entry.id),
            lit(&entry.id)
        ));
    }
    out.push_str("});\n\n");
    out.push_str(KIND_SUPPORT_TYPES);
    out.push_str(&format!(
        "impl IntegrationKind {{\n    pub const ALL: [IntegrationKind; {}] = [\n",
        variants.len()
    ));
    for variant in &variants {
        out.push_str(&format!("        IntegrationKind::{variant},\n"));
    }
    out.push_str(&format!(
        "    ];\n\n    /// The kinds a license feature controls.\n    pub const CONTROLLED: [IntegrationKind; {}] = [\n",
        controlled.len()
    ));
    for kind in &controlled {
        out.push_str(&format!("        {kind}\n"));
    }
    out.push_str(
        "    ];\n\n    pub fn aliases(self) -> &'static [&'static str] {\n        match self {\n",
    );
    out.push_str(&kind_arms(manifest, |entry| {
        format!("&[{}]", or_list(&entry.aliases))
    }));
    out.push_str(
        "        }\n    }\n\n    pub fn family(self) -> IntegrationFamily {\n        match self {\n",
    );
    out.push_str(&kind_arms(manifest, |entry| {
        format!("IntegrationFamily::{:?}", entry.family)
    }));
    out.push_str(concat!(
        "        }\n    }\n\n",
        "    /// The licensed feature a destination of this kind needs; `None` for the core kinds,\n",
        "    /// which deliver whatever the license state is (§8.17.13).\n",
        "    pub fn feature(self) -> Option<FeatureId> {\n        match self {\n",
    ));
    out.push_str(&kind_arms(manifest, feature_expr));
    out.push_str(
        "        }\n    }\n\n    pub fn delivery(self) -> DeliveryMode {\n        match self {\n",
    );
    out.push_str(&kind_arms(manifest, |entry| {
        format!("DeliveryMode::{:?}", entry.delivery)
    }));
    out.push_str(concat!(
        "        }\n    }\n\n",
        "    /// The scope levels a destination of this kind may be created at.\n",
        "    pub fn scopes(self) -> &'static [ScopeLevel] {\n        match self {\n",
    ));
    out.push_str(&kind_arms(manifest, |entry| {
        let levels: Vec<String> = entry
            .scopes
            .iter()
            .map(|scope| format!("ScopeLevel::{scope:?}"))
            .collect();
        format!("&[{}]", levels.join(", "))
    }));
    out.push_str(
        "        }\n    }\n\n    /// The kind a registered id or alias names.\n    pub fn resolve(name: &str) -> Option<IntegrationKind> {\n        match name {\n",
    );
    for entry in entries {
        out.push_str(&format!(
            "            {} => Some(IntegrationKind::{}),\n",
            or_pattern(std::iter::once(&entry.id).chain(&entry.aliases)),
            variant_of(&entry.id)
        ));
    }
    out.push_str("            _ => None,\n        }\n    }\n}\n\n");
    out.push_str("/// Where an accepted name of the old system lands (appendix A.3.1).\npub fn legacy_target(name: &str) -> Option<LegacyTarget> {\n    match name {\n");
    out.push_str(&legacy_target_arms(manifest, owners));
    out.push_str("    }\n}\n");
    out
}

fn or_list(names: &[String]) -> String {
    names
        .iter()
        .map(|name| lit(name))
        .collect::<Vec<_>>()
        .join(", ")
}

fn render_registry(manifest: &IntegrationManifest) -> Option<String> {
    let driven: Vec<&IntegrationEntry> = manifest
        .integration
        .iter()
        .filter(|entry| entry.driver.is_some())
        .collect();
    if driven.is_empty() {
        return None;
    }
    let mut out = String::from(concat!(
        "//! The integration driver composition root. @generated by `xtask gen-integrations`\n",
        "//! from crates/infra-integrations-core/manifest.toml. Do not edit.\n\n",
        "use std::sync::Arc;\n\n",
        "use litellm_domain::integrations::IntegrationKind;\n",
        "use litellm_infra_integrations_core::DriverDeps;\n",
        "use litellm_ports::integration::{ExportDriver, IntegrationDriver};\n\n",
    ));
    for (name, trait_name, delivery) in [
        ("build_driver", "IntegrationDriver", Delivery::Event),
        ("build_export_driver", "ExportDriver", Delivery::Scheduled),
    ] {
        let arms: Vec<&&IntegrationEntry> = driven
            .iter()
            .filter(|entry| entry.delivery == delivery)
            .collect();
        if arms.is_empty() {
            out.push_str(&format!(
                "pub fn {name}(_kind: IntegrationKind, _deps: &DriverDeps) -> Option<Arc<dyn {trait_name}>> {{\n    None\n}}\n\n"
            ));
            continue;
        }
        out.push_str(&format!(
            "pub fn {name}(kind: IntegrationKind, deps: &DriverDeps) -> Option<Arc<dyn {trait_name}>> {{\n    match kind {{\n"
        ));
        for entry in &arms {
            let krate = entry
                .crate_name
                .as_deref()
                .unwrap_or_default()
                .replace('-', "_");
            out.push_str(&format!(
                "        IntegrationKind::{} => Some(Arc::new(litellm_{krate}::{}::new(deps))),\n",
                variant_of(&entry.id),
                entry.driver.as_deref().unwrap_or_default(),
            ));
        }
        if arms.len() < manifest.integration.len() {
            out.push_str("        _ => None,\n");
        }
        out.push_str("    }\n}\n\n");
    }
    out.truncate(out.trim_end().len());
    out.push('\n');
    Some(out)
}

fn render_schema_table(manifest: &IntegrationManifest) -> String {
    let mut out = format!(
        concat!(
            "//! The generated configuration schema of every kind. @generated by `xtask gen-integrations`\n",
            "//! from crates/infra-integrations-core/manifest.toml. Do not edit.\n\n",
            "use litellm_domain::integrations::IntegrationKind;\n\n",
            "pub(crate) const SCHEMAS: [(IntegrationKind, &str); {}] = [\n"
        ),
        manifest.integration.len()
    );
    for entry in &manifest.integration {
        out.push_str(&format!(
            "    (\n        IntegrationKind::{},\n        include_str!(\"../schemas/{}{SCHEMA_SUFFIX}\"),\n    ),\n",
            variant_of(&entry.id),
            entry.id
        ));
    }
    out.push_str("];\n");
    out
}

fn render_schema_document(entry: &IntegrationEntry) -> Result<String, XtaskError> {
    let Value::Object(mut document) = json_of(&entry.schema)? else {
        return Err(bad(&entry.id, "the schema root must be a table"));
    };
    document.insert("$schema".to_owned(), Value::String(SCHEMA_DRAFT.to_owned()));
    document.insert(
        "title".to_owned(),
        Value::String(entry.config_schema.clone()),
    );
    Ok(serde_json::to_string_pretty(&Value::Object(document))? + "\n")
}

/// Checks the manifest against the legacy name list and renders every derived file.
pub fn generate_integrations(
    manifest: &IntegrationManifest,
    owners: &LegacyOwners,
    names: &LegacyNames,
) -> Result<Vec<GeneratedText>, XtaskError> {
    check_legacy_names(manifest, owners, names)?;
    let mut files = vec![
        GeneratedText {
            path: KIND_GEN_PATH.to_owned(),
            content: render_kind(manifest, owners),
        },
        GeneratedText {
            path: SCHEMA_TABLE_GEN_PATH.to_owned(),
            content: render_schema_table(manifest),
        },
    ];
    if let Some(content) = render_registry(manifest) {
        files.push(GeneratedText {
            path: REGISTRY_GEN_PATH.to_owned(),
            content,
        });
    }
    for entry in &manifest.integration {
        files.push(GeneratedText {
            path: format!("{SCHEMA_DIR}/{}{SCHEMA_SUFFIX}", entry.id),
            content: render_schema_document(entry)?,
        });
    }
    Ok(files)
}

fn read(root: &Path, relative: &str) -> Result<String, XtaskError> {
    Ok(std::fs::read_to_string(root.join(relative))?)
}

fn guardrail_outputs(root: &Path) -> Result<Vec<GeneratedText>, XtaskError> {
    let manifest = parse_manifest(&read(root, GUARDRAIL_MANIFEST)?)?;
    Ok(render(&manifest)
        .into_iter()
        .map(|file| GeneratedText {
            path: file.path.to_owned(),
            content: file.content,
        })
        .collect())
}

fn integration_outputs(root: &Path) -> Result<Vec<GeneratedText>, XtaskError> {
    generate_integrations(
        &parse_integration_manifest(&read(root, INTEGRATION_MANIFEST)?)?,
        &parse_legacy_owners(&read(root, LEGACY_OWNERS)?)?,
        &parse_legacy_names(&read(root, LEGACY_NAMES)?)?,
    )
}

fn schema_orphans(root: &Path, files: &[GeneratedText]) -> Result<Vec<String>, XtaskError> {
    let dir = root.join(SCHEMA_DIR);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut orphans = Vec::new();
    for item in std::fs::read_dir(dir)? {
        let name = item?.file_name().to_string_lossy().into_owned();
        let path = format!("{SCHEMA_DIR}/{name}");
        if name.ends_with(SCHEMA_SUFFIX) && !files.iter().any(|file| file.path == path) {
            orphans.push(path);
        }
    }
    orphans.sort();
    Ok(orphans)
}

/// Writes the generated files, or with `check` only reports the paths that differ. A registry
/// or schema left behind after its manifest entry went away counts as stale.
pub fn run(root: &Path, check: bool) -> Result<Vec<String>, XtaskError> {
    let mut files = guardrail_outputs(root)?;
    files.extend(integration_outputs(root)?);
    let mut stale = Vec::new();
    for file in &files {
        let content = if file.path.ends_with(".rs") {
            rustfmt(root, &file.content)?
        } else {
            file.content.clone()
        };
        let target = root.join(&file.path);
        if std::fs::read_to_string(&target).ok().as_deref() == Some(content.as_str()) {
            continue;
        }
        stale.push(file.path.clone());
        if !check {
            if let Some(dir) = target.parent() {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(&target, content)?;
        }
    }
    let mut orphans = schema_orphans(root, &files)?;
    for path in [SERVER_REGISTRY_PATH, REGISTRY_GEN_PATH] {
        if !files.iter().any(|file| file.path == path) && root.join(path).exists() {
            orphans.push(path.to_owned());
        }
    }
    for path in orphans {
        if !check {
            std::fs::remove_file(root.join(&path))?;
        }
        stale.push(path);
    }
    Ok(stale)
}

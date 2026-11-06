//! `xtask gen-integrations`: validates the guardrail driver manifest and writes what is derived
//! from it, so a registered name exists in exactly one hand-written place.
//!
//! Generated: `domain::guardrails::driver_kind` (every registered name) and, as soon as one
//! `owner = "p8"` driver is listed, the server's registry composition.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use litellm_domain::guardrails::Mode;
use serde::Deserialize;

use crate::XtaskError;

pub const GUARDRAIL_MANIFEST: &str = "crates/infra-guardrails-core/manifest.toml";
pub const DRIVER_KIND_PATH: &str = "crates/domain/src/guardrails/driver_kind.rs";
pub const SERVER_REGISTRY_PATH: &str = "crates/server/src/guardrail_registry_gen.rs";

const CAPABILITIES: [&str; 7] = [
    "block",
    "mask",
    "modify",
    "route",
    "flag",
    "reversible_mask",
    "stream_incremental",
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
    out.push_str("            _ => None,\n        }\n    }\n}\n");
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

/// Writes the generated files, or with `check` only reports the paths that differ. A server
/// registry left behind after the last p8 driver left the manifest counts as stale.
pub fn run(root: &Path, check: bool) -> Result<Vec<&'static str>, XtaskError> {
    let manifest = parse_manifest(&std::fs::read_to_string(root.join(GUARDRAIL_MANIFEST))?)?;
    let files = render(&manifest);
    let mut stale = Vec::new();
    for file in &files {
        let content = rustfmt(root, &file.content)?;
        let target = root.join(file.path);
        if std::fs::read_to_string(&target).ok().as_deref() == Some(content.as_str()) {
            continue;
        }
        stale.push(file.path);
        if !check {
            std::fs::write(&target, content)?;
        }
    }
    let orphan = !files.iter().any(|file| file.path == SERVER_REGISTRY_PATH)
        && root.join(SERVER_REGISTRY_PATH).exists();
    if orphan {
        stale.push(SERVER_REGISTRY_PATH);
        if !check {
            std::fs::remove_file(root.join(SERVER_REGISTRY_PATH))?;
        }
    }
    Ok(stale)
}

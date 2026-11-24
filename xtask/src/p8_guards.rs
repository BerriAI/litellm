//! `xtask p8-guards`: the source-level rules of the P8 integrations and observability work in
//! one gate (design D32). The runner owns the framework, each rule is added by the task that
//! introduces what it protects, and the last task runs them all.

use std::path::Path;

use crate::XtaskError;
use crate::repo::{FileSet, list_files};

/// A tracked file the rules read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFile {
    pub path: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub rule: &'static str,
    pub path: String,
    pub message: String,
}

pub struct Rule {
    pub id: &'static str,
    pub summary: &'static str,
    pub check: fn(&[SourceFile]) -> Vec<Violation>,
}

pub const RULES: [Rule; 2] = [
    Rule {
        id: "R1",
        summary: "a generated registry holds no implicit registration (inventory, linkme)",
        check: no_implicit_registration,
    },
    Rule {
        id: "R2",
        summary: "key authentication never reads or writes the external key store",
        check: auth_ignores_key_store,
    },
];

const AUTH_PATHS: [&str; 2] = ["crates/app/src/auth/", "crates/infra-postgres/src/auth.rs"];
const KEY_STORE_NAMES: [&str; 5] = [
    "SecretWriter",
    "SecretResolver",
    "StorageTarget",
    "KeyStorage",
    "key_storage",
];

const FORBIDDEN_CRATES: [&str; 2] = ["inventory", "linkme"];
const DEPENDENCY_TABLES: [&str; 3] = ["dependencies", "dev-dependencies", "build-dependencies"];

fn is_generated_registry(path: &str) -> bool {
    path.ends_with("registry_gen.rs")
}

fn names_forbidden_crate(source: &str) -> Option<&'static str> {
    FORBIDDEN_CRATES.iter().copied().find(|name| {
        source
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .any(|word| word == *name)
    })
}

fn forbidden_in_dependencies(table: &toml::Table) -> Option<&'static str> {
    table.iter().find_map(|(key, value)| {
        let package = value
            .as_table()
            .and_then(|spec| spec.get("package"))
            .and_then(toml::Value::as_str);
        [Some(key.as_str()), package]
            .into_iter()
            .flatten()
            .find_map(|name| FORBIDDEN_CRATES.iter().copied().find(|bad| *bad == name))
    })
}

fn forbidden_in_manifest(table: &toml::Table) -> Option<&'static str> {
    table.iter().find_map(|(key, value)| {
        let nested = value.as_table()?;
        if DEPENDENCY_TABLES.contains(&key.as_str()) {
            return forbidden_in_dependencies(nested);
        }
        if key == "workspace" {
            let dependencies = nested.get("dependencies")?.as_table()?;
            return forbidden_in_dependencies(dependencies);
        }
        forbidden_in_manifest(nested)
    })
}

fn no_implicit_registration(files: &[SourceFile]) -> Vec<Violation> {
    let mut violations = Vec::new();
    for file in files {
        let found = if is_generated_registry(&file.path) {
            names_forbidden_crate(&file.content).map(|name| {
                format!("a generated registry must be an explicit match, found `{name}`")
            })
        } else if file.path.ends_with("Cargo.toml") {
            match file.content.parse::<toml::Table>() {
                Ok(table) => forbidden_in_manifest(&table)
                    .map(|name| format!("`{name}` registers implicitly and is not a dependency")),
                Err(err) => Some(format!("manifest does not parse: {err}")),
            }
        } else {
            None
        };
        if let Some(message) = found {
            violations.push(Violation {
                rule: "R1",
                path: file.path.clone(),
                message,
            });
        }
    }
    violations
}

fn auth_ignores_key_store(files: &[SourceFile]) -> Vec<Violation> {
    files
        .iter()
        .filter(|file| {
            AUTH_PATHS
                .iter()
                .any(|prefix| file.path.starts_with(prefix))
        })
        .filter_map(|file| {
            let name = KEY_STORE_NAMES.iter().copied().find(|name| {
                file.content
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .any(|word| word == *name)
            })?;
            Some(Violation {
                rule: "R2",
                path: file.path.clone(),
                message: format!("authentication must not name `{name}`"),
            })
        })
        .collect()
}

/// Every violation of every rule, rule by rule.
pub fn check(files: &[SourceFile]) -> Vec<Violation> {
    RULES.iter().flat_map(|rule| (rule.check)(files)).collect()
}

pub fn exit_code(violations: &[Violation]) -> u8 {
    u8::from(!violations.is_empty())
}

/// The tracked `.rs` and `Cargo.toml` files under `root`.
pub fn collect(root: &Path) -> Result<Vec<SourceFile>, XtaskError> {
    let mut files = Vec::new();
    for path in list_files(root, FileSet::Tracked)? {
        let name = path.to_string_lossy().into_owned();
        if !(name.ends_with(".rs") || name.ends_with("Cargo.toml")) {
            continue;
        }
        files.push(SourceFile {
            content: std::fs::read_to_string(root.join(&path))?,
            path: name,
        });
    }
    Ok(files)
}

pub fn run(root: &Path) -> Result<Vec<Violation>, XtaskError> {
    Ok(check(&collect(root)?))
}

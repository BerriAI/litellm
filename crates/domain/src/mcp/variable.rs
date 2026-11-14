//! Server variables: the one declaration that serves HTTP headers and stdio environments
//! (design §8.10.13).

use std::collections::{BTreeMap, BTreeSet};

use litellm_util::secret::SecretValue;

use crate::secret_ref::SecretRef;

const MAX_NAME_LEN: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarScope {
    Global,
    User,
}

persisted_names!(VarScope, name, { Global => "global", User => "user" });

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpVariable {
    pub name: String,
    pub scope: VarScope,
    pub secret: bool,
    pub description: Option<String>,
    /// Where a global variable gets its value: a `secret://` reference, never an inline value.
    pub reference: Option<SecretRef>,
}

pub type Resolved = BTreeMap<String, SecretValue>;

pub fn valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name.len() <= MAX_NAME_LEN
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unresolved variables: {}", names.join(", "))]
pub struct Missing {
    pub names: Vec<String>,
}

enum Piece<'a> {
    Text(&'a str),
    Placeholder(&'a str),
}

fn pieces(template: &str) -> Vec<Piece<'_>> {
    let mut out = Vec::new();
    let mut rest = template;
    while let Some((head, after)) = rest.split_once("${") {
        out.push(Piece::Text(head));
        match after.split_once('}') {
            Some((name, tail)) if valid_name(name) => {
                out.push(Piece::Placeholder(name));
                rest = tail;
            }
            _ => {
                out.push(Piece::Text("${"));
                rest = after;
            }
        }
    }
    out.push(Piece::Text(rest));
    out
}

/// True when `text` still contains a `${NAME}` placeholder.
pub fn has_unresolved(text: &str) -> bool {
    pieces(text)
        .iter()
        .any(|p| matches!(p, Piece::Placeholder(_)))
}

/// Substitutes every `${NAME}` once. A substituted value is never scanned again, so a value that
/// looks like a placeholder is not expanded.
pub fn interpolate(template: &str, vars: &Resolved) -> Result<SecretValue, Missing> {
    let mut out = String::with_capacity(template.len());
    let mut missing = BTreeSet::new();
    for piece in pieces(template) {
        match piece {
            Piece::Text(text) => out.push_str(text),
            Piece::Placeholder(name) => match vars.get(name) {
                Some(value) => out.push_str(value.expose()),
                None => {
                    missing.insert(name.to_owned());
                }
            },
        }
    }
    if missing.is_empty() {
        return Ok(SecretValue::new(out));
    }
    Err(Missing {
        names: missing.into_iter().collect(),
    })
}

/// A non-empty global value wins over the user's. Only declared names count, and a name declared
/// `global` never takes a user value. Empty values are unset.
pub fn merge(global: &Resolved, user: &Resolved, declared: &[McpVariable]) -> Resolved {
    let non_empty =
        |map: &Resolved, name: &str| map.get(name).filter(|v| !v.expose().is_empty()).cloned();
    declared
        .iter()
        .filter_map(|var| {
            let value = non_empty(global, &var.name).or_else(|| match var.scope {
                VarScope::User => non_empty(user, &var.name),
                VarScope::Global => None,
            })?;
            Some((var.name.clone(), value))
        })
        .collect()
}

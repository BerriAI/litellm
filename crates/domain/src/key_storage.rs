//! Where issued virtual keys may be written (design §16.1 #7, plan Task 71): the backend
//! settings of a target and the path template a key's location is rendered from. Only
//! identifiers can enter a path, never key material.

use serde::{Deserialize, Serialize};

use crate::ids::{ApiKeyId, OrgId, TeamId};

const MAX_TEMPLATE_LEN: usize = 256;
const BACKENDS: [&str; 4] = ["vault", "aws_sm", "azure_kv", "gcp_sm"];

/// The non-secret settings of a storage backend. The `backend` tag is the only way a backend is
/// named, so a backend that cannot be written (`env`, the KMS backends, `cyberark`) has no
/// representation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case", deny_unknown_fields)]
pub enum BackendSettings {
    Vault {
        mount: String,
        field: String,
        #[serde(default)]
        namespace: Option<String>,
    },
    AwsSm {
        region: String,
    },
    AzureKv {
        tenant_id: String,
        client_id: String,
    },
    GcpSm {
        project: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SettingsError {
    #[error("backend `{0}` cannot store issued keys")]
    UnsupportedBackend(String),
    #[error("backend settings are not valid: {0}")]
    Invalid(&'static str),
}

impl BackendSettings {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Vault { .. } => "vault",
            Self::AwsSm { .. } => "aws_sm",
            Self::AzureKv { .. } => "azure_kv",
            Self::GcpSm { .. } => "gcp_sm",
        }
    }

    /// Parses the stored or submitted settings object: an unknown backend is refused by name, a
    /// known one must carry exactly its own fields, each non-empty.
    pub fn parse(value: &serde_json::Value) -> Result<Self, SettingsError> {
        let backend = value
            .get("backend")
            .and_then(serde_json::Value::as_str)
            .ok_or(SettingsError::Invalid("backend is missing"))?;
        if !BACKENDS.contains(&backend) {
            return Err(SettingsError::UnsupportedBackend(backend.to_owned()));
        }
        let settings: Self = serde_json::from_value(value.clone())
            .map_err(|_| SettingsError::Invalid("fields do not match the backend"))?;
        settings.validate()?;
        Ok(settings)
    }

    fn validate(&self) -> Result<(), SettingsError> {
        let fields: Vec<&str> = match self {
            Self::Vault {
                mount,
                field,
                namespace,
            } => {
                if mount.contains('/') {
                    return Err(SettingsError::Invalid("mount must be a single segment"));
                }
                [
                    Some(mount.as_str()),
                    Some(field.as_str()),
                    namespace.as_deref(),
                ]
                .into_iter()
                .flatten()
                .collect()
            }
            Self::AwsSm { region } => vec![region],
            Self::AzureKv {
                tenant_id,
                client_id,
            } => vec![tenant_id, client_id],
            Self::GcpSm { project } => vec![project],
        };
        if fields
            .iter()
            .any(|f| f.trim().is_empty() || f.chars().any(char::is_control))
        {
            return Err(SettingsError::Invalid("a field is empty"));
        }
        Ok(())
    }

    /// Whether `c` may appear in a literal part of a template written to this backend: the
    /// character sets of the backends' resource names.
    fn accepts_literal(&self, c: char) -> bool {
        match self {
            Self::Vault { .. } | Self::AwsSm { .. } => true,
            Self::AzureKv { .. } => c == '-',
            Self::GcpSm { .. } => c == '-' || c == '_',
        }
    }

    /// The template must render to a name this backend takes.
    pub fn check_template(&self, template: &PathTemplate) -> Result<(), TemplateError> {
        let literal_chars = template.parts.iter().flat_map(|part| match part {
            Part::Literal(text) => text.chars().collect::<Vec<_>>(),
            Part::Var(_) => Vec::new(),
        });
        for c in literal_chars {
            if !c.is_ascii_alphanumeric() && !self.accepts_literal(c) {
                return Err(TemplateError::NotAcceptedByBackend(self.name()));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Var {
    Org,
    Team,
    KeyId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Part {
    Literal(String),
    Var(Var),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TemplateError {
    #[error("the path template is empty")]
    Empty,
    #[error("the path template is longer than {MAX_TEMPLATE_LEN} characters")]
    TooLong,
    #[error("unknown template variable `{0}`")]
    UnknownVariable(String),
    #[error("braces in the path template are unbalanced")]
    Unbalanced,
    #[error(
        "the path template has an empty or dot segment, or a character outside letters, digits and `-_./`"
    )]
    InvalidPath,
    #[error("the path template must contain `{{key_id}}`")]
    MissingKeyId,
    #[error("the path template does not render to a name backend `{0}` accepts")]
    NotAcceptedByBackend(&'static str),
}

/// The identifiers a path is rendered from.
#[derive(Debug, Clone, Copy)]
pub struct TemplateVars {
    pub org: OrgId,
    pub team: TeamId,
    pub key: ApiKeyId,
}

/// A path with the variables `{org}`, `{team}` and `{key_id}`, each rendered as the bare ULID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathTemplate {
    source: String,
    parts: Vec<Part>,
}

impl PathTemplate {
    pub fn parse(source: &str) -> Result<Self, TemplateError> {
        if source.is_empty() {
            return Err(TemplateError::Empty);
        }
        if source.len() > MAX_TEMPLATE_LEN {
            return Err(TemplateError::TooLong);
        }
        let parts = split_parts(source)?;
        if !parts.contains(&Part::Var(Var::KeyId)) {
            return Err(TemplateError::MissingKeyId);
        }
        check_segments(source)?;
        Ok(Self {
            source: source.to_owned(),
            parts,
        })
    }

    pub fn as_str(&self) -> &str {
        &self.source
    }

    pub fn render(&self, vars: &TemplateVars) -> String {
        self.parts
            .iter()
            .map(|part| match part {
                Part::Literal(text) => text.clone(),
                Part::Var(Var::Org) => vars.org.ulid().to_string(),
                Part::Var(Var::Team) => vars.team.ulid().to_string(),
                Part::Var(Var::KeyId) => vars.key.ulid().to_string(),
            })
            .collect()
    }
}

fn split_parts(source: &str) -> Result<Vec<Part>, TemplateError> {
    let mut parts = Vec::new();
    let mut literal = String::new();
    let mut chars = source.chars();
    while let Some(c) = chars.next() {
        match c {
            '{' => {
                if !literal.is_empty() {
                    parts.push(Part::Literal(std::mem::take(&mut literal)));
                }
                let name: String = chars.by_ref().take_while(|c| *c != '}').collect();
                if !source.contains(&format!("{{{name}}}")) {
                    return Err(TemplateError::Unbalanced);
                }
                parts.push(Part::Var(variable(&name)?));
            }
            '}' => return Err(TemplateError::Unbalanced),
            c => literal.push(c),
        }
    }
    if !literal.is_empty() {
        parts.push(Part::Literal(literal));
    }
    Ok(parts)
}

fn variable(name: &str) -> Result<Var, TemplateError> {
    match name {
        "org" => Ok(Var::Org),
        "team" => Ok(Var::Team),
        "key_id" => Ok(Var::KeyId),
        other => Err(TemplateError::UnknownVariable(other.to_owned())),
    }
}

fn check_segments(source: &str) -> Result<(), TemplateError> {
    let literal_ok =
        |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | '{' | '}');
    if !source.chars().all(literal_ok) {
        return Err(TemplateError::InvalidPath);
    }
    if source
        .split('/')
        .any(|segment| matches!(segment, "" | "." | ".."))
    {
        return Err(TemplateError::InvalidPath);
    }
    Ok(())
}

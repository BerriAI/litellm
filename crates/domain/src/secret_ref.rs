//! `secret://` reference syntax (design §8.13): parsing and printing are inverses.

use std::{fmt, str::FromStr};

use litellm_util::secret::SecretValue;
use serde::{Deserialize, Deserializer};

/// The prefix that marks a value as a `secret://` reference.
pub const SCHEME: &str = "secret://";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SecretRef {
    Env {
        var: String,
    },
    AwsSm {
        secret_id: String,
        json_key: Option<String>,
        version_stage: Option<String>,
    },
    AwsKms {
        ciphertext_b64: String,
    },
    /// `version == None` is requested from the backend as `latest`.
    GcpSm {
        project: String,
        secret: String,
        version: Option<String>,
    },
    GcpKms {
        key_name: String,
        ciphertext_b64: String,
    },
    AzureKv {
        vault: String,
        name: String,
        version: Option<String>,
    },
    Vault {
        mount: String,
        path: String,
        field: String,
    },
    CyberArk {
        account: String,
        kind: String,
        id: String,
    },
    /// `secret://file/<path>`: a file on the gateway host. `path` is absolute (it starts with
    /// `/`). Only the bootstrap view of the resolver reads it; every runtime resolution and every
    /// credential write refuses it (design §8.13, ruling 54).
    File {
        path: String,
    },
}

impl SecretRef {
    /// Whether the reference reads the gateway host's own file system. Such a reference may only
    /// come from the gateway's bootstrap configuration, never from an organization or the admin API.
    pub fn is_host_file(&self) -> bool {
        matches!(self, Self::File { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SecretRefError {
    #[error("not a secret:// reference")]
    Scheme,
    /// The backend name is never echoed: a mistyped value (`secret://<token>`) would land here.
    #[error("unknown secret backend")]
    UnknownBackend,
    #[error("malformed {backend} reference: {reason}")]
    Shape {
        backend: &'static str,
        reason: &'static str,
    },
}

fn shape(backend: &'static str, reason: &'static str) -> SecretRefError {
    SecretRefError::Shape { backend, reason }
}

fn is_env_var(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some('A'..='Z' | '_'))
        && chars.all(|c| matches!(c, 'A'..='Z' | '0'..='9' | '_'))
}

fn is_base64(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '-' | '_'))
}

fn non_empty_segments<'a>(
    s: &'a str,
    backend: &'static str,
) -> Result<Vec<&'a str>, SecretRefError> {
    let segments: Vec<&str> = s.split('/').collect();
    if segments.iter().any(|seg| seg.is_empty()) {
        return Err(shape(backend, "empty path segment"));
    }
    Ok(segments)
}

/// `<path>` is the absolute path without its leading `/`, so a relative path cannot be written.
fn parse_file(rest: &str) -> Result<SecretRef, SecretRefError> {
    if rest.contains(['\\', '\0']) {
        return Err(shape("file", "path holds a backslash or NUL"));
    }
    let segments = non_empty_segments(rest, "file")?;
    if segments
        .iter()
        .any(|segment| matches!(*segment, "." | ".."))
    {
        return Err(shape("file", "path holds a dot segment"));
    }
    Ok(SecretRef::File {
        path: format!("/{rest}"),
    })
}

fn parse_env(rest: &str) -> Result<SecretRef, SecretRefError> {
    if !is_env_var(rest) {
        return Err(shape("env", "variable must match [A-Z_][A-Z0-9_]*"));
    }
    Ok(SecretRef::Env {
        var: rest.to_owned(),
    })
}

fn parse_aws_sm(rest: &str) -> Result<SecretRef, SecretRefError> {
    let (head, version_stage) = match rest.split_once('?') {
        Some((head, query)) => match query.strip_prefix("version_stage=") {
            Some(stage) if stage.is_empty() || stage.contains('#') => {
                return Err(shape("aws-sm", "invalid version_stage"));
            }
            None => return Err(shape("aws-sm", "query must be version_stage=<stage>")),
            Some(stage) => (head, Some(stage.to_owned())),
        },
        None => (rest, None),
    };
    let (secret_id, json_key) = match head.split_once('#') {
        Some((_, "")) => return Err(shape("aws-sm", "empty json key")),
        Some((id, key)) => (id, Some(key.to_owned())),
        None => (head, None),
    };
    if secret_id.is_empty() {
        return Err(shape("aws-sm", "empty secret id"));
    }
    Ok(SecretRef::AwsSm {
        secret_id: secret_id.to_owned(),
        json_key,
        version_stage,
    })
}

fn parse_aws_kms(rest: &str) -> Result<SecretRef, SecretRefError> {
    if !is_base64(rest) {
        return Err(shape("aws-kms", "ciphertext must be base64"));
    }
    Ok(SecretRef::AwsKms {
        ciphertext_b64: rest.to_owned(),
    })
}

fn parse_gcp_sm(rest: &str) -> Result<SecretRef, SecretRefError> {
    let segments = non_empty_segments(rest, "gcp-sm")?;
    match segments.as_slice() {
        ["projects", project, "secrets", secret] => Ok(SecretRef::GcpSm {
            project: (*project).to_owned(),
            secret: (*secret).to_owned(),
            version: None,
        }),
        ["projects", project, "secrets", secret, "versions", version] => Ok(SecretRef::GcpSm {
            project: (*project).to_owned(),
            secret: (*secret).to_owned(),
            version: Some((*version).to_owned()),
        }),
        _ => Err(shape(
            "gcp-sm",
            "expected projects/<p>/secrets/<s>[/versions/<v>]",
        )),
    }
}

fn parse_gcp_kms(rest: &str) -> Result<SecretRef, SecretRefError> {
    let (key_name, ciphertext) = rest
        .split_once('#')
        .ok_or_else(|| shape("gcp-kms", "missing #<ciphertext>"))?;
    if !is_base64(ciphertext) {
        return Err(shape("gcp-kms", "ciphertext must be base64"));
    }
    let segments = non_empty_segments(key_name, "gcp-kms")?;
    match segments.as_slice() {
        [
            "projects",
            _,
            "locations",
            _,
            "keyRings",
            _,
            "cryptoKeys",
            _,
        ] => Ok(SecretRef::GcpKms {
            key_name: key_name.to_owned(),
            ciphertext_b64: ciphertext.to_owned(),
        }),
        _ => Err(shape(
            "gcp-kms",
            "expected projects/<p>/locations/<l>/keyRings/<r>/cryptoKeys/<k>",
        )),
    }
}

fn parse_azure_kv(rest: &str) -> Result<SecretRef, SecretRefError> {
    let segments = non_empty_segments(rest, "azure-kv")?;
    match segments.as_slice() {
        [vault, name] => Ok(SecretRef::AzureKv {
            vault: (*vault).to_owned(),
            name: (*name).to_owned(),
            version: None,
        }),
        [vault, name, version] => Ok(SecretRef::AzureKv {
            vault: (*vault).to_owned(),
            name: (*name).to_owned(),
            version: Some((*version).to_owned()),
        }),
        _ => Err(shape("azure-kv", "expected <vault>/<name>[/<version>]")),
    }
}

fn parse_vault(rest: &str) -> Result<SecretRef, SecretRefError> {
    let (location, field) = rest
        .split_once('#')
        .filter(|(_, field)| !field.is_empty())
        .ok_or_else(|| shape("vault", "missing #<field>"))?;
    let (mount, path) = location
        .split_once('/')
        .filter(|(mount, path)| !mount.is_empty() && !path.is_empty())
        .ok_or_else(|| shape("vault", "expected <mount>/<path>"))?;
    Ok(SecretRef::Vault {
        mount: mount.to_owned(),
        path: path.to_owned(),
        field: field.to_owned(),
    })
}

fn parse_cyberark(rest: &str) -> Result<SecretRef, SecretRefError> {
    let mut parts = rest.splitn(3, '/');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(account), Some(kind), Some(id))
            if !account.is_empty() && !kind.is_empty() && !id.is_empty() =>
        {
            Ok(SecretRef::CyberArk {
                account: account.to_owned(),
                kind: kind.to_owned(),
                id: id.to_owned(),
            })
        }
        _ => Err(shape("cyberark", "expected <account>/<kind>/<id>")),
    }
}

impl FromStr for SecretRef {
    type Err = SecretRefError;

    fn from_str(s: &str) -> Result<SecretRef, SecretRefError> {
        let body = s.strip_prefix(SCHEME).ok_or(SecretRefError::Scheme)?;
        let (backend, rest) = body.split_once('/').unwrap_or((body, ""));
        match backend {
            "env" => parse_env(rest),
            "aws-sm" => parse_aws_sm(rest),
            "aws-kms" => parse_aws_kms(rest),
            "gcp-sm" => parse_gcp_sm(rest),
            "gcp-kms" => parse_gcp_kms(rest),
            "azure-kv" => parse_azure_kv(rest),
            "vault" => parse_vault(rest),
            "cyberark" => parse_cyberark(rest),
            "file" => parse_file(rest),
            _ => Err(SecretRefError::UnknownBackend),
        }
    }
}

impl fmt::Display for SecretRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Env { var } => write!(f, "{SCHEME}env/{var}"),
            Self::AwsSm {
                secret_id,
                json_key,
                version_stage,
            } => {
                write!(f, "{SCHEME}aws-sm/{secret_id}")?;
                if let Some(key) = json_key {
                    write!(f, "#{key}")?;
                }
                if let Some(stage) = version_stage {
                    write!(f, "?version_stage={stage}")?;
                }
                Ok(())
            }
            Self::AwsKms { ciphertext_b64 } => write!(f, "{SCHEME}aws-kms/{ciphertext_b64}"),
            Self::GcpSm {
                project,
                secret,
                version,
            } => {
                write!(f, "{SCHEME}gcp-sm/projects/{project}/secrets/{secret}")?;
                if let Some(version) = version {
                    write!(f, "/versions/{version}")?;
                }
                Ok(())
            }
            Self::GcpKms {
                key_name,
                ciphertext_b64,
            } => write!(f, "{SCHEME}gcp-kms/{key_name}#{ciphertext_b64}"),
            Self::AzureKv {
                vault,
                name,
                version,
            } => {
                write!(f, "{SCHEME}azure-kv/{vault}/{name}")?;
                if let Some(version) = version {
                    write!(f, "/{version}")?;
                }
                Ok(())
            }
            Self::Vault { mount, path, field } => {
                write!(f, "{SCHEME}vault/{mount}/{path}#{field}")
            }
            Self::CyberArk { account, kind, id } => {
                write!(f, "{SCHEME}cyberark/{account}/{kind}/{id}")
            }
            Self::File { path } => write!(f, "{SCHEME}file{path}"),
        }
    }
}

/// A secret given either inline or as a `secret://` reference (a value starting with
/// [`SCHEME`] must parse as a reference). It has no `Serialize`: inline plaintext must never be
/// written back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SecretField {
    Inline(SecretValue),
    Reference(SecretRef),
}

impl<'de> Deserialize<'de> for SecretField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<SecretField, D::Error> {
        let value = SecretValue::deserialize(deserializer)?;
        if value.expose().starts_with(SCHEME) {
            return value
                .expose()
                .parse::<SecretRef>()
                .map(SecretField::Reference)
                .map_err(|error| {
                    serde::de::Error::custom(format!("invalid secret reference: {error}"))
                });
        }
        Ok(SecretField::Inline(value))
    }
}

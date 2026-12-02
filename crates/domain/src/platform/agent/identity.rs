//! Managed agent identities (design §8.23.7, ported from the reference `managed_identity.py`):
//! what a verified token must say to act as a registered agent, and the routes such an identity
//! may reach. Signature, expiry, audience and key id are judged before this, by the shared JWT
//! verification; this module judges only the claims.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use super::record::ExecutionMode;

/// The routes a managed identity may call: inference, MCP and the agent routes. Anything else,
/// the management API and billing included, is refused (allowlist).
const MANAGED_ROUTES: [&str; 11] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/embeddings",
    "/v1/models",
    "/mcp",
    "/a2a/",
    "/v1/a2a/",
    "/chat/completions",
    "/responses",
];

/// Whether a managed identity may call `path`.
pub fn route_allowed(path: &str) -> bool {
    MANAGED_ROUTES.iter().any(|allowed| {
        path == *allowed
            || path
                .strip_prefix(*allowed)
                .is_some_and(|rest| rest.starts_with('/') || allowed.ends_with('/'))
    })
}

/// The registered binding of an agent to an application of an identity provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentityBinding {
    pub active: bool,
    pub issuer: String,
    pub tenant_id: String,
    pub client_id: String,
    pub service_principal_id: Option<String>,
    pub required_roles: BTreeSet<String>,
    pub required_scopes: BTreeSet<String>,
    /// Changes whenever the binding is rewritten; a token judged against an older revision is
    /// refused.
    pub revision: i64,
}

/// Who the token stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentSubject {
    /// The agent's own application (autonomous).
    Application { oid: String },
    /// A person who delegated to the agent (delegated): must be a verified subject.
    Delegated { oid: String },
}

/// Why a token does not stand for the agent. The text names the rule, never a claim value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum IdentityDenied {
    #[error("the token does not match the registered application")]
    ApplicationMismatch,
    #[error("the token does not identify its object subject")]
    NoSubject,
    #[error("native agent-user authentication is not supported by this binding")]
    NativeAgentUser,
    #[error("the delegated scope claim is invalid")]
    InvalidScope,
    #[error("a delegated token contradicts the configured identity or mode")]
    DelegatedContradiction,
    #[error("the token lacks the required delegated scopes")]
    MissingScopes,
    #[error("an application token contradicts the configured identity or mode")]
    ApplicationContradiction,
    #[error("the application roles claim is invalid")]
    InvalidRoles,
    #[error("the token lacks the required application roles")]
    MissingRoles,
    #[error("the identity is not active")]
    Inactive,
    #[error("the delegating person is not a verified subject")]
    UnverifiedSubject,
    #[error("the identity changed while the token was judged")]
    StaleRevision,
    #[error("the issuer is not trusted for this agent")]
    UntrustedIssuer,
}

fn text<'a>(claims: &'a Map<String, Value>, name: &str) -> Option<&'a str> {
    claims.get(name).and_then(Value::as_str)
}

/// Judges the claims of a verified token against the agent's binding and execution mode.
pub fn classify(
    binding: &IdentityBinding,
    claims: &Map<String, Value>,
    mode: ExecutionMode,
) -> Result<AgentSubject, IdentityDenied> {
    if !binding.active {
        return Err(IdentityDenied::Inactive);
    }
    let matches = text(claims, "iss") == Some(binding.issuer.as_str())
        && text(claims, "tid") == Some(binding.tenant_id.as_str())
        && text(claims, "azp") == Some(binding.client_id.as_str());
    if !matches {
        return Err(IdentityDenied::ApplicationMismatch);
    }
    let oid = text(claims, "oid")
        .filter(|oid| !oid.is_empty())
        .ok_or(IdentityDenied::NoSubject)?;
    match claims.get("xms_sub_fct") {
        None => {}
        Some(Value::String(facets)) if !facets.split_whitespace().any(|f| f == "13") => {}
        Some(_) => return Err(IdentityDenied::NativeAgentUser),
    }
    let is_service_principal = binding.service_principal_id.as_deref() == Some(oid);
    match claims.get("scp") {
        Some(Value::String(scope)) if !scope.is_empty() => {
            if mode == ExecutionMode::Autonomous
                || is_service_principal
                || text(claims, "idtyp") == Some("app")
            {
                return Err(IdentityDenied::DelegatedContradiction);
            }
            let granted: BTreeSet<&str> = scope.split_whitespace().collect();
            let covers = !granted.is_empty()
                && binding
                    .required_scopes
                    .iter()
                    .all(|needed| granted.contains(needed.as_str()));
            if !covers {
                return Err(IdentityDenied::MissingScopes);
            }
            return Ok(AgentSubject::Delegated {
                oid: oid.to_owned(),
            });
        }
        Some(Value::String(_)) | None => {}
        Some(_) => return Err(IdentityDenied::InvalidScope),
    }
    if mode == ExecutionMode::Delegated
        || !is_service_principal
        || text(claims, "idtyp") == Some("user")
    {
        return Err(IdentityDenied::ApplicationContradiction);
    }
    let roles: BTreeSet<&str> = match claims.get("roles") {
        None => BTreeSet::new(),
        Some(Value::Array(items)) => items
            .iter()
            .map(Value::as_str)
            .collect::<Option<_>>()
            .ok_or(IdentityDenied::InvalidRoles)?,
        Some(_) => return Err(IdentityDenied::InvalidRoles),
    };
    if !binding
        .required_roles
        .iter()
        .all(|needed| roles.contains(needed.as_str()))
    {
        return Err(IdentityDenied::MissingRoles);
    }
    Ok(AgentSubject::Application {
        oid: oid.to_owned(),
    })
}

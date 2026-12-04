//! MCP server definitions and their write-time validation (design §8.10.4).

use std::collections::BTreeMap;

use url::Url;

use super::auth::{
    AuthInvalid, AuthWriteContext, ClientAuthMethod, CredentialFacts, UpstreamAuth, validate_auth,
};
use super::name::Prefix;
use crate::credential::CredentialKind;
use crate::ids::{McpOpenapiSpecId, McpStdioSpecId, OrgId};
use crate::net::is_internal_host_literal;
use crate::passthrough::headers::client_floor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamTransport {
    Http,
    Sse,
    Stdio,
    Openapi,
}

persisted_names!(UpstreamTransport, name, {
    Http => "http",
    Sse => "sse",
    Stdio => "stdio",
    Openapi => "openapi",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProtocolVersion {
    V2024_11_05,
    V2025_03_26,
    V2025_06_18,
    V2025_11_25,
    V2026_07_28,
}

persisted_names!(ProtocolVersion, name, {
    V2024_11_05 => "2024-11-05",
    V2025_03_26 => "2025-03-26",
    V2025_06_18 => "2025-06-18",
    V2025_11_25 => "2025-11-25",
    V2026_07_28 => "2026-07-28",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolPin {
    Auto,
    Fixed(ProtocolVersion),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Visibility {
    Granted,
    AllKeys,
}

persisted_names!(Visibility, name, { Granted => "granted", AllKeys => "all_keys" });

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetworkExposure {
    Public,
    InternalOnly,
}

persisted_names!(NetworkExposure, name, { Public => "public", InternalOnly => "internal_only" });

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalStatus {
    Active,
    PendingReview,
    Rejected,
    Disabled,
}

persisted_names!(ApprovalStatus, name, {
    Active => "active",
    PendingReview => "pending_review",
    Rejected => "rejected",
    Disabled => "disabled",
});

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerDef {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub alias: Option<String>,
    pub short_prefix: Option<String>,
    pub transport: UpstreamTransport,
    pub url: Option<Url>,
    pub protocol: ProtocolPin,
    pub stdio_spec: Option<McpStdioSpecId>,
    pub openapi_spec: Option<McpOpenapiSpecId>,
    pub auth: UpstreamAuth,
    pub static_headers: BTreeMap<String, String>,
    pub forward_headers: Vec<String>,
    pub visibility: Visibility,
    pub network_exposure: NetworkExposure,
    pub approval_status: ApprovalStatus,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerWriteContext {
    pub platform_admin: bool,
    pub credential: Option<CredentialFacts>,
    /// The credential that holds the values of the global variables.
    pub variables_credential: Option<CredentialFacts>,
    /// The linked upstream OAuth client of a `client_credentials` server that authenticates with
    /// `private_key_jwt` or `none`, as it stands once the write is done; for another auth, a client
    /// the write would link.
    pub linked_client: Option<LinkedClientFacts>,
    pub login_idp_saml: bool,
}

/// What the write path knows of a linked client: the credential holding its key, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinkedClientFacts {
    pub credential: Option<CredentialFacts>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ServerInvalid {
    #[error("`{0}` must match [a-z0-9_]{{1,64}}")]
    BadName(&'static str),
    #[error("protocol 2026-07-28 cannot be pinned on a legacy SSE server")]
    SseCannotPinLatest,
    #[error("a stdio server must be global")]
    StdioMustBeGlobal,
    #[error("`{transport}` servers need `{field}`")]
    Missing {
        transport: &'static str,
        field: &'static str,
    },
    #[error("`{transport}` servers cannot carry `{field}`")]
    NotAllowed {
        transport: &'static str,
        field: &'static str,
    },
    #[error("the url must be http(s) without userinfo or fragment")]
    BadUrl,
    #[error("an organization server cannot point at an internal address")]
    InternalUrl,
    #[error("forwarding the `{0}` header is not allowed")]
    ForbiddenForwardHeader(String),
    #[error("the global variables credential must be an integration_secret, not `{0}`")]
    VariablesCredentialKind(&'static str),
    #[error("the global variables credential must belong to the server's owner")]
    VariablesCredentialOrgMismatch,
    #[error("a client_credentials server with private_key_jwt or none needs a linked client")]
    LinkedClientRequired,
    #[error("only a client_credentials server with private_key_jwt or none takes a linked client")]
    LinkedClientNotAllowed,
    #[error("a private_key_jwt client needs an oauth_private_key credential")]
    LinkedClientKeyRequired,
    #[error("a client with token_endpoint_auth none takes no credential")]
    LinkedClientKeyNotAllowed,
    #[error("the client key credential kind `{0}` is not oauth_private_key")]
    LinkedClientKeyKind(&'static str),
    #[error("the client key credential must belong to the server's owner")]
    LinkedClientKeyOrgMismatch,
    #[error(transparent)]
    Auth(#[from] AuthInvalid),
}

fn check_name(field: &'static str, value: &str) -> Result<(), ServerInvalid> {
    if Prefix::valid(value) {
        Ok(())
    } else {
        Err(ServerInvalid::BadName(field))
    }
}

pub fn validate_server(def: &McpServerDef, ctx: &ServerWriteContext) -> Result<(), ServerInvalid> {
    check_name("name", &def.name)?;
    if let Some(alias) = &def.alias {
        check_name("alias", alias)?;
    }
    if let Some(prefix) = &def.short_prefix {
        check_name("short_prefix", prefix)?;
    }
    let transport = def.transport.name();
    if def.transport == UpstreamTransport::Sse
        && def.protocol == ProtocolPin::Fixed(ProtocolVersion::V2026_07_28)
    {
        return Err(ServerInvalid::SseCannotPinLatest);
    }
    if def.transport == UpstreamTransport::Stdio && def.owner_org.is_some() {
        return Err(ServerInvalid::StdioMustBeGlobal);
    }
    check_shape(def, transport)?;
    check_url(def)?;
    check_forward_headers(def)?;
    validate_auth(
        &def.auth,
        &AuthWriteContext {
            platform_admin: ctx.platform_admin,
            server_owner_org: def.owner_org,
            credential: ctx.credential,
            login_idp_saml: ctx.login_idp_saml,
        },
    )?;
    check_variables_credential(def, ctx.variables_credential)?;
    check_linked_client(def, ctx.linked_client)?;
    Ok(())
}

/// A `client_credentials` server with `private_key_jwt` or `none` takes its client id from its
/// linked client; the key of `private_key_jwt` is the client's `oauth_private_key` credential of
/// the server's owner, and `none` has no credential. No other auth takes such a client.
fn check_linked_client(
    def: &McpServerDef,
    client: Option<LinkedClientFacts>,
) -> Result<(), ServerInvalid> {
    let Some((method, _)) = def.auth.linked_client() else {
        return match client {
            Some(_) => Err(ServerInvalid::LinkedClientNotAllowed),
            None => Ok(()),
        };
    };
    let client = client.ok_or(ServerInvalid::LinkedClientRequired)?;
    match (method, client.credential) {
        (ClientAuthMethod::PrivateKeyJwt, None) => Err(ServerInvalid::LinkedClientKeyRequired),
        (ClientAuthMethod::PrivateKeyJwt, Some(key)) => {
            if key.kind != CredentialKind::OauthPrivateKey {
                return Err(ServerInvalid::LinkedClientKeyKind(key.kind.name()));
            }
            if key.owner_org != def.owner_org {
                return Err(ServerInvalid::LinkedClientKeyOrgMismatch);
            }
            Ok(())
        }
        (_, Some(_)) => Err(ServerInvalid::LinkedClientKeyNotAllowed),
        (_, None) => Ok(()),
    }
}

/// The global variables credential is an `integration_secret` of the server's own owner: an
/// organization's, or the platform's for a global server.
fn check_variables_credential(
    def: &McpServerDef,
    credential: Option<CredentialFacts>,
) -> Result<(), ServerInvalid> {
    let Some(credential) = credential else {
        return Ok(());
    };
    if credential.kind != CredentialKind::IntegrationSecret {
        return Err(ServerInvalid::VariablesCredentialKind(
            credential.kind.name(),
        ));
    }
    if credential.owner_org != def.owner_org {
        return Err(ServerInvalid::VariablesCredentialOrgMismatch);
    }
    Ok(())
}

fn check_shape(def: &McpServerDef, transport: &'static str) -> Result<(), ServerInvalid> {
    let needs_url = matches!(
        def.transport,
        UpstreamTransport::Http | UpstreamTransport::Sse
    );
    let url_present = def.url.is_some();
    if needs_url && !url_present {
        return Err(ServerInvalid::Missing {
            transport,
            field: "url",
        });
    }
    if def.transport == UpstreamTransport::Stdio && url_present {
        return Err(ServerInvalid::NotAllowed {
            transport,
            field: "url",
        });
    }
    match (
        def.transport == UpstreamTransport::Stdio,
        def.stdio_spec.is_some(),
    ) {
        (true, false) => {
            return Err(ServerInvalid::Missing {
                transport,
                field: "stdio_spec",
            });
        }
        (false, true) => {
            return Err(ServerInvalid::NotAllowed {
                transport,
                field: "stdio_spec",
            });
        }
        _ => {}
    }
    match (
        def.transport == UpstreamTransport::Openapi,
        def.openapi_spec.is_some(),
    ) {
        (true, false) => Err(ServerInvalid::Missing {
            transport,
            field: "openapi_spec",
        }),
        (false, true) => Err(ServerInvalid::NotAllowed {
            transport,
            field: "openapi_spec",
        }),
        _ => Ok(()),
    }
}

fn check_url(def: &McpServerDef) -> Result<(), ServerInvalid> {
    let Some(url) = &def.url else {
        return Ok(());
    };
    let scheme_ok = matches!(url.scheme(), "http" | "https");
    if !scheme_ok
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || url.host().is_none()
    {
        return Err(ServerInvalid::BadUrl);
    }
    if def.owner_org.is_some() && is_internal_host_literal(url) {
        return Err(ServerInvalid::InternalUrl);
    }
    Ok(())
}

pub(crate) fn forbidden_header(lower: &str) -> bool {
    client_floor(lower) || lower.starts_with("x-litellm-")
}

fn check_forward_headers(def: &McpServerDef) -> Result<(), ServerInvalid> {
    for header in &def.forward_headers {
        let lower = header.to_ascii_lowercase();
        let caller_credential_allowed =
            lower == "authorization" && def.auth.forwards_caller_credential();
        if forbidden_header(&lower) && !caller_credential_allowed {
            return Err(ServerInvalid::ForbiddenForwardHeader(lower));
        }
    }
    for header in def.static_headers.keys() {
        let lower = header.to_ascii_lowercase();
        if forbidden_header(&lower) {
            return Err(ServerInvalid::ForbiddenForwardHeader(lower));
        }
    }
    Ok(())
}

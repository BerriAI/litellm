//! Downstream client registration (RFC 7591) and client id metadata documents.

use url::Url;

use super::redirect::{RedirectInvalid, RedirectPolicy, is_trusted, validate_shape};
use crate::ids::OAuthClientId;

pub const MAX_REDIRECT_URIS: usize = 4;
pub const MAX_REDIRECT_URI_LEN: usize = 256;
pub const MAX_NAME_LEN: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientKind {
    Public,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistrationRequest {
    pub redirect_uris: Vec<String>,
    pub client_name: Option<String>,
    pub software_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredClient {
    pub client_id: OAuthClientId,
    pub redirect_uris: Vec<String>,
    pub client_name: Option<String>,
    pub software_id: Option<String>,
    pub kind: ClientKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RegistrationInvalid {
    #[error("at least one redirect uri is required")]
    NoRedirectUri,
    #[error("at most {MAX_REDIRECT_URIS} redirect uris are accepted")]
    TooManyRedirectUris,
    #[error("a redirect uri is longer than {MAX_REDIRECT_URI_LEN} characters")]
    RedirectUriTooLong,
    #[error(transparent)]
    RedirectShape(#[from] RedirectInvalid),
    #[error("a redirect uri is not trusted")]
    UntrustedRedirectUri,
    #[error("a redirect uri is registered twice")]
    DuplicateRedirectUri,
    #[error("`{0}` is too long or contains control characters")]
    BadText(&'static str),
}

fn clean_text(
    field: &'static str,
    value: Option<String>,
) -> Result<Option<String>, RegistrationInvalid> {
    match value {
        Some(text) if text.chars().count() > MAX_NAME_LEN || text.chars().any(char::is_control) => {
            Err(RegistrationInvalid::BadText(field))
        }
        other => Ok(other),
    }
}

/// Registration always yields a public client.
pub fn validate_registration(
    client_id: OAuthClientId,
    req: RegistrationRequest,
    policy: &RedirectPolicy,
) -> Result<RegisteredClient, RegistrationInvalid> {
    if req.redirect_uris.is_empty() {
        return Err(RegistrationInvalid::NoRedirectUri);
    }
    if req.redirect_uris.len() > MAX_REDIRECT_URIS {
        return Err(RegistrationInvalid::TooManyRedirectUris);
    }
    for (i, raw) in req.redirect_uris.iter().enumerate() {
        if raw.chars().count() > MAX_REDIRECT_URI_LEN {
            return Err(RegistrationInvalid::RedirectUriTooLong);
        }
        let url = validate_shape(raw)?;
        if !is_trusted(policy, raw, &url) {
            return Err(RegistrationInvalid::UntrustedRedirectUri);
        }
        if req.redirect_uris.iter().take(i).any(|seen| seen == raw) {
            return Err(RegistrationInvalid::DuplicateRedirectUri);
        }
    }
    Ok(RegisteredClient {
        client_id,
        client_name: clean_text("client_name", req.client_name)?,
        software_id: clean_text("software_id", req.software_id)?,
        redirect_uris: req.redirect_uris,
        kind: ClientKind::Public,
    })
}

/// A client id metadata document id is an https URL with a path and neither userinfo nor fragment.
pub fn cimd_client_id_valid(url: &Url) -> bool {
    url.scheme() == "https"
        && url.host().is_some()
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none()
        && url.path().len() > 1
}

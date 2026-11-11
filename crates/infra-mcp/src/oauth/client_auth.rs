use std::fmt;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::{HeaderMap, HeaderValue, header};
use litellm_domain::mcp::auth::ClientAuthMethod;
use litellm_util::secret::SecretValue;
use url::form_urlencoded::byte_serialize;

use super::TokenForm;

#[derive(Clone)]
pub struct ClientCreds {
    pub client_id: String,
    pub secret: Option<SecretValue>,
}

impl fmt::Debug for ClientCreds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientCreds")
            .field("has_secret", &self.secret.is_some())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ClientAuthError {
    #[error("the client authentication method needs a client secret")]
    MissingSecret,
    #[error("the client authentication method is not supported here")]
    Unsupported,
    #[error("client credentials cannot be sent as a header")]
    InvalidHeader,
}

/// Puts the client's identity into the token request: the form for `none` and
/// `client_secret_post`, the `Authorization` header for `client_secret_basic` (RFC 6749 §2.3.1,
/// both parts form-urlencoded before encoding).
pub fn apply(
    method: ClientAuthMethod,
    creds: &ClientCreds,
    form: &mut TokenForm,
) -> Result<HeaderMap, ClientAuthError> {
    let mut headers = HeaderMap::new();
    match method {
        ClientAuthMethod::None => form.push("client_id", &creds.client_id),
        ClientAuthMethod::ClientSecretPost => {
            let secret = creds
                .secret
                .as_ref()
                .ok_or(ClientAuthError::MissingSecret)?;
            form.push("client_id", &creds.client_id);
            form.push("client_secret", secret.expose());
        }
        ClientAuthMethod::ClientSecretBasic => {
            let secret = creds
                .secret
                .as_ref()
                .ok_or(ClientAuthError::MissingSecret)?;
            let pair = format!(
                "{}:{}",
                byte_serialize(creds.client_id.as_bytes()).collect::<String>(),
                byte_serialize(secret.expose().as_bytes()).collect::<String>(),
            );
            let mut value =
                HeaderValue::from_str(&format!("Basic {}", STANDARD.encode(pair.as_bytes())))
                    .map_err(|_| ClientAuthError::InvalidHeader)?;
            value.set_sensitive(true);
            headers.insert(header::AUTHORIZATION, value);
        }
        ClientAuthMethod::PrivateKeyJwt => return Err(ClientAuthError::Unsupported),
    }
    Ok(headers)
}

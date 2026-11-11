use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::{HeaderMap, HeaderValue, header};
use jiff::Timestamp;
use litellm_domain::mcp::auth::ClientAuthMethod;
use litellm_util::jws::{SigningKey, sign_compact};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value};
use url::Url;
use url::form_urlencoded::byte_serialize;

use super::TokenForm;

const ASSERTION_TYPE: &str = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer";
const ASSERTION_LIFETIME: Duration = Duration::from_secs(60);

#[derive(Clone)]
pub struct ClientCreds {
    pub client_id: String,
    pub secret: Option<SecretValue>,
    signing: Option<ClientSigning>,
}

#[derive(Clone)]
struct ClientSigning {
    key: Arc<SigningKey>,
    kid: Option<String>,
}

impl ClientCreds {
    pub fn new(client_id: String, secret: Option<SecretValue>) -> ClientCreds {
        ClientCreds {
            client_id,
            secret,
            signing: None,
        }
    }

    pub fn with_signing_key(
        client_id: String,
        key: Arc<SigningKey>,
        kid: Option<String>,
    ) -> ClientCreds {
        ClientCreds {
            client_id,
            secret: None,
            signing: Some(ClientSigning { key, kid }),
        }
    }

    pub fn with_client_id(&self, client_id: String) -> ClientCreds {
        ClientCreds {
            client_id,
            ..self.clone()
        }
    }
}

impl fmt::Debug for ClientCreds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientCreds")
            .field("has_secret", &self.secret.is_some())
            .field("has_signing_key", &self.signing.is_some())
            .finish_non_exhaustive()
    }
}

/// What a `private_key_jwt` assertion is bound to: the token endpoint it is for, the time it is
/// issued and a `jti` that must never repeat.
#[derive(Debug, Clone, Copy)]
pub struct Assertion<'a> {
    pub audience: &'a Url,
    pub now: Timestamp,
    pub jti: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ClientAuthError {
    #[error("the client authentication method needs a client secret")]
    MissingSecret,
    #[error("the client authentication method needs a signing key")]
    MissingKey,
    #[error("the client assertion could not be signed")]
    Signing,
    #[error("client credentials cannot be sent as a header")]
    InvalidHeader,
}

/// Puts the client's identity into the token request: the form for `none`, `client_secret_post`
/// and `private_key_jwt` (RFC 7523, signed by `util::jws`), the `Authorization` header for
/// `client_secret_basic` (RFC 6749 §2.3.1, both parts form-urlencoded before encoding).
pub fn apply(
    method: ClientAuthMethod,
    creds: &ClientCreds,
    assertion: &Assertion<'_>,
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
        ClientAuthMethod::PrivateKeyJwt => {
            let signing = creds.signing.as_ref().ok_or(ClientAuthError::MissingKey)?;
            form.push("client_id", &creds.client_id);
            form.push("client_assertion_type", ASSERTION_TYPE);
            form.push(
                "client_assertion",
                &signed_assertion(signing, &creds.client_id, assertion)?,
            );
        }
    }
    Ok(headers)
}

fn signed_assertion(
    signing: &ClientSigning,
    client_id: &str,
    assertion: &Assertion<'_>,
) -> Result<String, ClientAuthError> {
    let issued = assertion.now.as_second();
    let expires = assertion
        .now
        .checked_add(ASSERTION_LIFETIME)
        .map_err(|_| ClientAuthError::Signing)?
        .as_second();
    let claims = Map::from_iter([
        ("iss".to_owned(), Value::from(client_id)),
        ("sub".to_owned(), Value::from(client_id)),
        ("aud".to_owned(), Value::from(assertion.audience.as_str())),
        ("jti".to_owned(), Value::from(assertion.jti)),
        ("iat".to_owned(), Value::from(issued)),
        ("exp".to_owned(), Value::from(expires)),
    ]);
    sign_compact(&signing.key, signing.kid.as_deref(), &claims)
        .map_err(|_| ClientAuthError::Signing)
}

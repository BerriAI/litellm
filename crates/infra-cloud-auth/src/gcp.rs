//! GCP access tokens.

use std::sync::Arc;

use gcp_auth::{CustomServiceAccount, MetadataServiceAccount, TokenProvider};
use litellm_util::secret::SecretValue;
use tokio::sync::OnceCell;

use crate::CloudAuthError;
use crate::error::chain_message;

/// Hosts the SDK may post the signed assertion to (D19: fixed platform endpoints only).
const TOKEN_HOST_SUFFIX: &str = ".googleapis.com";

enum Source {
    ServiceAccount(Arc<dyn TokenProvider>),
    // Application default credentials: discovery is asynchronous, so it runs on first use.
    ApplicationDefault(OnceCell<Arc<dyn TokenProvider>>),
}

/// Access tokens for fixed scopes; the SDK caches them until expiry.
pub struct GcpAuth {
    scopes: Vec<String>,
    source: Source,
}

fn invalid(message: impl Into<String>) -> CloudAuthError {
    CloudAuthError::InvalidServiceAccount(message.into())
}

/// Checks the fields the SDK needs and that `token_uri` points at a Google endpoint.
fn validate_service_account(json: &str) -> Result<(), CloudAuthError> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|_| invalid("not valid json"))?;
    let field = |name: &str| {
        value
            .get(name)
            .and_then(serde_json::Value::as_str)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| invalid(format!("missing or empty field `{name}`")))
    };
    field("private_key")?;
    field("client_email")?;
    let token_uri = field("token_uri")?;
    let on_google = token_uri
        .strip_prefix("https://")
        .map(|rest| rest.split(['/', '?', '#']).next().unwrap_or_default())
        .is_some_and(|authority| {
            authority
                .strip_suffix(TOKEN_HOST_SUFFIX)
                .is_some_and(|name| {
                    !name.is_empty()
                        && name
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'))
                })
        });
    if !on_google {
        return Err(invalid(
            "`token_uri` must be an https googleapis.com endpoint",
        ));
    }
    Ok(())
}

/// Env key file first, then the metadata server: the two sources of `gcp_auth::provider()`
/// that need no child process (it would also fall back to the `gcloud` CLI).
async fn application_default_provider() -> Result<Arc<dyn TokenProvider>, CloudAuthError> {
    let credentials_error = |e: &gcp_auth::Error| CloudAuthError::Credentials(chain_message(e));
    if let Some(account) = CustomServiceAccount::from_env().map_err(|e| credentials_error(&e))? {
        return Ok(Arc::new(account));
    }
    let metadata = MetadataServiceAccount::new()
        .await
        .map_err(|e| credentials_error(&e))?;
    Ok(Arc::new(metadata))
}

impl GcpAuth {
    /// A service account key file; the key is parsed now, nothing is fetched.
    pub fn from_service_account_json(
        json: &SecretValue,
        scopes: &[&str],
    ) -> Result<Self, CloudAuthError> {
        validate_service_account(json.expose())?;
        // The SDK error may quote key material: only a fixed message is kept.
        let account = CustomServiceAccount::from_json(json.expose())
            .map_err(|_| invalid("private key could not be parsed"))?;
        Ok(Self {
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            source: Source::ServiceAccount(Arc::new(account)),
        })
    }

    /// Application default credentials, discovered on the first token request: the key file
    /// named by `GOOGLE_APPLICATION_CREDENTIALS`, else the metadata server. The `gcloud` CLI
    /// is never consulted. Host identity is for operator global-scope configuration only (see
    /// the crate docs).
    pub fn application_default(scopes: &[&str]) -> Result<Self, CloudAuthError> {
        Ok(Self {
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            source: Source::ApplicationDefault(OnceCell::new()),
        })
    }

    /// A bearer token for the configured scopes.
    pub async fn token(&self) -> Result<SecretValue, CloudAuthError> {
        let provider = match &self.source {
            Source::ServiceAccount(provider) => provider,
            Source::ApplicationDefault(cell) => {
                cell.get_or_try_init(application_default_provider).await?
            }
        };
        let scopes: Vec<&str> = self.scopes.iter().map(String::as_str).collect();
        let token = provider
            .token(&scopes)
            .await
            .map_err(|e| CloudAuthError::Token(chain_message(&e)))?;
        Ok(SecretValue::new(token.as_str()))
    }
}

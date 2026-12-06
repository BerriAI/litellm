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

/// Validates `json` and builds the SDK provider from it. The SDK error may quote key
/// material: only a fixed message is kept.
fn service_account_provider(json: &str) -> Result<Arc<dyn TokenProvider>, CloudAuthError> {
    validate_service_account(json)?;
    let account = CustomServiceAccount::from_json(json)
        .map_err(|_| invalid("private key could not be parsed"))?;
    Ok(Arc::new(account))
}

/// Reads and validates the key file ourselves: the SDK would post to whatever `token_uri` the
/// file names.
fn read_service_account(path: &std::path::Path) -> Result<Arc<dyn TokenProvider>, CloudAuthError> {
    let json =
        std::fs::read_to_string(path).map_err(|_| invalid("credentials file could not be read"))?;
    service_account_provider(&json)
}

/// `GOOGLE_APPLICATION_CREDENTIALS` key file first, then the metadata server: the two sources
/// of `gcp_auth::provider()` that need no child process (it would also fall back to the
/// `gcloud` CLI).
/// Design §8.14 (cloud SDK boundary): GCP ADC takes only the file the environment names and the
/// metadata server. Listed in the strict scan's `CRATE_ENV_READS`.
async fn application_default_provider() -> Result<Arc<dyn TokenProvider>, CloudAuthError> {
    if let Some(path) = std::env::var_os("GOOGLE_APPLICATION_CREDENTIALS").filter(|p| !p.is_empty())
    {
        return read_service_account(std::path::Path::new(&path));
    }
    let metadata = MetadataServiceAccount::new()
        .await
        .map_err(|e| CloudAuthError::Credentials(chain_message(&e)))?;
    Ok(Arc::new(metadata))
}

impl GcpAuth {
    /// A service account key file; the key is parsed now, nothing is fetched.
    pub fn from_service_account_json(
        json: &SecretValue,
        scopes: &[&str],
    ) -> Result<Self, CloudAuthError> {
        Ok(Self {
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            source: Source::ServiceAccount(service_account_provider(json.expose())?),
        })
    }

    /// A service account key file on disk, validated like `from_service_account_json`.
    pub fn from_credentials_file(
        path: &std::path::Path,
        scopes: &[&str],
    ) -> Result<Self, CloudAuthError> {
        Ok(Self {
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            source: Source::ServiceAccount(read_service_account(path)?),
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

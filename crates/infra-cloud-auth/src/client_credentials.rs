//! OAuth 2.0 client credentials (RFC 6749 section 4.4): the generic provider and the Databricks
//! machine-to-machine variant, which is its own credential kind with a fixed path on the
//! workspace host and HTTP Basic client authentication.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_util::secret::SecretValue;
use url::Url;

use crate::CloudAuthError;
use crate::cache::TokenCache;
use crate::token_http::{TokenEgress, form_body, form_request};

const DATABRICKS_TOKEN_PATH: &str = "/oidc/v1/token";
const DATABRICKS_SCOPE: &str = "all-apis";

/// Access tokens from `token_endpoint` with the client's id and secret in the form body.
pub struct ClientCredentialsAuth {
    egress: TokenEgress,
    endpoint: Url,
    client_id: String,
    client_secret: SecretValue,
    scope: Option<String>,
    cache: TokenCache<SecretValue>,
}

impl std::fmt::Debug for ClientCredentialsAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientCredentialsAuth")
            .field("client_id", &self.client_id)
            .finish_non_exhaustive()
    }
}

impl ClientCredentialsAuth {
    pub fn new(
        egress: TokenEgress,
        endpoint: Url,
        client_id: String,
        client_secret: SecretValue,
        scope: Option<String>,
    ) -> Result<ClientCredentialsAuth, CloudAuthError> {
        egress.check_endpoint(&endpoint)?;
        Ok(ClientCredentialsAuth {
            egress,
            endpoint,
            client_id,
            client_secret,
            scope,
            cache: TokenCache::new(),
        })
    }

    pub fn request(&self) -> Result<http::Request<bytes::Bytes>, CloudAuthError> {
        let mut fields = vec![
            ("grant_type", "client_credentials"),
            ("client_id", self.client_id.as_str()),
            ("client_secret", self.client_secret.expose()),
        ];
        if let Some(scope) = &self.scope {
            fields.push(("scope", scope.as_str()));
        }
        form_request(&self.endpoint, None, form_body(&fields))
    }

    pub async fn token(&self) -> Result<SecretValue, CloudAuthError> {
        self.cache
            .get_or_refresh(|| async {
                self.egress
                    .fetch("oauth_client_credentials", self.request()?)
                    .await
            })
            .await
    }
}

/// Access tokens of a Databricks service principal from `{host}/oidc/v1/token`.
pub struct DatabricksM2mAuth {
    egress: TokenEgress,
    endpoint: Url,
    client_id: String,
    client_secret: SecretValue,
    cache: TokenCache<SecretValue>,
}

impl std::fmt::Debug for DatabricksM2mAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DatabricksM2mAuth")
            .field("client_id", &self.client_id)
            .finish_non_exhaustive()
    }
}

impl DatabricksM2mAuth {
    pub fn new(
        egress: TokenEgress,
        host: &Url,
        client_id: String,
        client_secret: SecretValue,
    ) -> Result<DatabricksM2mAuth, CloudAuthError> {
        let mut endpoint = host.clone();
        endpoint.set_path(DATABRICKS_TOKEN_PATH);
        endpoint.set_query(None);
        endpoint.set_fragment(None);
        egress.check_endpoint(&endpoint)?;
        Ok(DatabricksM2mAuth {
            egress,
            endpoint,
            client_id,
            client_secret,
            cache: TokenCache::new(),
        })
    }

    /// Whether `base_url` is the workspace the token is minted for.
    pub fn serves(&self, base_url: &Url) -> bool {
        self.endpoint.origin() == base_url.origin()
    }

    pub fn request(&self) -> Result<http::Request<bytes::Bytes>, CloudAuthError> {
        let basic = STANDARD.encode(format!(
            "{}:{}",
            self.client_id,
            self.client_secret.expose()
        ));
        form_request(
            &self.endpoint,
            Some(format!("Basic {basic}")),
            form_body(&[
                ("grant_type", "client_credentials"),
                ("scope", DATABRICKS_SCOPE),
            ]),
        )
    }

    pub async fn token(&self) -> Result<SecretValue, CloudAuthError> {
        self.cache
            .get_or_refresh(|| async {
                self.egress.fetch("databricks_oauth", self.request()?).await
            })
            .await
    }
}

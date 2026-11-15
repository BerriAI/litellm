//! Google Distributed Cloud air-gapped (GDCH) access tokens: the service account's key signs a
//! short JWT (ES256) that the account's token service exchanges for an access token for the
//! declared audience (RFC 8693).

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::Timestamp;
use litellm_util::secret::SecretValue;
use p256::ecdsa::signature::Signer;
use p256::ecdsa::{Signature, SigningKey};
use p256::pkcs8::DecodePrivateKey;
use serde::Deserialize;
use url::Url;

use crate::CloudAuthError;
use crate::cache::TokenCache;
use crate::token_http::{TokenEgress, form_body, form_request};

const ASSERTION_LIFETIME_SECONDS: i64 = 3600;
const GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:token-exchange";
const REQUESTED_TOKEN_TYPE: &str = "urn:ietf:params:oauth:token-type:access_token";
const SUBJECT_TOKEN_TYPE: &str = "urn:k8s:params:oauth:token-type:serviceaccount";

#[derive(Deserialize)]
struct ServiceAccountFile {
    project: String,
    name: String,
    private_key_id: String,
    private_key: String,
    token_uri: Url,
    ca_cert_path: Option<serde_json::Value>,
}

pub struct GdchAuth {
    egress: TokenEgress,
    issuer: String,
    key_id: String,
    key: SigningKey,
    token_uri: Url,
    audience: String,
    cache: TokenCache<SecretValue>,
}

impl std::fmt::Debug for GdchAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GdchAuth")
            .field("issuer", &self.issuer)
            .finish_non_exhaustive()
    }
}

fn invalid() -> CloudAuthError {
    CloudAuthError::InvalidServiceAccount(
        "the gdch service account file is malformed or incomplete".to_owned(),
    )
}

impl GdchAuth {
    pub fn new(
        egress: TokenEgress,
        service_account_json: &SecretValue,
        audience: String,
    ) -> Result<GdchAuth, CloudAuthError> {
        let file: ServiceAccountFile =
            serde_json::from_str(service_account_json.expose()).map_err(|_| invalid())?;
        let key = SigningKey::from_pkcs8_pem(&file.private_key)
            .or_else(|_| p256::SecretKey::from_sec1_pem(&file.private_key).map(SigningKey::from))
            .map_err(|_| invalid())?;
        if audience.is_empty() || file.private_key_id.is_empty() {
            return Err(invalid());
        }
        if file.ca_cert_path.is_some() {
            return Err(CloudAuthError::InvalidServiceAccount(
                "the gdch service account file names a ca_cert_path, which is not supported: only public CAs are trusted".to_owned(),
            ));
        }
        egress.check_endpoint(&file.token_uri)?;
        Ok(GdchAuth {
            egress,
            issuer: format!("system:serviceaccount:{}:{}", file.project, file.name),
            key_id: file.private_key_id,
            key,
            token_uri: file.token_uri,
            audience,
            cache: TokenCache::new(),
        })
    }

    pub fn assertion(&self, now: Timestamp) -> Result<String, CloudAuthError> {
        let header = serde_json::json!({ "alg": "ES256", "typ": "JWT", "kid": self.key_id });
        let issued = now.as_second();
        let claims = serde_json::json!({
            "iss": self.issuer,
            "sub": self.issuer,
            "aud": self.token_uri.as_str(),
            "iat": issued,
            "exp": issued + ASSERTION_LIFETIME_SECONDS,
        });
        let encode = |value: &serde_json::Value| URL_SAFE_NO_PAD.encode(value.to_string());
        let signing_input = format!("{}.{}", encode(&header), encode(&claims));
        let signature: Signature = self.key.sign(signing_input.as_bytes());
        Ok(format!(
            "{signing_input}.{}",
            URL_SAFE_NO_PAD.encode(signature.to_bytes())
        ))
    }

    pub fn request(&self, now: Timestamp) -> Result<http::Request<bytes::Bytes>, CloudAuthError> {
        let assertion = self.assertion(now)?;
        form_request(
            &self.token_uri,
            None,
            form_body(&[
                ("grant_type", GRANT_TYPE),
                ("audience", self.audience.as_str()),
                ("requested_token_type", REQUESTED_TOKEN_TYPE),
                ("subject_token", assertion.as_str()),
                ("subject_token_type", SUBJECT_TOKEN_TYPE),
            ]),
        )
    }

    pub async fn token(&self) -> Result<SecretValue, CloudAuthError> {
        self.cache
            .get_or_refresh(|| async {
                self.egress
                    .fetch("gdch_service_account", self.request(Timestamp::now())?)
                    .await
            })
            .await
    }
}

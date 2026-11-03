//! The HTTP client of the custom auth and SSO webhooks (§8.21.8). Requests carry
//! `X-LiteLLM-Signature: t=<unix>, v1=HMAC-SHA256(secret, t.body)` and a random
//! `X-LiteLLM-Request-Id`; a reply must carry the same header computed over
//! `<request id>.<reply body>`, so a reply captured for one request is useless for another.
//! Every request passes the shared outbound client's URL policy.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use jiff::Timestamp;
use litellm_domain::identity::login::VerifiedAssertion;
use litellm_domain::identity::provider::{AuthWebhookConfig, SsoWebhookConfig};
use litellm_domain::identity::webhook::{
    AuthWebhookRequest, AuthWebhookResponse, SIGNATURE_TOLERANCE_S, SsoWebhookResponse,
    parse_auth_webhook_response, parse_sso_webhook_response, signature_header, verify_signature,
};
use litellm_infra_http::{
    ClientIdentity, ClientTimeouts, Egress, HttpClients, PoolKey, TlsProfile, UrlPolicy,
};
use litellm_ports::identity::{
    AuthWebhookClient, IdpError, ProviderRow, SsoWebhookClient, WebhookCredentials,
};
use litellm_util::secret::SecretValue;
use serde::Serialize;
use url::Url;

const SIGNATURE_HEADER: &str = "x-litellm-signature";
const REQUEST_ID_HEADER: &str = "x-litellm-request-id";
const MAX_REPLY_BYTES: usize = 64 * 1024;
const POOL_PURPOSE: &str = "identity_webhook";

/// What the SSO webhook is told about a login: the verified assertion without its raw claims.
#[derive(Serialize)]
struct SsoRequest<'a> {
    provider: String,
    subject: &'a str,
    email: Option<&'a str>,
    email_verified: Option<bool>,
    tenant: Option<&'a str>,
    display_name: Option<&'a str>,
    groups: &'a [String],
}

impl<'a> SsoRequest<'a> {
    fn of(a: &'a VerifiedAssertion) -> SsoRequest<'a> {
        SsoRequest {
            provider: a.provider.to_string(),
            subject: &a.subject,
            email: a.email.as_deref(),
            email_verified: a.email_verified,
            tenant: a.tenant.as_deref(),
            display_name: a.display_name.as_deref(),
            groups: &a.groups,
        }
    }
}

/// [`AuthWebhookClient`] and [`SsoWebhookClient`] over the shared outbound client. Secrets are
/// read through `C` on every call and never stored.
#[derive(Clone)]
pub struct HttpWebhookClient<C> {
    http: HttpClients,
    policy: UrlPolicy,
    credentials: C,
}

impl<C: WebhookCredentials> HttpWebhookClient<C> {
    /// Reaches public addresses only.
    pub fn new(http: &HttpClients, credentials: C) -> HttpWebhookClient<C> {
        HttpWebhookClient::with_policy(http, UrlPolicy::public_only(), credentials)
    }

    /// Reaches only what `policy` allows.
    pub fn with_policy(
        http: &HttpClients,
        policy: UrlPolicy,
        credentials: C,
    ) -> HttpWebhookClient<C> {
        HttpWebhookClient {
            http: http.clone(),
            policy,
            credentials,
        }
    }

    async fn tls(&self, p: &ProviderRow) -> Result<TlsProfile, IdpError> {
        match self.credentials.client_certificate(p).await? {
            None => Ok(TlsProfile::Default),
            Some(cert) => {
                let identity = ClientIdentity::from_pem(cert.chain_pem.as_bytes(), &cert.key_pem)
                    .map_err(|error| {
                        tracing::error!(provider = %p.id, %error, "webhook client certificate is unusable");
                        IdpError::Unavailable
                    })?;
                Ok(TlsProfile::ClientIdentity(Arc::new(identity)))
            }
        }
    }

    /// Posts the signed `body` and returns the reply body once its signature is verified.
    async fn post(
        &self,
        p: &ProviderRow,
        url: &Url,
        timeout_ms: u32,
        hmac: &SecretValue,
        body: Vec<u8>,
        authorization: Option<&SecretValue>,
    ) -> Result<Bytes, IdpError> {
        let unavailable = |error: &dyn std::fmt::Display| {
            tracing::warn!(provider = %p.id, %error, "webhook call failed");
            IdpError::Unavailable
        };
        let origin = PoolKey::origin_of(url).ok_or(IdpError::Unavailable)?;
        let timeout = Duration::from_millis(u64::from(timeout_ms));
        let client = self
            .http
            .client_with(
                PoolKey {
                    purpose: POOL_PURPOSE.to_owned(),
                    origin,
                    tls: self.tls(p).await?,
                    credential: Some(p.id.to_string()),
                },
                self.policy.clone(),
                ClientTimeouts {
                    connect: timeout,
                    total: Some(timeout),
                },
                Egress::Configured,
            )
            .map_err(|e| unavailable(&e))?;
        let request_id = hex::encode(rand::random::<[u8; 16]>());
        let signature = signature_header(
            hmac.expose().as_bytes(),
            Timestamp::now().as_second(),
            &body,
        )
        .map_err(|e| unavailable(&e))?;
        let mut builder = http::Request::builder()
            .method(http::Method::POST)
            .uri(url.as_str())
            .header(http::header::CONTENT_TYPE, "application/json")
            .header(SIGNATURE_HEADER, signature)
            .header(REQUEST_ID_HEADER, &request_id);
        if let Some(token) = authorization {
            let mut value = http::HeaderValue::from_str(&format!("Bearer {}", token.expose()))
                .map_err(|e| unavailable(&e))?;
            value.set_sensitive(true);
            builder = builder.header(http::header::AUTHORIZATION, value);
        }
        let request = builder
            .body(Bytes::from(body))
            .map_err(|e| unavailable(&e))?;
        let response = client.send(request).await.map_err(|e| unavailable(&e))?;
        if !response.status.is_success() {
            return Err(unavailable(&response.status));
        }
        let reply_signature = response
            .headers
            .get(SIGNATURE_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let reply = response
            .bytes_limited(MAX_REPLY_BYTES)
            .await
            .map_err(|e| unavailable(&e))?;
        verify_reply(p, hmac, &request_id, reply_signature.as_deref(), &reply)?;
        Ok(reply)
    }
}

fn verify_reply(
    p: &ProviderRow,
    hmac: &SecretValue,
    request_id: &str,
    signature: Option<&str>,
    reply: &[u8],
) -> Result<(), IdpError> {
    let refused = |reason: &str| {
        tracing::warn!(provider = %p.id, reason, "webhook reply refused");
        IdpError::Token
    };
    let signature = signature.ok_or_else(|| refused("signature_missing"))?;
    let bound = [request_id.as_bytes(), b".", reply].concat();
    verify_signature(
        hmac.expose().as_bytes(),
        signature,
        &bound,
        Timestamp::now().as_second(),
        SIGNATURE_TOLERANCE_S,
    )
    .map_err(|e| refused(&e.to_string()))
}

impl<C: WebhookCredentials> AuthWebhookClient for HttpWebhookClient<C> {
    async fn hmac_key(&self, p: &ProviderRow) -> Result<SecretValue, IdpError> {
        self.credentials.hmac_key(p).await
    }

    async fn decide(
        &self,
        p: &ProviderRow,
        cfg: &AuthWebhookConfig,
        hmac: &SecretValue,
        req: &AuthWebhookRequest,
        raw_credential: Option<&SecretValue>,
    ) -> Result<AuthWebhookResponse, IdpError> {
        let body = serde_json::to_vec(req).map_err(|_| IdpError::Unavailable)?;
        let reply = self
            .post(p, &cfg.url, cfg.timeout_ms, hmac, body, raw_credential)
            .await?;
        parse_auth_webhook_response(&reply).map_err(|error| {
            tracing::warn!(provider = %p.id, %error, "auth webhook reply refused");
            IdpError::Token
        })
    }
}

impl<C: WebhookCredentials> SsoWebhookClient for HttpWebhookClient<C> {
    async fn hmac_key(&self, p: &ProviderRow) -> Result<SecretValue, IdpError> {
        self.credentials.hmac_key(p).await
    }

    async fn enrich(
        &self,
        p: &ProviderRow,
        cfg: &SsoWebhookConfig,
        hmac: &SecretValue,
        assertion: &VerifiedAssertion,
    ) -> Result<SsoWebhookResponse, IdpError> {
        let body =
            serde_json::to_vec(&SsoRequest::of(assertion)).map_err(|_| IdpError::Unavailable)?;
        let reply = self
            .post(p, &cfg.url, cfg.timeout_ms, hmac, body, None)
            .await?;
        parse_sso_webhook_response(&reply).map_err(|error| {
            tracing::warn!(provider = %p.id, %error, "sso webhook reply refused");
            IdpError::Token
        })
    }
}

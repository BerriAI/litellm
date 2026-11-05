//! The outbound requests of an OIDC login (discovery, JWKS, token and Graph calls) through the
//! shared client, which checks every URL and every resolved address against a [`UrlPolicy`].
//! An organization's provider is held to public addresses only (§8.21.2 ④); the platform's
//! providers use the policy the deployment configured. Replies are size-bounded and redirects are
//! never followed.

use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_infra_http::{
    ClientTimeouts, Egress, HttpClients, HttpError, OutboundClient, PoolKey, TlsProfile, UrlPolicy,
};
use litellm_ports::identity::{IdpError, ProviderRow};
use litellm_util::secret::SecretValue;
use url::Url;

const POOL_PURPOSE: &str = "oidc";

/// Why a request failed; the caller names the step when it turns this into an [`IdpError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BridgeError {
    Policy,
    Failed,
}

impl BridgeError {
    pub(crate) fn into_idp(self, step: IdpError) -> IdpError {
        match self {
            BridgeError::Policy => IdpError::PolicyViolation,
            BridgeError::Failed => step,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Bridge {
    http: HttpClients,
    platform_policy: UrlPolicy,
    timeout: Duration,
    max_body: usize,
}

impl Bridge {
    pub(crate) fn new(
        http: HttpClients,
        platform_policy: UrlPolicy,
        timeout: Duration,
        max_body: usize,
    ) -> Bridge {
        Bridge {
            http,
            platform_policy,
            timeout,
            max_body,
        }
    }

    fn client(&self, p: &ProviderRow, url: &Url) -> Result<OutboundClient, BridgeError> {
        let (policy, egress) = match p.owner_org {
            Some(_) => (
                UrlPolicy::public_only(),
                self.http.org_egress(url).map_err(failed)?,
            ),
            None => (self.platform_policy.clone(), Egress::Configured),
        };
        let origin = PoolKey::origin_of(url).ok_or(BridgeError::Failed)?;
        self.http
            .client_with(
                PoolKey {
                    purpose: POOL_PURPOSE.to_owned(),
                    origin,
                    tls: TlsProfile::Default,
                    credential: None,
                },
                policy,
                ClientTimeouts {
                    connect: self.timeout,
                    total: Some(self.timeout),
                },
                egress,
            )
            .map_err(failed)
    }

    async fn send(
        &self,
        p: &ProviderRow,
        request: http::Request<Bytes>,
        url: &Url,
    ) -> Result<Bytes, BridgeError> {
        let response = self.client(p, url)?.send(request).await.map_err(failed)?;
        if !response.status.is_success() {
            tracing::warn!(provider = %p.id, status = response.status.as_u16(), "oidc request refused by the provider");
            return Err(BridgeError::Failed);
        }
        response.bytes_limited(self.max_body).await.map_err(failed)
    }

    /// A GET, optionally with a bearer token.
    pub(crate) async fn get(
        &self,
        p: &ProviderRow,
        url: &Url,
        bearer: Option<&SecretValue>,
    ) -> Result<Bytes, BridgeError> {
        let mut builder = http::Request::builder()
            .method(http::Method::GET)
            .uri(url.as_str())
            .header(http::header::ACCEPT, "application/json");
        if let Some(token) = bearer {
            builder = builder.header(
                http::header::AUTHORIZATION,
                sensitive(&format!("Bearer {}", token.expose()))?,
            );
        }
        let request = builder
            .body(Bytes::new())
            .map_err(|_| BridgeError::Failed)?;
        self.send(p, request, url).await
    }

    /// A form POST; `basic` is the client id and secret sent as HTTP Basic credentials.
    pub(crate) async fn post_form(
        &self,
        p: &ProviderRow,
        url: &Url,
        fields: &[(&str, &str)],
        basic: Option<(&str, &SecretValue)>,
    ) -> Result<Bytes, BridgeError> {
        let body = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(fields)
            .finish();
        let mut builder = http::Request::builder()
            .method(http::Method::POST)
            .uri(url.as_str())
            .header(http::header::ACCEPT, "application/json")
            .header(
                http::header::CONTENT_TYPE,
                "application/x-www-form-urlencoded",
            );
        if let Some((id, secret)) = basic {
            let encode = |value: &str| {
                url::form_urlencoded::byte_serialize(value.as_bytes()).collect::<String>()
            };
            let credentials = format!("{}:{}", encode(id), encode(secret.expose()));
            builder = builder.header(
                http::header::AUTHORIZATION,
                sensitive(&format!("Basic {}", STANDARD.encode(credentials)))?,
            );
        }
        let request = builder
            .body(Bytes::from(body))
            .map_err(|_| BridgeError::Failed)?;
        self.send(p, request, url).await
    }
}

fn sensitive(value: &str) -> Result<http::HeaderValue, BridgeError> {
    let mut value = http::HeaderValue::from_str(value).map_err(|_| BridgeError::Failed)?;
    value.set_sensitive(true);
    Ok(value)
}

fn failed(error: HttpError) -> BridgeError {
    match error {
        HttpError::Policy(_) => BridgeError::Policy,
        other => {
            tracing::warn!(error = %other, "oidc request failed");
            BridgeError::Failed
        }
    }
}

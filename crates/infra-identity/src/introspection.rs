//! The OAuth2 token introspection client (RFC 7662, design §8.21.8, plan Task 23). The request
//! goes through the policy-checked outbound client like every identity call: redirects are never
//! followed and the reply is size-bounded. The token travels in the form body and the client
//! secret in a sensitive Basic header; neither is logged.

use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::identity::provider::IntrospectionConfig;
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_ports::identity::{IdpError, IntrospectionResult, ProviderRow, TokenIntrospector};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value};

use crate::http_bridge::Bridge;

/// Limits of the introspection client. The defaults are the production values.
#[derive(Debug, Clone)]
pub struct IntrospectionSettings {
    /// What the platform's endpoint may resolve to; introspection is platform-level only.
    pub platform_policy: UrlPolicy,
    /// Connect and whole-request limit.
    pub request_timeout: Duration,
    /// Largest accepted reply body.
    pub max_body_bytes: usize,
}

impl Default for IntrospectionSettings {
    fn default() -> IntrospectionSettings {
        IntrospectionSettings {
            platform_policy: UrlPolicy::public_only(),
            request_timeout: Duration::from_secs(5),
            max_body_bytes: 64 * 1024,
        }
    }
}

/// [`TokenIntrospector`] over the shared outbound client (D15).
#[derive(Clone)]
pub struct HttpIntrospector {
    bridge: Bridge,
}

impl HttpIntrospector {
    pub fn new(http: HttpClients) -> HttpIntrospector {
        HttpIntrospector::with_settings(http, IntrospectionSettings::default())
    }

    pub fn with_settings(http: HttpClients, settings: IntrospectionSettings) -> HttpIntrospector {
        HttpIntrospector {
            bridge: Bridge::new(
                http,
                settings.platform_policy,
                settings.request_timeout,
                settings.max_body_bytes,
            ),
        }
    }
}

impl TokenIntrospector for HttpIntrospector {
    async fn introspect(
        &self,
        p: &ProviderRow,
        cfg: &IntrospectionConfig,
        client_secret: &SecretValue,
        token: &SecretValue,
    ) -> Result<IntrospectionResult, IdpError> {
        let reply = self
            .bridge
            .post_form(
                p,
                &cfg.endpoint,
                &[
                    ("token", token.expose()),
                    ("token_type_hint", "access_token"),
                ],
                Some((cfg.client_id.as_str(), client_secret)),
            )
            .await
            .map_err(|error| {
                tracing::warn!(provider = %p.id, ?error, "the introspection endpoint did not answer");
                IdpError::Unavailable
            })?;
        let claims: Map<String, Value> = serde_json::from_slice(&reply).map_err(|_| {
            tracing::warn!(provider = %p.id, "the introspection reply is not a JSON object");
            IdpError::Unavailable
        })?;
        let active = claims
            .get("active")
            .and_then(Value::as_bool)
            .ok_or(IdpError::Unavailable)?;
        let exp = claims
            .get("exp")
            .and_then(Value::as_i64)
            .and_then(|seconds| Timestamp::from_second(seconds).ok());
        Ok(IntrospectionResult {
            active,
            claims,
            exp,
        })
    }
}

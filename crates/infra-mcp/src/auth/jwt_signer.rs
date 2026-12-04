//! The JWT the gateway signs for a `jwt_signer` upstream (design §8.10.9). Every claim comes from
//! the server's configuration, the authenticated caller or the clock: nothing a downstream client
//! sent reaches this module, so no client value can set or widen a claim.

use std::sync::Arc;

use litellm_domain::ids::AgentId;
use litellm_domain::mcp::auth::{JWT_SIGNER_MAX_TTL_SECS, UpstreamAuth};
use litellm_domain::mcp::server::McpServerDef;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::mcp::{ClientKey, UpstreamTokenError};
use litellm_util::jws::{Algorithm, SigningKey, sign_compact};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};

/// Signs RS256 JWTs for upstream MCP servers.
pub struct JwtSigner {
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
}

impl JwtSigner {
    pub fn new(clock: Arc<dyn Clock>, ids: Arc<dyn IdGen>) -> JwtSigner {
        JwtSigner { clock, ids }
    }

    /// A token for `sub`, the authenticated caller. The claims are `iss`, `aud`, `sub`, `iat`,
    /// `nbf`, `exp`, `jti` and the RFC 8693 `act` claim. Without an agent `act` names the gateway
    /// as the acting party (`{sub: issuer}`); with `agent`, the agent the gateway resolved for the
    /// session, the outermost actor is the agent and the gateway is nested under it
    /// (`{sub: agent, act: {sub: issuer}}`). A server that is not a `jwt_signer`, an empty issuer,
    /// audience or `sub`, a lifetime outside the allowed range, a key that is not RSA or has no
    /// `kid`, and any signing failure each refuse: no token is produced.
    pub fn sign(
        &self,
        server: &McpServerDef,
        key: &ClientKey,
        sub: &str,
        agent: Option<AgentId>,
    ) -> Result<SecretValue, UpstreamTokenError> {
        let UpstreamAuth::JwtSigner {
            issuer,
            audience,
            ttl_secs,
        } = &server.auth
        else {
            return Err(UpstreamTokenError::Misconfigured);
        };
        if issuer.trim().is_empty()
            || audience.trim().is_empty()
            || sub.is_empty()
            || !(1..=JWT_SIGNER_MAX_TTL_SECS).contains(ttl_secs)
        {
            return Err(UpstreamTokenError::Misconfigured);
        }
        let kid = key
            .kid
            .as_deref()
            .filter(|kid| !kid.is_empty())
            .ok_or(UpstreamTokenError::Misconfigured)?;
        let signing = SigningKey::from_pem(key.pem.expose())
            .filter(|signing| signing.algorithm() == Algorithm::Rs256)
            .ok_or(UpstreamTokenError::Misconfigured)?;
        let issued = self.clock.now().as_second();
        let mut claims = Map::new();
        claims.insert("iss".to_owned(), json!(issuer));
        claims.insert("aud".to_owned(), json!(audience));
        claims.insert("sub".to_owned(), json!(sub));
        let gateway = json!({ "sub": issuer });
        let act = match agent {
            Some(agent) => json!({ "sub": agent.to_string(), "act": gateway }),
            None => gateway,
        };
        claims.insert("act".to_owned(), act);
        claims.insert("iat".to_owned(), json!(issued));
        claims.insert("nbf".to_owned(), json!(issued));
        claims.insert(
            "exp".to_owned(),
            Value::from(issued.saturating_add(i64::from(*ttl_secs))),
        );
        claims.insert("jti".to_owned(), json!(self.ids.ulid().to_string()));
        sign_compact(&signing, Some(kid), &claims)
            .map(SecretValue::new)
            .map_err(|_| UpstreamTokenError::Misconfigured)
    }
}

use std::sync::Arc;

use litellm_domain::ids::{McpServerId, UserId};
use litellm_domain::mcp::auth::{ClientAuthMethod, ResourceClient, UpstreamAuth};
use litellm_domain::mcp::server::McpServerDef;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::mcp::{SubjectToken, TokenLock};
use litellm_ports::secrets::OrgRowSealer;
use litellm_ports::sessions::FlowStore;
use serde_json::Value;
use url::Url;

use super::client_auth::{Assertion, ClientCreds, apply};
use super::client_credentials::is_header_safe;
use super::exchange::{SubjectExchangeError, parse_access_token, refusal, transport_error};
use super::token_cache::{Cached, SharedTokens, Slot, TokenConfig, digest};
use super::{AccessToken, OAuthHttp, OAuthResponse, Purpose, TokenForm};

const KEY_DOMAIN: &[u8] = b"litellm-mcp-id-jag-v1\0";
const LOCAL_DOMAIN: &[u8] = b"litellm-mcp-id-jag-slot-v1\0";
const TOKEN_EXCHANGE_GRANT: &str = "urn:ietf:params:oauth:grant-type:token-exchange";
const JWT_BEARER_GRANT: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";
const ID_JAG_TYPE: &str = "urn:ietf:params:oauth:token-type:id-jag";

/// The `FlowKind::McpCache` id of the sealed access token of one (user, server) pair, which the
/// credential invalidation takes when the pair's credentials change.
pub fn user_token_flow_id(user: UserId, server: McpServerId) -> String {
    format!("utok:{user}:{server}")
}

struct Params<'a> {
    idp_endpoint: &'a Url,
    resource_endpoint: &'a Url,
    resource: &'a str,
    audience: Option<&'a str>,
    client: &'a ResourceClient,
}

impl<'a> Params<'a> {
    fn of(server: &'a McpServerDef) -> Result<Params<'a>, SubjectExchangeError> {
        match &server.auth {
            UpstreamAuth::Oauth2IdJag {
                idp_token_endpoint,
                resource_token_endpoint,
                resource,
                audience,
                resource_client,
                ..
            } => Ok(Params {
                idp_endpoint: idp_token_endpoint,
                resource_endpoint: resource_token_endpoint,
                resource,
                audience: audience.as_deref(),
                client: resource_client,
            }),
            _ => Err(SubjectExchangeError::NotApplicable),
        }
    }

    fn method(&self) -> ClientAuthMethod {
        self.client.token_endpoint_auth
    }
}

/// Identity assertion authorization grant: the IdP exchanges the user's subject token for an
/// ID-JAG, the resource authorization server exchanges that for the access token. The result is
/// cached per (user, server) until shortly before it expires.
pub struct IdJagClient<F, S, L> {
    http: OAuthHttp,
    shared: SharedTokens<F, S, L>,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
}

impl<F: FlowStore, S: OrgRowSealer, L: TokenLock> IdJagClient<F, S, L> {
    /// Counts the refreshes that reach the token endpoint, by result.
    pub fn with_metrics(
        mut self,
        metrics: std::sync::Arc<dyn litellm_ports::telemetry::McpMetrics>,
    ) -> Self {
        self.shared = self.shared.with_metrics(metrics);
        self
    }

    pub fn new(
        http: OAuthHttp,
        flows: F,
        sealer: S,
        lock: L,
        clock: Arc<dyn Clock>,
        ids: Arc<dyn IdGen>,
        cfg: TokenConfig,
    ) -> IdJagClient<F, S, L> {
        let wait = http.limits().timeout;
        IdJagClient {
            http,
            shared: SharedTokens::new(flows, sealer, lock, Arc::clone(&clock), cfg, wait),
            clock,
            ids,
        }
    }

    /// Both legs authenticate with the `token_endpoint_auth` of the server's `resource_client`.
    /// Leg one uses `creds` as given, leg two the same secret under the resource client's id.
    pub async fn token(
        &self,
        user: UserId,
        server_id: McpServerId,
        server: &McpServerDef,
        subject: &SubjectToken,
        creds: &ClientCreds,
    ) -> Result<AccessToken, SubjectExchangeError> {
        let params = Params::of(server)?;
        let slot = slot_of(user, server_id, server, &params, subject, creds);
        self.shared
            .get(&slot, || self.exchange(&params, subject, creds, &slot))
            .await
    }

    /// Drops this instance's copy and the shared sealed copy of one pair's token.
    pub async fn forget(
        &self,
        user: UserId,
        server_id: McpServerId,
    ) -> Result<(), SubjectExchangeError> {
        self.shared
            .forget(
                &local_key(user, server_id),
                &user_token_flow_id(user, server_id),
            )
            .await
            .map_err(Into::into)
    }

    async fn exchange(
        &self,
        params: &Params<'_>,
        subject: &SubjectToken,
        creds: &ClientCreds,
        slot: &Slot,
    ) -> Result<Cached, SubjectExchangeError> {
        let assertion = self.leg_one(params, subject, creds).await?;
        let resource_creds = creds.with_client_id(params.client.client_id.clone());
        let mut form = TokenForm::new();
        form.push("grant_type", JWT_BEARER_GRANT);
        form.push("assertion", &assertion);
        let response = self
            .post(
                params.resource_endpoint,
                params.method(),
                &resource_creds,
                form,
            )
            .await?;
        if response.status.is_success() {
            return parse_access_token(self.shared.config(), self.clock.now(), slot, &response);
        }
        Err(refusal(&response))
    }

    async fn leg_one(
        &self,
        params: &Params<'_>,
        subject: &SubjectToken,
        creds: &ClientCreds,
    ) -> Result<String, SubjectExchangeError> {
        let mut form = TokenForm::new();
        form.push("grant_type", TOKEN_EXCHANGE_GRANT);
        form.push("requested_token_type", ID_JAG_TYPE);
        form.push("subject_token", subject.value.expose());
        form.push("subject_token_type", &subject.token_type);
        if let Some(audience) = params.audience {
            form.push("audience", audience);
        }
        form.push("resource", params.resource);
        let response = self
            .post(params.idp_endpoint, params.method(), creds, form)
            .await?;
        if !response.status.is_success() {
            return Err(refusal(&response));
        }
        let body: Value = response
            .json()
            .ok_or(SubjectExchangeError::InvalidResponse)?;
        let issued = body.get("issued_token_type").and_then(Value::as_str);
        body.get("access_token")
            .and_then(Value::as_str)
            .filter(|token| issued == Some(ID_JAG_TYPE) && is_header_safe(token))
            .map(str::to_owned)
            .ok_or(SubjectExchangeError::InvalidResponse)
    }

    async fn post(
        &self,
        endpoint: &Url,
        method: ClientAuthMethod,
        creds: &ClientCreds,
        mut form: TokenForm,
    ) -> Result<OAuthResponse, SubjectExchangeError> {
        let jti = self.ids.ulid().to_string();
        let assertion = Assertion {
            audience: endpoint,
            now: self.clock.now(),
            jti: &jti,
        };
        let headers = apply(method, creds, &assertion, &mut form)?;
        self.http
            .post_form(Purpose::Token, endpoint, headers, &form)
            .await
            .map_err(transport_error)
    }
}

fn local_key(user: UserId, server_id: McpServerId) -> [u8; 32] {
    digest(
        LOCAL_DOMAIN,
        &[user.to_string().as_str(), server_id.to_string().as_str()],
    )
}

fn slot_of(
    user: UserId,
    server_id: McpServerId,
    server: &McpServerDef,
    params: &Params<'_>,
    subject: &SubjectToken,
    creds: &ClientCreds,
) -> Slot {
    let fingerprint = digest(
        KEY_DOMAIN,
        &[
            subject.value.expose(),
            subject.token_type.as_str(),
            params.idp_endpoint.as_str(),
            params.resource_endpoint.as_str(),
            params.resource,
            params.audience.unwrap_or_default(),
            params.client.client_id.as_str(),
            &format!("{:?}", params.method()),
            creds.client_id.as_str(),
        ],
    );
    Slot {
        local: local_key(user, server_id),
        flow: user_token_flow_id(user, server_id),
        fingerprint,
        owner: server.owner_org,
    }
}

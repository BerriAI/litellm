//! The OpenID Connect authorization code flow with PKCE (design §8.21.4, plan Task 20).
//!
//! Discovery documents and JWK Sets are fetched through the policy-checked outbound client and
//! cached per provider. The id token is accepted only when its algorithm is on the allow list, its
//! signature verifies under a key of the provider's JWK Set, and issuer, audience, authorized
//! party, expiry, not-before, issued-at and nonce all hold. Failures carry the name of the check
//! that failed and never a token, code or claim value.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::Timestamp;
use litellm_domain::identity::login::VerifiedAssertion;
use litellm_domain::identity::provider::{OidcConfig, OidcTemplate};
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_ports::identity::{
    IdpError, IdpTokens, OidcBegin, OidcClient, OidcCompleted, OidcExchange, OidcProbe, ProviderRow,
};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde::Deserialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use url::Url;

use crate::http_bridge::Bridge;
use crate::jwks_cache::{CachePolicy, JwksCache, KeysError};
use litellm_util::jws::{Jws, KeySet};

const RANDOM_BYTES: usize = 32;
const MAX_GRAPH_PAGES: usize = 50;
const MAX_GROUPS: usize = 10_000;
const MAX_CLAIMS: usize = 256;
const MAX_CLAIM_VALUES: usize = 256;
const MAX_CLAIM_VALUE_CHARS: usize = 1024;
const MAX_SUBJECT_CHARS: usize = 255;
const MAX_EMAIL_CHARS: usize = 320;
const DEFAULT_GRAPH_LOGIN: &str = "https://login.microsoftonline.com/";
const DEFAULT_GRAPH: &str = "https://graph.microsoft.com/";
const CACHE_CAPACITY: u64 = 1024;

/// Limits and endpoints of the OIDC client. The defaults are the production values.
#[derive(Debug, Clone)]
pub struct OidcSettings {
    /// What platform-level providers may reach; organization-level providers are always held to
    /// public addresses.
    pub platform_policy: UrlPolicy,
    /// Connect and whole-request limit of every outbound call.
    pub request_timeout: Duration,
    /// Largest accepted reply body.
    pub max_body_bytes: usize,
    /// How long a discovery document is kept.
    pub discovery_ttl: Duration,
    /// How long a JWK Set is kept.
    pub jwks_ttl: Duration,
    /// The shortest time between two JWK Set fetches of one provider, which a token naming an
    /// unknown key id may otherwise trigger at will.
    pub jwks_refresh_cooldown: Duration,
    /// Tolerated difference between the provider's clock and ours.
    pub clock_skew: Duration,
    /// The oldest `iat` accepted, on top of the skew.
    pub max_token_age: Duration,
    /// Where Microsoft client credentials are obtained.
    pub graph_login_base: String,
    /// Where Microsoft Graph is called.
    pub graph_base: String,
}

impl Default for OidcSettings {
    fn default() -> OidcSettings {
        OidcSettings {
            platform_policy: UrlPolicy::public_only(),
            request_timeout: Duration::from_secs(10),
            max_body_bytes: 256 * 1024,
            discovery_ttl: Duration::from_secs(24 * 3600),
            jwks_ttl: Duration::from_secs(3600),
            jwks_refresh_cooldown: Duration::from_secs(60),
            clock_skew: Duration::from_secs(60),
            max_token_age: Duration::from_secs(600),
            graph_login_base: DEFAULT_GRAPH_LOGIN.to_owned(),
            graph_base: DEFAULT_GRAPH.to_owned(),
        }
    }
}

struct Discovered {
    authorization_endpoint: Url,
    token_endpoint: Url,
    jwks_uri: Url,
    basic_auth: bool,
}

#[derive(Deserialize)]
struct DiscoveryDocument {
    issuer: String,
    authorization_endpoint: String,
    token_endpoint: String,
    jwks_uri: String,
    code_challenge_methods_supported: Option<Vec<String>>,
    token_endpoint_auth_methods_supported: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct TokenResponse {
    id_token: Option<String>,
    refresh_token: Option<String>,
}

#[derive(Deserialize)]
struct GraphToken {
    access_token: String,
}

#[derive(Deserialize)]
struct GraphPage {
    value: Vec<GraphGroup>,
    #[serde(rename = "@odata.nextLink")]
    next_link: Option<String>,
}

#[derive(Deserialize)]
struct GraphGroup {
    id: String,
}

/// [`OidcClient`] over the shared outbound client (D15).
#[derive(Clone)]
pub struct OpenIdClient {
    bridge: Bridge,
    settings: OidcSettings,
    discovery: moka::sync::Cache<String, Arc<Discovered>>,
    jwks: JwksCache,
}

fn rejected(check: &str) -> IdpError {
    IdpError::IdTokenRejected(check.to_owned())
}

fn random_token() -> Result<SecretValue, IdpError> {
    let mut bytes = [0_u8; RANDOM_BYTES];
    OsRng.try_fill_bytes(&mut bytes).map_err(|error| {
        tracing::error!(%error, "the operating system random source failed");
        IdpError::Unavailable
    })?;
    Ok(SecretValue::new(URL_SAFE_NO_PAD.encode(bytes)))
}

/// Whether `presented` names `configured`: exactly, except that the root path of a configured
/// issuer may be written with or without its trailing slash (`Url` always adds it).
fn issuer_matches(configured: &Url, presented: &str) -> bool {
    let exact = configured.as_str();
    presented == exact || (configured.path() == "/" && presented == exact.trim_end_matches('/'))
}

fn discovery_url(issuer: &Url) -> Result<Url, IdpError> {
    Url::parse(&format!(
        "{}/.well-known/openid-configuration",
        issuer.as_str().trim_end_matches('/')
    ))
    .map_err(|_| IdpError::Discovery)
}

fn string_claim<'a>(claims: &'a Map<String, Value>, name: &str) -> Option<&'a str> {
    claims.get(name).and_then(Value::as_str)
}

fn number_claim(claims: &Map<String, Value>, name: &str) -> Option<f64> {
    claims.get(name).and_then(Value::as_f64)
}

fn bool_claim(claims: &Map<String, Value>, name: &str) -> Option<bool> {
    match claims.get(name)? {
        Value::Bool(b) => Some(*b),
        Value::String(s) if s == "true" => Some(true),
        Value::String(s) if s == "false" => Some(false),
        _ => None,
    }
}

fn list_claim(claims: &Map<String, Value>, name: &str) -> Vec<String> {
    match claims.get(name) {
        Some(Value::String(one)) => vec![one.clone()],
        Some(Value::Array(many)) => many
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

fn scalar_values(value: &Value) -> Vec<String> {
    let clipped = |s: &str| s.chars().take(MAX_CLAIM_VALUE_CHARS).collect::<String>();
    match value {
        Value::String(s) => vec![clipped(s)],
        Value::Bool(b) => vec![b.to_string()],
        Value::Number(n) => vec![n.to_string()],
        Value::Array(items) => items
            .iter()
            .filter_map(|v| match v {
                Value::String(s) => Some(clipped(s)),
                Value::Bool(_) | Value::Number(_) => scalar_values(v).into_iter().next(),
                Value::Null | Value::Array(_) | Value::Object(_) => None,
            })
            .take(MAX_CLAIM_VALUES)
            .collect(),
        Value::Null | Value::Object(_) => Vec::new(),
    }
}

fn claim_table(claims: &Map<String, Value>) -> BTreeMap<String, Vec<String>> {
    claims
        .iter()
        .map(|(name, value)| (name.clone(), scalar_values(value)))
        .filter(|(_, values)| !values.is_empty())
        .take(MAX_CLAIMS)
        .collect()
}

impl OpenIdClient {
    pub fn new(http: HttpClients) -> OpenIdClient {
        OpenIdClient::with_settings(http, OidcSettings::default())
    }

    pub fn with_settings(http: HttpClients, settings: OidcSettings) -> OpenIdClient {
        let bridge = Bridge::new(
            http,
            settings.platform_policy.clone(),
            settings.request_timeout,
            settings.max_body_bytes,
        );
        OpenIdClient {
            jwks: JwksCache::new(
                bridge.clone(),
                CachePolicy {
                    ttl: settings.jwks_ttl,
                    max_age: settings.jwks_ttl,
                    cooldown: settings.jwks_refresh_cooldown,
                },
            ),
            bridge,
            discovery: moka::sync::Cache::builder()
                .max_capacity(CACHE_CAPACITY)
                .time_to_live(settings.discovery_ttl)
                .build(),
            settings,
        }
    }

    async fn discover(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
    ) -> Result<Arc<Discovered>, IdpError> {
        let cache_key = format!("{}|{}", p.id, cfg.issuer);
        if let Some(found) = self.discovery.get(&cache_key) {
            return Ok(found);
        }
        self.discover_fresh(p, cfg).await
    }

    /// Reads the discovery document whatever the cache holds, and caches the result.
    async fn discover_fresh(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
    ) -> Result<Arc<Discovered>, IdpError> {
        let cache_key = format!("{}|{}", p.id, cfg.issuer);
        let url = discovery_url(&cfg.issuer)?;
        let body = self
            .bridge
            .get(p, &url, None)
            .await
            .map_err(|e| e.into_idp(IdpError::Discovery))?;
        let document: DiscoveryDocument =
            serde_json::from_slice(&body).map_err(|_| IdpError::Discovery)?;
        let discovered = Arc::new(validate_discovery(p, cfg, &document)?);
        self.discovery.insert(cache_key, Arc::clone(&discovered));
        Ok(discovered)
    }

    /// The key set that holds a key for `jws`, from the cache or, when the cache lacks the key
    /// and the cooldown allows, from the provider.
    async fn keys_for(
        &self,
        p: &ProviderRow,
        jwks_uri: &Url,
        jws: &Jws,
    ) -> Result<Arc<KeySet>, IdpError> {
        self.jwks
            .keys_for(p, jwks_uri, jws.alg, jws.kid.as_deref(), Timestamp::now())
            .await
            .map_err(|error| match error {
                KeysError::UnknownKid => rejected("kid"),
                KeysError::Policy => IdpError::PolicyViolation,
                KeysError::Unavailable => IdpError::Jwks,
            })
    }

    async fn id_token_claims(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        found: &Discovered,
        token: &str,
        nonce: &SecretValue,
    ) -> Result<Map<String, Value>, IdpError> {
        let jws = Jws::parse(token).map_err(|e| rejected(e.reason()))?;
        let keys = self.keys_for(p, &found.jwks_uri, &jws).await?;
        jws.verify(&keys).map_err(|e| rejected(e.reason()))?;
        self.check_claims(cfg, &jws.claims, nonce)
            .map_err(rejected)?;
        Ok(jws.claims)
    }

    /// Renews the login tokens with the refresh token the provider issued at login (RFC 6749 §6).
    /// The refreshed id token is verified like the login one except `nonce` and `iat` age, which
    /// a refresh response does not repeat (OIDC Core §12.2). A provider that rotates the refresh
    /// token returns the new one, otherwise the old one stays in force.
    pub async fn refresh_tokens(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        client_secret: Option<&SecretValue>,
        refresh_token: &SecretValue,
    ) -> Result<IdpTokens, IdpError> {
        let found = self.discover(p, cfg).await?;
        let mut fields = vec![
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token.expose()),
        ];
        let basic = match client_secret {
            Some(secret) if found.basic_auth => Some((cfg.client_id.as_str(), secret)),
            Some(secret) => {
                fields.push(("client_id", cfg.client_id.as_str()));
                fields.push(("client_secret", secret.expose()));
                None
            }
            None => {
                fields.push(("client_id", cfg.client_id.as_str()));
                None
            }
        };
        let reply = self
            .bridge
            .post_form(p, &found.token_endpoint, &fields, basic)
            .await
            .map_err(|e| e.into_idp(IdpError::Token))?;
        let response =
            serde_json::from_slice::<TokenResponse>(&reply).map_err(|_| IdpError::Token)?;
        let token = response.id_token.ok_or(IdpError::Token)?;
        let jws = Jws::parse(&token).map_err(|e| rejected(e.reason()))?;
        let keys = self.keys_for(p, &found.jwks_uri, &jws).await?;
        jws.verify(&keys).map_err(|e| rejected(e.reason()))?;
        let claims = jws.claims;
        let now = Timestamp::now().as_second() as f64;
        let skew = self.settings.clock_skew.as_secs_f64();
        if !string_claim(&claims, "iss").is_some_and(|iss| issuer_matches(&cfg.issuer, iss)) {
            return Err(rejected("iss"));
        }
        if !list_claim(&claims, "aud").contains(&cfg.client_id) {
            return Err(rejected("aud"));
        }
        if !number_claim(&claims, "exp").is_some_and(|exp| exp + skew > now) {
            return Err(rejected("exp"));
        }
        let expires_at = claims
            .get("exp")
            .and_then(Value::as_i64)
            .and_then(|seconds| Timestamp::from_second(seconds).ok())
            .ok_or_else(|| rejected("exp"))?;
        Ok(IdpTokens {
            id_token: SecretValue::new(token),
            refresh_token: response
                .refresh_token
                .map(SecretValue::new)
                .or_else(|| Some(refresh_token.clone())),
            expires_at,
        })
    }

    fn check_claims(
        &self,
        cfg: &OidcConfig,
        claims: &Map<String, Value>,
        nonce: &SecretValue,
    ) -> Result<(), &'static str> {
        let now = Timestamp::now().as_second() as f64;
        let skew = self.settings.clock_skew.as_secs_f64();
        let max_age = self.settings.max_token_age.as_secs_f64();
        if !string_claim(claims, "iss").is_some_and(|iss| issuer_matches(&cfg.issuer, iss)) {
            return Err("iss");
        }
        let audiences = list_claim(claims, "aud");
        if !audiences.contains(&cfg.client_id) {
            return Err("aud");
        }
        let azp = string_claim(claims, "azp");
        if azp.is_some_and(|a| a != cfg.client_id) || (audiences.len() > 1 && azp.is_none()) {
            return Err("azp");
        }
        if !number_claim(claims, "exp").is_some_and(|exp| exp + skew > now) {
            return Err("exp");
        }
        if claims.contains_key("nbf")
            && !number_claim(claims, "nbf").is_some_and(|nbf| nbf <= now + skew)
        {
            return Err("nbf");
        }
        if !number_claim(claims, "iat")
            .is_some_and(|iat| iat <= now + skew && iat + max_age + skew >= now)
        {
            return Err("iat");
        }
        if !string_claim(claims, "nonce").is_some_and(|n| SecretValue::new(n) == *nonce) {
            return Err("nonce");
        }
        Ok(())
    }

    fn assertion(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        claims: &Map<String, Value>,
    ) -> Result<VerifiedAssertion, IdpError> {
        let subject = string_claim(claims, &cfg.claim_map.subject)
            .filter(|s| !s.is_empty() && s.chars().count() <= MAX_SUBJECT_CHARS)
            .ok_or_else(|| rejected("sub"))?;
        let tenant = match &cfg.template {
            OidcTemplate::Microsoft { tenant_id, .. } => {
                let tid = string_claim(claims, "tid").ok_or_else(|| rejected("tid"))?;
                if !tid.eq_ignore_ascii_case(tenant_id) {
                    return Err(rejected("tid"));
                }
                Some(tid.to_owned())
            }
            OidcTemplate::Google { hd } => {
                let presented = string_claim(claims, "hd");
                if let Some(pinned) = hd
                    && !presented.is_some_and(|got| got.eq_ignore_ascii_case(pinned))
                {
                    return Err(rejected("hd"));
                }
                presented.map(str::to_owned)
            }
            OidcTemplate::Generic => None,
        };
        let groups = cfg
            .claim_map
            .groups
            .as_deref()
            .map(|name| list_claim(claims, name))
            .unwrap_or_default();
        if groups.len() > MAX_GROUPS {
            return Err(rejected("groups"));
        }
        Ok(VerifiedAssertion {
            provider: p.id,
            subject: subject.to_owned(),
            email: string_claim(claims, &cfg.claim_map.email)
                .filter(|e| !e.is_empty() && e.chars().count() <= MAX_EMAIL_CHARS)
                .map(str::to_owned),
            email_verified: bool_claim(claims, "email_verified"),
            tenant,
            display_name: string_claim(claims, &cfg.claim_map.display_name).map(str::to_owned),
            groups,
            claims: claim_table(claims),
        })
    }

    /// Whether the id token says the user's groups are too many to list and must be read from
    /// Microsoft Graph (`_claim_names.groups`).
    fn groups_overage(cfg: &OidcConfig, claims: &Map<String, Value>) -> Option<String> {
        let OidcTemplate::Microsoft {
            graph_groups: true,
            tenant_id,
        } = &cfg.template
        else {
            return None;
        };
        claims
            .get("_claim_names")
            .and_then(Value::as_object)
            .is_some_and(|names| names.contains_key("groups"))
            .then(|| tenant_id.clone())
    }

    /// The object ids of every group `oid` belongs to, directly or through nesting, read with the
    /// application's own credentials (Microsoft Graph `transitiveMemberOf`, at most 50 pages).
    pub(crate) async fn graph_groups(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        tenant_id: &str,
        client_secret: &SecretValue,
        oid: &str,
    ) -> Result<Vec<String>, IdpError> {
        if oid.is_empty() || !oid.chars().all(|c| c.is_ascii_hexdigit() || c == '-') {
            return Err(rejected("oid"));
        }
        let unavailable = |_: url::ParseError| IdpError::Unavailable;
        let token_url = Url::parse(&self.settings.graph_login_base)
            .and_then(|base| base.join(&format!("{tenant_id}/oauth2/v2.0/token")))
            .map_err(unavailable)?;
        let graph = Url::parse(&self.settings.graph_base).map_err(unavailable)?;
        let mut url = graph
            .join(&format!(
                "v1.0/users/{oid}/transitiveMemberOf/microsoft.graph.group"
            ))
            .map_err(unavailable)?;
        url.query_pairs_mut()
            .append_pair("$select", "id,displayName");
        let reply = self
            .bridge
            .post_form(
                p,
                &token_url,
                &[
                    ("grant_type", "client_credentials"),
                    ("client_id", cfg.client_id.as_str()),
                    ("client_secret", client_secret.expose()),
                    ("scope", "https://graph.microsoft.com/.default"),
                ],
                None,
            )
            .await
            .map_err(|e| e.into_idp(IdpError::Token))?;
        let token: GraphToken = serde_json::from_slice(&reply).map_err(|_| IdpError::Token)?;
        let bearer = SecretValue::new(token.access_token);
        let mut groups = Vec::new();
        let mut next = Some(url);
        for _ in 0..MAX_GRAPH_PAGES {
            let Some(page_url) = next.take() else {
                break;
            };
            let body = self
                .bridge
                .get(p, &page_url, Some(&bearer))
                .await
                .map_err(|e| e.into_idp(IdpError::Unavailable))?;
            let page: GraphPage =
                serde_json::from_slice(&body).map_err(|_| IdpError::Unavailable)?;
            groups.extend(page.value.into_iter().map(|g| g.id));
            if groups.len() > MAX_GROUPS {
                return Err(rejected("groups"));
            }
            next = match page.next_link {
                None => None,
                Some(link) => Some(same_origin(&graph, &link)?),
            };
        }
        if next.is_some() {
            return Err(IdpError::Unavailable);
        }
        Ok(groups)
    }
}

/// `link` parsed, provided it points at the same origin as `base`: a paging link is never a way
/// to send the bearer token elsewhere.
fn same_origin(base: &Url, link: &str) -> Result<Url, IdpError> {
    let url = Url::parse(link).map_err(|_| IdpError::Unavailable)?;
    if url.origin() == base.origin() {
        Ok(url)
    } else {
        Err(IdpError::PolicyViolation)
    }
}

fn validate_discovery(
    p: &ProviderRow,
    cfg: &OidcConfig,
    document: &DiscoveryDocument,
) -> Result<Discovered, IdpError> {
    let refuse = |why: &str| {
        tracing::warn!(provider = %p.id, why, "discovery document refused");
        IdpError::Discovery
    };
    if !issuer_matches(&cfg.issuer, &document.issuer) {
        return Err(refuse("issuer_mismatch"));
    }
    let endpoint = |raw: &str| {
        Url::parse(raw)
            .ok()
            .filter(|u| u.scheme() == cfg.issuer.scheme())
            .ok_or_else(|| refuse("endpoint"))
    };
    if document
        .code_challenge_methods_supported
        .as_ref()
        .is_some_and(|methods| !methods.iter().any(|m| m == "S256"))
    {
        return Err(refuse("no_s256"));
    }
    let methods = document.token_endpoint_auth_methods_supported.as_ref();
    let supports = |name: &str| methods.is_none_or(|m| m.iter().any(|x| x == name));
    Ok(Discovered {
        authorization_endpoint: endpoint(&document.authorization_endpoint)?,
        token_endpoint: endpoint(&document.token_endpoint)?,
        jwks_uri: endpoint(&document.jwks_uri)?,
        basic_auth: supports("client_secret_basic") || !supports("client_secret_post"),
    })
}

impl OidcClient for OpenIdClient {
    async fn begin(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        redirect_uri: &Url,
    ) -> Result<OidcBegin, IdpError> {
        let found = self.discover(p, cfg).await?;
        let state = random_token()?;
        let nonce = random_token()?;
        let verifier = random_token()?;
        let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.expose().as_bytes()));
        let mut authorize_url = found.authorization_endpoint.clone();
        authorize_url
            .query_pairs_mut()
            .append_pair("response_type", "code")
            .append_pair("client_id", &cfg.client_id)
            .append_pair("redirect_uri", redirect_uri.as_str())
            .append_pair("scope", &cfg.scopes.join(" "))
            .append_pair("state", state.expose())
            .append_pair("nonce", nonce.expose())
            .append_pair("code_challenge", &challenge)
            .append_pair("code_challenge_method", "S256");
        Ok(OidcBegin {
            authorize_url,
            state: state.expose().to_owned(),
            nonce,
            pkce_verifier: verifier,
        })
    }

    async fn complete(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        client_secret: Option<&SecretValue>,
        exchange: OidcExchange<'_>,
    ) -> Result<OidcCompleted, IdpError> {
        let found = self.discover(p, cfg).await?;
        let mut fields = vec![
            ("grant_type", "authorization_code"),
            ("code", exchange.code.expose()),
            ("redirect_uri", exchange.redirect_uri.as_str()),
            ("code_verifier", exchange.pkce_verifier.expose()),
        ];
        let basic = match client_secret {
            Some(secret) if found.basic_auth => Some((cfg.client_id.as_str(), secret)),
            Some(secret) => {
                fields.push(("client_id", cfg.client_id.as_str()));
                fields.push(("client_secret", secret.expose()));
                None
            }
            None => {
                fields.push(("client_id", cfg.client_id.as_str()));
                None
            }
        };
        let reply = self
            .bridge
            .post_form(p, &found.token_endpoint, &fields, basic)
            .await
            .map_err(|e| e.into_idp(IdpError::Token))?;
        let response =
            serde_json::from_slice::<TokenResponse>(&reply).map_err(|_| IdpError::Token)?;
        let token = response.id_token.ok_or(IdpError::Token)?;
        let claims = self
            .id_token_claims(p, cfg, &found, &token, exchange.nonce)
            .await?;
        let mut assertion = self.assertion(p, cfg, &claims)?;
        if let Some(tenant_id) = OpenIdClient::groups_overage(cfg, &claims) {
            let secret = client_secret.ok_or(IdpError::Unavailable)?;
            let oid = string_claim(&claims, "oid").ok_or_else(|| rejected("oid"))?;
            let more = self.graph_groups(p, cfg, &tenant_id, secret, oid).await?;
            assertion.groups.extend(more);
        }
        let expires_at = claims
            .get("exp")
            .and_then(Value::as_i64)
            .and_then(|seconds| Timestamp::from_second(seconds).ok())
            .ok_or_else(|| rejected("exp"))?;
        Ok(OidcCompleted {
            assertion,
            tokens: IdpTokens {
                id_token: SecretValue::new(token),
                refresh_token: response.refresh_token.map(SecretValue::new),
                expires_at,
            },
        })
    }
}

impl OidcProbe for OpenIdClient {
    async fn probe_discovery(&self, p: &ProviderRow, cfg: &OidcConfig) -> Result<(), IdpError> {
        self.discover_fresh(p, cfg).await.map(drop)
    }

    async fn refresh_jwks(&self, p: &ProviderRow, cfg: &OidcConfig) -> Result<(), IdpError> {
        let found = self.discover(p, cfg).await?;
        self.jwks
            .refresh(p, &found.jwks_uri, Timestamp::now())
            .await
            .map_err(|error| match error {
                KeysError::Policy => IdpError::PolicyViolation,
                KeysError::UnknownKid | KeysError::Unavailable => IdpError::Jwks,
            })
    }
}

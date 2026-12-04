//! The signed webhook client against a real local peer (plan Task 24, design §8.21.8): request
//! and reply signatures, the binding of a reply to its request, the reply fields that are
//! refused, timeouts and the outbound URL policy.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::time::{Duration, Instant};

use ipnet::IpNet;
use litellm_domain::authz::Role;
use litellm_domain::identity::login::VerifiedAssertion;
use litellm_domain::identity::mapping::RoleSync;
use litellm_domain::identity::provider::{
    AuthWebhookConfig, ProviderKind, SsoWebhookConfig, WebhookMode,
};
use litellm_domain::identity::webhook::{AuthWebhookRequest, WebhookDecision, WebhookPrincipal};
use litellm_domain::ids::{ApiKeyId, IdentityProviderId};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_identity::HttpWebhookClient;
use litellm_ports::identity::{
    AuthWebhookClient, ClientCertificate, IdpError, ProviderMode, ProviderRow, SsoWebhookClient,
    WebhookCredentials,
};
use litellm_test_suite::webhook_peer::{Reply, WebhookPeer};
use litellm_util::secret::SecretValue;
use serde_json::json;
use ulid::Ulid;

pub(crate) const SECRET: &str = "webhook-signing-secret-for-tests";

/// A fixed signing secret, standing in for the credential service.
#[derive(Clone)]
pub(crate) struct StaticSecrets(pub(crate) &'static str);

impl WebhookCredentials for StaticSecrets {
    async fn hmac_key(&self, _p: &ProviderRow) -> Result<SecretValue, IdpError> {
        Ok(SecretValue::new(self.0))
    }

    async fn client_certificate(
        &self,
        _p: &ProviderRow,
    ) -> Result<Option<ClientCertificate>, IdpError> {
        Ok(None)
    }
}

pub(crate) fn loopback_policy() -> UrlPolicy {
    let loopback: IpNet = "127.0.0.0/8".parse().unwrap();
    UrlPolicy::with_allowed(vec![loopback])
}

pub(crate) fn provider_row(kind: ProviderKind) -> ProviderRow {
    ProviderRow {
        id: IdentityProviderId::new(Ulid::new()),
        owner_org: None,
        name: "webhook".to_owned(),
        kind,
        enabled: true,
        mode: ProviderMode::Active,
        config: json!({}),
        credential_id: None,
        aux_credential_id: None,
        max_role: Role::Member,
        role_sync: RoleSync::Sync,
        jit_enabled: false,
        created_by_role: None,
        version: 1,
        jwks_refreshed_at: None,
    }
}

pub(crate) fn auth_config(peer: &WebhookPeer, timeout_ms: u32) -> AuthWebhookConfig {
    AuthWebhookConfig {
        url: peer.url(),
        header_allowlist: Vec::new(),
        forward_credential: false,
        timeout_ms,
        mode: WebhookMode::Exclusive,
    }
}

fn client(policy: UrlPolicy, secret: &'static str) -> HttpWebhookClient<StaticSecrets> {
    HttpWebhookClient::with_policy(
        &HttpClients::new(HttpConfig::default()).unwrap(),
        policy,
        StaticSecrets(secret),
    )
}

fn request() -> AuthWebhookRequest {
    AuthWebhookRequest {
        method: "POST".to_owned(),
        path: "/v1/chat/completions".to_owned(),
        client_ip: IpAddr::from([203, 0, 113, 9]),
        headers: BTreeMap::new(),
        credential_sha256: "ab".repeat(32),
    }
}

fn allow_key(key: ApiKeyId) -> String {
    json!({"decision": "allow", "principal": {"key_id": key.to_string()}, "ttl_seconds": 30})
        .to_string()
}

async fn decide(
    peer: &WebhookPeer,
    c: &HttpWebhookClient<StaticSecrets>,
    timeout_ms: u32,
) -> Result<litellm_domain::identity::webhook::AuthWebhookResponse, IdpError> {
    let row = provider_row(ProviderKind::CustomAuthWebhook);
    let key = AuthWebhookClient::hmac_key(c, &row).await?;
    c.decide(&row, &auth_config(peer, timeout_ms), &key, &request(), None)
        .await
}

#[tokio::test]
async fn request_and_response_are_signed() {
    let key = ApiKeyId::new(Ulid::new());
    let body = allow_key(key);
    let peer = WebhookPeer::start(SECRET, {
        let body = body.clone();
        move |_| Reply::Signed(body.clone())
    })
    .await
    .unwrap();

    let ok = decide(&peer, &client(loopback_policy(), SECRET), 2000)
        .await
        .unwrap();
    assert_eq!(ok.decision, WebhookDecision::Allow);
    assert_eq!(ok.principal, Some(WebhookPrincipal::Key(key)));
    assert_eq!(ok.ttl_seconds, 30);
    let calls = peer.calls();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].signature_valid);
    assert_eq!(calls[0].request_id.len(), 32);
    assert_eq!(calls[0].json["credential_sha256"], "ab".repeat(32));
    assert!(!calls[0].headers.contains_key("authorization"));

    for tampered in [
        Reply::Tampered(body.clone()),
        Reply::ForOtherRequest(body.clone()),
        Reply::Unsigned(body.clone()),
    ] {
        let peer = WebhookPeer::start(SECRET, {
            let tampered = tampered.clone();
            move |_| tampered.clone()
        })
        .await
        .unwrap();
        assert_eq!(
            decide(&peer, &client(loopback_policy(), SECRET), 2000).await,
            Err(IdpError::Token),
            "{tampered:?}"
        );
    }
}

#[tokio::test]
async fn reply_with_privilege_fields_or_wrong_shape_is_refused() {
    let key = ApiKeyId::new(Ulid::new());
    for body in [
        json!({"decision": "allow", "principal": {"key_id": key.to_string()}, "ttl_seconds": 30, "role": "platform_admin"}),
        json!({"decision": "allow", "principal": {"key_id": key.to_string(), "scopes": ["admin:*"]}, "ttl_seconds": 30}),
        json!({"decision": "allow", "ttl_seconds": 30}),
    ] {
        let body = body.to_string();
        let peer = WebhookPeer::start(SECRET, move |_| Reply::Signed(body.clone()))
            .await
            .unwrap();
        assert_eq!(
            decide(&peer, &client(loopback_policy(), SECRET), 2000).await,
            Err(IdpError::Token)
        );
    }
}

#[tokio::test]
async fn failures_are_unavailable() {
    let slow = WebhookPeer::start(SECRET, |_| {
        Reply::After(
            Duration::from_secs(3),
            Box::new(Reply::Signed("{}".to_owned())),
        )
    })
    .await
    .unwrap();
    let started = Instant::now();
    assert_eq!(
        decide(&slow, &client(loopback_policy(), SECRET), 300).await,
        Err(IdpError::Unavailable)
    );
    assert!(started.elapsed() < Duration::from_secs(2));

    let broken = WebhookPeer::start(SECRET, |_| Reply::Status(500))
        .await
        .unwrap();
    assert_eq!(
        decide(&broken, &client(loopback_policy(), SECRET), 2000).await,
        Err(IdpError::Unavailable)
    );

    let wrong_key = WebhookPeer::start(SECRET, |_| Reply::Signed("{}".to_owned()))
        .await
        .unwrap();
    assert_eq!(
        decide(
            &wrong_key,
            &client(loopback_policy(), "another-secret-entirely"),
            2000
        )
        .await,
        Err(IdpError::Unavailable),
        "the peer refuses a request signed with another secret"
    );
}

#[tokio::test]
async fn internal_addresses_are_not_reached_under_the_public_policy() {
    let peer = WebhookPeer::start(SECRET, |_| Reply::Signed("{}".to_owned()))
        .await
        .unwrap();
    assert_eq!(
        decide(&peer, &client(UrlPolicy::public_only(), SECRET), 2000).await,
        Err(IdpError::Unavailable)
    );
    assert!(peer.calls().is_empty(), "nothing was sent");
}

#[tokio::test]
async fn forwarded_credential_is_the_authorization_header_only() {
    let key = ApiKeyId::new(Ulid::new());
    let body = allow_key(key);
    let peer = WebhookPeer::start(SECRET, move |_| Reply::Signed(body.clone()))
        .await
        .unwrap();
    let row = provider_row(ProviderKind::CustomAuthWebhook);
    let token = SecretValue::new("customer-token-value");
    client(loopback_policy(), SECRET)
        .decide(
            &row,
            &auth_config(&peer, 2000),
            &SecretValue::new(SECRET),
            &request(),
            Some(&token),
        )
        .await
        .unwrap();
    let call = &peer.calls()[0];
    assert_eq!(
        call.headers.get("authorization").map(String::as_str),
        Some("Bearer customer-token-value")
    );
    assert!(
        !String::from_utf8_lossy(&call.body).contains("customer-token-value"),
        "the body never carries the credential"
    );
}

#[tokio::test]
async fn sso_webhook_sends_the_assertion_without_claims_and_reads_two_fields() {
    let peer = WebhookPeer::start(SECRET, |_| {
        Reply::Signed(json!({"display_name": "Nora N", "groups": ["admins"]}).to_string())
    })
    .await
    .unwrap();
    let row = provider_row(ProviderKind::CustomSsoWebhook);
    let assertion = VerifiedAssertion {
        provider: IdentityProviderId::new(Ulid::new()),
        subject: "sub-1".to_owned(),
        email: Some("nora@example.test".to_owned()),
        email_verified: Some(true),
        tenant: None,
        display_name: None,
        groups: vec!["staff".to_owned()],
        claims: BTreeMap::from([("access_token".to_owned(), vec!["tok-123".to_owned()])]),
    };
    let cfg = SsoWebhookConfig {
        url: peer.url(),
        timeout_ms: 2000,
    };
    let answer = client(loopback_policy(), SECRET)
        .enrich(&row, &cfg, &SecretValue::new(SECRET), &assertion)
        .await
        .unwrap();
    assert_eq!(answer.display_name.as_deref(), Some("Nora N"));
    assert_eq!(answer.groups, vec!["admins".to_owned()]);
    let call = &peer.calls()[0];
    assert!(call.signature_valid);
    assert_eq!(call.json["subject"], "sub-1");
    assert_eq!(call.json["groups"], json!(["staff"]));
    assert!(!String::from_utf8_lossy(&call.body).contains("tok-123"));

    let escalating = WebhookPeer::start(SECRET, |_| {
        Reply::Signed(json!({"groups": ["admins"], "role": "platform_admin"}).to_string())
    })
    .await
    .unwrap();
    let cfg = SsoWebhookConfig {
        url: escalating.url(),
        timeout_ms: 2000,
    };
    assert_eq!(
        client(loopback_policy(), SECRET)
            .enrich(&row, &cfg, &SecretValue::new(SECRET), &assertion)
            .await,
        Err(IdpError::Token)
    );
}

/// A client that sends every call to `to`, whatever URL the provider config names: a stored
/// config must be `https`, which a loopback peer is not.
#[derive(Clone)]
pub(crate) struct Redirected<C> {
    inner: HttpWebhookClient<C>,
    to: url::Url,
}

impl<C: WebhookCredentials> Redirected<C> {
    pub(crate) fn new(inner: HttpWebhookClient<C>, to: url::Url) -> Redirected<C> {
        Redirected { inner, to }
    }
}

impl<C: WebhookCredentials> AuthWebhookClient for Redirected<C> {
    async fn hmac_key(&self, p: &ProviderRow) -> Result<SecretValue, IdpError> {
        AuthWebhookClient::hmac_key(&self.inner, p).await
    }

    async fn decide(
        &self,
        p: &ProviderRow,
        cfg: &AuthWebhookConfig,
        hmac: &SecretValue,
        req: &AuthWebhookRequest,
        raw_credential: Option<&SecretValue>,
    ) -> Result<litellm_domain::identity::webhook::AuthWebhookResponse, IdpError> {
        let cfg = AuthWebhookConfig {
            url: self.to.clone(),
            ..cfg.clone()
        };
        self.inner.decide(p, &cfg, hmac, req, raw_credential).await
    }
}

impl<C: WebhookCredentials> SsoWebhookClient for Redirected<C> {
    async fn hmac_key(&self, p: &ProviderRow) -> Result<SecretValue, IdpError> {
        SsoWebhookClient::hmac_key(&self.inner, p).await
    }

    async fn enrich(
        &self,
        p: &ProviderRow,
        cfg: &SsoWebhookConfig,
        hmac: &SecretValue,
        assertion: &VerifiedAssertion,
    ) -> Result<litellm_domain::identity::webhook::SsoWebhookResponse, IdpError> {
        let cfg = SsoWebhookConfig {
            url: self.to.clone(),
            ..cfg.clone()
        };
        self.inner.enrich(p, &cfg, hmac, assertion).await
    }
}

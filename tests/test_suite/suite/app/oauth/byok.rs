use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use litellm_app::OsSecretRng;
use litellm_app::oauth::OAuthErrorKind;
use litellm_app::oauth::authorize::TeamChoice;
use litellm_app::oauth::byok::{ByokRequest, ByokServers, ByokService, ByokTarget};
use litellm_domain::ids::{McpServerId, UserId};
use litellm_domain::oauth::client::RegistrationRequest;
use litellm_domain::oauth::pkce::challenge_s256;
use litellm_ports::sessions::FlowKind;
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;

use super::support::{MemFlows, MemGrants, REDIRECT, Registration, Rig, Teams, rig, shared_keys};

const VERIFIER: &str = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
const API_KEY: &str = "sk-upstream-very-secret-0123456789";

/// The servers that take a user key: who may give one, and the keys stored.
#[derive(Clone, Default)]
struct MemByok {
    allowed: Arc<Mutex<BTreeSet<(UserId, McpServerId)>>>,
    stored: Arc<Mutex<Vec<(UserId, McpServerId, String)>>>,
}

impl ByokServers for MemByok {
    async fn target(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> Result<Option<ByokTarget>, litellm_app::oauth::OAuthError> {
        Ok(self
            .allowed
            .lock()
            .unwrap()
            .contains(&(user, server))
            .then(|| ByokTarget {
                name: "vault".to_owned(),
            }))
    }

    async fn store_key(
        &self,
        user: UserId,
        server: McpServerId,
        key: SecretValue,
    ) -> Result<(), litellm_app::oauth::OAuthError> {
        self.stored
            .lock()
            .unwrap()
            .push((user, server, key.expose().to_owned()));
        Ok(())
    }
}

type Service = ByokService<Registration, MemFlows, MemGrants, Teams, MemByok>;

fn service(rig: &Rig, servers: &MemByok) -> Service {
    ByokService::new(
        Arc::clone(&rig.registration),
        rig.flows.clone(),
        Arc::clone(&rig.grants),
        Teams(vec![TeamChoice {
            id: rig.team,
            name: "core".to_owned(),
        }]),
        servers.clone(),
        shared_keys(),
        Arc::new(OsSecretRng),
        Arc::new(rig.clock.clone()),
        Arc::clone(&rig.cfg),
    )
}

async fn client(rig: &Rig, redirect: &str) -> String {
    rig.registration
        .register(RegistrationRequest {
            redirect_uris: vec![redirect.to_owned()],
            client_name: Some("Test Client".to_owned()),
            software_id: None,
        })
        .await
        .unwrap()
        .client_id
        .to_string()
}

fn request(client: &str, server: McpServerId, redirect: &str) -> ByokRequest {
    ByokRequest {
        server,
        client_id: client.to_owned(),
        redirect_uri: redirect.to_owned(),
        code_challenge: challenge_s256(VERIFIER),
        code_challenge_method: "S256".to_owned(),
        state: Some("client-state".to_owned()),
    }
}

fn code_of(redirect: &str) -> SecretValue {
    let url = Url::parse(redirect).unwrap();
    let code = url
        .query_pairs()
        .find(|(k, _)| k == "code")
        .unwrap()
        .1
        .into_owned();
    SecretValue::new(code)
}

async fn exchange(
    service: &Service,
    client: &str,
    code: &SecretValue,
    verifier: &str,
) -> Result<litellm_app::oauth::grants::IssuedTokens, litellm_app::oauth::OAuthError> {
    let verifier = SecretValue::new(verifier);
    service
        .token(client, code, Some(REDIRECT), Some(&verifier))
        .await
}

#[tokio::test]
async fn byok_code_is_cross_instance_and_single_use() {
    let rig = rig();
    let servers = MemByok::default();
    let (user, server) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    servers.allowed.lock().unwrap().insert((user, server));
    let client = client(&rig, REDIRECT).await;
    // The page is served by one instance, the token endpoint by another, over the same flow store.
    let (page, token_endpoint) = (service(&rig, &servers), service(&rig, &servers));
    let to = page
        .submit(
            user,
            &request(&client, server, REDIRECT),
            SecretValue::new(API_KEY),
        )
        .await
        .unwrap();
    assert!(to.starts_with(REDIRECT) && to.contains("state=client-state"));
    let issuer: Option<String> = Url::parse(&to)
        .unwrap()
        .query_pairs()
        .find(|(k, _)| k == "iss")
        .map(|(_, v)| v.into_owned());
    assert_eq!(issuer, Some(rig.cfg.issuer()));
    assert!(!to.contains(API_KEY));
    let code = code_of(&to);
    // The sealed record is the only place the key lives, and it is not readable.
    assert_eq!(rig.flows.holds(FlowKind::ByokCode), 1);
    assert!(
        rig.flows
            .dump()
            .iter()
            .all(|row| !String::from_utf8_lossy(row).contains(API_KEY))
    );

    exchange(&token_endpoint, &client, &code, VERIFIER)
        .await
        .unwrap();
    assert_eq!(
        servers.stored.lock().unwrap().as_slice(),
        &[(user, server, API_KEY.to_owned())]
    );
    let replay = exchange(&token_endpoint, &client, &code, VERIFIER)
        .await
        .unwrap_err();
    assert_eq!(replay.kind, OAuthErrorKind::InvalidGrant);
    assert_eq!(servers.stored.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn byok_flow_allows_only_loopback_redirect_and_s256() {
    let rig = rig();
    let servers = MemByok::default();
    let (user, server) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    servers.allowed.lock().unwrap().insert((user, server));
    let service = service(&rig, &servers);
    let https = "https://app.trusted.example.test/callback";
    let remote_client = client(&rig, https).await;
    let refused = service
        .check(user, &request(&remote_client, server, https))
        .await
        .unwrap_err();
    assert_eq!(refused.kind, OAuthErrorKind::InvalidRedirectUri);

    let local_client = client(&rig, REDIRECT).await;
    let mut plain = request(&local_client, server, REDIRECT);
    plain.code_challenge_method = "plain".to_owned();
    assert_eq!(
        service.check(user, &plain).await.unwrap_err().kind,
        OAuthErrorKind::InvalidRequest
    );
    let near_miss = request(&local_client, server, "http://127.0.0.1:7778/callback");
    assert_eq!(
        service.check(user, &near_miss).await.unwrap_err().kind,
        OAuthErrorKind::InvalidRedirectUri
    );
    // A server the user may not give a key for is refused the same way as a missing one.
    let other = McpServerId::new(Ulid::new());
    assert_eq!(
        service
            .check(user, &request(&local_client, other, REDIRECT))
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::AccessDenied
    );
    assert_eq!(
        service
            .check(user, &request(&local_client, server, REDIRECT))
            .await
            .unwrap()
            .name,
        "vault"
    );
}

#[tokio::test]
async fn byok_token_scope_is_per_server_and_a_wrong_verifier_burns_the_code() {
    let rig = rig();
    let servers = MemByok::default();
    let (user, server) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    servers.allowed.lock().unwrap().insert((user, server));
    let client = client(&rig, REDIRECT).await;
    let service = service(&rig, &servers);
    let submit = || async {
        service
            .submit(
                user,
                &request(&client, server, REDIRECT),
                SecretValue::new(API_KEY),
            )
            .await
            .unwrap()
    };
    let code = code_of(&submit().await);
    let issued = exchange(&service, &client, &code, VERIFIER).await.unwrap();
    let found = rig
        .grants
        .introspect(&issued.access_token, Some(user), false)
        .await
        .unwrap();
    assert_eq!(found.scope, Some(format!("mcp:byok:{server}")));
    let grant = rig.grants.load(issued.grant).await.unwrap().unwrap();
    assert_eq!(
        grant.audience.as_str(),
        format!("{}/vault/mcp", rig.cfg.issuer())
    );

    // A wrong verifier burns the code: the right one no longer redeems it, and no key is stored.
    let burned = code_of(&submit().await);
    let stored_before = servers.stored.lock().unwrap().len();
    assert_eq!(
        exchange(&service, &client, &burned, "x".repeat(43).as_str())
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
    assert_eq!(
        exchange(&service, &client, &burned, VERIFIER)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
    assert_eq!(servers.stored.lock().unwrap().len(), stored_before);

    // Another client cannot redeem the code either.
    let thief = self::client(&rig, REDIRECT).await;
    let code = code_of(&submit().await);
    assert_eq!(
        exchange(&service, &thief, &code, VERIFIER)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
}

#[tokio::test]
async fn byok_code_expires_after_five_minutes() {
    let rig = rig();
    let servers = MemByok::default();
    let (user, server) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    servers.allowed.lock().unwrap().insert((user, server));
    let client = client(&rig, REDIRECT).await;
    let service = service(&rig, &servers);
    let to = service
        .submit(
            user,
            &request(&client, server, REDIRECT),
            SecretValue::new(API_KEY),
        )
        .await
        .unwrap();
    rig.clock.advance(std::time::Duration::from_secs(301));
    assert_eq!(
        exchange(&service, &client, &code_of(&to), VERIFIER)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
    assert!(servers.stored.lock().unwrap().is_empty());
}

#[tokio::test]
async fn byok_key_and_code_never_in_logs_spans_or_debug() {
    let logs = litellm_test_suite::spans::LogCapture::install();
    let rig = rig();
    let servers = MemByok::default();
    let (user, server) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    servers.allowed.lock().unwrap().insert((user, server));
    let client = client(&rig, REDIRECT).await;
    let service = service(&rig, &servers);

    // A code redeemed with the wrong verifier is burned, with the key inside it.
    let burned_to = service
        .submit(
            user,
            &request(&client, server, REDIRECT),
            SecretValue::new(API_KEY),
        )
        .await
        .unwrap();
    let burned = code_of(&burned_to);
    let wrong_verifier = exchange(&service, &client, &burned, &"x".repeat(43))
        .await
        .unwrap_err();

    let to = service
        .submit(
            user,
            &request(&client, server, REDIRECT),
            SecretValue::new(API_KEY),
        )
        .await
        .unwrap();
    let code = code_of(&to);
    let issued = exchange(&service, &client, &code, VERIFIER).await.unwrap();
    let replayed = exchange(&service, &client, &code, VERIFIER)
        .await
        .unwrap_err();
    let stranger = service
        .submit(
            UserId::new(Ulid::new()),
            &request(&client, server, REDIRECT),
            SecretValue::new(API_KEY),
        )
        .await
        .unwrap_err();

    let text = logs.text();
    assert!(
        text.contains("oauth_byok_code_issued"),
        "the capture sees the flow's own log lines"
    );
    let rendered = [
        text,
        format!("{issued:?}"),
        format!("{wrong_verifier:?} {wrong_verifier}"),
        format!("{replayed:?} {replayed}"),
        format!("{stranger:?} {stranger}"),
    ]
    .join("\n");
    for secret in [
        API_KEY,
        burned.expose(),
        code.expose(),
        VERIFIER,
        issued.access_token.expose(),
        issued.refresh_token.expose(),
    ] {
        assert!(!rendered.contains(secret), "`{secret}` leaked");
    }
}

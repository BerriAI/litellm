use std::time::Duration;

use litellm_app::oauth::OAuthErrorKind;
use litellm_app::oauth::authorize::{
    AuthorizeFailure, AuthorizeRequest, AuthorizeStep, UpstreamResult,
};
use litellm_app::oauth::device::DeviceService;
use litellm_app::oauth::grants::IssuedTokens;
use litellm_app::oauth::token::{CodeExchange, TokenService};
use litellm_domain::ids::UserId;
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::client::RegistrationRequest;
use litellm_domain::oauth::pkce::challenge_s256;
use litellm_ports::sessions::FlowKind;
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;

use litellm_app::oauth::authorize::AuthorizeService;

use super::support::{REDIRECT, Resources, Rig, Teams, rig, scopes_of, shared_keys};

const VERIFIER: &str = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";

async fn register(rig: &Rig) -> String {
    rig.registration
        .register(RegistrationRequest {
            redirect_uris: vec![REDIRECT.to_owned()],
            client_name: Some("Test Client".to_owned()),
            software_id: None,
        })
        .await
        .unwrap()
        .client_id
        .to_string()
}

fn request(client: &str) -> AuthorizeRequest {
    AuthorizeRequest {
        response_type: Some("code".to_owned()),
        client_id: Some(client.to_owned()),
        redirect_uri: Some(REDIRECT.to_owned()),
        state: Some("client-state".to_owned()),
        code_challenge: Some(challenge_s256(VERIFIER)),
        code_challenge_method: Some("S256".to_owned()),
        scope: Some("mcp".to_owned()),
        resource: None,
        route: RouteScope::Aggregate,
        team: None,
    }
}

fn token_service(
    rig: &Rig,
) -> TokenService<super::support::Registration, super::support::MemFlows, super::support::MemGrants>
{
    TokenService::new(
        std::sync::Arc::clone(&rig.registration),
        rig.flows.clone(),
        std::sync::Arc::clone(&rig.grants),
        shared_keys(),
        std::sync::Arc::new(rig.clock.clone()),
    )
}

/// Runs authorize and complete for `user`, returning the code and the redirect it came in.
async fn code_for(rig: &Rig, client: &str, user: UserId) -> (SecretValue, Url) {
    let AuthorizeStep::Flow { handle } = rig
        .authorize
        .start(request(client), Some(user))
        .await
        .unwrap()
    else {
        panic!("a logged in user gets a flow");
    };
    let to = rig.authorize.complete(&handle, user, None).await.unwrap();
    let url = Url::parse(&to).unwrap();
    let code = url
        .query_pairs()
        .find(|(k, _)| k == "code")
        .unwrap()
        .1
        .into_owned();
    (SecretValue::new(code), url)
}

async fn exchange(
    tokens: &TokenService<
        super::support::Registration,
        super::support::MemFlows,
        super::support::MemGrants,
    >,
    client: &str,
    code: &SecretValue,
    redirect: Option<&str>,
    verifier: &str,
) -> Result<IssuedTokens, litellm_app::oauth::OAuthError> {
    let verifier = SecretValue::new(verifier);
    tokens
        .authorization_code(CodeExchange {
            client_id: client,
            code,
            redirect_uri: redirect,
            code_verifier: Some(&verifier),
        })
        .await
}

#[tokio::test]
async fn registration_enforces_public_client_four_uris_and_exact_shape() {
    let rig = rig();
    let bad = |uris: Vec<&str>| RegistrationRequest {
        redirect_uris: uris.into_iter().map(str::to_owned).collect(),
        client_name: None,
        software_id: None,
    };
    for uris in [
        vec![],
        vec![
            "http://127.0.0.1:1/a",
            "http://127.0.0.1:2/a",
            "http://127.0.0.1:3/a",
            "http://127.0.0.1:4/a",
            "http://127.0.0.1:5/a",
        ],
        vec!["https://evil.example.test/cb"],
        vec!["http://127.0.0.1:1/a#frag"],
        vec!["http://user@127.0.0.1:1/a"],
    ] {
        let error = rig
            .registration
            .register(bad(uris.clone()))
            .await
            .unwrap_err();
        assert_eq!(error.kind, OAuthErrorKind::InvalidRedirectUri, "{uris:?}");
    }
    assert!(
        rig.registration
            .register(bad(vec!["https://app.trusted.example.test/cb"]))
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn authorize_without_s256_pkce_is_rejected() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    for (challenge, method) in [
        (None, None),
        (Some(challenge_s256(VERIFIER)), Some("plain".to_owned())),
        (Some(challenge_s256(VERIFIER)), None),
    ] {
        let mut req = request(&client);
        req.code_challenge = challenge;
        req.code_challenge_method = method;
        let Err(AuthorizeFailure::Redirect(to)) = rig.authorize.start(req, Some(user)).await else {
            panic!("a missing or weak challenge goes back to the registered redirect");
        };
        assert!(
            to.starts_with(REDIRECT) && to.contains("error=invalid_request"),
            "{to}"
        );
    }
}

#[tokio::test]
async fn unregistered_or_near_miss_redirect_uri_is_rejected_without_redirecting() {
    let rig = rig();
    let client = register(&rig).await;
    for uri in [
        "http://127.0.0.1:7777/callback/",
        "http://127.0.0.1:7778/callback",
        "http://localhost:7777/callback",
        "https://evil.example.test/",
    ] {
        let mut req = request(&client);
        req.redirect_uri = Some(uri.to_owned());
        let result = rig
            .authorize
            .start(req, Some(UserId::new(Ulid::new())))
            .await;
        assert!(matches!(result, Err(AuthorizeFailure::Page(_))), "{uri}");
    }
    let mut unknown = request(&client);
    unknown.client_id = Some(Ulid::new().to_string());
    assert!(matches!(
        rig.authorize.start(unknown, None).await,
        Err(AuthorizeFailure::Page(_))
    ));
}

#[tokio::test]
async fn unauthenticated_user_is_sent_to_login() {
    let rig = rig();
    let client = register(&rig).await;
    assert!(matches!(
        rig.authorize.start(request(&client), None).await,
        Ok(AuthorizeStep::NeedsLogin)
    ));
    assert_eq!(rig.flows.holds(FlowKind::OAuthFlow), 0);
}

#[tokio::test]
async fn anonymous_authorize_gets_the_login_redirect_for_a_used_and_an_unused_name_alike() {
    let rig = rig();
    let client = register(&rig).await;
    for resource in [
        "https://gw.example.test/files/mcp",
        "https://gw.example.test/unknown/mcp",
    ] {
        let mut req = request(&client);
        req.resource = Some(resource.to_owned());
        assert!(
            matches!(
                rig.authorize.start(req, None).await,
                Ok(AuthorizeStep::NeedsLogin)
            ),
            "{resource}"
        );
    }
    assert_eq!(rig.flows.holds(FlowKind::OAuthFlow), 0);
}

#[tokio::test]
async fn resource_parameter_is_validated_per_rfc8707() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    for resource in [
        "https://other.example.test/mcp",
        "http://gw.example.test/mcp",
        "https://gw.example.test/mcp#frag",
        "https://gw.example.test/mcp?x=1",
        "https://gw.example.test/unknown/mcp",
        "not a url",
    ] {
        let mut req = request(&client);
        req.resource = Some(resource.to_owned());
        let Err(AuthorizeFailure::Redirect(to)) = rig.authorize.start(req, Some(user)).await else {
            panic!("{resource} must be refused");
        };
        assert!(to.contains("error=invalid_target"), "{resource}: {to}");
    }
    let mut ok = request(&client);
    ok.resource = Some("https://gw.example.test/files/mcp".to_owned());
    assert!(rig.authorize.start(ok, Some(user)).await.is_ok());
}

#[tokio::test]
async fn auth_code_exchange_issues_tokens_bound_to_resource_and_stores_only_hashes() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let (code, url) = code_for(&rig, &client, user).await;
    assert_eq!(
        url.query_pairs().find(|(k, _)| k == "state").unwrap().1,
        "client-state"
    );
    assert_eq!(
        url.query_pairs().find(|(k, _)| k == "iss").unwrap().1,
        rig.cfg.issuer()
    );
    let tokens = token_service(&rig);
    let issued = exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
        .await
        .unwrap();
    assert_eq!(issued.scope, "mcp");
    assert_eq!(issued.expires_in, Duration::from_secs(3_600));
    let refresh = issued.refresh_token.expose().to_owned();
    // Only hashes are stored, and no sealed flow record holds the refresh token.
    assert!(
        rig.grants_repo
            .stored_hashes()
            .iter()
            .all(|h| h.as_slice() != refresh.as_bytes())
    );
    for value in rig.flows.dump() {
        assert!(!String::from_utf8_lossy(&value).contains(&refresh));
    }
    assert!(rig.grants.is_active(issued.grant).await.unwrap());
}

#[tokio::test]
async fn auth_code_is_single_use_under_concurrency() {
    let rig = rig();
    let client = register(&rig).await;
    let (code, _) = code_for(&rig, &client, UserId::new(Ulid::new())).await;
    let tokens = std::sync::Arc::new(token_service(&rig));
    let mut tasks = Vec::new();
    for _ in 0..64 {
        let (tokens, client, code) = (std::sync::Arc::clone(&tokens), client.clone(), code.clone());
        tasks.push(tokio::spawn(async move {
            exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
                .await
                .is_ok()
        }));
    }
    let mut wins = 0;
    for task in tasks {
        wins += usize::from(task.await.unwrap());
    }
    assert_eq!(wins, 1);
}

#[tokio::test]
async fn code_is_bound_to_client_and_redirect_and_a_wrong_verifier_burns_it() {
    let rig = rig();
    let client = register(&rig).await;
    let other = register(&rig).await;
    let tokens = token_service(&rig);
    let user = UserId::new(Ulid::new());

    let (code, _) = code_for(&rig, &client, user).await;
    let error = exchange(&tokens, &other, &code, Some(REDIRECT), VERIFIER)
        .await
        .unwrap_err();
    assert_eq!(error.kind, OAuthErrorKind::InvalidGrant);

    let (code, _) = code_for(&rig, &client, user).await;
    let error = exchange(
        &tokens,
        &client,
        &code,
        Some("http://127.0.0.1:7777/other"),
        VERIFIER,
    )
    .await
    .unwrap_err();
    assert_eq!(error.kind, OAuthErrorKind::InvalidGrant);

    let (code, _) = code_for(&rig, &client, user).await;
    let error = exchange(&tokens, &client, &code, None, VERIFIER)
        .await
        .unwrap_err();
    assert_eq!(error.kind, OAuthErrorKind::InvalidGrant);

    let (code, _) = code_for(&rig, &client, user).await;
    let wrong = "A".repeat(43);
    assert_eq!(
        exchange(&tokens, &client, &code, Some(REDIRECT), &wrong)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
    // The right verifier no longer redeems the burnt code.
    assert_eq!(
        exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
}

#[tokio::test]
async fn code_expires_after_120_seconds() {
    let rig = rig();
    let client = register(&rig).await;
    let (code, _) = code_for(&rig, &client, UserId::new(Ulid::new())).await;
    rig.clock.advance(Duration::from_secs(121));
    let tokens = token_service(&rig);
    assert_eq!(
        exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
}

#[tokio::test]
async fn a_flow_of_another_user_cannot_be_completed_and_completes_once() {
    let rig = rig();
    let client = register(&rig).await;
    let (alice, mallory) = (UserId::new(Ulid::new()), UserId::new(Ulid::new()));
    let AuthorizeStep::Flow { handle } = rig
        .authorize
        .start(request(&client), Some(alice))
        .await
        .unwrap()
    else {
        panic!("flow");
    };
    assert_eq!(
        rig.authorize
            .complete(&handle, mallory, None)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::AccessDenied
    );
    assert!(rig.authorize.complete(&handle, alice, None).await.is_ok());
    assert!(rig.authorize.complete(&handle, alice, None).await.is_err());
}

#[tokio::test]
async fn upstream_state_is_a_flow_bound_single_use_handle() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let server = litellm_domain::ids::McpServerId::new(Ulid::new());
    rig.upstream.needs.lock().unwrap().push(server);
    let AuthorizeStep::Flow { handle } = rig
        .authorize
        .start(request(&client), Some(user))
        .await
        .unwrap()
    else {
        panic!("flow");
    };
    let started = rig.authorize.connect(&handle, user, server).await.unwrap();
    let state = started
        .query_pairs()
        .find(|(k, _)| k == "state")
        .unwrap()
        .1
        .into_owned();
    // A state this flow never started is refused.
    assert!(
        rig.authorize
            .upstream_callback(
                &handle,
                user,
                UpstreamResult::Code {
                    code: "c",
                    state: "forged",
                    issuer: Some("i")
                }
            )
            .await
            .is_err()
    );
    // A server the user does not need is not connectable.
    let stranger = litellm_domain::ids::McpServerId::new(Ulid::new());
    assert!(
        rig.authorize
            .connect(&handle, user, stranger)
            .await
            .is_err()
    );
    rig.authorize
        .upstream_callback(
            &handle,
            user,
            UpstreamResult::Code {
                code: "c",
                state: &state,
                issuer: Some("i"),
            },
        )
        .await
        .unwrap();
    assert_eq!(rig.upstream.completed.lock().unwrap().len(), 1);
    // The same state cannot be replayed.
    assert!(
        rig.authorize
            .upstream_callback(
                &handle,
                user,
                UpstreamResult::Code {
                    code: "c",
                    state: &state,
                    issuer: Some("i")
                }
            )
            .await
            .is_err()
    );
}

#[tokio::test]
async fn refresh_reuse_revokes_whole_family() {
    let rig = rig();
    let client = register(&rig).await;
    let (code, _) = code_for(&rig, &client, UserId::new(Ulid::new())).await;
    let tokens = token_service(&rig);
    let first = exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
        .await
        .unwrap();
    let second = tokens
        .refresh_token(&client, &first.refresh_token)
        .await
        .unwrap();
    assert_ne!(second.refresh_token, first.refresh_token);
    // The attacker replays the retired token: refused, and the live successor dies with it.
    assert_eq!(
        tokens
            .refresh_token(&client, &first.refresh_token)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
    assert_eq!(
        tokens
            .refresh_token(&client, &second.refresh_token)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
    assert!(!rig.grants.is_active(first.grant).await.unwrap());
}

#[tokio::test]
async fn revoke_introspect_and_user_revocation() {
    let rig = rig();
    let client = register(&rig).await;
    let (alice, bob) = (UserId::new(Ulid::new()), UserId::new(Ulid::new()));
    let tokens = token_service(&rig);
    let (code, _) = code_for(&rig, &client, alice).await;
    let issued = exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
        .await
        .unwrap();

    let own = rig
        .grants
        .introspect(&issued.access_token, Some(alice), false)
        .await
        .unwrap();
    assert!(own.active && own.sub == Some(alice));
    let foreign = rig
        .grants
        .introspect(&issued.access_token, Some(bob), false)
        .await
        .unwrap();
    assert!(!foreign.active && foreign.sub.is_none());
    assert!(
        rig.grants
            .introspect(&issued.access_token, Some(bob), true)
            .await
            .unwrap()
            .active
    );

    rig.grants
        .revoke_token(&issued.refresh_token)
        .await
        .unwrap();
    assert!(
        !rig.grants
            .introspect(&issued.access_token, Some(alice), false)
            .await
            .unwrap()
            .active
    );
    // An unknown token revokes nothing and is not an error.
    rig.grants
        .revoke_token(&SecretValue::new("nope"))
        .await
        .unwrap();

    let (code, _) = code_for(&rig, &client, alice).await;
    let second = exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
        .await
        .unwrap();
    assert_eq!(rig.grants.revoke_for_user(alice).await.unwrap(), 1);
    assert!(!rig.grants.is_active(second.grant).await.unwrap());
}

#[tokio::test]
async fn expired_refresh_token_is_invalid_grant() {
    let rig = rig();
    let client = register(&rig).await;
    let (code, _) = code_for(&rig, &client, UserId::new(Ulid::new())).await;
    let tokens = token_service(&rig);
    let issued = exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
        .await
        .unwrap();
    rig.clock.advance(Duration::from_secs(15 * 86_400));
    assert_eq!(
        tokens
            .refresh_token(&client, &issued.refresh_token)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
}

#[tokio::test]
async fn admin_scopes_need_a_loopback_redirect_and_make_a_cli_grant() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let mut req = request(&client);
    req.scope = Some("admin:read litellm:llm".to_owned());
    // `litellm:llm` is not a command line scope; the admin one alone is served.
    let AuthorizeStep::Flow { handle } = rig.authorize.start(req, Some(user)).await.unwrap() else {
        panic!("flow");
    };
    let to = rig.authorize.complete(&handle, user, None).await.unwrap();
    let code = Url::parse(&to)
        .unwrap()
        .query_pairs()
        .find(|(k, _)| k == "code")
        .unwrap()
        .1
        .into_owned();
    let issued = exchange(
        &token_service(&rig),
        &client,
        &SecretValue::new(code),
        Some(REDIRECT),
        VERIFIER,
    )
    .await
    .unwrap();
    assert_eq!(issued.scope, "admin:read");
    assert_eq!(issued.expires_in, Duration::from_secs(15 * 60));
    assert!(
        !scopes_of(&[&issued.scope])
            .iter()
            .any(|s| s.wire() == "litellm:llm")
    );

    // A trusted https client never gets an admin scope.
    let https = rig
        .registration
        .register(RegistrationRequest {
            redirect_uris: vec!["https://app.trusted.example.test/cb".to_owned()],
            client_name: None,
            software_id: None,
        })
        .await
        .unwrap()
        .client_id
        .to_string();
    let mut req = request(&https);
    req.redirect_uri = Some("https://app.trusted.example.test/cb".to_owned());
    req.scope = Some("admin:write".to_owned());
    let Err(AuthorizeFailure::Redirect(to)) = rig.authorize.start(req, Some(user)).await else {
        panic!("refused");
    };
    assert!(to.contains("error=invalid_scope"), "{to}");
}

fn device(
    rig: &Rig,
) -> DeviceService<
    super::support::Registration,
    super::support::MemFlows,
    super::support::MemGrants,
    Teams,
> {
    DeviceService::new(
        std::sync::Arc::clone(&rig.registration),
        rig.flows.clone(),
        std::sync::Arc::clone(&rig.grants),
        Teams(vec![litellm_app::oauth::authorize::TeamChoice {
            id: rig.team,
            name: "core".to_owned(),
        }]),
        shared_keys(),
        std::sync::Arc::new(litellm_app::OsSecretRng),
        std::sync::Arc::new(rig.clock.clone()),
        std::sync::Arc::clone(&rig.cfg),
    )
}

#[tokio::test]
async fn device_flow_polling_slow_down_approval_and_single_redemption() {
    let rig = rig();
    let client = register(&rig).await;
    let service = device(&rig);
    let user = UserId::new(Ulid::new());
    let start = service.start(&client, None).await.unwrap();
    assert_eq!(start.user_code.len(), 9);

    // A poll right away is too fast.
    assert_eq!(
        service
            .poll(&client, &start.device_code)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::SlowDown
    );
    rig.clock.advance(Duration::from_secs(11));
    assert_eq!(
        service
            .poll(&client, &start.device_code)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::AuthorizationPending
    );
    service
        .decide(user, &start.user_code, None, true)
        .await
        .unwrap();
    // The typed code is spent.
    assert!(
        service
            .decide(user, &start.user_code, None, true)
            .await
            .is_err()
    );
    rig.clock.advance(Duration::from_secs(11));
    let issued = service.poll(&client, &start.device_code).await.unwrap();
    assert!(issued.scope.contains("admin:write") && !issued.scope.contains("litellm:llm"));
    rig.clock.advance(Duration::from_secs(11));
    assert_eq!(
        service
            .poll(&client, &start.device_code)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidGrant
    );
}

#[tokio::test]
async fn device_denial_and_expiry_and_scope_rules() {
    let rig = rig();
    let client = register(&rig).await;
    let service = device(&rig);
    let user = UserId::new(Ulid::new());
    assert_eq!(
        service
            .start(&client, Some("litellm:llm"))
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidScope
    );
    let start = service.start(&client, Some("mcp")).await.unwrap();
    service
        .decide(user, &start.user_code, None, false)
        .await
        .unwrap();
    rig.clock.advance(Duration::from_secs(11));
    assert_eq!(
        service
            .poll(&client, &start.device_code)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::AccessDenied
    );
    let start = service.start(&client, Some("mcp")).await.unwrap();
    rig.clock.advance(Duration::from_secs(601));
    assert_eq!(
        service
            .poll(&client, &start.device_code)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::ExpiredToken
    );
}

#[tokio::test]
async fn user_code_guessing_is_locked_out() {
    let rig = rig();
    let client = register(&rig).await;
    let service = device(&rig);
    let user = UserId::new(Ulid::new());
    let start = service.start(&client, None).await.unwrap();
    for _ in 0..10 {
        assert_eq!(
            service
                .decide(user, "BBBB-BBBB", None, true)
                .await
                .unwrap_err()
                .kind,
            OAuthErrorKind::InvalidGrant
        );
    }
    // Locked: even the right code is refused for this user now.
    assert_eq!(
        service
            .decide(user, &start.user_code, None, true)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::AccessDenied
    );
}

#[tokio::test]
async fn logout_revokes_every_grant_of_the_user_and_only_theirs() {
    use litellm_app::identity::sessions::LogoutHook;
    use litellm_app::oauth::grants::RevokeGrantsOnLogout;

    let rig = rig();
    let client = register(&rig).await;
    let (alice, bob) = (UserId::new(Ulid::new()), UserId::new(Ulid::new()));
    let tokens = token_service(&rig);
    let mut issued = Vec::new();
    for user in [alice, alice, bob] {
        let (code, _) = code_for(&rig, &client, user).await;
        issued.push(
            exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
                .await
                .unwrap(),
        );
    }
    RevokeGrantsOnLogout(std::sync::Arc::clone(&rig.grants))
        .logged_out(alice)
        .await;
    assert!(!rig.grants.is_active(issued[0].grant).await.unwrap());
    assert!(!rig.grants.is_active(issued[1].grant).await.unwrap());
    assert!(rig.grants.is_active(issued[2].grant).await.unwrap());
    let refused = rig
        .grants
        .refresh(
            &issued[0].refresh_token,
            &rig.registration.resolve_client(&client).await.unwrap(),
        )
        .await
        .unwrap_err();
    assert_eq!(refused.kind, OAuthErrorKind::InvalidGrant);
}

#[test]
fn introspection_of_every_user_needs_the_platform_credential_read() {
    use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
    use litellm_ports::tenancy::Actor;

    let user = UserId::new(Ulid::new());
    let actor = |role: Role, scope: RoleScope| Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: "test".to_owned(),
    };
    assert!(litellm_app::oauth::reads_all_grants(&actor(
        Role::PlatformAdmin,
        RoleScope::Platform
    )));
    assert!(!litellm_app::oauth::reads_all_grants(&actor(
        Role::Member,
        RoleScope::Org(litellm_domain::ids::OrgId::new(Ulid::new()))
    )));
}

#[tokio::test]
async fn a_signed_in_user_of_another_organization_cannot_tell_a_private_name_from_an_unused_one() {
    let rig = rig();
    let client = register(&rig).await;
    let outsider = AuthorizeService::new(
        std::sync::Arc::clone(&rig.registration),
        rig.flows.clone(),
        Teams(Vec::new()),
        rig.upstream.clone(),
        Resources,
        shared_keys(),
        std::sync::Arc::new(litellm_app::OsSecretRng),
        std::sync::Arc::new(rig.clock.clone()),
        std::sync::Arc::clone(&rig.cfg),
    );
    let ask = |name: &str| AuthorizeRequest {
        route: RouteScope::Server(name.to_owned()),
        ..request(&client)
    };
    let user = UserId::new(Ulid::new());
    let refused = |outcome: Result<AuthorizeStep, AuthorizeFailure>| match outcome {
        Err(AuthorizeFailure::Redirect(to)) => to,
        _ => panic!("the authorization was not refused with a redirect"),
    };

    // A member of the organization that owns `ops` is served.
    assert!(matches!(
        rig.authorize.start(ask("ops"), Some(user)).await,
        Ok(AuthorizeStep::Flow { .. })
    ));
    // Anyone else is told the same thing for `ops` as for a name nobody uses.
    let private = refused(outsider.start(ask("ops"), Some(user)).await);
    let unused = refused(outsider.start(ask("nobody-uses-this"), Some(user)).await);
    assert!(private.contains("invalid_target"), "{private}");
    assert_eq!(private, unused);
    // The platform's resources stay open to them.
    assert!(matches!(
        outsider.start(ask("files"), Some(user)).await,
        Ok(AuthorizeStep::Flow { .. })
    ));
}

#[tokio::test]
async fn two_concurrent_completions_by_the_owner_complete_the_flow_once() {
    let rig = rig();
    let client = register(&rig).await;
    let alice = UserId::new(Ulid::new());
    let AuthorizeStep::Flow { handle } = rig
        .authorize
        .start(request(&client), Some(alice))
        .await
        .unwrap()
    else {
        panic!("flow");
    };
    let (first, second) = tokio::join!(
        rig.authorize.complete(&handle, alice, None),
        rig.authorize.complete(&handle, alice, None)
    );
    assert_eq!(
        usize::from(first.is_ok()) + usize::from(second.is_ok()),
        1,
        "exactly one of two concurrent completions issues a code"
    );
}

#[tokio::test]
async fn a_bridged_authorization_can_name_only_a_team_of_the_user() {
    let rig = rig();
    let user = UserId::new(Ulid::new());
    assert_eq!(rig.authorize.named_team(user, None).await, Ok(None));
    assert_eq!(
        rig.authorize
            .named_team(user, Some(&rig.team.to_string()))
            .await,
        Ok(Some(rig.team))
    );
    let stranger = litellm_domain::ids::TeamId::new(Ulid::new()).to_string();
    for named in [stranger.as_str(), "not-a-team", ""] {
        let refused = rig
            .authorize
            .named_team(user, Some(named))
            .await
            .unwrap_err();
        assert!(
            matches!(
                refused.kind,
                OAuthErrorKind::AccessDenied | OAuthErrorKind::InvalidRequest
            ),
            "{named}"
        );
    }
}

#[tokio::test]
async fn auth_code_and_state_never_in_logs_spans_or_debug() {
    let logs = litellm_test_suite::spans::LogCapture::install();
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let server = litellm_domain::ids::McpServerId::new(Ulid::new());
    rig.upstream.needs.lock().unwrap().push(server);
    let AuthorizeStep::Flow { handle } = rig
        .authorize
        .start(request(&client), Some(user))
        .await
        .unwrap()
    else {
        panic!("a logged in user gets a flow");
    };
    let started = rig.authorize.connect(&handle, user, server).await.unwrap();
    let upstream_state = started
        .query_pairs()
        .find(|(k, _)| k == "state")
        .unwrap()
        .1
        .into_owned();
    let forged = rig
        .authorize
        .upstream_callback(
            &handle,
            user,
            UpstreamResult::Code {
                code: "upstream-code-secret",
                state: "forged-state-secret",
                issuer: Some("https://idp.example.test"),
            },
        )
        .await
        .unwrap_err();
    rig.authorize
        .upstream_callback(
            &handle,
            user,
            UpstreamResult::Code {
                code: "upstream-code-secret",
                state: &upstream_state,
                issuer: Some("https://idp.example.test"),
            },
        )
        .await
        .unwrap();
    let to = rig.authorize.complete(&handle, user, None).await.unwrap();
    let burned = SecretValue::new(
        Url::parse(&to)
            .unwrap()
            .query_pairs()
            .find(|(k, _)| k == "code")
            .unwrap()
            .1
            .into_owned(),
    );
    let tokens = token_service(&rig);
    let wrong_verifier = exchange(
        &tokens,
        &client,
        &burned,
        Some(REDIRECT),
        &"x".repeat(43),
    )
    .await
    .unwrap_err();
    let replayed = exchange(&tokens, &client, &burned, Some(REDIRECT), VERIFIER)
        .await
        .unwrap_err();

    let (code, _) = code_for(&rig, &client, user).await;
    let issued = exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
        .await
        .unwrap();
    let reused = exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
        .await
        .unwrap_err();

    let text = logs.text();
    assert!(
        text.contains("oauth_authorization_code_issued"),
        "the capture sees the flow's own log lines"
    );
    let rendered = [
        text,
        format!("{forged:?} {forged}"),
        format!("{wrong_verifier:?} {wrong_verifier}"),
        format!("{replayed:?} {replayed}"),
        format!("{reused:?} {reused}"),
        format!("{issued:?}"),
        format!("{handle:?}"),
    ]
    .join("\n");
    for secret in [
        burned.expose(),
        code.expose(),
        upstream_state.as_str(),
        "forged-state-secret",
        "upstream-code-secret",
        "client-state",
        handle.expose(),
        VERIFIER,
    ] {
        assert!(!rendered.contains(secret), "`{secret}` leaked");
    }
}

#[tokio::test]
async fn refresh_tokens_and_access_tokens_never_in_logs_spans_or_debug() {
    let logs = litellm_test_suite::spans::LogCapture::install();
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let tokens = token_service(&rig);
    let (code, _) = code_for(&rig, &client, user).await;
    let first = exchange(&tokens, &client, &code, Some(REDIRECT), VERIFIER)
        .await
        .unwrap();
    let second = tokens
        .refresh_token(&client, &first.refresh_token)
        .await
        .unwrap();
    let introspected = rig
        .grants
        .introspect(&second.access_token, Some(user), false)
        .await
        .unwrap();
    // The retired token is replayed: the family is revoked and the attempt is logged.
    let replay = tokens
        .refresh_token(&client, &first.refresh_token)
        .await
        .unwrap_err();
    rig.grants.revoke_token(&second.refresh_token).await.unwrap();

    let text = logs.text();
    assert!(
        text.contains("oauth_refresh_reuse_revoked_family") && text.contains(&first.grant.to_string()),
        "the log names the grant, which is all it may name"
    );
    let rendered = [
        text,
        format!("{first:?}"),
        format!("{second:?}"),
        format!("{introspected:?}"),
        format!("{replay:?} {replay}"),
    ]
    .join("\n");
    for secret in [
        first.access_token.expose(),
        first.refresh_token.expose(),
        second.access_token.expose(),
        second.refresh_token.expose(),
    ] {
        assert!(!rendered.contains(secret), "`{secret}` leaked");
    }
}

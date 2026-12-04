//! The bridge authorization (design §8.10.12 "bridge 信封", plan P7 Task 28): the gateway sends
//! the browser to the upstream, seals the upstream code into a single use gateway code at the
//! callback, and redeems it at the token endpoint without storing anything, answering with
//! envelopes.

use litellm_app::oauth::OAuthErrorKind;
use litellm_app::oauth::authorize::{
    AuthorizeFailure, AuthorizeRequest, UpstreamAuthError, UpstreamResult,
};
use litellm_app::oauth::bridge::{BRIDGE_CODE_PREFIX, is_bridge_code, is_bridge_refresh};
use litellm_app::oauth::envelope::EnvelopeKind;
use litellm_app::oauth::token::CodeExchange;
use litellm_domain::ids::{McpServerId, TeamId, UserId};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::client::RegistrationRequest;
use litellm_domain::oauth::pkce::challenge_s256;
use litellm_ports::sessions::FlowKind;
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;

use super::support::{REDIRECT, Rig, rig};

const VERIFIER: &str = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
const SERVER: &str = "vault";

async fn register(rig: &Rig) -> String {
    rig.registration
        .register(RegistrationRequest {
            redirect_uris: vec![REDIRECT.to_owned()],
            client_name: Some("Bridge Client".to_owned()),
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
        scope: None,
        resource: None,
        route: RouteScope::Server(SERVER.to_owned()),
        team: None,
    }
}

fn bridged_server(rig: &Rig) -> McpServerId {
    let id = McpServerId::new(Ulid::new());
    *rig.upstream.bridge.lock().unwrap() = Some((SERVER.to_owned(), id));
    id
}

fn pair(url: &Url, name: &str) -> Option<String> {
    url.query_pairs()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.into_owned())
}

/// Starts a bridged authorization and has the upstream answer the callback; returns the redirect
/// back to the client.
async fn authorized(rig: &Rig, client: &str, user: UserId) -> (Url, String) {
    let to = rig
        .bridge
        .start(request(client), user, bridged_server(rig), None)
        .await
        .unwrap();
    let state = pair(&to, "state").unwrap();
    let back = rig
        .bridge
        .callback(
            user,
            UpstreamResult::Code {
                code: "upstream-code",
                state: &state,
                issuer: Some("https://idp.example.test"),
            },
        )
        .await
        .unwrap();
    (Url::parse(&back).unwrap(), state)
}

fn exchange<'a>(
    client: &'a str,
    code: &'a SecretValue,
    verifier: Option<&'a SecretValue>,
) -> CodeExchange<'a> {
    CodeExchange {
        client_id: client,
        code,
        redirect_uri: Some(REDIRECT),
        code_verifier: verifier,
    }
}

#[tokio::test]
async fn bridged_authorization_answers_with_envelopes_and_stores_nothing() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let (back, upstream_state) = authorized(&rig, &client, user).await;

    assert_eq!(pair(&back, "state").as_deref(), Some("client-state"));
    assert_eq!(
        pair(&back, "iss").as_deref(),
        Some(format!("{}/{SERVER}", rig.cfg.issuer()).as_str()),
        "the issuer is the relay's, as its metadata names it"
    );
    let code = SecretValue::new(pair(&back, "code").unwrap());
    assert!(is_bridge_code(code.expose()));
    assert!(code.expose().starts_with(BRIDGE_CODE_PREFIX));
    assert!(
        rig.upstream.redeemed.lock().unwrap().is_empty(),
        "the callback does not redeem the upstream code"
    );

    let verifier = SecretValue::new(VERIFIER);
    let tokens = rig
        .bridge
        .authorization_code(exchange(&client, &code, Some(&verifier)))
        .await
        .unwrap();
    assert_eq!(
        *rig.upstream.redeemed.lock().unwrap(),
        [("upstream-code".to_owned(), upstream_state)]
    );
    let access = rig
        .envelopes
        .open(&tokens.access_token, EnvelopeKind::Access)
        .unwrap();
    assert_eq!(access.token.expose(), "upstream-access-1");
    assert_eq!(access.subject, user.to_string());
    let refresh = tokens.refresh_token.clone().unwrap();
    assert!(is_bridge_refresh(refresh.expose()));
    assert_eq!(
        rig.envelopes
            .open(&refresh, EnvelopeKind::Refresh)
            .unwrap()
            .token
            .expose(),
        "upstream-refresh-1"
    );
    assert_eq!(tokens.scope, "read");
    assert_eq!(tokens.expires_in.as_secs(), 3_600, "an hour at most");

    assert_eq!(rig.flows.holds(FlowKind::OAuthCode), 0, "the code is spent");
    assert_eq!(rig.flows.holds(FlowKind::OAuthFlow), 0, "the flow is spent");
    for stored in rig.flows.dump() {
        let text = String::from_utf8_lossy(&stored);
        assert!(!text.contains("upstream-access-1") && !text.contains("upstream-refresh-1"));
    }
    assert!(
        rig.grants_repo.stored_hashes().is_empty(),
        "no gateway grant exists for a bridged authorization"
    );
}

#[tokio::test]
async fn bridge_code_is_single_use_and_bound_to_client_redirect_and_verifier() {
    let rig = rig();
    let client = register(&rig).await;
    let other = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let verifier = SecretValue::new(VERIFIER);
    let wrong = SecretValue::new("x".repeat(43));
    let fresh = || async {
        let (back, _) = authorized(&rig, &client, user).await;
        SecretValue::new(pair(&back, "code").unwrap())
    };

    let code = fresh().await;
    let burned = rig
        .bridge
        .authorization_code(exchange(&client, &code, Some(&wrong)))
        .await;
    assert_eq!(burned.unwrap_err().kind, OAuthErrorKind::InvalidGrant);
    let again = rig
        .bridge
        .authorization_code(exchange(&client, &code, Some(&verifier)))
        .await;
    assert_eq!(
        again.unwrap_err().kind,
        OAuthErrorKind::InvalidGrant,
        "a wrong verifier burns the code"
    );

    let code = fresh().await;
    let stranger = rig
        .bridge
        .authorization_code(exchange(&other, &code, Some(&verifier)))
        .await;
    assert_eq!(stranger.unwrap_err().kind, OAuthErrorKind::InvalidGrant);

    let code = fresh().await;
    let mut moved = exchange(&client, &code, Some(&verifier));
    moved.redirect_uri = Some("http://127.0.0.1:7778/callback");
    assert_eq!(
        rig.bridge.authorization_code(moved).await.unwrap_err().kind,
        OAuthErrorKind::InvalidGrant
    );

    let code = fresh().await;
    assert!(
        rig.bridge
            .authorization_code(exchange(&client, &code, Some(&verifier)))
            .await
            .is_ok()
    );
    let replay = rig
        .bridge
        .authorization_code(exchange(&client, &code, Some(&verifier)))
        .await;
    assert_eq!(replay.unwrap_err().kind, OAuthErrorKind::InvalidGrant);
    assert_eq!(
        rig.upstream.redeemed.lock().unwrap().len(),
        1,
        "the upstream code is redeemed once, by the one valid exchange"
    );
}

#[tokio::test]
async fn bridge_code_expires_with_the_code_lifetime() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let (back, _) = authorized(&rig, &client, user).await;
    let code = SecretValue::new(pair(&back, "code").unwrap());
    rig.clock.advance(rig.cfg.code_ttl);
    let verifier = SecretValue::new(VERIFIER);
    let late = rig
        .bridge
        .authorization_code(exchange(&client, &code, Some(&verifier)))
        .await;
    assert_eq!(late.unwrap_err().kind, OAuthErrorKind::InvalidGrant);
}

#[tokio::test]
async fn upstream_callback_state_is_single_use_and_bound_to_the_user() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let to = rig
        .bridge
        .start(request(&client), user, bridged_server(&rig), None)
        .await
        .unwrap();
    let state = pair(&to, "state").unwrap();
    let result = UpstreamResult::Code {
        code: "upstream-code",
        state: &state,
        issuer: None,
    };
    let stranger = rig.bridge.callback(UserId::new(Ulid::new()), result).await;
    assert_eq!(stranger.unwrap_err().kind, OAuthErrorKind::AccessDenied);
    let replay = rig.bridge.callback(user, result).await;
    assert_eq!(
        replay.unwrap_err().kind,
        OAuthErrorKind::AccessDenied,
        "the state of the flow is gone once anyone presented it"
    );

    let unknown = UpstreamResult::Code {
        code: "c",
        state: "never-parked",
        issuer: None,
    };
    assert!(rig.bridge.callback(user, unknown).await.is_err());

    let to = rig
        .bridge
        .start(request(&client), user, bridged_server(&rig), None)
        .await
        .unwrap();
    let state = pair(&to, "state").unwrap();
    rig.clock.advance(rig.cfg.flow_ttl);
    let late = rig
        .bridge
        .callback(
            user,
            UpstreamResult::Code {
                code: "c",
                state: &state,
                issuer: None,
            },
        )
        .await;
    assert_eq!(late.unwrap_err().kind, OAuthErrorKind::AccessDenied);
}

#[tokio::test]
async fn upstream_denial_goes_back_to_the_client_as_access_denied() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let to = rig
        .bridge
        .start(request(&client), user, bridged_server(&rig), None)
        .await
        .unwrap();
    let state = pair(&to, "state").unwrap();
    let back = rig
        .bridge
        .callback(user, UpstreamResult::Denied { state: &state })
        .await
        .unwrap();
    let back = Url::parse(&back).unwrap();
    assert_eq!(pair(&back, "error").as_deref(), Some("access_denied"));
    assert_eq!(pair(&back, "state").as_deref(), Some("client-state"));
    assert!(pair(&back, "code").is_none());
}

#[tokio::test]
async fn bridge_start_requires_s256_a_registered_redirect_and_a_matching_resource() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let server = bridged_server(&rig);

    let mut plain = request(&client);
    plain.code_challenge_method = Some("plain".to_owned());
    assert!(matches!(
        rig.bridge.start(plain, user, server, None).await,
        Err(AuthorizeFailure::Redirect(to)) if to.contains("error=invalid_request")
    ));
    let mut missing = request(&client);
    missing.code_challenge = None;
    assert!(matches!(
        rig.bridge.start(missing, user, server, None).await,
        Err(AuthorizeFailure::Redirect(_))
    ));
    let mut near = request(&client);
    near.redirect_uri = Some("http://127.0.0.1:7777/callback/".to_owned());
    assert!(matches!(
        rig.bridge.start(near, user, server, None).await,
        Err(AuthorizeFailure::Page(_))
    ));
    let mut foreign = request(&client);
    foreign.resource = Some(format!("{}/other/mcp", rig.cfg.issuer()));
    assert!(matches!(
        rig.bridge.start(foreign, user, server, None).await,
        Err(AuthorizeFailure::Redirect(to)) if to.contains("error=invalid_target")
    ));
    let mut own = request(&client);
    own.resource = Some(format!("{}/{SERVER}/mcp", rig.cfg.issuer()));
    assert!(rig.bridge.start(own, user, server, None).await.is_ok());
    assert_eq!(
        rig.upstream.started.lock().unwrap().len(),
        1,
        "only the valid request reached the upstream"
    );
}

#[tokio::test]
async fn refresh_envelope_renews_through_the_upstream_and_maps_refusals_to_invalid_grant() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let (back, _) = authorized(&rig, &client, user).await;
    let code = SecretValue::new(pair(&back, "code").unwrap());
    let verifier = SecretValue::new(VERIFIER);
    let first = rig
        .bridge
        .authorization_code(exchange(&client, &code, Some(&verifier)))
        .await
        .unwrap();
    let refresh = first.refresh_token.unwrap();

    let renewed = rig.bridge.refresh_token(&client, &refresh).await.unwrap();
    assert_eq!(
        *rig.upstream.renewed.lock().unwrap(),
        ["upstream-refresh-1".to_owned()],
        "the upstream sees the inner token, never the envelope"
    );
    assert_eq!(
        rig.envelopes
            .open(&renewed.access_token, EnvelopeKind::Access)
            .unwrap()
            .token
            .expose(),
        "upstream-access-2"
    );

    // An access envelope, a tampered envelope and a gateway refresh token are not refresh envelopes.
    for presented in [
        first.access_token.clone(),
        SecretValue::new(format!("{}x", refresh.expose())),
        SecretValue::new("not.an.envelope"),
    ] {
        let refused = rig.bridge.refresh_token(&client, &presented).await;
        assert_eq!(refused.unwrap_err().kind, OAuthErrorKind::InvalidGrant);
    }

    *rig.upstream.refuse.lock().unwrap() = Some(UpstreamAuthError::Revoked);
    let revoked = rig.bridge.refresh_token(&client, &refresh).await;
    assert_eq!(revoked.unwrap_err().kind, OAuthErrorKind::InvalidGrant);
    *rig.upstream.refuse.lock().unwrap() = Some(UpstreamAuthError::Unknown);
    let gone = rig.bridge.refresh_token(&client, &refresh).await;
    assert_eq!(
        gone.unwrap_err().kind,
        OAuthErrorKind::InvalidGrant,
        "a user that no longer resolves renews nothing"
    );
    *rig.upstream.refuse.lock().unwrap() = Some(UpstreamAuthError::Unavailable);
    let down = rig.bridge.refresh_token(&client, &refresh).await;
    assert_eq!(
        down.unwrap_err().kind,
        OAuthErrorKind::TemporarilyUnavailable
    );
}

#[tokio::test]
async fn upstream_refusal_at_the_token_endpoint_is_invalid_grant_and_unavailable_is_temporary() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let verifier = SecretValue::new(VERIFIER);
    for (error, kind) in [
        (UpstreamAuthError::Revoked, OAuthErrorKind::InvalidGrant),
        (UpstreamAuthError::Failed, OAuthErrorKind::InvalidGrant),
        (
            UpstreamAuthError::Unavailable,
            OAuthErrorKind::TemporarilyUnavailable,
        ),
    ] {
        let (back, _) = authorized(&rig, &client, user).await;
        let code = SecretValue::new(pair(&back, "code").unwrap());
        *rig.upstream.refuse.lock().unwrap() = Some(error);
        let refused = rig
            .bridge
            .authorization_code(exchange(&client, &code, Some(&verifier)))
            .await;
        assert_eq!(refused.unwrap_err().kind, kind, "{error:?}");
    }
}

#[tokio::test]
async fn only_a_bridged_server_is_bridged() {
    let rig = rig();
    let user = UserId::new(Ulid::new());
    let id = bridged_server(&rig);
    let route = RouteScope::Server(SERVER.to_owned());
    assert_eq!(rig.bridge.bridged(&route, user).await.unwrap(), Some(id));
    for other in [
        RouteScope::Server("files".to_owned()),
        RouteScope::Aggregate,
        RouteScope::Proxy,
        RouteScope::Toolset(SERVER.to_owned()),
    ] {
        assert_eq!(rig.bridge.bridged(&other, user).await.unwrap(), None);
    }
}

#[tokio::test]
async fn a_team_named_at_the_start_travels_into_the_access_and_the_renewed_envelopes() {
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    let to = rig
        .bridge
        .start(request(&client), user, bridged_server(&rig), Some(team))
        .await
        .unwrap();
    let state = pair(&to, "state").unwrap();
    let back = rig
        .bridge
        .callback(
            user,
            UpstreamResult::Code {
                code: "upstream-code",
                state: &state,
                issuer: Some("https://idp.example.test"),
            },
        )
        .await
        .unwrap();
    let code = SecretValue::new(pair(&Url::parse(&back).unwrap(), "code").unwrap());
    let verifier = SecretValue::new(VERIFIER);
    let tokens = rig
        .bridge
        .authorization_code(exchange(&client, &code, Some(&verifier)))
        .await
        .unwrap();
    let access = rig
        .envelopes
        .open(&tokens.access_token, EnvelopeKind::Access)
        .unwrap();
    assert_eq!(access.team, Some(team));
    let refresh = tokens.refresh_token.unwrap();
    let renewed = rig.bridge.refresh_token(&client, &refresh).await.unwrap();
    assert_eq!(
        rig.envelopes
            .open(&renewed.access_token, EnvelopeKind::Access)
            .unwrap()
            .team,
        Some(team),
        "renewing keeps the team the user chose"
    );

    // Without a team the envelope names none and the user's only team applies at admission.
    let (back, _) = authorized(&rig, &client, user).await;
    let code = SecretValue::new(pair(&back, "code").unwrap());
    let plain = rig
        .bridge
        .authorization_code(exchange(&client, &code, Some(&verifier)))
        .await
        .unwrap();
    assert_eq!(
        rig.envelopes
            .open(&plain.access_token, EnvelopeKind::Access)
            .unwrap()
            .team,
        None
    );
}

#[tokio::test]
async fn bridge_envelopes_and_upstream_tokens_never_in_logs_spans_or_debug() {
    let logs = litellm_test_suite::spans::LogCapture::install();
    let rig = rig();
    let client = register(&rig).await;
    let user = UserId::new(Ulid::new());
    let verifier = SecretValue::new(VERIFIER);

    // A code that is redeemed with the wrong verifier is burned.
    let (burned_back, burned_state) = authorized(&rig, &client, user).await;
    let burned = SecretValue::new(pair(&burned_back, "code").unwrap());
    let wrong = SecretValue::new("x".repeat(43));
    let wrong_verifier = rig
        .bridge
        .authorization_code(exchange(&client, &burned, Some(&wrong)))
        .await
        .unwrap_err();

    let (back, state) = authorized(&rig, &client, user).await;
    let code = SecretValue::new(pair(&back, "code").unwrap());
    let first = rig
        .bridge
        .authorization_code(exchange(&client, &code, Some(&verifier)))
        .await
        .unwrap();
    let refresh = first.refresh_token.clone().unwrap();
    let renewed = rig.bridge.refresh_token(&client, &refresh).await.unwrap();
    let tampered = SecretValue::new(format!("{}x", refresh.expose()));
    let refused = rig
        .bridge
        .refresh_token(&client, &tampered)
        .await
        .unwrap_err();
    *rig.upstream.refuse.lock().unwrap() = Some(UpstreamAuthError::Revoked);
    let revoked = rig
        .bridge
        .refresh_token(&client, &refresh)
        .await
        .unwrap_err();
    *rig.upstream.refuse.lock().unwrap() = Some(UpstreamAuthError::Unavailable);
    let down = rig
        .bridge
        .refresh_token(&client, &refresh)
        .await
        .unwrap_err();

    let text = logs.text();
    assert!(
        text.contains("oauth_bridge_code_issued"),
        "the capture sees the bridge's own log lines"
    );
    let rendered = [
        text,
        format!("{first:?}"),
        format!("{renewed:?}"),
        format!("{wrong_verifier:?} {wrong_verifier}"),
        format!("{refused:?} {refused}"),
        format!("{revoked:?} {revoked}"),
        format!("{down:?} {down}"),
    ]
    .join("\n");
    let renewed_refresh = renewed.refresh_token.clone().unwrap();
    for secret in [
        first.access_token.expose(),
        refresh.expose(),
        renewed.access_token.expose(),
        renewed_refresh.expose(),
        "upstream-access-1",
        "upstream-refresh-1",
        "upstream-access-2",
        "upstream-refresh-2",
        "upstream-code",
        burned.expose(),
        code.expose(),
        burned_state.as_str(),
        state.as_str(),
        VERIFIER,
    ] {
        assert!(!rendered.contains(secret), "`{secret}` leaked");
    }
}

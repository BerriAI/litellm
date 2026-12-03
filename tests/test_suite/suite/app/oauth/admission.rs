//! Admission of the gateway's own credentials at the MCP routes (design §8.10.12): access tokens
//! and bridge envelopes, over in-memory stores. What the selection resolves to (the key, the
//! user) is the authenticator's, tested with the real database in `identity::api_auth`.

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
use std::time::Duration;

use litellm_app::OsSecretRng;
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Selected};
use litellm_app::mcp::session::{Admission, McpAdmission};
use litellm_app::oauth::envelope::UpstreamTokens;
use litellm_app::oauth::grants::{GatewayAdmission, IssuedTokens, NewGrant};
use litellm_app::oauth::registration::ClientRecord;
use litellm_domain::authz::{AuthMethod, KeyScope};
use litellm_domain::ids::{ApiKeyId, McpServerId, OAuthClientId, OAuthGrantId, TeamId, UserId};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::grant::GrantKind;
use litellm_domain::oauth::scope::{OAuthScope, audience_for};
use litellm_infra_identity::{GatewayKeys, GatewayTokenSigner, GatewayTokenVerifier};
use litellm_ports::oauth::{AccessClaims, AccessTokenSigner};
use litellm_util::jws::SigningKey;
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;

use super::support::{BASE, Rig, rig};

fn client() -> ClientRecord {
    ClientRecord {
        wire_id: "client-1".to_owned(),
        id: OAuthClientId::new(Ulid::new()),
        redirect_uris: Vec::new(),
        name: None,
    }
}

pub(crate) fn admission(rig: &Rig) -> GatewayAdmission<super::support::MemGrants> {
    admission_over(rig, Arc::clone(&rig.cfg))
}

/// The admission of a gateway whose public base is `cfg`'s: a rig served at an address of its own
/// issues tokens with the audience of that base, so it must judge the audience against that base
/// and not the rig's default. The tokens are still signed by the rig's signer, whose issuer is the
/// rig's.
pub(crate) fn admission_over(
    rig: &Rig,
    cfg: Arc<litellm_app::oauth::OAuthConfig>,
) -> GatewayAdmission<super::support::MemGrants> {
    GatewayAdmission::new(
        rig.grants_repo.clone(),
        Arc::new(GatewayTokenVerifier::new(
            Arc::clone(&rig.keys),
            rig.cfg.issuer(),
        )),
        Arc::clone(&rig.envelopes),
        Arc::new(rig.clock.clone()),
        cfg,
    )
}

pub(crate) struct Issued {
    pub(crate) user: UserId,
    pub(crate) tokens: IssuedTokens,
}

pub(crate) async fn issue(
    rig: &Rig,
    key: Option<ApiKeyId>,
    scopes: BTreeSet<OAuthScope>,
    route: &RouteScope,
) -> Issued {
    let user = UserId::new(Ulid::new());
    let tokens = rig
        .grants
        .issue(NewGrant {
            user,
            client: &client(),
            team: rig.team,
            key,
            kind: GrantKind::Mcp,
            scopes,
            audience: audience_for(route, &Url::parse(BASE).unwrap()).unwrap(),
        })
        .await
        .unwrap();
    Issued { user, tokens }
}

pub(crate) fn mcp() -> BTreeSet<OAuthScope> {
    BTreeSet::from([OAuthScope::Mcp])
}

pub(crate) fn gateway(token: &SecretValue) -> ApiCredentials {
    ApiCredentials {
        gateway: Some(Credentials::Bearer(token.clone())),
        upstream: None,
        consumed: HashSet::new(),
    }
}

async fn admit(
    rig: &Rig,
    creds: &ApiCredentials,
    route: &RouteScope,
) -> Result<Admission, AuthError> {
    admission(rig).admit(creds, route).await
}

fn nothing_decided(admission: &Admission) -> bool {
    admission.granted.is_none() && admission.envelope.is_none() && admission.only_server.is_none()
}

#[tokio::test]
async fn an_access_token_selects_the_grants_user_and_team_and_names_its_client() {
    let rig = rig();
    let issued = issue(&rig, None, mcp(), &RouteScope::Aggregate).await;
    let admitted = admit(
        &rig,
        &gateway(&issued.tokens.access_token),
        &RouteScope::Aggregate,
    )
    .await
    .unwrap();
    let granted = admitted.granted.unwrap();
    assert_eq!(
        granted.selection.method,
        AuthMethod::GatewayOAuth {
            grant: issued.tokens.grant
        }
    );
    assert_eq!(
        granted.selection.entity,
        Selected::User {
            user: issued.user,
            team: Some(rig.team),
            email: None
        }
    );
    // Whatever the grant says, the selection holds the MCP scope and nothing else.
    assert_eq!(granted.selection.scopes, BTreeSet::from([KeyScope::Mcp]));
    assert_eq!(granted.client_id.as_deref(), Some("client-1"));
    assert!(admitted.envelope.is_none() && admitted.only_server.is_none());
}

#[tokio::test]
async fn a_grant_that_carries_a_key_selects_that_key() {
    let rig = rig();
    let key = ApiKeyId::new(Ulid::new());
    let issued = issue(&rig, Some(key), mcp(), &RouteScope::Aggregate).await;
    let admitted = admit(
        &rig,
        &gateway(&issued.tokens.access_token),
        &RouteScope::Aggregate,
    )
    .await
    .unwrap();
    assert_eq!(
        admitted.granted.unwrap().selection.entity,
        Selected::Key(key)
    );
}

#[tokio::test]
async fn revoking_the_grant_ends_the_token_at_once_and_so_does_its_expiry() {
    let rig = rig();
    let route = RouteScope::Aggregate;
    let live = issue(&rig, None, mcp(), &route).await;
    let creds = gateway(&live.tokens.access_token);
    assert!(admit(&rig, &creds, &route).await.unwrap().granted.is_some());
    assert!(rig.grants.revoke_family(live.tokens.grant).await.unwrap());
    assert_eq!(
        admit(&rig, &creds, &route).await.unwrap_err(),
        AuthError::Unauthenticated
    );

    let old = issue(&rig, None, mcp(), &route).await;
    rig.clock.advance(Duration::from_secs(2 * 3_600));
    assert_eq!(
        admit(&rig, &gateway(&old.tokens.access_token), &route)
            .await
            .unwrap_err(),
        AuthError::Unauthenticated,
        "an access token lives an hour"
    );
}

#[tokio::test]
async fn a_token_names_its_resource_and_an_aggregate_token_may_only_narrow() {
    let rig = rig();
    let files = RouteScope::Server("files".to_owned());
    let other = RouteScope::Server("other".to_owned());
    let server_token = issue(&rig, None, mcp(), &files).await;
    let creds = gateway(&server_token.tokens.access_token);
    assert!(admit(&rig, &creds, &files).await.unwrap().granted.is_some());
    for refused in [
        &other,
        &RouteScope::Aggregate,
        &RouteScope::Toolset("files".to_owned()),
    ] {
        assert_eq!(
            admit(&rig, &creds, refused).await.unwrap_err(),
            AuthError::Unauthenticated,
            "{refused:?}"
        );
    }
    let aggregate = issue(&rig, None, mcp(), &RouteScope::Aggregate).await;
    let creds = gateway(&aggregate.tokens.access_token);
    for narrowed in [&files, &other, &RouteScope::Toolset("reports".to_owned())] {
        assert!(
            admit(&rig, &creds, narrowed)
                .await
                .unwrap()
                .granted
                .is_some()
        );
    }
}

#[tokio::test]
async fn a_token_that_cannot_reach_mcp_is_forbidden_and_a_byok_token_reaches_one_server() {
    let rig = rig();
    let route = RouteScope::Server("files".to_owned());
    let llm = issue(&rig, None, BTreeSet::from([OAuthScope::LitellmLlm]), &route).await;
    assert_eq!(
        admit(&rig, &gateway(&llm.tokens.access_token), &route)
            .await
            .unwrap_err(),
        AuthError::Forbidden
    );
    let server = McpServerId::new(Ulid::new());
    let byok = issue(
        &rig,
        None,
        BTreeSet::from([OAuthScope::McpByok(server)]),
        &route,
    )
    .await;
    let admitted = admit(&rig, &gateway(&byok.tokens.access_token), &route)
        .await
        .unwrap();
    assert!(admitted.granted.is_some());
    assert_eq!(admitted.only_server, Some(server));
}

#[tokio::test]
async fn credentials_that_are_not_the_gateways_are_left_to_the_ordinary_chain() {
    let rig = rig();
    let route = RouteScope::Aggregate;
    for token in [
        "sk-abcdefghijklmnop",
        "not.a.jwt",
        "eyJhbGciOiJSUzI1NiJ9.e30.c2ln",
    ] {
        let admitted = admit(&rig, &gateway(&SecretValue::new(token)), &route)
            .await
            .unwrap();
        assert!(nothing_decided(&admitted), "{token}");
    }
    let none = ApiCredentials {
        gateway: None,
        upstream: None,
        consumed: HashSet::new(),
    };
    assert!(nothing_decided(&admit(&rig, &none, &route).await.unwrap()));

    // A token that names this gateway as its issuer but is signed by a key of another ring is no
    // access token of this gateway: it selects nobody (the ordinary chain refuses it).
    let rogue = Arc::new(
        GatewayKeys::new(vec![(
            "k1".to_owned(),
            SigningKey::Ed25519(ed25519_dalek::SigningKey::from_bytes(&[9; 32])),
        )])
        .unwrap(),
    );
    let forged = GatewayTokenSigner::new(
        rogue,
        rig.cfg.issuer(),
        Arc::new(rig.clock.clone()),
        Arc::new(OsSecretRng),
    )
    .sign(&AccessClaims {
        sub: UserId::new(Ulid::new()),
        client_id: "client-1".to_owned(),
        team_id: rig.team,
        grant_id: OAuthGrantId::new(Ulid::new()),
        aud: audience_for(&route, &Url::parse(BASE).unwrap()).unwrap(),
        scopes: mcp(),
        ttl: Duration::from_secs(600),
    })
    .unwrap();
    assert!(nothing_decided(
        &admit(&rig, &gateway(&forged), &route).await.unwrap()
    ));
}

pub(crate) fn seal(
    rig: &Rig,
    server: McpServerId,
    subject: &str,
    expires_in: Duration,
) -> (SecretValue, SecretValue) {
    let (access, refresh) = (
        SecretValue::new("upstream-access-77"),
        SecretValue::new("upstream-refresh-77"),
    );
    let pair = rig
        .envelopes
        .seal(UpstreamTokens {
            server,
            subject,
            team: None,
            access: &access,
            refresh: Some(&refresh),
            expires_in,
        })
        .unwrap();
    (pair.access, pair.refresh.unwrap())
}

#[tokio::test]
async fn an_envelope_alone_selects_its_user_and_is_good_for_its_server_only() {
    let rig = rig();
    let server = McpServerId::new(Ulid::new());
    let user = UserId::new(Ulid::new());
    let (access, _) = seal(&rig, server, &user.to_string(), Duration::from_secs(600));
    let route = RouteScope::Server("files".to_owned());
    let admitted = admit(&rig, &gateway(&access), &route).await.unwrap();
    let granted = admitted.granted.unwrap();
    assert_eq!(
        granted.selection.method,
        AuthMethod::BridgeEnvelope { server }
    );
    assert_eq!(
        granted.selection.entity,
        Selected::User {
            user,
            team: None,
            email: None
        }
    );
    assert_eq!(granted.selection.scopes, BTreeSet::from([KeyScope::Mcp]));
    assert_eq!(admitted.only_server, Some(server));
    let opened = admitted.envelope.unwrap();
    assert_eq!(opened.token.expose(), "upstream-access-77");
    assert_eq!(opened.server, server);
}

#[tokio::test]
async fn an_envelope_beside_another_gateway_credential_is_opened_for_the_binding() {
    let rig = rig();
    let server = McpServerId::new(Ulid::new());
    let (access, _) = seal(&rig, server, "someone", Duration::from_secs(600));
    let both = ApiCredentials {
        gateway: Some(Credentials::XLitellmApiKey(SecretValue::new(
            "sk-abcdefghijklmnop",
        ))),
        upstream: Some(access),
        consumed: HashSet::new(),
    };
    let admitted = admit(&rig, &both, &RouteScope::Server("files".to_owned()))
        .await
        .unwrap();
    assert!(
        admitted.granted.is_none(),
        "the key is judged by the ordinary chain"
    );
    let opened = admitted.envelope.unwrap();
    assert_eq!(
        (opened.server, opened.subject.as_str()),
        (server, "someone")
    );
}

#[tokio::test]
async fn altered_expired_refresh_and_misplaced_envelopes_are_refused() {
    let rig = rig();
    let server = McpServerId::new(Ulid::new());
    let user = UserId::new(Ulid::new()).to_string();
    let route = RouteScope::Server("files".to_owned());
    let (access, refresh) = seal(&rig, server, &user, Duration::from_secs(600));

    // A changed signature leaves a token that still says it is this gateway's envelope.
    let compact = access.expose().to_owned();
    let (head, signature) = compact.rsplit_once('.').unwrap();
    let flipped = if signature.starts_with('A') { 'B' } else { 'A' };
    let tampered = SecretValue::new(format!("{head}.{flipped}{}", &signature[1..]));
    assert_eq!(
        admit(&rig, &gateway(&tampered), &route).await.unwrap_err(),
        AuthError::Unauthenticated
    );
    let beside = ApiCredentials {
        gateway: Some(Credentials::XLitellmApiKey(SecretValue::new(
            "sk-abcdefghijklmnop",
        ))),
        upstream: Some(tampered),
        consumed: HashSet::new(),
    };
    assert_eq!(
        admit(&rig, &beside, &route).await.unwrap_err(),
        AuthError::Unauthenticated,
        "an altered envelope is not forwarded as if it were the upstream's own token"
    );

    // A refresh envelope is not an access credential.
    assert_eq!(
        admit(&rig, &gateway(&refresh), &route).await.unwrap_err(),
        AuthError::Unauthenticated
    );

    // An envelope as the gateway credential next to another upstream credential is ambiguous.
    let ambiguous = ApiCredentials {
        gateway: Some(Credentials::XLitellmApiKey(access.clone())),
        upstream: Some(SecretValue::new("another-upstream-token")),
        consumed: HashSet::new(),
    };
    assert_eq!(
        admit(&rig, &ambiguous, &route).await.unwrap_err(),
        AuthError::Unauthenticated
    );

    // A subject that is no user id selects nobody.
    let (stranger, _) = seal(&rig, server, "not-a-user-id", Duration::from_secs(600));
    assert_eq!(
        admit(&rig, &gateway(&stranger), &route).await.unwrap_err(),
        AuthError::Unauthenticated
    );

    rig.clock.advance(Duration::from_secs(601));
    assert_eq!(
        admit(&rig, &gateway(&access), &route).await.unwrap_err(),
        AuthError::Unauthenticated,
        "an expired envelope"
    );
}

#[tokio::test]
async fn an_envelope_made_for_a_team_selects_that_team_and_the_membership_is_judged_later() {
    let rig = rig();
    let server = McpServerId::new(Ulid::new());
    let user = UserId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    let access = SecretValue::new("upstream-access-77");
    let pair = rig
        .envelopes
        .seal(UpstreamTokens {
            server,
            subject: &user.to_string(),
            team: Some(team),
            access: &access,
            refresh: None,
            expires_in: Duration::from_secs(600),
        })
        .unwrap();
    let route = RouteScope::Server("files".to_owned());
    let admitted = admit(&rig, &gateway(&pair.access), &route).await.unwrap();
    // The admission names the team; whether the user still belongs to it is the authenticator's
    // judgement of that selection on every request.
    assert_eq!(
        admitted.granted.unwrap().selection.entity,
        Selected::User {
            user,
            team: Some(team),
            email: None
        }
    );
    assert_eq!(admitted.envelope.unwrap().team, Some(team));
}

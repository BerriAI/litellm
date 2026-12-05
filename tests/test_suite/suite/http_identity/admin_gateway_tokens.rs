//! Gateway access tokens at `/admin/v1` (design §8.21.8, §8.11): the bearer the CLI login flow
//! obtains from the gateway's own authorization server. A token is minted by the real grant
//! service and signer, admitted by the real `GatewayAdmission` behind the real authentication
//! chain, and what it may do is the intersection of its scopes and its user's own roles.

use std::collections::BTreeSet;
use std::str::FromStr;
use std::time::Duration;

use http::{Method, StatusCode};
use litellm_app::oauth::grants::NewGrant;
use litellm_app::oauth::registration::ClientRecord;
use litellm_domain::authz::Role;
use litellm_domain::ids::{ApiKeyId, OAuthClientId, OAuthGrantId, UserId};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::grant::GrantKind;
use litellm_domain::oauth::scope::{OAuthScope, audience_for};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::NewMembership;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::admin_identity::AdminRig;
use super::{PASSWORD, Req, body_json};
use crate::app::oauth::support::BASE;

const CLI_KEYS: &str = "/admin/v1/me/cli-keys";
const KEYS: &str = "/admin/v1/keys";
const NAME: &str = "integration:claude:laptop.example.test";

const READ: [OAuthScope; 1] = [OAuthScope::AdminRead];
const WRITE: [OAuthScope; 1] = [OAuthScope::AdminWrite];
const BOTH: [OAuthScope; 2] = [OAuthScope::AdminRead, OAuthScope::AdminWrite];

pub(super) struct Token {
    pub(super) secret: SecretValue,
    grant: OAuthGrantId,
}

pub(super) async fn member(rig: &AdminRig, email: &str, role: Role) -> UserId {
    let base = &rig.base;
    let user = base.user_with_password(email, PASSWORD).await;
    base.tenancy
        .add_membership(
            &base.root,
            NewMembership {
                user,
                org: base.org,
                team: Some(base.team),
                project: None,
                role,
            },
        )
        .await
        .unwrap();
    user
}

/// A grant of the CLI login flow for `user` in the fixture team, issued the way the flow does.
async fn issue(
    rig: &AdminRig,
    user: UserId,
    scopes: &[OAuthScope],
    kind: GrantKind,
    audience: &RouteScope,
) -> Token {
    let client = ClientRecord {
        wire_id: "litellm-cli".to_owned(),
        id: OAuthClientId::new(Ulid::new()),
        redirect_uris: Vec::new(),
        name: None,
    };
    let issued = rig
        .oauth
        .grants
        .issue(NewGrant {
            user,
            client: &client,
            team: rig.base.team,
            key: None,
            kind,
            scopes: scopes.iter().cloned().collect::<BTreeSet<_>>(),
            audience: audience_for(audience, &Url::parse(BASE).unwrap()).unwrap(),
        })
        .await
        .unwrap();
    Token {
        secret: issued.access_token,
        grant: issued.grant,
    }
}

pub(super) async fn cli_token(rig: &AdminRig, user: UserId, scopes: &[OAuthScope]) -> Token {
    issue(rig, user, scopes, GrantKind::Cli, &RouteScope::Aggregate).await
}

fn bearer(method: Method, uri: &str, token: &Token) -> Req {
    Req::new(method, uri).header(
        "authorization",
        &format!("Bearer {}", token.secret.expose()),
    )
}

async fn status_of(rig: &AdminRig, req: Req) -> (StatusCode, Value) {
    let resp = req.send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

fn cli_key_body(rig: &AdminRig, admin_read: bool) -> Value {
    json!({"team_id": rig.base.team.to_string(), "name": NAME, "admin_read": admin_read})
}

async fn cli_keys(rig: &AdminRig, user: UserId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM api_keys WHERE owner_user_id = $1 AND origin = 'cli_login'"#,
        to_uuid(user.ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn a_read_with_an_admin_read_token_passes() {
    let rig = AdminRig::new("gateway_token_read").await;
    let user = member(&rig, "gw-read@example.test", Role::Member).await;
    let token = cli_token(&rig, user, &READ).await;
    let (status, body) = status_of(&rig, bearer(Method::GET, KEYS, &token)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn a_read_with_an_admin_write_only_token_is_refused() {
    let rig = AdminRig::new("gateway_token_no_read").await;
    let user = member(&rig, "gw-noread@example.test", Role::Member).await;
    let token = cli_token(&rig, user, &WRITE).await;
    let (status, _) = status_of(&rig, bearer(Method::GET, KEYS, &token)).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn a_write_with_an_admin_read_only_token_is_refused_and_writes_nothing() {
    let rig = AdminRig::new("gateway_token_no_write").await;
    let user = member(&rig, "gw-nowrite@example.test", Role::Member).await;
    let token = cli_token(&rig, user, &READ).await;
    let (status, _) = status_of(
        &rig,
        bearer(Method::POST, CLI_KEYS, &token).json(&cli_key_body(&rig, false)),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(cli_keys(&rig, user).await, 0);
}

#[tokio::test]
async fn the_token_never_exceeds_the_user() {
    let rig = AdminRig::new("gateway_token_user_ceiling").await;
    // A viewer holds both scopes on its token and still cannot write: its own roles decide.
    let viewer = member(&rig, "gw-viewer@example.test", Role::Viewer).await;
    let token = cli_token(&rig, viewer, &BOTH).await;
    let (status, _) = status_of(
        &rig,
        bearer(Method::POST, CLI_KEYS, &token).json(&cli_key_body(&rig, false)),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(cli_keys(&rig, viewer).await, 0);

    // A user without any membership has no role at all: refused, as an unusable principal.
    let nobody = rig
        .base
        .user_with_password("gw-nobody@example.test", PASSWORD)
        .await;
    let token = cli_token(&rig, nobody, &BOTH).await;
    let (status, _) = status_of(&rig, bearer(Method::GET, KEYS, &token)).await;
    assert!(
        matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN),
        "{status}"
    );
}

#[tokio::test]
async fn a_revoked_grant_is_refused_at_once() {
    let rig = AdminRig::new("gateway_token_revoked").await;
    let user = member(&rig, "gw-revoked@example.test", Role::Member).await;
    let token = cli_token(&rig, user, &BOTH).await;
    let (status, _) = status_of(&rig, bearer(Method::GET, KEYS, &token)).await;
    assert_eq!(status, StatusCode::OK);
    assert!(rig.oauth.grants.revoke_family(token.grant).await.unwrap());
    let (status, _) = status_of(&rig, bearer(Method::GET, KEYS, &token)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn an_expired_token_a_disabled_user_and_another_resource_are_refused() {
    let rig = AdminRig::new("gateway_token_claims").await;
    let user = member(&rig, "gw-claims@example.test", Role::Member).await;

    // Another resource: the audience of one MCP server is not the CLI login resource.
    let other = issue(
        &rig,
        user,
        &BOTH,
        GrantKind::Cli,
        &RouteScope::Server("some-server".to_owned()),
    )
    .await;
    let (status, _) = status_of(&rig, bearer(Method::GET, KEYS, &other)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // A disabled user: the grant stands, the user does not.
    let live = cli_token(&rig, user, &BOTH).await;
    let (status, _) = status_of(&rig, bearer(Method::GET, KEYS, &live)).await;
    assert_eq!(status, StatusCode::OK);
    rig.base
        .tenancy
        .disable_user(&rig.base.root, user)
        .await
        .unwrap();
    let (status, _) = status_of(&rig, bearer(Method::GET, KEYS, &live)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // An expired token: the access lifetime of a CLI grant is 15 minutes.
    let other_user = member(&rig, "gw-expiry@example.test", Role::Member).await;
    let aging = cli_token(&rig, other_user, &BOTH).await;
    rig.oauth.clock.advance(Duration::from_secs(16 * 60));
    let (status, _) = status_of(&rig, bearer(Method::GET, KEYS, &aging)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn an_mcp_token_has_no_admin_access() {
    let rig = AdminRig::new("gateway_token_mcp_only").await;
    let user = member(&rig, "gw-mcp@example.test", Role::Member).await;
    let mcp_scope = [OAuthScope::Mcp];
    // An MCP-only scope set on a CLI grant, and a grant of the MCP flow that names admin scopes.
    let cli_mcp = issue(
        &rig,
        user,
        &mcp_scope,
        GrantKind::Cli,
        &RouteScope::Aggregate,
    )
    .await;
    let mcp_grant = issue(&rig, user, &BOTH, GrantKind::Mcp, &RouteScope::Aggregate).await;
    for token in [&cli_mcp, &mcp_grant] {
        for (method, uri) in [(Method::GET, KEYS), (Method::POST, CLI_KEYS)] {
            let req = bearer(method, uri, token).json(&cli_key_body(&rig, false));
            let (status, _) = status_of(&rig, req).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{uri}");
        }
    }
    assert_eq!(cli_keys(&rig, user).await, 0);
}

#[tokio::test]
async fn an_admin_write_token_issues_a_cli_login_key_end_to_end() {
    let rig = AdminRig::new("gateway_token_cli_key").await;
    let user = member(&rig, "gw-cli@example.test", Role::Member).await;
    let token = cli_token(&rig, user, &BOTH).await;
    let (status, reply) = status_of(
        &rig,
        bearer(Method::POST, CLI_KEYS, &token).json(&cli_key_body(&rig, true)),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    // The reply lists the scopes in no promised order (the design fixes the set, not its order).
    let mut scopes: Vec<&str> = reply["scopes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|scope| scope.as_str().unwrap())
        .collect();
    scopes.sort_unstable();
    assert_eq!(scopes, ["admin:read", "inference"]);
    let id = ApiKeyId::from_str(reply["key_id"].as_str().unwrap()).unwrap();
    let row = sqlx::query!(
        "SELECT origin, state, owner_user_id FROM api_keys WHERE id = $1",
        to_uuid(id.ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(row.origin, "cli_login");
    assert_eq!(row.state, "active");
    assert_eq!(row.owner_user_id, Some(to_uuid(user.ulid())));
}

#[tokio::test]
async fn a_token_that_asks_for_more_admin_read_than_it_carries_cannot_hand_it_on() {
    let rig = AdminRig::new("gateway_token_hand_on").await;
    let user = member(&rig, "gw-handon@example.test", Role::Member).await;
    let token = cli_token(&rig, user, &WRITE).await;
    let (status, _) = status_of(
        &rig,
        bearer(Method::POST, CLI_KEYS, &token).json(&cli_key_body(&rig, true)),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(cli_keys(&rig, user).await, 0);
}

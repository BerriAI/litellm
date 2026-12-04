//! What a bridge envelope becomes at MCP admission (design §8.10.12): its inner token is the
//! upstream `Authorization` of the one server it was issued for, for the principal it was issued
//! to, and never anything else.

use std::sync::Arc;

use http::header::AUTHORIZATION;
use http::{HeaderName, HeaderValue};
use litellm_app::auth::AuthError;
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::session::{McpAccessError, bind_envelope};
use litellm_app::oauth::envelope::Opened;
use litellm_domain::ids::{McpServerId, UserId};
use litellm_domain::mcp::permission::TriState;
use litellm_util::secret::SecretValue;
use ulid::Ulid;

use super::features::mcp_principal;

const ENVELOPE: &str = "envelope.of.the.gateway";
const INNER: &str = "upstream-access-token-31";

fn principal_of(user: Option<UserId>) -> McpPrincipal {
    let mut principal = mcp_principal(TriState::Off);
    let mut inner = (*principal.principal).clone();
    inner.user = user;
    principal.principal = Arc::new(inner);
    principal.headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer envelope.of.the.gateway"),
    );
    principal
        .consumed
        .extend([AUTHORIZATION, HeaderName::from_static("x-litellm-api-key")]);
    principal
}

fn opened(server: McpServerId, user: UserId) -> Opened {
    Opened {
        server,
        subject: user.to_string(),
        team: None,
        token: SecretValue::new(INNER),
    }
}

fn authorization(principal: &McpPrincipal) -> Option<&str> {
    principal
        .headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
}

#[test]
fn an_envelope_becomes_the_upstream_authorization_for_its_server() {
    let (user, server) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    let mut principal = principal_of(Some(user));
    bind_envelope(&mut principal, &opened(server, user), Some(server)).unwrap();
    assert_eq!(
        authorization(&principal),
        Some("Bearer upstream-access-token-31")
    );
    assert!(
        !principal.consumed.contains(&AUTHORIZATION),
        "the inner token is meant for the upstream"
    );
    assert!(
        principal
            .consumed
            .contains(&HeaderName::from_static("x-litellm-api-key")),
        "a gateway credential header stays unforwardable"
    );
    assert_eq!(
        principal
            .upstream_credential
            .as_ref()
            .map(SecretValue::expose),
        Some(INNER)
    );
    assert!(
        principal
            .headers
            .get(AUTHORIZATION)
            .is_some_and(HeaderValue::is_sensitive)
    );
}

#[test]
fn an_envelope_is_refused_on_another_server_an_aggregate_or_for_another_principal() {
    let (user, server) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    let forbidden = Err(McpAccessError::Auth(AuthError::Forbidden));
    let cases: [(Option<UserId>, UserId, Option<McpServerId>, &str); 4] = [
        (
            Some(user),
            user,
            Some(McpServerId::new(Ulid::new())),
            "another server",
        ),
        (
            Some(user),
            user,
            None,
            "a route that names no single server",
        ),
        (
            Some(user),
            UserId::new(Ulid::new()),
            Some(server),
            "another user's envelope",
        ),
        (None, user, Some(server), "a caller that is no user"),
    ];
    for (caller, subject, sole, case) in cases {
        let mut principal = principal_of(caller);
        assert_eq!(
            bind_envelope(&mut principal, &opened(server, subject), sole),
            forbidden,
            "{case}"
        );
        assert_eq!(
            authorization(&principal),
            Some("Bearer envelope.of.the.gateway"),
            "{case}"
        );
        assert!(principal.upstream_credential.is_none(), "{case}");
        assert!(principal.consumed.contains(&AUTHORIZATION), "{case}");
    }
}

#[test]
fn an_inner_token_that_cannot_be_a_header_is_refused() {
    let (user, server) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    let mut principal = principal_of(Some(user));
    let mut envelope = opened(server, user);
    envelope.token = SecretValue::new("two\nlines");
    assert_eq!(
        bind_envelope(&mut principal, &envelope, Some(server)),
        Err(McpAccessError::Auth(AuthError::Unauthenticated))
    );
    assert_eq!(
        authorization(&principal),
        Some(&*format!("Bearer {ENVELOPE}"))
    );
}

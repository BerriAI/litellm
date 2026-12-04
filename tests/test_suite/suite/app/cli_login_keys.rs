//! `Keys::issue_cli_login` (design §8.11 `cli_login`, §8.27.1): who may ask, what scopes the key
//! gets and how it is replaced, over PostgreSQL. The token callers carry the key scopes
//! `gateway_token_key_scopes` derives from real OAuth scopes (design §8.10.12).

use std::collections::BTreeSet;
use std::time::Duration;

use litellm_domain::authz::{
    AuthMethod, Caller, KeyScope, Role, RoleScope, Subject, gateway_token_key_scopes,
};
use litellm_domain::ids::{ApiKeyId, IdentityProviderId, OAuthGrantId, TeamId, UserId};
use litellm_domain::oauth::scope::OAuthScope;
use litellm_ports::keys::KeyError;
use litellm_ports::tenancy::Actor;
use sqlx::PgPool;
use ulid::Ulid;

use super::keys::{Fx, fixture, keys_over};
use super::tenancy::{at, session};
use crate::support::bounded;

const NAME: &str = "integration:claude:laptop.example.test";

/// The caller the CLI login flow produces: its user, behind a gateway OAuth access token whose
/// OAuth scopes are `oauth` and whose roles are `grants`.
fn token_actor(user: UserId, oauth: &[OAuthScope], fx: &Fx, role: Role) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::External {
                user: Some(user),
                method: AuthMethod::GatewayOAuth {
                    grant: OAuthGrantId::new(Ulid::new()),
                },
                scopes: gateway_token_key_scopes(&oauth.iter().cloned().collect()),
            },
            grants: at(role, RoleScope::Team(fx.team)),
        },
        audit_id: user.to_string(),
    }
}

const CLI_TOKEN: [OAuthScope; 2] = [OAuthScope::AdminRead, OAuthScope::AdminWrite];

async fn cli_keys(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM api_keys WHERE origin = 'cli_login'"#)
        .fetch_one(pool)
        .await
        .unwrap()
}

async fn state_of(pool: &PgPool, key: ApiKeyId) -> String {
    sqlx::query_scalar!(
        "SELECT state FROM api_keys WHERE id = $1",
        litellm_infra_postgres::ids::to_uuid(key.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn a_token_with_admin_write_issues_a_cli_login_key_to_its_user() {
    bounded(async {
        let fx = fixture("cli_login_token_issues").await;
        let actor = token_actor(fx.owner, &CLI_TOKEN, &fx, Role::Member);
        let issued = fx
            .keys
            .issue_cli_login(&actor, fx.team, NAME, false)
            .await
            .unwrap();
        assert_eq!(issued.scopes, BTreeSet::from([KeyScope::Inference]));
        assert!(issued.secret.expose().starts_with("sk-"));
        let row = sqlx::query!(
            "SELECT origin, state, name, owner_user_id FROM api_keys WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(issued.key.ulid())
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(row.origin, "cli_login");
        assert_eq!(row.state, "active");
        assert_eq!(row.name.as_deref(), Some(NAME));
        assert_eq!(
            row.owner_user_id,
            Some(litellm_infra_postgres::ids::to_uuid(fx.owner.ulid()))
        );
    })
    .await;
}

#[tokio::test]
async fn a_token_without_admin_write_is_refused_and_writes_nothing() {
    bounded(async {
        let fx = fixture("cli_login_token_no_write").await;
        for oauth in [
            vec![OAuthScope::AdminRead],
            vec![OAuthScope::Mcp],
            vec![OAuthScope::LitellmLlm],
            Vec::new(),
        ] {
            let actor = token_actor(fx.owner, &oauth, &fx, Role::Member);
            assert_eq!(
                fx.keys
                    .issue_cli_login(&actor, fx.team, NAME, false)
                    .await
                    .unwrap_err(),
                KeyError::Forbidden,
                "{oauth:?}"
            );
        }
        assert_eq!(cli_keys(&fx.h.pool).await, 0);
    })
    .await;
}

#[tokio::test]
async fn a_token_whose_user_is_not_in_the_named_team_is_refused() {
    bounded(async {
        let fx = fixture("cli_login_token_foreign_team").await;
        let other = fx.h.team(fx.org, "other").await;
        let unknown = TeamId::new(Ulid::new());
        let actor = token_actor(fx.owner, &CLI_TOKEN, &fx, Role::Member);
        for team in [other, unknown] {
            for admin_read in [false, true] {
                assert_eq!(
                    fx.keys
                        .issue_cli_login(&actor, team, NAME, admin_read)
                        .await
                        .unwrap_err(),
                    KeyError::Forbidden
                );
            }
        }
        assert_eq!(cli_keys(&fx.h.pool).await, 0);
    })
    .await;
}

#[tokio::test]
async fn admin_read_needs_the_request_the_users_role_and_a_token_that_carries_it() {
    bounded(async {
        let fx = fixture("cli_login_admin_read").await;
        let both = token_actor(fx.owner, &CLI_TOKEN, &fx, Role::Member);
        let issued = fx
            .keys
            .issue_cli_login(&both, fx.team, NAME, true)
            .await
            .unwrap();
        assert_eq!(
            issued.scopes,
            BTreeSet::from([KeyScope::Inference, KeyScope::AdminRead])
        );
        // The token cannot hand on what it does not carry.
        let write_only = token_actor(fx.owner, &[OAuthScope::AdminWrite], &fx, Role::Member);
        assert_eq!(
            fx.keys
                .issue_cli_login(&write_only, fx.team, "integration:codex:laptop", true)
                .await
                .unwrap_err(),
            KeyError::Forbidden
        );
        // Not asked for: never added, even with a token and a role that allow it.
        let plain = fx
            .keys
            .issue_cli_login(&both, fx.team, "integration:codex:laptop", false)
            .await
            .unwrap();
        assert_eq!(plain.scopes, BTreeSet::from([KeyScope::Inference]));
        // A console session of the same member gets the same.
        let console = fx
            .keys
            .issue_cli_login(&fx.member, fx.team, "integration:gemini:laptop", true)
            .await
            .unwrap();
        assert_eq!(
            console.scopes,
            BTreeSet::from([KeyScope::Inference, KeyScope::AdminRead])
        );
    })
    .await;
}

#[tokio::test]
async fn only_users_behind_a_session_or_a_gateway_token_may_ask() {
    bounded(async {
        let fx = fixture("cli_login_callers").await;
        let grants = at(Role::PlatformAdmin, RoleScope::Platform);
        let key = ApiKeyId::new(Ulid::new());
        let everything: BTreeSet<KeyScope> = [
            KeyScope::Inference,
            KeyScope::AdminRead,
            KeyScope::AdminWrite,
        ]
        .into();
        let callers = [
            Caller::MasterKey,
            Caller::Key {
                key,
                owner_user: Some(fx.owner),
                scopes: everything.clone(),
            },
            Caller::External {
                user: Some(fx.owner),
                method: AuthMethod::Jwt {
                    provider: IdentityProviderId::new(Ulid::new()),
                },
                scopes: everything.clone(),
            },
            Caller::External {
                user: Some(fx.owner),
                method: AuthMethod::VirtualKey,
                scopes: everything.clone(),
            },
            Caller::External {
                user: None,
                method: AuthMethod::GatewayOAuth {
                    grant: OAuthGrantId::new(Ulid::new()),
                },
                scopes: everything,
            },
        ];
        for caller in callers {
            let actor = Actor {
                subject: Subject {
                    caller,
                    grants: grants.clone(),
                },
                audit_id: "x".to_owned(),
            };
            assert_eq!(
                fx.keys
                    .issue_cli_login(&actor, fx.team, NAME, false)
                    .await
                    .unwrap_err(),
                KeyError::Forbidden
            );
        }
        assert_eq!(cli_keys(&fx.h.pool).await, 0);
    })
    .await;
}

#[tokio::test]
async fn a_viewer_cannot_get_a_key_with_or_without_admin_read() {
    bounded(async {
        // No role has Read(Keys) without Write(Keys) in a team (domain::authz member_allows,
        // project_admin_allows, team and org admin, viewer_allows: Read yes, Write no), so a role
        // that lacks only the admin read does not exist; a viewer lacks the own-key write.
        let fx = fixture("cli_login_viewer").await;
        let viewer = fx.h.user("viewer@example.test", None).await;
        let actor =
            fx.h.member(viewer, fx.org, Some(fx.team), Role::Viewer)
                .await;
        for admin_read in [false, true] {
            assert_eq!(
                fx.keys
                    .issue_cli_login(&actor, fx.team, NAME, admin_read)
                    .await
                    .unwrap_err(),
                KeyError::Forbidden
            );
        }
        let token = token_actor(viewer, &CLI_TOKEN, &fx, Role::Viewer);
        assert_eq!(
            fx.keys
                .issue_cli_login(&token, fx.team, NAME, false)
                .await
                .unwrap_err(),
            KeyError::Forbidden
        );
        assert_eq!(cli_keys(&fx.h.pool).await, 0);
    })
    .await;
}

#[tokio::test]
async fn the_lifetime_is_the_configured_one_and_never_unbounded() {
    bounded(async {
        let fx = fixture("cli_login_ttl").await;
        let now = litellm_ports::clock::Clock::now(&fx.clock);
        let default = fx
            .keys
            .issue_cli_login(&fx.member, fx.team, NAME, false)
            .await
            .unwrap();
        assert_eq!(
            default.expires_at,
            now.checked_add(Duration::from_secs(30 * 86_400)).unwrap()
        );
        for bad in [Duration::ZERO, Duration::from_secs(365 * 86_400 + 1)] {
            assert!(matches!(
                keys_over(&fx.h.pools, &fx.clock).with_cli_login_ttl(bad),
                Err(KeyError::Validation(_))
            ));
        }
        let max = keys_over(&fx.h.pools, &fx.clock)
            .with_cli_login_ttl(Duration::from_secs(365 * 86_400))
            .unwrap();
        let one_day = keys_over(&fx.h.pools, &fx.clock)
            .with_cli_login_ttl(Duration::from_secs(86_400))
            .unwrap();
        let issued = one_day
            .issue_cli_login(&fx.member, fx.team, "integration:codex:laptop", false)
            .await
            .unwrap();
        assert_eq!(
            issued.expires_at,
            now.checked_add(Duration::from_secs(86_400)).unwrap()
        );
        let longest = max
            .issue_cli_login(&fx.member, fx.team, "integration:gemini:laptop", false)
            .await
            .unwrap();
        assert_eq!(
            longest.expires_at,
            now.checked_add(Duration::from_secs(365 * 86_400)).unwrap()
        );
    })
    .await;
}

#[tokio::test]
async fn issuing_again_revokes_the_users_key_of_that_name_in_any_team_and_only_that() {
    bounded(async {
        let fx = fixture("cli_login_replace").await;
        let second_team = fx.h.team(fx.org, "second").await;
        let user = fx.owner;
        fx.h.member(user, fx.org, Some(second_team), Role::Member)
            .await;
        let both_teams = {
            let mut grants = at(Role::Member, RoleScope::Team(fx.team));
            grants.extend(at(Role::Member, RoleScope::Team(second_team)));
            session(user, grants)
        };
        let first = fx
            .keys
            .issue_cli_login(&both_teams, fx.team, NAME, false)
            .await
            .unwrap();
        let other_name = fx
            .keys
            .issue_cli_login(&both_teams, fx.team, "integration:codex:laptop", false)
            .await
            .unwrap();
        let second = fx
            .keys
            .issue_cli_login(&both_teams, second_team, NAME, false)
            .await
            .unwrap();
        assert_eq!(second.replaced, vec![first.key]);
        assert_eq!(state_of(&fx.h.pool, first.key).await, "revoked");
        assert_eq!(state_of(&fx.h.pool, second.key).await, "active");
        assert_eq!(state_of(&fx.h.pool, other_name.key).await, "active");

        // Another user's key of the same name is untouched.
        let stranger = fx.h.user("other@example.test", None).await;
        let theirs =
            fx.h.member(stranger, fx.org, Some(fx.team), Role::Member)
                .await;
        let theirs = fx
            .keys
            .issue_cli_login(&theirs, fx.team, NAME, false)
            .await
            .unwrap();
        fx.keys
            .issue_cli_login(&both_teams, fx.team, NAME, false)
            .await
            .unwrap();
        assert_eq!(state_of(&fx.h.pool, theirs.key).await, "active");
    })
    .await;
}

#[tokio::test]
async fn names_other_than_integration_agent_host_are_refused() {
    bounded(async {
        let fx = fixture("cli_login_names").await;
        for name in [
            "",
            "ci",
            "playground",
            "integration:claude",
            "integration::host",
            "integration:claude:",
            "integration:Claude:host",
            "integration:claude:host name",
        ] {
            assert!(
                matches!(
                    fx.keys
                        .issue_cli_login(&fx.member, fx.team, name, false)
                        .await,
                    Err(KeyError::Validation(_))
                ),
                "`{name}`"
            );
        }
        assert_eq!(cli_keys(&fx.h.pool).await, 0);
    })
    .await;
}

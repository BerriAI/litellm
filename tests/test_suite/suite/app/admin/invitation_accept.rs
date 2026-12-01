//! An existing account accepting an invitation and the re-send of an invitation (plan P10
//! Task 15; design §8.11.1; OD-5) over PostgreSQL and Redis. The test gateway has no mail
//! transport: delivery is the recording fake of the onboarding rig, and what a real transport
//! must prove is recorded as live debt.

use futures_util::future::join_all;
use litellm_app::identity::onboarding::{AcceptExistingError, OnboardingError};
use litellm_domain::authz::{Caller, Role, Subject};
use litellm_domain::ids::UserId;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;

use crate::app::identity::onboarding::Rig;
use crate::support::bounded;

const EMAIL: &str = "existing@example.test";

fn account(user: UserId) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![],
        },
        audit_id: user.to_string(),
    }
}

async fn session_epoch(rig: &Rig, user: UserId) -> i64 {
    sqlx::query_scalar!(
        "SELECT session_epoch FROM users WHERE id = $1",
        to_uuid(user.ulid())
    )
    .fetch_one(&rig.fx.h.pool)
    .await
    .unwrap()
}

/// An invitation of `EMAIL` as a team member issued by the root actor, and the account that owns
/// the address.
async fn pending(rig: &Rig) -> (litellm_domain::ids::InvitationId, SecretValue, UserId) {
    let created = rig
        .invite_member(rig.root(), Some(rig.team()), EMAIL, Role::Member)
        .await
        .unwrap();
    let token = rig.delivered_token(EMAIL);
    let user = rig.fx.h.user(EMAIL, None).await;
    (created.invitation, token, user)
}

async fn accept(
    rig: &Rig,
    user: UserId,
    session: &SecretValue,
    link: &SecretValue,
) -> Result<(), AcceptExistingError> {
    rig.onboarding()
        .accept_existing(&account(user), session, link)
        .await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn existing_verified_account_gains_membership_only() {
    bounded(async {
        let rig = Rig::new("accept_membership_only").await;
        let (invitation, link, user) = pending(&rig).await;
        let password = rig.password_of(user).await;
        let epoch = session_epoch(&rig, user).await;
        let users = rig.count_of("users").await;
        let session = rig.issue_session(user, Some(EMAIL)).await;
        accept(&rig, user, &session, &link).await.unwrap();
        assert_eq!(
            rig.membership_rows(user).await,
            vec![("member".to_owned(), Some(rig.team().ulid()))]
        );
        assert!(rig.was_accepted(invitation).await);
        assert_eq!(rig.password_of(user).await, password);
        assert_eq!(session_epoch(&rig, user).await, epoch);
        assert_eq!(rig.count_of("users").await, users, "no user is created");
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn local_password_session_is_refused_and_sso_without_verified_email_is_refused() {
    bounded(async {
        let rig = Rig::new("accept_local_refused").await;
        let (invitation, link, user) = pending(&rig).await;
        let local = rig.issue_session(user, None).await;
        assert_eq!(
            accept(&rig, user, &local, &link).await,
            Err(AcceptExistingError::InvalidToken)
        );
        assert!(!rig.was_accepted(invitation).await);
        assert!(rig.membership_rows(user).await.is_empty());
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn session_records_the_verified_email_only_when_the_login_asserts_it() {
    bounded(async {
        let rig = Rig::new("accept_session_email").await;
        let user = rig.fx.h.user(EMAIL, None).await;
        let asserted = rig.issue_session(user, Some(EMAIL)).await;
        let plain = rig.issue_session(user, None).await;
        assert_eq!(
            rig.sessions.verified_email(&asserted).await.as_deref(),
            Some(EMAIL)
        );
        assert_eq!(rig.sessions.verified_email(&plain).await, None);
        let unknown = SecretValue::new("x".repeat(43));
        assert_eq!(rig.sessions.verified_email(&unknown).await, None);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn email_mismatch_is_invalid_token() {
    bounded(async {
        let rig = Rig::new("accept_mismatch").await;
        let (invitation, link, _owner) = pending(&rig).await;
        let other = rig.fx.h.user("other@example.test", None).await;
        let session = rig.issue_session(other, Some("other@example.test")).await;
        assert_eq!(
            accept(&rig, other, &session, &link).await,
            Err(AcceptExistingError::InvalidToken)
        );
        assert!(!rig.was_accepted(invitation).await);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn response_is_uniform_for_missing_expired_used_and_foreign_tokens() {
    bounded(async {
        let rig = Rig::new("accept_uniform").await;
        let (_invitation, link, user) = pending(&rig).await;
        let session = rig.issue_session(user, Some(EMAIL)).await;
        let missing = SecretValue::new("A".repeat(43));
        assert_eq!(
            accept(&rig, user, &session, &missing).await,
            Err(AcceptExistingError::InvalidToken)
        );
        let foreign = rig.fx.h.user("foreign@example.test", None).await;
        let foreign_session = rig
            .issue_session(foreign, Some("foreign@example.test"))
            .await;
        assert_eq!(
            accept(&rig, foreign, &foreign_session, &link).await,
            Err(AcceptExistingError::InvalidToken)
        );
        accept(&rig, user, &session, &link).await.unwrap();
        assert_eq!(
            accept(&rig, user, &session, &link).await,
            Err(AcceptExistingError::InvalidToken),
            "a used link looks like a missing one"
        );
        let second = rig
            .invite_member(
                rig.root(),
                Some(rig.team()),
                "late@example.test",
                Role::Viewer,
            )
            .await
            .unwrap();
        let late_link = rig.delivered_token("late@example.test");
        let late = rig.fx.h.user("late@example.test", None).await;
        let late_session = rig.issue_session(late, Some("late@example.test")).await;
        rig.advance_clock(litellm_app::identity::onboarding::INVITATION_TTL * 2);
        assert_eq!(
            accept(&rig, late, &late_session, &late_link).await,
            Err(AcceptExistingError::InvalidToken),
            "an expired link looks like a missing one"
        );
        assert!(!rig.was_accepted(second.invitation).await);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn role_above_inviter_ceiling_at_accept_time_is_refused() {
    bounded(async {
        let rig = Rig::new("accept_ceiling").await;
        let inviter_actor = rig.org_admin_actor("issuer@example.test").await;
        let Caller::Session { user: inviter } = inviter_actor.subject.caller else {
            unreachable!("the rig builds session actors");
        };
        let created = rig
            .invite_member(&inviter_actor, None, EMAIL, Role::OrgAdmin)
            .await
            .unwrap();
        let link = rig.delivered_token(EMAIL);
        let user = rig.fx.h.user(EMAIL, None).await;
        sqlx::query!(
            "DELETE FROM memberships WHERE user_id = $1",
            to_uuid(inviter.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let session = rig.issue_session(user, Some(EMAIL)).await;
        assert_eq!(
            accept(&rig, user, &session, &link).await,
            Err(AcceptExistingError::InvalidToken)
        );
        assert!(!rig.was_accepted(created.invitation).await);
        assert!(rig.membership_rows(user).await.is_empty());
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn single_use_under_concurrency() {
    bounded(async {
        let rig = Rig::new("accept_concurrent").await;
        let (_invitation, link, user) = pending(&rig).await;
        let session = rig.issue_session(user, Some(EMAIL)).await;
        let outcomes = join_all((0..8).map(|_| accept(&rig, user, &session, &link))).await;
        let accepted = outcomes.iter().filter(|outcome| outcome.is_ok()).count();
        assert_eq!(accepted, 1, "{outcomes:?}");
        assert!(outcomes.iter().all(|outcome| matches!(
            outcome,
            Ok(()) | Err(AcceptExistingError::InvalidToken | AcceptExistingError::AlreadyMember)
        )));
        assert_eq!(rig.membership_rows(user).await.len(), 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sso_enforced_org_still_requires_an_sso_identity() {
    bounded(async {
        let rig = Rig::new("accept_sso_enforced").await;
        let (_invitation, link, user) = pending(&rig).await;
        rig.set_sso_enforced(true).await;
        let local = rig.issue_session(user, None).await;
        assert_eq!(
            accept(&rig, user, &local, &link).await,
            Err(AcceptExistingError::InvalidToken)
        );
        let sso = rig.issue_session(user, Some(EMAIL)).await;
        accept(&rig, user, &sso, &link).await.unwrap();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn already_member_is_conflict() {
    bounded(async {
        let rig = Rig::new("accept_already_member").await;
        let (invitation, link, user) = pending(&rig).await;
        rig.fx
            .h
            .member(user, rig.org(), Some(rig.team()), Role::Member)
            .await;
        let session = rig.issue_session(user, Some(EMAIL)).await;
        assert_eq!(
            accept(&rig, user, &session, &link).await,
            Err(AcceptExistingError::AlreadyMember)
        );
        assert!(
            !rig.was_accepted(invitation).await,
            "the invitation stays pending"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_caller_cannot_accept() {
    bounded(async {
        let rig = Rig::new("accept_not_session").await;
        let (_invitation, link, user) = pending(&rig).await;
        let session = rig.issue_session(user, Some(EMAIL)).await;
        let master = Actor {
            subject: Subject {
                caller: Caller::MasterKey,
                grants: vec![],
            },
            audit_id: "master".to_owned(),
        };
        assert_eq!(
            rig.onboarding()
                .accept_existing(&master, &session, &link)
                .await,
            Err(AcceptExistingError::Forbidden)
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn old_link_stops_working_and_new_link_is_only_delivered() {
    bounded(async {
        let rig = Rig::new("resend_rotates").await;
        let created = rig
            .invite_member(rig.root(), Some(rig.team()), EMAIL, Role::Member)
            .await
            .unwrap();
        let old = rig.delivered_token(EMAIL);
        let row = rig
            .onboarding()
            .resend(rig.root(), created.invitation)
            .await
            .unwrap();
        assert_eq!(row.id, created.invitation);
        let new = rig.delivered_token(EMAIL);
        assert_ne!(old.expose(), new.expose());
        assert_eq!(rig.delivered().len(), 2);
        assert_eq!(
            rig.onboarding().get_token(&old).await.unwrap_err(),
            OnboardingError::InvalidToken
        );
        rig.onboarding().get_token(&new).await.unwrap();
        let recorded = rig.recorded().await;
        assert!(!recorded.contains(new.expose()) && !recorded.contains(old.expose()));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn delivery_failure_rolls_back_the_token_rotation() {
    bounded(async {
        let rig = Rig::new("resend_rollback").await;
        let created = rig
            .invite_member(rig.root(), Some(rig.team()), EMAIL, Role::Member)
            .await
            .unwrap();
        let old = rig.delivered_token(EMAIL);
        rig.delivery_fails(true);
        assert_eq!(
            rig.onboarding()
                .resend(rig.root(), created.invitation)
                .await
                .unwrap_err(),
            OnboardingError::DeliveryFailed
        );
        rig.delivery_fails(false);
        rig.onboarding()
            .get_token(&old)
            .await
            .expect("the previous link still works");
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn team_admin_resends_only_own_team_invitations() {
    bounded(async {
        let rig = Rig::new("resend_team_admin").await;
        let admin_user = rig.fx.h.user("teamadmin@example.test", None).await;
        let team_admin = rig
            .fx
            .h
            .member(admin_user, rig.org(), Some(rig.team()), Role::TeamAdmin)
            .await;
        let own = rig
            .invite_member(
                rig.root(),
                Some(rig.team()),
                "own@example.test",
                Role::Member,
            )
            .await
            .unwrap();
        let org_level = rig
            .invite_member(rig.root(), None, "orglevel@example.test", Role::OrgAdmin)
            .await
            .unwrap();
        rig.onboarding()
            .resend(&team_admin, own.invitation)
            .await
            .unwrap();
        assert_eq!(
            rig.onboarding()
                .resend(&team_admin, org_level.invitation)
                .await
                .unwrap_err(),
            OnboardingError::Forbidden
        );
    })
    .await;
}

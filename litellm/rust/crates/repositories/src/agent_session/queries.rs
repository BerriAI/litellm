//! The statements behind agent sessions. The ones that renew or end a session change its key in the same statement.

use std::time::Duration;

use chrono::NaiveDateTime;
use litellm_db::Error;
use sqlx::{PgExecutor, types::Json};

use super::repository::{NewAgentSession, PersonRef, SessionParties};
use crate::{RawJson, utc_timestamp};

/// How long a session runs unless it is renewed, and how long it can be renewed for.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct SessionPeriod {
    #[serde(with = "utc_timestamp")]
    pub expires_at: NaiveDateTime,
    #[serde(with = "utc_timestamp")]
    pub max_expires_at: NaiveDateTime,
}

/// One session. `live` is whether it had neither ended nor expired when it was read.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct AgentSession {
    pub id: String,
    pub key_hash: String,
    pub agent_id: String,
    pub team_id: String,
    pub user_id: Option<String>,
    #[serde(with = "utc_timestamp")]
    pub created_at: NaiveDateTime,
    #[serde(with = "utc_timestamp")]
    pub expires_at: NaiveDateTime,
    #[serde(with = "utc_timestamp")]
    pub max_expires_at: NaiveDateTime,
    #[serde(with = "utc_timestamp::option")]
    pub ended_at: Option<NaiveDateTime>,
    pub end_reason: Option<String>,
    pub live: bool,
}

/// One call a session made, without anything it sent or received.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct AgentSessionLog {
    #[serde(with = "utc_timestamp")]
    pub start_time: NaiveDateTime,
    pub call_type: String,
    pub model: Option<String>,
    pub mcp_namespaced_tool_name: Option<String>,
    pub service: Option<String>,
    pub service_request: Option<String>,
    pub service_outcome: Option<String>,
    pub status: Option<String>,
    pub error_code: Option<String>,
    pub spend: f64,
}

/// Whether each party of a session may still act, read straight from the database on every call.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct SessionStanding {
    /// The agent exists, is enabled, and does not sign in through an identity provider
    pub agent_usable: bool,
    /// The models the agent's own permissions name, empty when they name none
    pub agent_models: Vec<String>,
    /// The team exists and is not blocked
    pub team_usable: bool,
    /// The person exists, is not deactivated, and is not a proxy admin
    pub person_usable: bool,
    pub person_in_team: bool,
    /// The session has neither ended nor expired
    pub session_live: bool,
    /// The services the agent's own permissions and access groups name, empty when they name none
    pub agent_services: Vec<String>,
    pub team_services: Vec<String>,
    /// The person's own limit, empty when they have none
    pub person_services: Vec<String>,
    /// The stored services both the agent and the team are given, of the names asked for
    pub stored_services: RawJson,
}

pub(super) async fn insert_session(
    executor: impl PgExecutor<'_>,
    session: &NewAgentSession<'_>,
) -> Result<SessionPeriod, Error> {
    Ok(sqlx::query_file_as!(
        SessionPeriod,
        "src/agent_session/queries/insert_agent_session.sql",
        session.id,
        session.key_hash,
        session.agent_id,
        session.team_id,
        session.user_id,
        session.models,
        session.mcp_servers,
        session.services,
        Json(session.metadata) as _,
        session.lifetime.as_secs_f64(),
        session.max_lifetime.as_secs_f64(),
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn find_session(
    executor: impl PgExecutor<'_>,
    id: &str,
) -> Result<Option<AgentSession>, Error> {
    Ok(sqlx::query_file_as!(
        AgentSession,
        "src/agent_session/queries/find_agent_session.sql",
        id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn renew_session(
    executor: impl PgExecutor<'_>,
    id: &str,
    lifetime: Duration,
) -> Result<Option<SessionPeriod>, Error> {
    Ok(sqlx::query_file_as!(
        SessionPeriod,
        "src/agent_session/queries/renew_agent_session.sql",
        id,
        lifetime.as_secs_f64(),
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn end_session(
    executor: impl PgExecutor<'_>,
    id: &str,
    reason: &str,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/agent_session/queries/end_agent_session.sql",
        id,
        reason
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn end_expired_sessions(
    executor: impl PgExecutor<'_>,
    agent_id: &str,
    limit: i64,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/agent_session/queries/end_expired_agent_sessions.sql",
        agent_id,
        limit
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn find_session_standing(
    executor: impl PgExecutor<'_>,
    parties: SessionParties<'_>,
    session_id: Option<&str>,
    services: Option<&[String]>,
) -> Result<SessionStanding, Error> {
    Ok(sqlx::query_file_as!(
        SessionStanding,
        "src/agent_session/queries/find_session_standing.sql",
        parties.agent_id,
        parties.team_id,
        parties.user_id,
        session_id,
        services as _,
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn find_person_ids(
    executor: impl PgExecutor<'_>,
    person: &PersonRef,
) -> Result<Vec<String>, Error> {
    let (user_id, sso_user_id, email) = match person {
        PersonRef::UserId(id) => (Some(id.as_str()), None, None),
        PersonRef::SsoUserId(id) => (None, Some(id.as_str()), None),
        PersonRef::Email(email) => (None, None, Some(email.as_str())),
    };
    Ok(sqlx::query_file_scalar!(
        "src/agent_session/queries/find_person_ids.sql",
        user_id,
        sso_user_id,
        email,
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn find_session_logs(
    executor: impl PgExecutor<'_>,
    key_hash: &str,
    limit: i64,
) -> Result<Vec<AgentSessionLog>, Error> {
    Ok(sqlx::query_file_as!(
        AgentSessionLog,
        "src/agent_session/queries/find_agent_session_logs.sql",
        key_hash,
        limit
    )
    .fetch_all(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;
    use std::time::Duration;

    use chrono::TimeDelta;
    use rstest::rstest;
    use serde_json::value::RawValue;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::{
        end_expired_sessions, end_session, find_person_ids, find_session, find_session_logs,
        find_session_standing, insert_session, renew_session,
    };
    use crate::agent_session::repository::{NewAgentSession, PersonRef, SessionParties};
    use crate::test_support::{database_pool, leave_utc};

    const TEN_MINUTES: Duration = Duration::from_secs(600);
    const ONE_HOUR: Duration = Duration::from_secs(3600);

    async fn execute(
        tx: &mut Transaction<'_, Postgres>,
        statement: &'static str,
        id: &str,
    ) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture statements are outside the compile-checked query set"
        )]
        let result = sqlx::query(statement).bind(id).execute(&mut **tx).await;
        result.map(|_| ())
    }

    async fn start(tx: &mut Transaction<'_, Postgres>, id: &str) -> Result<(), Box<dyn StdError>> {
        let metadata = RawValue::from_string(r#"{"run": "r-1"}"#.to_owned())?;
        let period = insert_session(
            &mut **tx,
            &NewAgentSession {
                id,
                key_hash: id,
                agent_id: "agent-session-test",
                team_id: "team-a",
                user_id: Some("user-a"),
                models: &["claude-opus-5-6".to_owned()],
                mcp_servers: &[],
                services: &[],
                metadata: &metadata,
                lifetime: TEN_MINUTES,
                max_lifetime: ONE_HOUR,
            },
        )
        .await?;
        assert_eq!(
            period.max_expires_at - period.expires_at,
            TimeDelta::minutes(50)
        );
        execute(
            tx,
            r#"INSERT INTO "LiteLLM_VerificationToken" (token) VALUES ($1)"#,
            id,
        )
        .await?;
        Ok(())
    }

    async fn expire(tx: &mut Transaction<'_, Postgres>, id: &str) -> Result<(), sqlx::Error> {
        execute(
            tx,
            r#"UPDATE "LiteLLM_AgentSession" SET expires_at = NOW() AT TIME ZONE 'UTC' - interval '1 second' WHERE id = $1"#,
            id,
        )
        .await
    }

    async fn keys(tx: &mut Transaction<'_, Postgres>) -> Result<Vec<String>, sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Assertion reads are outside the compile-checked query set"
        )]
        sqlx::query_scalar(
            r#"SELECT token FROM "LiteLLM_VerificationToken" WHERE token LIKE 'as-test-%' ORDER BY token"#,
        )
        .fetch_all(&mut **tx)
        .await
    }

    async fn key_minutes_left(
        tx: &mut Transaction<'_, Postgres>,
        id: &str,
    ) -> Result<i64, sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Assertion reads are outside the compile-checked query set"
        )]
        sqlx::query_scalar(
            r#"
            SELECT round(extract(epoch FROM expires - NOW() AT TIME ZONE 'UTC') / 60)::bigint
            FROM "LiteLLM_VerificationToken" WHERE token = $1
            "#,
        )
        .bind(id)
        .fetch_one(&mut **tx)
        .await
    }

    async fn end_reason(
        tx: &mut Transaction<'_, Postgres>,
        id: &str,
    ) -> Result<Option<String>, Box<dyn StdError>> {
        Ok(find_session(&mut **tx, id)
            .await?
            .ok_or("no session")?
            .end_reason)
    }

    #[rstest]
    #[case::shorter_than_the_time_left(TEN_MINUTES, 10)]
    #[case::longer_than_the_time_left(Duration::from_secs(7200), 60)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_renewal_moves_the_key_with_the_session_and_stops_at_its_last_moment(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] lifetime: Duration,
        #[case] expected_minutes: i64,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        leave_utc(&mut tx).await?;
        start(&mut tx, "as-test-a").await?;

        let period = renew_session(&mut *tx, "as-test-a", lifetime)
            .await?
            .ok_or("not renewed")?;

        let session = find_session(&mut *tx, "as-test-a")
            .await?
            .ok_or("no session")?;
        assert_eq!(session.expires_at, period.expires_at);
        assert!(session.live);
        assert_eq!(
            (session.expires_at - session.created_at).num_minutes(),
            expected_minutes
        );
        assert_eq!(
            key_minutes_left(&mut tx, "as-test-a").await?,
            expected_minutes
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn an_ended_session_loses_its_key_and_can_never_be_renewed(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        start(&mut tx, "as-test-a").await?;
        start(&mut tx, "as-test-b").await?;

        end_session(&mut *tx, "as-test-a", "ended_by_platform").await?;
        end_session(&mut *tx, "as-test-a", "person_removed").await?;

        assert_eq!(
            end_reason(&mut tx, "as-test-a").await?.as_deref(),
            Some("ended_by_platform")
        );
        assert_eq!(end_reason(&mut tx, "as-test-b").await?, None);
        assert_eq!(keys(&mut tx).await?, ["as-test-b"]);
        execute(
            &mut tx,
            r#"INSERT INTO "LiteLLM_VerificationToken" (token) VALUES ($1)"#,
            "as-test-a",
        )
        .await?;
        assert_eq!(
            renew_session(&mut *tx, "as-test-a", TEN_MINUTES).await?,
            None
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn an_expired_session_is_not_renewed_and_the_sweep_ends_it_alone(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        leave_utc(&mut tx).await?;
        start(&mut tx, "as-test-expired").await?;
        start(&mut tx, "as-test-live").await?;
        expire(&mut tx, "as-test-expired").await?;

        let renewed = renew_session(&mut *tx, "as-test-expired", TEN_MINUTES).await?;
        end_expired_sessions(&mut *tx, "another-agent", 10).await?;
        let untouched = keys(&mut tx).await?;
        end_expired_sessions(&mut *tx, "agent-session-test", 10).await?;

        assert_eq!(renewed, None);
        assert_eq!(untouched, ["as-test-expired", "as-test-live"]);
        assert_eq!(keys(&mut tx).await?, ["as-test-live"]);
        assert_eq!(
            end_reason(&mut tx, "as-test-expired").await?.as_deref(),
            Some("expired")
        );
        assert_eq!(end_reason(&mut tx, "as-test-live").await?, None);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn logs_are_the_newest_calls_of_that_key_only(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        execute(
            &mut tx,
            r#"
            INSERT INTO "LiteLLM_SpendLogs"
                (request_id, call_type, api_key, spend, "startTime", "endTime", model, model_group, status,
                 metadata)
            VALUES ('as-log-1', 'acompletion', $1, 0.5, '2026-12-01 10:00', '2026-12-01 10:01', 'm', 'alias', 'success',
                    '{"service_call": {"service": "stripe", "request": "GET /v1/charges", "outcome": "200"}}'),
                   ('as-log-2', 'acompletion', $1, 0, '2026-12-01 11:00', '2026-12-01 11:01', 'm', '', 'failure',
                    '{"error_information": {"error_code": "403"}}'),
                   ('as-log-3', 'acompletion', $1, 0, '2026-12-01 09:00', '2026-12-01 09:01', '', '', NULL, NULL),
                   ('as-log-4', 'acompletion', 'as-test-other', 9, '2026-12-01 12:00', '2026-12-01 12:01', 'm', '',
                    'success', '{}')
            "#,
            "as-test-a",
        )
        .await?;

        let logs = find_session_logs(&mut *tx, "as-test-a", 2).await?;

        assert_eq!(
            logs.iter()
                .map(|log| (
                    log.model.as_deref(),
                    log.status.as_deref(),
                    log.error_code.as_deref(),
                    log.service.as_deref(),
                    log.service_request.as_deref(),
                    log.service_outcome.as_deref(),
                    log.spend
                ))
                .collect::<Vec<_>>(),
            [
                (
                    Some("m"),
                    Some("failure"),
                    Some("403"),
                    None,
                    None,
                    None,
                    0.0
                ),
                (
                    Some("alias"),
                    Some("success"),
                    None,
                    Some("stripe"),
                    Some("GET /v1/charges"),
                    Some("200"),
                    0.5
                )
            ]
        );
        Ok(())
    }

    async fn insert_parties(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        execute(
            tx,
            r#"
            WITH permission AS (
                INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, models)
                VALUES ('as-test-permission', ARRAY[$1])
            ), agents AS (
                INSERT INTO "LiteLLM_AgentsTable"
                    (agent_id, agent_name, agent_card_params, enabled, identity_managed, object_permission_id,
                     created_by, updated_by)
                VALUES ('as-agent', 'as-agent', '{}', true, false, 'as-test-permission', 't', 't'),
                       ('as-agent-off', 'as-agent-off', '{}', false, false, NULL, 't', 't'),
                       ('as-agent-managed', 'as-agent-managed', '{}', true, true, NULL, 't', 't')
            ), teams AS (
                INSERT INTO "LiteLLM_TeamTable" (team_id, members, admins, models, blocked, members_with_roles)
                VALUES ('as-team', '{}', '{}', '{}', false,
                        '[{"role": "user", "user_id": "as-person"}, {"role": "user", "user_id": "as-admin"},
                          {"role": "user", "user_id": "as-inactive"}]'),
                       ('as-team-blocked', '{}', '{}', '{}', true, '{}')
            )
            INSERT INTO "LiteLLM_UserTable" (user_id, user_role, user_email, sso_user_id, metadata, models)
            VALUES ('as-person', 'internal_user', 'Person@example.com', 'sso-1', '{}', '{}'),
                   ('as-outsider', NULL, 'person@example.com', NULL, '{}', '{}'),
                   ('as-admin', 'proxy_admin', NULL, NULL, '{}', '{}'),
                   ('as-inactive', 'internal_user', NULL, NULL, '{"scim_active": false}', '{}')
            "#,
            "claude-opus-5-6",
        )
        .await
    }

    #[rstest]
    #[case::all_good("as-agent", "as-team", Some("as-person"), (true, true, true, true))]
    #[case::disabled_agent("as-agent-off", "as-team", Some("as-person"), (false, true, true, true))]
    #[case::identity_managed_agent("as-agent-managed", "as-team", Some("as-person"), (false, true, true, true))]
    #[case::missing_agent("as-none", "as-team", Some("as-person"), (false, true, true, true))]
    #[case::blocked_team("as-agent", "as-team-blocked", Some("as-person"), (true, false, true, false))]
    #[case::missing_team("as-agent", "as-none", Some("as-person"), (true, false, true, false))]
    #[case::person_outside_the_team("as-agent", "as-team", Some("as-outsider"), (true, true, true, false))]
    #[case::proxy_admin("as-agent", "as-team", Some("as-admin"), (true, true, false, true))]
    #[case::deactivated_person("as-agent", "as-team", Some("as-inactive"), (true, true, false, true))]
    #[case::missing_person("as-agent", "as-team", Some("as-none"), (true, true, false, false))]
    #[case::no_person("as-agent", "as-team", None, (true, true, false, false))]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn standing_tells_which_party_can_no_longer_act(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] agent_id: &str,
        #[case] team_id: &str,
        #[case] user_id: Option<&str>,
        #[case] expected: (bool, bool, bool, bool),
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_parties(&mut tx).await?;

        let standing = find_session_standing(
            &mut *tx,
            SessionParties {
                agent_id,
                team_id,
                user_id,
            },
            None,
            None,
        )
        .await?;

        assert_eq!(
            (
                standing.agent_usable,
                standing.team_usable,
                standing.person_usable,
                standing.person_in_team
            ),
            expected
        );
        assert_eq!(standing.agent_models.is_empty(), agent_id != "as-agent");
        assert!(!standing.session_live);
        Ok(())
    }

    #[rstest]
    #[case::every_shared_service(None, &["both", "off"])]
    #[case::only_the_names_asked_for(Some(vec!["both".to_owned(), "agent-only".to_owned()]), &["both"])]
    #[case::none_asked_for(Some(vec![]), &[])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn standing_gives_the_services_both_the_agent_and_the_team_are_granted(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] asked: Option<Vec<String>>,
        #[case] expected: &[&str],
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_parties(&mut tx).await?;
        execute(
            &mut tx,
            r#"
            WITH permission AS (
                INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, services)
                VALUES ('as-svc-agent', ARRAY[$1, 'agent-only']), ('as-svc-person', ARRAY[$1])
            ), groups AS (
                INSERT INTO "LiteLLM_AccessGroupTable"
                    (access_group_id, access_group_name, access_service_names, updated_at)
                VALUES ('as-svc-group', 'as-svc-group', ARRAY[$1, 'off', 'team-only'], NOW()),
                       ('as-svc-agents', 'as-svc-agents', ARRAY['off'], NOW()),
                       ('as-svc-unused', 'as-svc-unused', ARRAY['agent-only'], NOW())
            ), agents AS (
                UPDATE "LiteLLM_AgentsTable"
                SET object_permission_id = 'as-svc-agent', access_group_ids = ARRAY['as-svc-agents']
                WHERE agent_id = 'as-agent'
            )
            INSERT INTO "LiteLLM_ServiceTable" (service_id, name, type, settings, source, auth, enabled)
            SELECT 'as-svc-' || name, name, 'http', '{}', 'default', '[]', name <> 'off'
            FROM unnest(ARRAY[$1, 'off', 'agent-only', 'team-only']) AS name
            "#,
            "both",
        )
        .await?;
        execute(
            &mut tx,
            r#"UPDATE "LiteLLM_TeamTable" SET access_group_ids = ARRAY['as-svc-group'] WHERE team_id = $1"#,
            "as-team",
        )
        .await?;
        execute(
            &mut tx,
            r#"UPDATE "LiteLLM_UserTable" SET object_permission_id = 'as-svc-person' WHERE user_id = $1"#,
            "as-person",
        )
        .await?;

        let standing = find_session_standing(
            &mut *tx,
            SessionParties {
                agent_id: "as-agent",
                team_id: "as-team",
                user_id: Some("as-person"),
            },
            None,
            asked.as_deref(),
        )
        .await?;

        #[derive(serde::Deserialize)]
        struct Named {
            name: String,
            enabled: bool,
        }
        let mut stored: Vec<Named> = serde_json::from_str(standing.stored_services.0.get())?;
        stored.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(
            stored
                .iter()
                .map(|service| service.name.as_str())
                .collect::<Vec<_>>(),
            expected
        );
        assert!(
            stored
                .iter()
                .all(|service| service.enabled == (service.name != "off"))
        );
        assert_eq!(standing.agent_services, ["both", "agent-only", "off"]);
        assert_eq!(standing.team_services, ["both", "off", "team-only"]);
        assert_eq!(standing.person_services, ["both"]);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn standing_reads_a_session_as_live_until_it_expires_or_ends(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        async fn live(
            tx: &mut Transaction<'_, Postgres>,
            id: &str,
        ) -> Result<bool, litellm_db::Error> {
            let parties = SessionParties {
                agent_id: "a",
                team_id: "t",
                user_id: None,
            };
            Ok(find_session_standing(&mut **tx, parties, Some(id), None)
                .await?
                .session_live)
        }
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        leave_utc(&mut tx).await?;
        start(&mut tx, "as-test-a").await?;
        start(&mut tx, "as-test-b").await?;

        assert!(live(&mut tx, "as-test-a").await? && live(&mut tx, "as-test-b").await?);
        expire(&mut tx, "as-test-a").await?;
        end_session(&mut *tx, "as-test-b", "ended_by_platform").await?;
        assert!(!live(&mut tx, "as-test-a").await?);
        assert!(!live(&mut tx, "as-test-b").await?);
        Ok(())
    }

    #[rstest]
    #[case::user_id(PersonRef::UserId("as-person".to_owned()), &["as-person"])]
    #[case::sso_user_id(PersonRef::SsoUserId("sso-1".to_owned()), &["as-person"])]
    #[case::shared_email(PersonRef::Email("PERSON@example.com".to_owned()), &["as-outsider", "as-person"])]
    #[case::an_id_is_not_read_as_another_kind(PersonRef::Email("as-person".to_owned()), &[])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_person_is_found_only_by_the_kind_of_reference_given(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] person: PersonRef,
        #[case] expected: &[&str],
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_parties(&mut tx).await?;

        assert_eq!(find_person_ids(&mut *tx, &person).await?, expected);
        Ok(())
    }
}

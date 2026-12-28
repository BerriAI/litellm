//! The statements behind approvals. Taking an approval, or asking for one, is a single statement, so one answer
//! lets one request through however many workers see it.

use std::time::Duration;

use chrono::NaiveDateTime;
use litellm_db::Error;
use sqlx::PgExecutor;

use super::repository::{ApprovalDecision, ApprovalRequest};
use crate::utc_timestamp;

/// What one try at a request found. `status` is `used` when an approval was spent on it, and otherwise the
/// `pending` or `denied` answer it has to live with.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct ApprovalClaim {
    pub approval_id: String,
    pub status: String,
}

#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct AgentApproval {
    pub approval_id: String,
    pub team_id: String,
    pub user_id: String,
    pub status: String,
    #[serde(with = "utc_timestamp")]
    pub expires_at: NaiveDateTime,
}

pub(super) async fn claim_approval(
    executor: impl PgExecutor<'_>,
    request: ApprovalRequest<'_>,
    new_id: &str,
    waits: Duration,
) -> Result<ApprovalClaim, Error> {
    Ok(sqlx::query_file_as!(
        ApprovalClaim,
        "src/agent_approval/queries/claim_agent_approval.sql",
        new_id,
        request.agent_id,
        request.team_id,
        request.user_id,
        request.service_id,
        request.request_hash,
        waits.as_secs_f64(),
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn find_approval(
    executor: impl PgExecutor<'_>,
    approval_id: &str,
    agent_id: &str,
) -> Result<Option<AgentApproval>, Error> {
    Ok(sqlx::query_file_as!(
        AgentApproval,
        "src/agent_approval/queries/find_agent_approval.sql",
        approval_id,
        agent_id,
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn decide_approval(
    executor: impl PgExecutor<'_>,
    approval_id: &str,
    agent_id: &str,
    decision: ApprovalDecision<'_>,
) -> Result<Option<AgentApproval>, Error> {
    Ok(sqlx::query_file_as!(
        AgentApproval,
        "src/agent_approval/queries/decide_agent_approval.sql",
        approval_id,
        agent_id,
        decision.status,
        decision.decided_by,
        decision.lasts.as_secs_f64(),
    )
    .fetch_optional(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::{error::Error as StdError, time::Duration};

    use crate::test_support::database_pool;
    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::{claim_approval, decide_approval, find_approval};
    use crate::{ApprovalDecision, ApprovalRequest};

    const HOUR: Duration = Duration::from_secs(3600);
    const REQUEST: ApprovalRequest<'static> = ApprovalRequest {
        agent_id: "ap-agent",
        team_id: "ap-team",
        user_id: "ap-person",
        service_id: "ap-service",
        request_hash: "ap-hash",
    };

    async fn claim(
        tx: &mut Transaction<'_, Postgres>,
        request: ApprovalRequest<'_>,
        new_id: &str,
    ) -> Result<(String, String), Box<dyn StdError>> {
        let found = claim_approval(&mut **tx, request, new_id, HOUR).await?;
        Ok((found.status, found.approval_id))
    }

    async fn decide(
        tx: &mut Transaction<'_, Postgres>,
        id: &str,
        status: &str,
    ) -> Result<Option<String>, Box<dyn StdError>> {
        let decision = ApprovalDecision {
            status,
            decided_by: "ap-person",
            lasts: HOUR,
        };
        Ok(decide_approval(&mut **tx, id, "ap-agent", decision)
            .await?
            .map(|approval| approval.status))
    }

    async fn expire(tx: &mut Transaction<'_, Postgres>) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Test statements are outside the compile-checked query set"
        )]
        let result = sqlx::query(r#"UPDATE "LiteLLM_AgentApproval" SET expires_at = NOW() AT TIME ZONE 'UTC' - INTERVAL '1 second' WHERE agent_id = 'ap-agent'"#)
            .execute(&mut **tx)
            .await;
        result.map(|_| ())
    }

    fn said(status: &str, id: &str) -> (String, String) {
        (status.to_owned(), id.to_owned())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn one_yes_lets_one_request_through_once(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;

        assert_eq!(
            claim(&mut tx, REQUEST, "ap-1").await?,
            said("pending", "ap-1")
        );
        assert_eq!(
            claim(&mut tx, REQUEST, "ap-2").await?,
            said("pending", "ap-1")
        );
        assert_eq!(
            decide(&mut tx, "ap-1", "approved").await?.as_deref(),
            Some("approved")
        );
        assert_eq!(claim(&mut tx, REQUEST, "ap-3").await?, said("used", "ap-1"));
        assert_eq!(decide(&mut tx, "ap-1", "approved").await?, None);
        assert_eq!(
            claim(&mut tx, REQUEST, "ap-4").await?,
            said("pending", "ap-4")
        );
        Ok(())
    }

    #[rstest]
    #[case::agent(ApprovalRequest { agent_id: "ap-other", ..REQUEST })]
    #[case::team(ApprovalRequest { team_id: "ap-other", ..REQUEST })]
    #[case::person(ApprovalRequest { user_id: "ap-other", ..REQUEST })]
    #[case::service(ApprovalRequest { service_id: "ap-other", ..REQUEST })]
    #[case::request(ApprovalRequest { request_hash: "ap-other", ..REQUEST })]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_yes_covers_nothing_but_the_request_it_was_given_for(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] other: ApprovalRequest<'static>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        claim(&mut tx, REQUEST, "ap-1").await?;
        decide(&mut tx, "ap-1", "approved").await?;

        assert_eq!(
            claim(&mut tx, other, "ap-2").await?,
            said("pending", "ap-2")
        );
        assert_eq!(claim(&mut tx, REQUEST, "ap-3").await?, said("used", "ap-1"));
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_no_holds_until_it_expires_and_can_not_become_a_yes(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        claim(&mut tx, REQUEST, "ap-1").await?;
        assert_eq!(
            decide(&mut tx, "ap-1", "denied").await?.as_deref(),
            Some("denied")
        );

        assert_eq!(decide(&mut tx, "ap-1", "approved").await?, None);
        assert_eq!(
            claim(&mut tx, REQUEST, "ap-2").await?,
            said("denied", "ap-1")
        );
        expire(&mut tx).await?;
        assert_eq!(
            claim(&mut tx, REQUEST, "ap-3").await?,
            said("pending", "ap-3")
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_yes_can_be_taken_back_and_is_not_prolonged_by_repeating_it(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        claim(&mut tx, REQUEST, "ap-1").await?;
        let yes = |lasts| ApprovalDecision {
            status: "approved",
            decided_by: "ap-person",
            lasts,
        };
        let first = decide_approval(&mut *tx, "ap-1", "ap-agent", yes(HOUR)).await?;
        let again = decide_approval(&mut *tx, "ap-1", "ap-agent", yes(HOUR * 9)).await?;
        assert_eq!(
            first.map(|approval| approval.expires_at),
            again.map(|approval| approval.expires_at)
        );

        assert_eq!(
            decide(&mut tx, "ap-1", "denied").await?.as_deref(),
            Some("denied")
        );
        assert_eq!(
            claim(&mut tx, REQUEST, "ap-2").await?,
            said("denied", "ap-1")
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn an_expired_yes_lets_nothing_through_and_an_expired_question_can_not_be_answered(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        claim(&mut tx, REQUEST, "ap-1").await?;
        decide(&mut tx, "ap-1", "approved").await?;
        expire(&mut tx).await?;

        assert_eq!(
            claim(&mut tx, REQUEST, "ap-2").await?,
            said("pending", "ap-2")
        );
        expire(&mut tx).await?;
        assert_eq!(decide(&mut tx, "ap-2", "approved").await?, None);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn another_agent_neither_sees_nor_answers_it(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        claim(&mut tx, REQUEST, "ap-1").await?;
        let yes = ApprovalDecision {
            status: "approved",
            decided_by: "ap-person",
            lasts: HOUR,
        };

        assert!(find_approval(&mut *tx, "ap-1", "ap-other").await?.is_none());
        assert!(
            decide_approval(&mut *tx, "ap-1", "ap-other", yes)
                .await?
                .is_none()
        );
        let found = find_approval(&mut *tx, "ap-1", "ap-agent").await?;
        assert_eq!(
            found.map(|approval| (approval.status, approval.user_id)),
            Some(said("pending", "ap-person"))
        );
        Ok(())
    }
}

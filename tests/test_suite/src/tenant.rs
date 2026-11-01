//! Minimal tenant rows for the ledger tests (plan D37). They are inserted directly with
//! `query!`: this is test data setup, not a second implementation of the tenancy use cases,
//! which later tests use instead.

use litellm_infra_postgres::ids::to_uuid;
use sqlx::PgPool;
use ulid::Ulid;

use crate::SupportError;

/// Identifiers of one organization, one of its teams and one active key of that team.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixtureIds {
    pub org: Ulid,
    pub team: Ulid,
    pub key: Ulid,
}

/// Inserts tenant rows for tests.
#[derive(Debug)]
pub struct TenantFixture;

impl TenantFixture {
    /// Inserts a fresh organization, a team in it and an active key of that team in one
    /// transaction. Names derive from the new ids, so repeated calls never collide.
    pub async fn insert_org_team_key(pool: &PgPool) -> Result<FixtureIds, SupportError> {
        let ids = FixtureIds {
            org: Ulid::new(),
            team: Ulid::new(),
            key: Ulid::new(),
        };
        let mut tx = pool.begin().await?;
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(ids.org),
            format!("fixture-org-{}", ids.org)
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
            to_uuid(ids.team),
            to_uuid(ids.org),
            format!("fixture-team-{}", ids.team)
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "INSERT INTO api_keys (id, org_id, team_id, state) VALUES ($1, $2, $3, 'active')",
            to_uuid(ids.key),
            to_uuid(ids.org),
            to_uuid(ids.team)
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(ids)
    }
}

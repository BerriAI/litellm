//! Minimal tenant rows for the ledger tests (plan D37). They are inserted directly with
//! `query!`: this is test data setup, not a second implementation of the tenancy use cases,
//! which later tests use instead.

use litellm_infra_postgres::ids::to_uuid;
use sqlx::PgPool;
use ulid::Ulid;

use crate::SupportError;

/// Identifiers of one organization, one of its teams, the user owning the key and one active,
/// issued key of that team.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixtureIds {
    pub org: Ulid,
    pub team: Ulid,
    pub user: Ulid,
    pub key: Ulid,
}

/// A 32-byte stand-in for the sha256 of a key: unique per call, never a real key's hash.
pub fn fixture_key_hash(key: Ulid) -> Vec<u8> {
    [key.to_bytes(), Ulid::new().to_bytes()].concat()
}

/// An 8-character `key_prefix` (the last 8 Crockford characters of `key`).
pub fn fixture_key_prefix(key: Ulid) -> String {
    key.to_string().chars().skip(18).collect()
}

/// Inserts tenant rows for tests.
#[derive(Debug)]
pub struct TenantFixture;

impl TenantFixture {
    /// Inserts a fresh organization, a team in it, a user and an active key of that team owned
    /// by the user (with the issuance columns `key_hash`, `key_prefix` and `issued_at`, D35) in
    /// one transaction. Names derive from the new ids, so repeated calls never collide.
    pub async fn insert_org_team_key(pool: &PgPool) -> Result<FixtureIds, SupportError> {
        let ids = FixtureIds {
            org: Ulid::new(),
            team: Ulid::new(),
            user: Ulid::new(),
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
            "INSERT INTO users (id, email, home_org_id) VALUES ($1, $2, $3)",
            to_uuid(ids.user),
            format!("fixture-user-{}@example.test", ids.user),
            to_uuid(ids.org)
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "INSERT INTO api_keys (id, org_id, team_id, state, owner_user_id, key_hash, key_prefix, \
             issued_at) VALUES ($1, $2, $3, 'active', $4, $5, $6, now())",
            to_uuid(ids.key),
            to_uuid(ids.org),
            to_uuid(ids.team),
            to_uuid(ids.user),
            fixture_key_hash(ids.key),
            fixture_key_prefix(ids.key)
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(ids)
    }
}

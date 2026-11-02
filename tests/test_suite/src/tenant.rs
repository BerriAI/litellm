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

/// One organization of a bulk fixture, with its teams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixtureOrg {
    pub id: Ulid,
    pub name: String,
    pub teams: Vec<FixtureTeam>,
}

/// One team of a bulk fixture, with the ids of its active keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixtureTeam {
    pub id: Ulid,
    pub name: String,
    pub keys: Vec<Ulid>,
}

/// Inserts tenant rows for tests.
#[derive(Debug)]
pub struct TenantFixture;

impl TenantFixture {
    /// Inserts a fresh organization, a team in it, a user and an active key of that team owned
    /// by the user (with the issuance columns `key_hash`, `key_prefix` and `issued_at`, D35) in
    /// one transaction. Names derive from the new ids, so repeated calls never collide.
    pub async fn insert_org_team_key(pool: &PgPool) -> Result<FixtureIds, SupportError> {
        let (org, team, key) = (Ulid::new(), Ulid::new(), Ulid::new());
        let tenant = FixtureOrg {
            id: org,
            name: format!("fixture-org-{org}"),
            teams: vec![FixtureTeam {
                id: team,
                name: format!("fixture-team-{team}"),
                keys: vec![key],
            }],
        };
        let users = TenantFixture::insert_tenants(pool, std::slice::from_ref(&tenant)).await?;
        let user = users
            .first()
            .copied()
            .ok_or_else(|| SupportError::Fixture("no owner user was inserted".to_owned()))?;
        Ok(FixtureIds {
            org,
            team,
            user,
            key,
        })
    }

    /// Inserts `orgs` with their teams, one owner user per organization (homed there) and every
    /// key as an active, issued key (D35) owned by that user, in one transaction with one
    /// statement per table. Returns the owner user of each organization, in order.
    pub async fn insert_tenants(
        pool: &PgPool,
        orgs: &[FixtureOrg],
    ) -> Result<Vec<Ulid>, SupportError> {
        let users: Vec<Ulid> = orgs.iter().map(|_| Ulid::new()).collect();
        let mut org_rows = (Vec::new(), Vec::new());
        let mut user_rows = (Vec::new(), Vec::new(), Vec::new());
        let mut team_rows = (Vec::new(), Vec::new(), Vec::new());
        let mut key_rows = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut key_issue = (Vec::new(), Vec::new());
        for (org, user) in orgs.iter().zip(&users) {
            org_rows.0.push(to_uuid(org.id));
            org_rows.1.push(org.name.clone());
            user_rows.0.push(to_uuid(*user));
            user_rows
                .1
                .push(format!("fixture-user-{user}@example.test"));
            user_rows.2.push(to_uuid(org.id));
            for team in &org.teams {
                team_rows.0.push(to_uuid(team.id));
                team_rows.1.push(to_uuid(org.id));
                team_rows.2.push(team.name.clone());
                for key in &team.keys {
                    key_rows.0.push(to_uuid(*key));
                    key_rows.1.push(to_uuid(org.id));
                    key_rows.2.push(to_uuid(team.id));
                    key_rows.3.push(to_uuid(*user));
                    key_issue.0.push(fixture_key_hash(*key));
                    key_issue.1.push(fixture_key_prefix(*key));
                }
            }
        }
        let mut tx = pool.begin().await?;
        sqlx::query!(
            "INSERT INTO organizations (id, name) SELECT * FROM unnest($1::uuid[], $2::text[])",
            &org_rows.0,
            &org_rows.1
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name)
             SELECT * FROM unnest($1::uuid[], $2::uuid[], $3::text[])",
            &team_rows.0,
            &team_rows.1,
            &team_rows.2
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "INSERT INTO users (id, email, home_org_id)
             SELECT * FROM unnest($1::uuid[], $2::text[], $3::uuid[])",
            &user_rows.0,
            &user_rows.1,
            &user_rows.2
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id,
                                   key_hash, key_prefix, issued_at)
             SELECT k.id, k.id, k.org_id, k.team_id, 'active', k.owner, k.hash, k.prefix, now()
               FROM unnest($1::uuid[], $2::uuid[], $3::uuid[], $4::uuid[], $5::bytea[], $6::text[])
                    AS k(id, org_id, team_id, owner, hash, prefix)",
            &key_rows.0,
            &key_rows.1,
            &key_rows.2,
            &key_rows.3,
            &key_issue.0,
            &key_issue.1
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(users)
    }
}

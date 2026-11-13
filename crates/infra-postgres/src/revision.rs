//! Scoped configuration revision: increment and notify inside the caller's transaction
//! (design §8.12).

use litellm_domain::ids::OrgId;
use litellm_ports::config::{ConfigNotification, ConfigScope, NOTIFY_CHANNEL, RevisionVector};
use sqlx::PgConnection;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};

/// Failure to bump or read configuration revisions.
#[derive(Debug, thiserror::Error)]
pub enum RevisionError {
    /// No `config_revision` row exists for the scope.
    #[error("no config_revision row for scope {0:?}")]
    UnknownScope(ConfigScope),
    /// The database returned a negative revision, which the schema forbids.
    #[error("negative revision {0} in config_revision")]
    NegativeRevision(i64),
    #[error("database error: {0}")]
    Db(#[from] sqlx::Error),
}

fn scope_uuid(scope: &ConfigScope) -> Option<Uuid> {
    match scope {
        ConfigScope::Global => None,
        ConfigScope::Org(id) => Some(to_uuid(id.ulid())),
    }
}

/// Idempotently creates the revision row of `org`. Production relies on the `organizations`
/// insert trigger; this exists for tests.
pub async fn ensure_org_scope(conn: &mut PgConnection, org: OrgId) -> Result<(), RevisionError> {
    sqlx::query!(
        "INSERT INTO config_revision (org_id) VALUES ($1) ON CONFLICT DO NOTHING",
        to_uuid(org.ulid())
    )
    .execute(conn)
    .await?;
    Ok(())
}

/// Increments the revision of `scope` and queues a `NOTIFY` delivered when the caller's
/// transaction commits. Call it in the same transaction as the entity write; the row lock
/// serializes writers of the same scope only.
pub async fn bump(conn: &mut PgConnection, scope: &ConfigScope) -> Result<u64, RevisionError> {
    let row = sqlx::query_scalar!(
        "UPDATE config_revision SET revision = revision + 1, updated_at = now() \
         WHERE org_id IS NOT DISTINCT FROM $1 RETURNING revision",
        scope_uuid(scope)
    )
    .fetch_optional(&mut *conn)
    .await?;
    let revision = match row {
        Some(r) => u64::try_from(r).map_err(|_| RevisionError::NegativeRevision(r))?,
        None => return Err(RevisionError::UnknownScope(*scope)),
    };
    let payload = ConfigNotification {
        scope: *scope,
        revision,
    }
    .to_payload();
    sqlx::query!("SELECT pg_notify($1, $2)", NOTIFY_CHANNEL, payload)
        .fetch_one(&mut *conn)
        .await?;
    Ok(revision)
}

/// Reads the revision of every scope.
pub async fn read_all(conn: &mut PgConnection) -> Result<RevisionVector, RevisionError> {
    let rows = sqlx::query!("SELECT org_id, revision FROM config_revision")
        .fetch_all(conn)
        .await?;
    let mut vector = RevisionVector::default();
    for row in rows {
        let revision = u64::try_from(row.revision)
            .map_err(|_| RevisionError::NegativeRevision(row.revision))?;
        match row.org_id {
            None => vector.global = revision,
            Some(id) => {
                vector.orgs.insert(OrgId::new(from_uuid(id)), revision);
            }
        }
    }
    Ok(vector)
}

/// How long ago the database wrote `revision` of `scope`, by the database clock: the end-to-end
/// latency of that revision's notification when read as it arrives. `None` when the row has moved
/// on to another revision, whose write time would say nothing about this one.
pub(crate) async fn revision_age(
    pool: &sqlx::PgPool,
    scope: &ConfigScope,
    revision: u64,
) -> Result<Option<std::time::Duration>, RevisionError> {
    let Ok(revision) = i64::try_from(revision) else {
        return Ok(None);
    };
    let seconds = sqlx::query_scalar!(
        r#"SELECT extract(epoch FROM (clock_timestamp() - updated_at))::float8 AS "seconds!"
             FROM config_revision
            WHERE org_id IS NOT DISTINCT FROM $1 AND revision = $2"#,
        scope_uuid(scope),
        revision
    )
    .fetch_optional(pool)
    .await?;
    Ok(seconds.and_then(|seconds| std::time::Duration::try_from_secs_f64(seconds).ok()))
}

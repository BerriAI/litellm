//! Skills in PostgreSQL (design §8.23.4): rows, the per-organization cap and the public index.

use litellm_domain::ids::{BlobId, OrgId, SkillId, TeamId};
use litellm_ports::platform::{
    AdminReach, NewSkill, Skill, SkillAdminRepo, SkillArchive, SkillRepo, SkillRepoError,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

const NAME_INDEX: &str = "skills_owner_name_live";

#[derive(Debug, Clone)]
pub struct PgSkillRepo {
    pool: PgPool,
}

impl PgSkillRepo {
    pub fn new(pools: &PgPools) -> PgSkillRepo {
        PgSkillRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> SkillRepoError {
    SkillRepoError::Db(error.to_string())
}

struct SkillDbRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    team_id: Option<Uuid>,
    owner_principal: Option<String>,
    display_title: Option<String>,
    description: Option<String>,
    instructions: Option<String>,
    visibility: String,
    archive_blob_id: Option<Uuid>,
    archive_sha256: Option<String>,
    archive_size: Option<i64>,
    embedding: Option<Vec<f32>>,
    embedding_model: Option<String>,
    created_us: i64,
    version: i64,
}

impl SkillDbRow {
    fn into_skill(self) -> Result<Skill, SkillRepoError> {
        let archive = match (self.archive_blob_id, self.archive_sha256, self.archive_size) {
            (Some(blob), Some(sha256), Some(size)) => Some(SkillArchive {
                blob: BlobId::new(from_uuid(blob)),
                sha256,
                size: u64::try_from(size).map_err(db)?,
            }),
            _ => None,
        };
        Ok(Skill {
            id: SkillId::new(from_uuid(self.id)),
            owner_org: self.owner_org.map(|org| OrgId::new(from_uuid(org))),
            name: self.name,
            team: self.team_id.map(|team| TeamId::new(from_uuid(team))),
            owner_principal: self.owner_principal,
            display_title: self.display_title,
            description: self.description,
            instructions: self.instructions,
            public: self.visibility == "public",
            archive,
            embedding: self.embedding,
            embedding_model: self.embedding_model,
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
        })
    }
}

impl SkillRepo for PgSkillRepo {
    async fn create(
        &self,
        entry: &AuditEntry,
        id: SkillId,
        new: &NewSkill,
        max_per_org: usize,
    ) -> Result<Skill, SkillRepoError> {
        let cap = i64::try_from(max_per_org).map_err(db)?;
        let size = i64::try_from(new.archive.size).map_err(db)?;
        let org = to_uuid(new.org.ulid());
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))",
            org.to_string()
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        let inserted = sqlx::query_scalar!(
            "INSERT INTO skills (id, owner_org, name, team_id, owner_principal, display_title,
                                 description, instructions, archive_blob_id, archive_sha256,
                                 archive_size)
             SELECT $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11
              WHERE (SELECT count(*) FROM skills WHERE owner_org = $2 AND deleted_at IS NULL) < $12
             RETURNING id",
            to_uuid(id.ulid()),
            org,
            new.name,
            to_uuid(new.team.ulid()),
            new.owner_principal,
            new.display_title,
            new.description,
            new.instructions,
            to_uuid(new.archive.blob.ulid()),
            new.archive.sha256,
            size,
            cap
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(|error| {
            let duplicate = error
                .as_database_error()
                .is_some_and(|d| d.constraint() == Some(NAME_INDEX));
            if duplicate {
                SkillRepoError::DuplicateName
            } else {
                db(error)
            }
        })?;
        if inserted.is_none() {
            return Err(SkillRepoError::OrgFull);
        }
        let what = Audited {
            action: "skill.create",
            target_kind: "skill",
            target_id: id.to_string(),
            org: Some(new.org),
            team: Some(new.team),
        };
        write_audit_details(&mut tx, entry, what, &json!({"size": new.archive.size}))
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)?;
        self.get(id).await?.ok_or(SkillRepoError::NotFound)
    }

    async fn get(&self, id: SkillId) -> Result<Option<Skill>, SkillRepoError> {
        let row = sqlx::query_as!(
            SkillDbRow,
            r#"SELECT id, owner_org, name, team_id, owner_principal, display_title, description,
                      instructions, visibility, archive_blob_id, archive_sha256, archive_size,
                      embedding, embedding_model,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      version
                 FROM skills WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(SkillDbRow::into_skill).transpose()
    }

    async fn list_in_org(&self, org: OrgId) -> Result<Vec<Skill>, SkillRepoError> {
        let rows = sqlx::query_as!(
            SkillDbRow,
            r#"SELECT id, owner_org, name, team_id, owner_principal, display_title, description,
                      instructions, visibility, archive_blob_id, archive_sha256, archive_size,
                      embedding, embedding_model,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      version
                 FROM skills WHERE owner_org = $1 AND deleted_at IS NULL ORDER BY id"#,
            to_uuid(org.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(SkillDbRow::into_skill).collect()
    }

    async fn delete(&self, entry: &AuditEntry, id: SkillId) -> Result<Skill, SkillRepoError> {
        let skill = self.get(id).await?.ok_or(SkillRepoError::NotFound)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let gone = sqlx::query_scalar!(
            "UPDATE skills SET deleted_at = now(), updated_at = now(), version = version + 1
              WHERE id = $1 AND deleted_at IS NULL RETURNING id",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if gone.is_none() {
            return Err(SkillRepoError::NotFound);
        }
        let what = Audited {
            action: "skill.delete",
            target_kind: "skill",
            target_id: id.to_string(),
            org: skill.owner_org,
            team: skill.team,
        };
        write_audit_details(&mut tx, entry, what, &json!({}))
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(skill)
    }

    async fn set_embedding(
        &self,
        id: SkillId,
        version: u64,
        model: &str,
        vector: &[f32],
    ) -> Result<(), SkillRepoError> {
        sqlx::query!(
            "UPDATE skills SET embedding = $3, embedding_model = $4
              WHERE id = $1 AND version = $2 AND deleted_at IS NULL",
            to_uuid(id.ulid()),
            i64::try_from(version).map_err(db)?,
            vector,
            model
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn set_public(
        &self,
        entry: &AuditEntry,
        id: SkillId,
        public: bool,
    ) -> Result<(), SkillRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let visibility = if public { "public" } else { "private" };
        let row = sqlx::query!(
            "UPDATE skills SET visibility = $2, updated_at = now() WHERE id = $1 AND deleted_at IS NULL
             RETURNING owner_org, team_id",
            to_uuid(id.ulid()),
            visibility
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(SkillRepoError::NotFound)?;
        let what = Audited {
            action: "skill.set_visibility",
            target_kind: "skill",
            target_id: id.to_string(),
            org: row.owner_org.map(|org| OrgId::new(from_uuid(org))),
            team: row.team_id.map(|team| TeamId::new(from_uuid(team))),
        };
        write_audit_details(&mut tx, entry, what, &json!({"visibility": visibility}))
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn public_index(
        &self,
        org: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Skill>, SkillRepoError> {
        let rows = sqlx::query_as!(
            SkillDbRow,
            r#"SELECT s.id, s.owner_org, s.name, s.team_id, s.owner_principal, s.display_title,
                      s.description, s.instructions, s.visibility, s.archive_blob_id,
                      s.archive_sha256, s.archive_size, s.embedding, s.embedding_model,
                      (extract(epoch from s.created_at) * 1000000)::bigint AS "created_us!",
                      s.version
                 FROM skills s LEFT JOIN organizations o ON o.id = s.owner_org
                WHERE s.deleted_at IS NULL AND s.visibility = 'public'
                  AND (s.owner_org IS NULL
                       OR ($1::text IS NOT NULL AND o.name = $1 AND o.public_skills_index
                           AND o.deleted_at IS NULL))
                ORDER BY s.id LIMIT $2"#,
            org,
            i64::try_from(limit).map_err(db)?
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(SkillDbRow::into_skill).collect()
    }

    async fn listed(&self, id: SkillId) -> Result<Option<Skill>, SkillRepoError> {
        let row = sqlx::query_as!(
            SkillDbRow,
            r#"SELECT s.id, s.owner_org, s.name, s.team_id, s.owner_principal, s.display_title,
                      s.description, s.instructions, s.visibility, s.archive_blob_id,
                      s.archive_sha256, s.archive_size, s.embedding, s.embedding_model,
                      (extract(epoch from s.created_at) * 1000000)::bigint AS "created_us!",
                      s.version
                 FROM skills s LEFT JOIN organizations o ON o.id = s.owner_org
                WHERE s.id = $1 AND s.deleted_at IS NULL AND s.visibility = 'public'
                  AND (s.owner_org IS NULL OR (o.public_skills_index AND o.deleted_at IS NULL))"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(SkillDbRow::into_skill).transpose()
    }
}

impl SkillAdminRepo for PgSkillRepo {
    async fn list_in(&self, reach: &AdminReach) -> Result<Vec<Skill>, SkillRepoError> {
        let (all, orgs): (bool, Vec<Uuid>) = match reach {
            AdminReach::All => (true, Vec::new()),
            AdminReach::Orgs(orgs) => (false, orgs.iter().map(|org| to_uuid(org.ulid())).collect()),
        };
        let rows = sqlx::query_as!(
            SkillDbRow,
            r#"SELECT id, owner_org, name, team_id, owner_principal, display_title, description,
                      instructions, visibility, archive_blob_id, archive_sha256, archive_size,
                      embedding, embedding_model,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      version
                 FROM skills
                WHERE deleted_at IS NULL AND ($1::bool OR owner_org = ANY($2::uuid[]))
                ORDER BY id"#,
            all,
            &orgs
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(SkillDbRow::into_skill).collect()
    }
}

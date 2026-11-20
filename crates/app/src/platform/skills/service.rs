//! The skill use cases. A skill belongs to `(team, owner principal)`: its owner sees it, the
//! team's admins see the team's skills and the organization's admins the organization's. For
//! anyone else a skill is `NotFound`, exactly like one that does not exist.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_domain::authz::{Role, RoleScope, Subject};
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{EventId, OrgId, SkillId};
use litellm_domain::platform::limits::{
    MAX_ORG_SKILLS, MAX_SKILL_FILES, MAX_SKILL_RATIO, MAX_ZIP_BYTES, SKILL_RATIO_FLOOR_BYTES,
};
use litellm_domain::platform::similarity::top_k;
use litellm_ports::blob::{BlobError, BlobStore};
use litellm_ports::clock::IdGen;
use litellm_ports::documents::{ArchiveInspector, ZipError, ZipLimits};
use litellm_ports::platform::{
    NewSkill, SearchModelSource, Skill, SkillArchive, SkillRepo, SkillRepoError,
};
use litellm_ports::tenancy::Actor;
use tokio_util::sync::CancellationToken;

use crate::admin::tenancy::audit_entry;
use crate::admission::AdmissionFailure;
use crate::auth::Principal;
use crate::config::SnapshotHandle;
use crate::router::smart::Embedder;
use crate::subcall::{SubCallError, SubCallParent};

pub const SKILL_SEARCH_TOP_K_DEFAULT: usize = 5;
pub const SKILL_SEARCH_TOP_K_MAX: usize = 100;
const NAME_MAX_CHARS: usize = 128;
const FIELD_MAX_CHARS: usize = 20_000;
const EMBED_TEXT_MAX_CHARS: usize = 8_000;
const EMBED_BATCH: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SkillError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("the caller has no identity to own a skill")]
    NoOwner,
    #[error("the name or a text field is not valid")]
    InvalidField,
    #[error("the archive is not acceptable: {0}")]
    InvalidArchive(ZipError),
    #[error("the archive has neither SKILL.md, README.md nor instructions")]
    MissingContent,
    #[error("the archive is larger than allowed")]
    TooLarge,
    #[error("the organization holds the most skills it may")]
    OrgFull,
    #[error("a skill of this organization already uses the name")]
    Duplicate,
    #[error("semantic search needs an embedding model for the organization")]
    SearchNotConfigured,
    #[error("semantic search is unavailable")]
    SearchUnavailable,
    #[error("the query could not be embedded within the caller's limits")]
    Budget(AdmissionFailure),
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<SkillRepoError> for SkillError {
    fn from(error: SkillRepoError) -> SkillError {
        match error {
            SkillRepoError::DuplicateName => SkillError::Duplicate,
            SkillRepoError::OrgFull => SkillError::OrgFull,
            SkillRepoError::NotFound => SkillError::NotFound,
            SkillRepoError::Db(detail) => {
                tracing::error!(event = "skill_store_failed", %detail);
                SkillError::Unavailable
            }
        }
    }
}

pub struct SkillUpload<'a> {
    pub name: String,
    pub display_title: Option<String>,
    pub description: Option<String>,
    pub instructions: Option<String>,
    pub body: BoxStream<'a, Result<Bytes, BlobError>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SkillListing {
    pub skill: Skill,
    pub score: Option<f32>,
}

pub struct SkillDeps<R, B, I, E, M, G> {
    pub repo: R,
    pub blobs: B,
    pub inspector: I,
    pub embedder: E,
    pub models: M,
    pub ids: G,
}

pub struct SkillService<R, B, I, E, M, G> {
    pub(super) repo: R,
    pub(super) blobs: B,
    inspector: I,
    embedder: E,
    models: M,
    ids: G,
    snapshot: SnapshotHandle,
    embed_timeout: Duration,
}

pub(crate) fn principal_id(principal: &Principal) -> Option<String> {
    principal
        .user
        .map(|user| format!("user:{user}"))
        .or_else(|| {
            principal
                .service_account
                .map(|account| format!("service_account:{account}"))
        })
        .or_else(|| principal.key.map(|key| format!("key:{key}")))
}

fn holds_role(subject: &Subject, role: Role, scope: RoleScope) -> bool {
    subject
        .grants
        .iter()
        .any(|grant| grant.role == role && grant.scope == scope)
}

fn can_see(caller: &Principal, skill: &Skill) -> bool {
    let (Some(org), Some(team)) = (skill.owner_org, skill.team) else {
        return false;
    };
    if holds_role(&caller.subject, Role::OrgAdmin, RoleScope::Org(org))
        || holds_role(&caller.subject, Role::TeamAdmin, RoleScope::Team(team))
    {
        return true;
    }
    let me = principal_id(caller);
    caller.org == org && caller.team == team && me.is_some() && me == skill.owner_principal
}

fn printable(text: &str, max: usize) -> bool {
    !text.trim().is_empty() && text.chars().count() <= max && !text.chars().any(char::is_control)
}

fn optional_text(text: &Option<String>) -> bool {
    text.as_ref()
        .is_none_or(|text| text.chars().count() <= FIELD_MAX_CHARS)
}

pub(super) fn search_text(skill: &Skill) -> String {
    let parts = [
        Some(skill.name.as_str()),
        skill.display_title.as_deref(),
        skill.description.as_deref(),
        skill.instructions.as_deref(),
    ];
    let joined = parts.into_iter().flatten().collect::<Vec<_>>().join("\n");
    joined.chars().take(EMBED_TEXT_MAX_CHARS).collect()
}

async fn read_limited(
    mut body: BoxStream<'_, Result<Bytes, BlobError>>,
    max: u64,
) -> Result<Bytes, SkillError> {
    let mut buf = BytesMut::new();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|_| SkillError::InvalidArchive(ZipError::Source))?;
        let total = u64::try_from(buf.len())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
        if total > max {
            return Err(SkillError::TooLarge);
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf.freeze())
}

impl<R, B, I, E, M, G> SkillService<R, B, I, E, M, G>
where
    R: SkillRepo,
    B: BlobStore,
    I: ArchiveInspector,
    E: Embedder,
    M: SearchModelSource,
    G: IdGen,
{
    pub fn new(
        deps: SkillDeps<R, B, I, E, M, G>,
        snapshot: SnapshotHandle,
        embed_timeout: Duration,
    ) -> SkillService<R, B, I, E, M, G> {
        SkillService {
            repo: deps.repo,
            blobs: deps.blobs,
            inspector: deps.inspector,
            embedder: deps.embedder,
            models: deps.models,
            ids: deps.ids,
            snapshot,
            embed_timeout,
        }
    }

    fn actor_of(&self, caller: &Principal) -> Actor {
        Actor {
            subject: caller.subject.clone(),
            audit_id: principal_id(caller).unwrap_or_default(),
        }
    }

    fn audit(&self, caller: &Principal) -> litellm_ports::tenancy::AuditEntry {
        audit_entry(&self.actor_of(caller), EventId::new(self.ids.ulid()))
    }

    pub async fn create(
        &self,
        caller: &Principal,
        upload: SkillUpload<'_>,
    ) -> Result<Skill, SkillError> {
        let owner = principal_id(caller).ok_or(SkillError::NoOwner)?;
        let fields_ok = printable(&upload.name, NAME_MAX_CHARS)
            && optional_text(&upload.display_title)
            && optional_text(&upload.description)
            && optional_text(&upload.instructions);
        if !fields_ok {
            return Err(SkillError::InvalidField);
        }
        let bytes = read_limited(upload.body, MAX_ZIP_BYTES).await?;
        let limits = ZipLimits {
            max_archive_bytes: MAX_ZIP_BYTES,
            max_unpacked_bytes: MAX_ZIP_BYTES,
            max_files: MAX_SKILL_FILES,
            max_ratio: MAX_SKILL_RATIO,
            ratio_floor_bytes: SKILL_RATIO_FLOOR_BYTES,
        };
        let report = self
            .inspector
            .inspect_zip(
                stream::once(std::future::ready(Ok(bytes.clone()))).boxed(),
                limits,
            )
            .await
            .map_err(SkillError::InvalidArchive)?;
        let has_instructions = upload
            .instructions
            .as_ref()
            .is_some_and(|text| !text.trim().is_empty());
        if !(report.has_skill_md || report.has_readme || has_instructions) {
            return Err(SkillError::MissingContent);
        }
        let reference = self
            .blobs
            .put(
                caller.team,
                stream::once(std::future::ready(Ok(bytes))).boxed(),
                MAX_ZIP_BYTES,
            )
            .await
            .map_err(|error| match error {
                BlobError::TooLarge { .. } => SkillError::TooLarge,
                other => {
                    tracing::error!(event = "skill_blob_failed", error = %other);
                    SkillError::Unavailable
                }
            })?;
        let new = NewSkill {
            org: caller.org,
            team: caller.team,
            owner_principal: owner,
            name: upload.name,
            display_title: upload.display_title,
            description: upload.description,
            instructions: upload.instructions,
            archive: SkillArchive {
                blob: reference.id,
                sha256: reference
                    .sha256
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect(),
                size: reference.size,
            },
        };
        let id = SkillId::new(self.ids.ulid());
        let created = match self
            .repo
            .create(&self.audit(caller), id, &new, MAX_ORG_SKILLS)
            .await
        {
            Ok(skill) => skill,
            Err(error) => {
                if let Err(cleanup) = self.blobs.delete(caller.team, reference.id).await {
                    tracing::error!(event = "skill_blob_cleanup_failed", error = %cleanup);
                }
                return Err(error.into());
            }
        };
        self.embed_owned(std::slice::from_ref(&created)).await;
        Ok(self.repo.get(created.id).await?.unwrap_or(created))
    }

    pub async fn get(&self, caller: &Principal, id: SkillId) -> Result<Skill, SkillError> {
        let skill = self.repo.get(id).await?.ok_or(SkillError::NotFound)?;
        if can_see(caller, &skill) {
            Ok(skill)
        } else {
            Err(SkillError::NotFound)
        }
    }

    pub async fn list(&self, caller: &Principal) -> Result<Vec<Skill>, SkillError> {
        Ok(self
            .repo
            .list_in_org(caller.org)
            .await?
            .into_iter()
            .filter(|skill| can_see(caller, skill))
            .collect())
    }

    /// The plaintext archive of a skill the caller can see.
    pub async fn archive(
        &self,
        caller: &Principal,
        id: SkillId,
    ) -> Result<BoxStream<'_, Result<Bytes, BlobError>>, SkillError> {
        let skill = self.get(caller, id).await?;
        let archive = skill.archive.ok_or(SkillError::NotFound)?;
        let team = skill.team.ok_or(SkillError::NotFound)?;
        Ok(self.blobs.open(team, archive.blob))
    }

    /// Lets the public index list the skill (or not). Only a platform-level admin may: whether a
    /// skill is published is the platform's decision, never its owner's. Anyone else is refused.
    pub async fn set_visibility(
        &self,
        caller: &Principal,
        id: SkillId,
        public: bool,
    ) -> Result<(), SkillError> {
        if !holds_role(&caller.subject, Role::PlatformAdmin, RoleScope::Platform) {
            return Err(SkillError::Forbidden);
        }
        self.repo.get(id).await?.ok_or(SkillError::NotFound)?;
        Ok(self
            .repo
            .set_public(&self.audit(caller), id, public)
            .await?)
    }

    pub async fn delete(&self, caller: &Principal, id: SkillId) -> Result<(), SkillError> {
        let skill = self.get(caller, id).await?;
        let removed = self.repo.delete(&self.audit(caller), skill.id).await?;
        if let (Some(archive), Some(team)) = (removed.archive, removed.team)
            && let Err(error) = self.blobs.delete(team, archive.blob).await
        {
            tracing::error!(event = "skill_blob_delete_failed", error = %error);
        }
        Ok(())
    }

    /// Embeds the skills that have no vector, as the system team of their owner (the platform's
    /// for a global skill), with the model of that owner organization. A skill that cannot be
    /// embedded stays out of the ranking and is tried again later.
    async fn embed_owned(&self, skills: &[Skill]) {
        let owners: BTreeSet<Option<OrgId>> = skills.iter().map(|s| s.owner_org).collect();
        for owner in owners {
            let Some(org) = owner else { continue };
            let model = match self.models.embedding_model(org).await {
                Ok(Some(model)) => model,
                Ok(None) => continue,
                Err(error) => {
                    tracing::error!(event = "skill_search_model_unreadable", %error);
                    continue;
                }
            };
            let missing: Vec<&Skill> = skills
                .iter()
                .filter(|skill| {
                    skill.owner_org == owner
                        && (skill.embedding.is_none()
                            || skill.embedding_model.as_deref() != Some(model.as_str()))
                })
                .collect();
            let snapshot = self.snapshot.load();
            let parent = match SubCallParent::system(
                &snapshot,
                owner,
                UsageOrigin::System,
                CancellationToken::new(),
                Instant::now() + self.embed_timeout * 4,
            ) {
                Ok(parent) => parent,
                Err(error) => {
                    tracing::warn!(event = "skill_embedding_unavailable", %error);
                    continue;
                }
            };
            for batch in missing.chunks(EMBED_BATCH) {
                let texts = batch.iter().map(|skill| search_text(skill)).collect();
                match self
                    .embedder
                    .embed(&parent, &model, texts, self.embed_timeout)
                    .await
                {
                    Ok(reply) if reply.vectors.len() == batch.len() => {
                        for (skill, vector) in batch.iter().zip(reply.vectors) {
                            if let Err(error) = self
                                .repo
                                .set_embedding(skill.id, skill.version, &model, &vector)
                                .await
                            {
                                tracing::error!(event = "skill_embedding_store_failed", %error);
                            }
                        }
                    }
                    Ok(_) => tracing::warn!(event = "skill_embedding_mismatch"),
                    Err(error) => tracing::warn!(event = "skill_embedding_failed", %error),
                }
            }
        }
    }

    /// The caller's visible skills ranked by cosine against `query`.
    pub async fn search(
        &self,
        caller: &Arc<Principal>,
        query: &str,
        top: usize,
    ) -> Result<Vec<SkillListing>, SkillError> {
        let model = self
            .models
            .embedding_model(caller.org)
            .await
            .map_err(|error| {
                tracing::error!(event = "skill_search_model_unreadable", %error);
                SkillError::Unavailable
            })?
            .ok_or(SkillError::SearchNotConfigured)?;
        let visible = self.list(caller).await?;
        self.embed_owned(&visible).await;
        let refreshed = self.list(caller).await?;
        let parent = SubCallParent {
            principal: Arc::clone(caller),
            request_id: None,
            origin: UsageOrigin::User,
            cancel: CancellationToken::new(),
            deadline: Instant::now() + self.embed_timeout,
        };
        let reply = self
            .embedder
            .embed(&parent, &model, vec![query.to_owned()], self.embed_timeout)
            .await
            .map_err(|error| match error {
                SubCallError::BudgetDenied(failure) => SkillError::Budget(failure),
                _ => SkillError::SearchUnavailable,
            })?;
        let vector = reply
            .vectors
            .into_iter()
            .next()
            .ok_or(SkillError::SearchUnavailable)?;
        let items: Vec<(SkillId, &[f32])> = refreshed
            .iter()
            .filter(|skill| skill.embedding_model.as_deref() == Some(model.as_str()))
            .filter_map(|skill| Some((skill.id, skill.embedding.as_deref()?)))
            .collect();
        let k = top.clamp(1, SKILL_SEARCH_TOP_K_MAX);
        let ranked = top_k(&vector, &items, k);
        Ok(ranked
            .into_iter()
            .filter_map(|(id, score)| {
                refreshed
                    .iter()
                    .find(|skill| skill.id == id)
                    .map(|skill| SkillListing {
                        skill: skill.clone(),
                        score: Some(score),
                    })
            })
            .collect())
    }
}

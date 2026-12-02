//! The administrator's view of hosted skills (design §8.23.4, resource `skills` of §8.23.26):
//! list, read, delete, and the public index switch. Authority is the management permission
//! `skills:read` / `skills:write` on the skill's organization, so platform administrators reach
//! every skill (global ones included) and organization administrators their own organization's;
//! owners and team administrators reach theirs through the data plane (`/v1/skills`). A skill the
//! actor may not read is `NotFound`. Only a platform administrator lists a skill in the public
//! index, as on the data plane: whether a skill is published is the platform's decision.

use std::future::Future;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, OrgId, SkillId};
use litellm_ports::blob::BlobStore;
use litellm_ports::clock::IdGen;
use litellm_ports::platform::{Skill, SkillAdminRepo, SkillRepo, SkillRepoError};
use litellm_ports::tenancy::Actor;

use crate::admin::tenancy::audit_entry;
use crate::platform::{admin_reach, allowed};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SkillAdminError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<SkillRepoError> for SkillAdminError {
    fn from(error: SkillRepoError) -> SkillAdminError {
        match error {
            SkillRepoError::NotFound => SkillAdminError::NotFound,
            SkillRepoError::DuplicateName | SkillRepoError::OrgFull => SkillAdminError::Unavailable,
            SkillRepoError::Db(detail) => {
                tracing::error!(event = "skill_store_failed", %detail);
                SkillAdminError::Unavailable
            }
        }
    }
}

pub trait SkillAdminFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<Skill>, SkillAdminError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: SkillId,
    ) -> impl Future<Output = Result<Skill, SkillAdminError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: SkillId,
    ) -> impl Future<Output = Result<(), SkillAdminError>> + Send;

    fn set_public(
        &self,
        actor: &Actor,
        id: SkillId,
        public: bool,
    ) -> impl Future<Output = Result<Skill, SkillAdminError>> + Send;
}

pub struct SkillAdmin<R, B, G> {
    repo: R,
    blobs: B,
    ids: G,
}

impl<R, B, G> SkillAdmin<R, B, G> {
    pub fn new(repo: R, blobs: B, ids: G) -> SkillAdmin<R, B, G> {
        SkillAdmin { repo, blobs, ids }
    }
}

fn can(actor: &Actor, action: Action, owner: Option<OrgId>) -> bool {
    allowed(actor, action, owner)
}

impl<R, B, G> SkillAdmin<R, B, G>
where
    R: SkillRepo + SkillAdminRepo,
    B: BlobStore,
    G: IdGen,
{
    /// The skill when the actor may read it; otherwise it does not exist for the actor.
    async fn readable(&self, actor: &Actor, id: SkillId) -> Result<Skill, SkillAdminError> {
        let skill = self.repo.get(id).await?.ok_or(SkillAdminError::NotFound)?;
        if can(actor, Action::Read(AdminResource::Skills), skill.owner_org) {
            Ok(skill)
        } else {
            Err(SkillAdminError::NotFound)
        }
    }
}

impl<R, B, G> SkillAdminFlows for SkillAdmin<R, B, G>
where
    R: SkillRepo + SkillAdminRepo + 'static,
    B: BlobStore + 'static,
    G: IdGen + 'static,
{
    async fn list(&self, actor: &Actor) -> Result<Vec<Skill>, SkillAdminError> {
        let reach = admin_reach(actor, AdminResource::Skills).ok_or(SkillAdminError::Forbidden)?;
        Ok(SkillAdminRepo::list_in(&self.repo, &reach).await?)
    }

    async fn get(&self, actor: &Actor, id: SkillId) -> Result<Skill, SkillAdminError> {
        self.readable(actor, id).await
    }

    async fn delete(&self, actor: &Actor, id: SkillId) -> Result<(), SkillAdminError> {
        let skill = self.readable(actor, id).await?;
        if !can(actor, Action::Write(AdminResource::Skills), skill.owner_org) {
            return Err(SkillAdminError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let removed = self.repo.delete(&audit, skill.id).await?;
        if let (Some(archive), Some(team)) = (removed.archive, removed.team)
            && let Err(error) = self.blobs.delete(team, archive.blob).await
        {
            tracing::error!(event = "skill_blob_delete_failed", error = %error);
        }
        Ok(())
    }

    async fn set_public(
        &self,
        actor: &Actor,
        id: SkillId,
        public: bool,
    ) -> Result<Skill, SkillAdminError> {
        let skill = self.readable(actor, id).await?;
        // A write on no organization is a platform administrator's alone.
        if !can(actor, Action::Write(AdminResource::Skills), None) {
            return Err(SkillAdminError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo.set_public(&audit, skill.id, public).await?;
        self.readable(actor, id).await
    }
}

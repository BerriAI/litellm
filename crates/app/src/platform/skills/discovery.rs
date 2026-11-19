//! The public skill index and archive download (design §8.23.4): no caller, only what an
//! organization chose to publish.

use bytes::Bytes;
use futures_util::stream::BoxStream;
use litellm_domain::ids::SkillId;
use litellm_domain::platform::limits::MAX_PUBLIC_SKILLS_INDEX;
use litellm_ports::blob::{BlobError, BlobStore};
use litellm_ports::clock::IdGen;
use litellm_ports::documents::ArchiveInspector;
use litellm_ports::platform::{SearchModelSource, Skill, SkillRepo};

use super::service::{SkillError, SkillService};
use crate::router::smart::Embedder;

impl<R, B, I, E, M, G> SkillService<R, B, I, E, M, G>
where
    R: SkillRepo,
    B: BlobStore,
    I: ArchiveInspector,
    E: Embedder,
    M: SearchModelSource,
    G: IdGen,
{
    /// The public skills of the global index, or of the organization named `org` when it
    /// publishes one, at most [`MAX_PUBLIC_SKILLS_INDEX`].
    pub async fn public_index(&self, org: Option<&str>) -> Result<Vec<Skill>, SkillError> {
        Ok(self.repo.public_index(org, MAX_PUBLIC_SKILLS_INDEX).await?)
    }

    /// The archive of a skill some public index lists; any other id is `NotFound`.
    pub async fn public_archive(
        &self,
        id: SkillId,
    ) -> Result<BoxStream<'_, Result<Bytes, BlobError>>, SkillError> {
        let skill = self.repo.listed(id).await?.ok_or(SkillError::NotFound)?;
        let archive = skill.archive.ok_or(SkillError::NotFound)?;
        let team = skill.team.ok_or(SkillError::NotFound)?;
        Ok(self.blobs.open(team, archive.blob))
    }
}

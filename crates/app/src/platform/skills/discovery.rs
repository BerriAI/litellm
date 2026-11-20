//! The public skill index and archive download (design §8.23.4): no caller, only what an
//! organization chose to publish.

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_domain::ids::SkillId;
use litellm_domain::platform::limits::{MAX_PUBLIC_SKILLS_INDEX, MAX_ZIP_BYTES};
use litellm_ports::blob::{BlobError, BlobStore};
use litellm_ports::clock::IdGen;
use litellm_ports::documents::ArchiveInspector;
use litellm_ports::platform::{SearchModelSource, Skill, SkillRepo};

use super::service::{SkillError, SkillService};
use crate::router::smart::Embedder;

/// Ends the stream with an error as soon as it carries more than `cap` bytes.
fn capped(
    stream: BoxStream<'_, Result<Bytes, BlobError>>,
    cap: u64,
) -> BoxStream<'_, Result<Bytes, BlobError>> {
    stream
        .scan((0u64, false), move |(sent, failed), item| {
            if *failed {
                return std::future::ready(None);
            }
            let out = match item {
                Ok(chunk) => {
                    *sent = sent.saturating_add(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
                    if *sent > cap {
                        *failed = true;
                        Err(BlobError::Source)
                    } else {
                        Ok(chunk)
                    }
                }
                Err(error) => {
                    *failed = true;
                    Err(error)
                }
            };
            std::future::ready(Some(out))
        })
        .boxed()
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
    /// The public skills of the global index, or of the organization named `org` when it
    /// publishes one, at most [`MAX_PUBLIC_SKILLS_INDEX`].
    pub async fn public_index(&self, org: Option<&str>) -> Result<Vec<Skill>, SkillError> {
        Ok(self.repo.public_index(org, MAX_PUBLIC_SKILLS_INDEX).await?)
    }

    /// The archive of a skill some public index lists, cut off with an error past its recorded size
    /// (and never past [`MAX_ZIP_BYTES`]); any other id is `NotFound`.
    pub async fn public_archive(
        &self,
        id: SkillId,
    ) -> Result<BoxStream<'_, Result<Bytes, BlobError>>, SkillError> {
        let skill = self.repo.listed(id).await?.ok_or(SkillError::NotFound)?;
        let archive = skill.archive.ok_or(SkillError::NotFound)?;
        let team = skill.team.ok_or(SkillError::NotFound)?;
        let cap = archive.size.min(MAX_ZIP_BYTES);
        Ok(capped(self.blobs.open(team, archive.blob), cap))
    }
}

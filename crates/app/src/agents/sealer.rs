//! Sealing of what an agent holds secret (design §8.23.7) under the data key of a system team: the
//! organization's `org-system` team for a private agent, the platform's for a global one.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_ports::blob::{ChunkSealer, SealFailure};
use litellm_ports::platform::AgentSealer;

use crate::auth::system_principal;
use crate::config::SnapshotHandle;

pub struct SystemTeamSealer<S> {
    inner: Arc<S>,
    snapshot: SnapshotHandle,
}

impl<S> Clone for SystemTeamSealer<S> {
    fn clone(&self) -> SystemTeamSealer<S> {
        SystemTeamSealer {
            inner: Arc::clone(&self.inner),
            snapshot: self.snapshot.clone(),
        }
    }
}

impl<S: ChunkSealer> SystemTeamSealer<S> {
    pub fn new(inner: Arc<S>, snapshot: SnapshotHandle) -> SystemTeamSealer<S> {
        SystemTeamSealer { inner, snapshot }
    }
}

impl<S: ChunkSealer> AgentSealer for SystemTeamSealer<S> {
    fn seal<'a>(
        &'a self,
        owner: Option<OrgId>,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<(TeamId, Vec<u8>), SealFailure>> {
        Box::pin(async move {
            let team = system_principal(&self.snapshot.load(), owner)
                .map_err(|_| SealFailure::Failed)?
                .team;
            let sealed = self.inner.seal(team, aad, plain).await?;
            Ok((team, sealed))
        })
    }

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        self.inner.open(team, aad, sealed)
    }
}

//! The session state of a complexity router profile (design §8.24.3, `lgw:cxs`): the tier the previous
//! turn of a session was classified to, which `classification_mode =
//! user_turn` replays on the continuation turns of an agent loop. The state is sealed under the
//! caller's team key with the team, the profile, the organization and the session as associated
//! data, so a session id another team of the same organization reuses opens to nothing: that is no
//! state, never an error and never a 409 (`session_state_lost` belongs to harness sessions). Its
//! life is the shortest of the affinity TTL and the organization and team retention; a zero
//! retention stores nothing. A store, a sealer or a retention source that fails is no state, and
//! the request is classified as if the session were new.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::cache::cache_ttl;
use litellm_domain::ids::{OrgId, RouterProfileId, TeamId};
use litellm_ports::blob::ChunkSealer;
use litellm_ports::cache::RetentionSource;
use litellm_ports::smart_state::SmartSession;
use serde::{Deserialize, Serialize};

/// What a turn leaves for the next one: a tier name, never content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionState {
    pub tier: String,
}

/// Who a state belongs to.
#[derive(Debug, Clone, Copy)]
pub struct SessionScope<'a> {
    pub profile: RouterProfileId,
    pub org: OrgId,
    pub team: TeamId,
    pub session: &'a str,
}

impl SessionScope<'_> {
    fn aad(&self) -> Vec<u8> {
        format!(
            "lgw:cxs:{}:{}:{}:{}",
            self.team, self.profile, self.org, self.session
        )
        .into_bytes()
    }
}

#[derive(Clone)]
pub struct SessionStates {
    store: Arc<dyn SmartSession>,
    sealer: Arc<dyn ChunkSealer>,
    retention: Arc<dyn RetentionSource>,
}

impl SessionStates {
    pub fn new(
        store: Arc<dyn SmartSession>,
        sealer: Arc<dyn ChunkSealer>,
        retention: Arc<dyn RetentionSource>,
    ) -> SessionStates {
        SessionStates {
            store,
            sealer,
            retention,
        }
    }

    /// The state of the session, or `None` when there is none or it cannot be read.
    pub async fn load(&self, scope: SessionScope<'_>) -> Option<SessionState> {
        let sealed = match self
            .store
            .get(scope.profile, scope.org, scope.session)
            .await
        {
            Ok(sealed) => sealed?,
            Err(error) => {
                tracing::warn!(event = "complexity_session_state_unreadable", %error);
                return None;
            }
        };
        match self.sealer.open(scope.team, &scope.aad(), &sealed).await {
            Ok(plain) => serde_json::from_slice(&plain).ok(),
            Err(error) => {
                tracing::debug!(
                    event = "complexity_session_state_not_openable",
                    %error,
                    "treated as no state"
                );
                None
            }
        }
    }

    /// Stores the state for the shortest of `configured` and the retention limits; nothing is
    /// stored when that is zero or any step fails.
    pub async fn save(&self, scope: SessionScope<'_>, state: &SessionState, configured: Duration) {
        let limits = match self.retention.limits(scope.org, scope.team).await {
            Ok(limits) => limits,
            Err(error) => {
                tracing::warn!(event = "complexity_session_retention_unreadable", %error);
                return;
            }
        };
        let Some(ttl) = cache_ttl(configured, &limits) else {
            return;
        };
        let Ok(plain) = serde_json::to_vec(state) else {
            return;
        };
        let sealed = match self.sealer.seal(scope.team, &scope.aad(), &plain).await {
            Ok(sealed) => sealed,
            Err(error) => {
                tracing::warn!(event = "complexity_session_seal_failed", %error);
                return;
            }
        };
        if let Err(error) = self
            .store
            .put(scope.profile, scope.org, scope.session, &sealed, ttl)
            .await
        {
            tracing::warn!(event = "complexity_session_state_unwritable", %error);
        }
    }
}

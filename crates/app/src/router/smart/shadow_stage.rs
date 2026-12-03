//! The replay body of a request of a shadowed target (design §8.24.7). The usage event the outbox
//! carries holds no body, so the pipeline hands the finished turn to [`ShadowStaging`], which seals
//! it under the team data key and keeps it on Redis for the shorter of 10 minutes and the team's
//! retention. A request whose retention is zero, whose log is masked or disabled, or whose body does
//! not fit is not staged; the consumer finds nothing and counts the request as withheld.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::cache::cache_ttl;
use litellm_domain::ids::{ModelGroupId, OrgId, RequestId, TeamId};
use litellm_domain::smart_routing::shadow::{
    Staged, StagedTurn, Surface, replayable, reply_text, sample,
};
use litellm_domain::usage::event::EventControls;
use litellm_ports::blob::ChunkSealer;
use litellm_ports::cache::RetentionSource;
use litellm_ports::shadow_evals::ActiveLeg;
use litellm_ports::smart_state::ShadowStage;
use rust_decimal::Decimal;
use serde_json::Value;

use super::shadow_jobs::ActiveLegs;
use crate::auth::Principal;

/// How long a staged turn lives at most; the team's retention can only shorten it.
pub const STAGE_TTL: Duration = Duration::from_secs(10 * 60);
/// The most a staged turn may weigh sealed: a larger turn is not staged.
pub const MAX_STAGED_BYTES: usize = 1024 * 1024;

/// Whether the request falls in the slice `leg` samples. The one place the formula is applied, so
/// that the pipeline's staging and the consumer's replay agree.
pub fn sampled(leg: &ActiveLeg, request: RequestId) -> bool {
    sample(
        &leg.id.to_string(),
        &request.to_string(),
        leg.shadow_percentage,
    )
}

/// A finished call of a caller, as the pipeline hands it over.
pub struct ShadowTurn {
    pub principal: Arc<Principal>,
    pub request_id: RequestId,
    pub controls: EventControls,
    pub staged: Staged,
}

/// What a call of a shadowed target keeps before it runs, because the call consumes its request.
pub struct PendingShadow {
    pub principal: Arc<Principal>,
    pub request_id: RequestId,
    pub controls: EventControls,
    pub surface: Surface,
    /// The chat-shaped request; `None` when the request has no chat form or was streamed.
    pub chat: Option<Value>,
    /// The model group the client named.
    pub requested_model: String,
    /// The router group that routed the call, when one did.
    pub router: Option<ModelGroupId>,
    pub tier: Option<String>,
    pub classifier_cost: Option<Decimal>,
}

impl PendingShadow {
    /// The turn to stage once the call is answered: the request and the real reply when both can
    /// be replayed and judged, otherwise the fact that they cannot, so the consumer counts it.
    /// `response` is `None` for a stream, whose text is not kept.
    pub fn into_turn(self, served_model: &str, response: Option<&Value>) -> ShadowTurn {
        let replay = self
            .chat
            .filter(replayable)
            .zip(response)
            .map(|(chat, response)| (chat, reply_text(self.surface, response)))
            .filter(|(_, reply)| !reply.is_empty());
        let staged = match replay {
            Some((chat, real_reply)) => Staged::Turn(Box::new(StagedTurn {
                chat,
                real_reply,
                requested_model: self.requested_model,
                router: self.router,
                served_model: served_model.to_owned(),
                tier: self.tier,
                classifier_cost: self.classifier_cost,
            })),
            None => Staged::Unjudgeable,
        };
        ShadowTurn {
            principal: self.principal,
            request_id: self.request_id,
            controls: self.controls,
            staged,
        }
    }
}

/// The pipeline's view of the shadow evaluation: nothing it does reaches the client, and a failure
/// of it is never the call's.
pub trait ShadowStaging: Send + Sync {
    /// Whether any active leg targets this caller, so the call keeps what staging needs.
    fn wants(&self, principal: &Principal) -> bool;

    fn stage<'a>(&'a self, turn: ShadowTurn) -> BoxFuture<'a, ()>;
}

/// Shadow evaluation switched off: nothing is staged.
pub struct NoShadowStaging;

impl ShadowStaging for NoShadowStaging {
    fn wants(&self, _: &Principal) -> bool {
        false
    }

    fn stage<'a>(&'a self, _: ShadowTurn) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
}

/// What the consumer reads back: the staged turn of a request, or why there is none.
pub trait StagedTurns: Send + Sync {
    /// `Ok(None)` when nothing is staged for the request (expired, never staged, or not this
    /// team's); `Err` when the store cannot be read.
    fn read<'a>(
        &'a self,
        org: OrgId,
        team: TeamId,
        request: RequestId,
    ) -> BoxFuture<'a, Result<Option<Staged>, StageUnavailable>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the staged replay body cannot be read")]
pub struct StageUnavailable;

/// Stages sealed turns on Redis.
pub struct SealedStaging {
    legs: Arc<ActiveLegs>,
    stage: Arc<dyn ShadowStage>,
    sealer: Arc<dyn ChunkSealer>,
    retention: Arc<dyn RetentionSource>,
}

impl SealedStaging {
    pub fn new(
        legs: Arc<ActiveLegs>,
        stage: Arc<dyn ShadowStage>,
        sealer: Arc<dyn ChunkSealer>,
        retention: Arc<dyn RetentionSource>,
    ) -> SealedStaging {
        SealedStaging {
            legs,
            stage,
            sealer,
            retention,
        }
    }

    /// Binds the ciphertext to the organization, the team and the request it is stored for.
    fn aad(org: OrgId, team: TeamId, request: RequestId) -> Vec<u8> {
        format!("lgw-shadow-stage-v1|{org}|{team}|{request}").into_bytes()
    }

    async fn put(&self, turn: ShadowTurn) {
        let principal = &turn.principal;
        let controls = &turn.controls;
        if controls.no_log || controls.mask_input || controls.mask_output {
            return;
        }
        let legs = self
            .legs
            .of_request(principal.key, principal.team, principal.user);
        if !legs.iter().any(|leg| sampled(leg, turn.request_id)) {
            return;
        }
        let limits = match self.retention.limits(principal.org, principal.team).await {
            Ok(limits) => limits,
            Err(error) => {
                tracing::warn!(team = %principal.team, %error, "retention unreadable; replay body not staged");
                return;
            }
        };
        let Some(ttl) = cache_ttl(STAGE_TTL, &limits) else {
            return;
        };
        let Ok(plain) = serde_json::to_vec(&turn.staged) else {
            return;
        };
        let aad = SealedStaging::aad(principal.org, principal.team, turn.request_id);
        let sealed = match self.sealer.seal(principal.team, &aad, &plain).await {
            Ok(sealed) if sealed.len() <= MAX_STAGED_BYTES => sealed,
            Ok(_) => {
                tracing::warn!(request = %turn.request_id, "replay body over its bound; not staged");
                return;
            }
            Err(_) => {
                tracing::warn!(request = %turn.request_id, "replay body could not be sealed; not staged");
                return;
            }
        };
        if let Err(error) = self
            .stage
            .set(principal.org, turn.request_id, &sealed, ttl)
            .await
        {
            tracing::warn!(request = %turn.request_id, %error, "replay body not staged");
        }
    }
}

impl ShadowStaging for SealedStaging {
    fn wants(&self, principal: &Principal) -> bool {
        self.legs
            .wants(principal.key, principal.team, principal.user)
    }

    fn stage<'a>(&'a self, turn: ShadowTurn) -> BoxFuture<'a, ()> {
        Box::pin(self.put(turn))
    }
}

impl StagedTurns for SealedStaging {
    fn read<'a>(
        &'a self,
        org: OrgId,
        team: TeamId,
        request: RequestId,
    ) -> BoxFuture<'a, Result<Option<Staged>, StageUnavailable>> {
        Box::pin(async move {
            let sealed = match self.stage.get(org, request).await {
                Ok(Some(sealed)) => sealed,
                Ok(None) => return Ok(None),
                Err(error) => {
                    tracing::warn!(%request, %error, "staged replay body unavailable");
                    return Err(StageUnavailable);
                }
            };
            let aad = SealedStaging::aad(org, team, request);
            let Ok(plain) = self.sealer.open(team, &aad, &sealed).await else {
                tracing::warn!(%request, "staged replay body is not this team's");
                return Ok(None);
            };
            match serde_json::from_slice(&plain) {
                Ok(staged) => Ok(Some(staged)),
                Err(_) => {
                    tracing::warn!(%request, "staged replay body is unreadable");
                    Ok(None)
                }
            }
        })
    }
}

//! What the adaptive router learns from the calls it routed (design §8.24.4): signals read from the
//! finished turn teach the cell of the model that produced the reply they are about, and the
//! counters of the session are snapshotted for the state route.
//!
//! The context a turn needs of the one before it (what was said, the tool call signatures, the
//! turn count) lives on Redis under the profile, the organization and the session, sealed under
//! the team data key with the team and the key in the AAD. A session id a team of the same
//! organization reuses opens to nothing and is overwritten; a Redis that fails skips the learning
//! of that turn. The context lives 24 hours or the shortest retention of the team, and none is
//! kept when a retention is zero. Nothing here can fail the call it learns from.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::cache::cache_ttl;
use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::adaptive::request_type;
use litellm_domain::smart_routing::adaptive::signals::{
    MIN_MESSAGES_FOR_SIGNALS, Signals, Turn, detect_response_signals, push_tool_calls,
};
use litellm_domain::smart_routing::adaptive::turn::{reply_of, tool_results_of};
use litellm_domain::smart_routing::adaptive::{
    Attribution, FEEDBACK_CONTEXT_TTL_SECONDS, FeedbackContext, attribute,
};
use litellm_domain::smart_routing::rollup::bounded_session_id;
use litellm_domain::smart_routing::text::last_user_text;
use litellm_ports::adaptive::{AdaptiveStore, SessionWrite};
use litellm_ports::blob::ChunkSealer;
use litellm_ports::cache::RetentionSource;
use litellm_ports::smart_state::AdaptiveSessions;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::adaptive::AdaptiveAccumulator;
use super::hook::{SmartFeedback, SmartTurn};
use super::params::messages_of;

/// The most a remembered context may weigh sealed: a turn whose context is larger is not
/// remembered, so the next turn has no previous turn to be judged against.
pub const MAX_CONTEXT_BYTES: usize = 256 * 1024;

#[derive(Serialize, Deserialize)]
struct Stored {
    context: FeedbackContext,
    tool_history: Vec<String>,
}

/// Learns from the calls of adaptive routers.
pub struct AdaptiveFeedback<S> {
    store: S,
    sessions: Arc<dyn AdaptiveSessions>,
    sealer: Arc<dyn ChunkSealer>,
    retention: Arc<dyn RetentionSource>,
    accumulator: Arc<AdaptiveAccumulator>,
}

impl<S: AdaptiveStore> AdaptiveFeedback<S> {
    pub fn new(
        store: S,
        sessions: Arc<dyn AdaptiveSessions>,
        sealer: Arc<dyn ChunkSealer>,
        retention: Arc<dyn RetentionSource>,
        accumulator: Arc<AdaptiveAccumulator>,
    ) -> AdaptiveFeedback<S> {
        AdaptiveFeedback {
            store,
            sessions,
            sealer,
            retention,
            accumulator,
        }
    }

    async fn update(&self, turn: SmartTurn) {
        let Some(profile) = turn.router.router_profile_id else {
            return;
        };
        let session = session_of(&turn);
        let messages = messages_of(&turn.body);
        let text = last_user_text(&messages, usize::MAX);
        let kind = request_type::classify(text.as_deref().unwrap_or_default());
        if turn.status >= 400 {
            self.note_failure(profile, &turn, &session, kind).await;
            return;
        }
        let Ok(previous) = self.load(profile, &turn, &session).await else {
            return;
        };
        let reply = turn.response.as_ref().map(reply_of).unwrap_or_default();
        let this_turn = Turn {
            user_content: text,
            assistant_content: reply.assistant_content,
            tool_calls: reply.tool_calls,
            tool_results: tool_results_of(&turn.body),
            response_status: Some(turn.status),
        };
        let history = previous
            .as_ref()
            .map(|stored| stored.tool_history.clone())
            .unwrap_or_default();
        let attribution = attribute(
            previous.as_ref().map(|stored| &stored.context),
            &turn.served_group,
            kind,
            &this_turn,
            &history,
        );
        if messages.len() >= MIN_MESSAGES_FOR_SIGNALS {
            self.record(profile, &turn, &session, &attribution).await;
        }
        let mut tool_history = history;
        push_tool_calls(&mut tool_history, &this_turn.tool_calls);
        self.save(
            profile,
            &turn,
            &session,
            &Stored {
                context: attribution.next,
                tool_history,
            },
        )
        .await;
    }

    /// A call that failed at the upstream: exhaustion counts for the model that failed, and no
    /// reply was produced, so the context of the session is left as it was.
    async fn note_failure(
        &self,
        profile: RouterProfileId,
        turn: &SmartTurn,
        session: &str,
        kind: request_type::RequestType,
    ) {
        let outcome = Turn {
            response_status: Some(turn.status),
            ..Turn::default()
        };
        let signals = detect_response_signals(None, None, &[], &outcome);
        if !signals.any_fired() {
            return;
        }
        self.write_session(SessionWrite {
            profile,
            org: turn.principal.org,
            session_hash: session.to_owned(),
            model: turn.served_group.clone(),
            request_type: kind,
            signals,
            turns: 0,
            turn: 0,
            clean_credit_awarded: false,
            terminal_status: Some(turn.status),
        })
        .await;
    }

    async fn record(
        &self,
        profile: RouterProfileId,
        turn: &SmartTurn,
        session: &str,
        attribution: &Attribution,
    ) {
        for update in &attribution.cell_updates {
            self.accumulator
                .record(profile, update.request_type, &update.model, &update.signals);
        }
        for update in &attribution.session_updates {
            let turns = u32::from(update.model == turn.served_group);
            if turns == 0 && update.signals == Signals::default() {
                continue;
            }
            self.write_session(SessionWrite {
                profile,
                org: turn.principal.org,
                session_hash: session.to_owned(),
                model: update.model.clone(),
                request_type: update.request_type,
                signals: update.signals,
                turns,
                turn: attribution.next.turn_count,
                clean_credit_awarded: update.clean_credit_awarded,
                terminal_status: None,
            })
            .await;
        }
    }

    async fn write_session(&self, write: SessionWrite) {
        match self.store.record_session(&write).await {
            Ok(true) => {}
            Ok(false) => tracing::warn!(
                profile = %write.profile,
                model = %write.model,
                "an adaptive session snapshot named a model group the profile does not have"
            ),
            Err(error) => tracing::warn!(
                profile = %write.profile, %error,
                "adaptive session snapshot not written"
            ),
        }
    }

    /// The context the previous turn left. A session this team cannot open is no context at all;
    /// a Redis that fails is `Err`, and the turn is not learned from.
    async fn load(
        &self,
        profile: RouterProfileId,
        turn: &SmartTurn,
        session: &str,
    ) -> Result<Option<Stored>, ()> {
        let principal = &turn.principal;
        let sealed = match self.sessions.get(profile, principal.org, session).await {
            Ok(Some(sealed)) => sealed,
            Ok(None) => return Ok(None),
            Err(error) => {
                tracing::warn!(%profile, %error, "adaptive session context unavailable; turn not learned from");
                return Err(());
            }
        };
        let aad = aad_of(profile, turn, session);
        let opened = match self.sealer.open(principal.team, &aad, &sealed).await {
            Ok(plain) => plain,
            Err(_) => {
                tracing::debug!(%profile, "adaptive session context is not this team's; replaced");
                return Ok(None);
            }
        };
        match serde_json::from_slice(&opened) {
            Ok(stored) => Ok(Some(stored)),
            Err(_) => {
                tracing::warn!(%profile, "adaptive session context is unreadable; replaced");
                Ok(None)
            }
        }
    }

    async fn save(
        &self,
        profile: RouterProfileId,
        turn: &SmartTurn,
        session: &str,
        stored: &Stored,
    ) {
        let principal = &turn.principal;
        let limits = match self.retention.limits(principal.org, principal.team).await {
            Ok(limits) => limits,
            Err(error) => {
                tracing::warn!(team = %principal.team, %error, "retention unreadable; adaptive context not kept");
                return;
            }
        };
        let Some(ttl) = cache_ttl(Duration::from_secs(FEEDBACK_CONTEXT_TTL_SECONDS), &limits)
        else {
            return;
        };
        let Ok(plain) = serde_json::to_vec(stored) else {
            return;
        };
        let aad = aad_of(profile, turn, session);
        let sealed = match self.sealer.seal(principal.team, &aad, &plain).await {
            Ok(sealed) if sealed.len() <= MAX_CONTEXT_BYTES => sealed,
            Ok(_) => {
                tracing::warn!(%profile, "adaptive context over its bound; not kept");
                return;
            }
            Err(_) => {
                tracing::warn!(%profile, "adaptive context could not be sealed; not kept");
                return;
            }
        };
        if let Err(error) = self
            .sessions
            .set(profile, principal.org, session, &sealed, ttl)
            .await
        {
            tracing::warn!(%profile, %error, "adaptive session context not written");
        }
    }
}

impl<S: AdaptiveStore + 'static> SmartFeedback for AdaptiveFeedback<S> {
    fn learn<'a>(&'a self, turn: SmartTurn) -> BoxFuture<'a, ()> {
        Box::pin(self.update(turn))
    }
}

/// Binds the ciphertext to the team and to the key it is stored under.
fn aad_of(profile: RouterProfileId, turn: &SmartTurn, session: &str) -> Vec<u8> {
    format!(
        "lgw-adaptive-session-v1|{profile}|{}|{}|{session}",
        turn.principal.org, turn.principal.team
    )
    .into_bytes()
}

/// The session of a call: the id the client gave, bounded as the rollups bound it, else the digest
/// of the caller's identity and the first message of the conversation.
fn session_of(turn: &SmartTurn) -> String {
    if let Some(id) = turn.session_id.as_deref().filter(|id| !id.is_empty()) {
        return bounded_session_id(id);
    }
    let principal = &turn.principal;
    let identity = match (principal.key, principal.user) {
        (Some(key), _) => format!("key:{key}"),
        (None, Some(user)) => format!("user:{user}"),
        (None, None) => format!("team:{}", principal.team),
    };
    let first = first_message(&turn.body);
    hex::encode(Sha256::digest(format!("{identity}|{first}").as_bytes()))
}

fn first_message(body: &Value) -> String {
    if let Some(first) = body
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|messages| messages.first())
    {
        return first.to_string();
    }
    match body.get("input") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => items.first().map(Value::to_string).unwrap_or_default(),
        _ => String::new(),
    }
}

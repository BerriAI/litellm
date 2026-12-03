//! The semantic router's request path (§8.24.2): one embedding of the newest user turn, compared
//! with utterance vectors that were computed when the profile was saved. Any failure routes to
//! the profile's default target and never fails the request.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::decision::{Cause, ClassifierFailureReason};
use litellm_domain::smart_routing::profile::{RouterProfileConfig, SemanticCfg};
use litellm_domain::smart_routing::semantic::{DEFAULT_TOP_K, RouteVectors, decide};
use litellm_domain::smart_routing::text::{Message, last_user_text};
use litellm_ports::config::RouterProfileRow;
use litellm_ports::router_embeddings::{RouterEmbeddingStore, StoredVector};

use super::Embedder;
use super::hook::{SmartCtx, SmartError, SmartStrategy, StrategyDecision};
use crate::subcall::{SubCallError, SubCallParent};

pub struct SemanticRequest<'a> {
    pub profile: &'a RouterProfileRow,
    pub cfg: &'a SemanticCfg,
    pub messages: &'a [Message],
    pub parent: &'a SubCallParent,
    pub timeout: Duration,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SemanticOutcome {
    pub target: String,
    pub cause: Cause,
    pub classifier_model: String,
    pub failure: Option<ClassifierFailureReason>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SemanticError {
    #[error("the profile has no default target")]
    NoDefaultTarget,
}

enum Slot {
    Ready(u64, Arc<Vec<RouteVectors>>),
    Pending(u64, Instant),
}

enum Vectors {
    Ready(Arc<Vec<RouteVectors>>),
    Pending,
    Unreadable,
}

pub struct SemanticRouter<S, E> {
    store: S,
    embedder: E,
    slots: Mutex<HashMap<RouterProfileId, Slot>>,
    pending_recheck: Duration,
}

impl<S: RouterEmbeddingStore, E: Embedder> SemanticRouter<S, E> {
    /// `pending_recheck` is how long a profile whose vectors are not computed yet is left alone
    /// before the store is asked again.
    pub fn new(store: S, embedder: E, pending_recheck: Duration) -> SemanticRouter<S, E> {
        SemanticRouter {
            store,
            embedder,
            slots: Mutex::new(HashMap::new()),
            pending_recheck,
        }
    }

    pub async fn route(
        &self,
        request: SemanticRequest<'_>,
    ) -> Result<SemanticOutcome, SemanticError> {
        let default = request
            .profile
            .default_target
            .clone()
            .ok_or(SemanticError::NoDefaultTarget)?;
        let model = request.cfg.embedding_model.clone();
        let outcome = |cause, failure| SemanticOutcome {
            target: default.clone(),
            cause,
            classifier_model: model.clone(),
            failure,
        };
        let Some(text) = last_user_text(request.messages, request.cfg.max_input_chars) else {
            return Ok(outcome(Cause::SemanticNoMatch, None));
        };
        let routes = match self.vectors(request.profile, request.cfg).await {
            Vectors::Ready(routes) => routes,
            Vectors::Pending => return Ok(outcome(Cause::EmbeddingsPending, None)),
            Vectors::Unreadable => {
                return Ok(outcome(
                    Cause::SemanticError,
                    Some(ClassifierFailureReason::ClassifierError),
                ));
            }
        };
        let reply = self
            .embedder
            .embed(request.parent, &model, vec![text], request.timeout)
            .await;
        let query = match reply {
            Ok(reply) => reply.vectors.into_iter().next(),
            Err(SubCallError::Timeout) => {
                return Ok(outcome(
                    Cause::SemanticError,
                    Some(ClassifierFailureReason::Timeout),
                ));
            }
            Err(_) => None,
        };
        let Some(query) = query else {
            return Ok(outcome(
                Cause::SemanticError,
                Some(ClassifierFailureReason::ClassifierError),
            ));
        };
        let decision = decide(&query, &routes, &default, DEFAULT_TOP_K);
        let failure = (decision.cause == Cause::SemanticError)
            .then_some(ClassifierFailureReason::ClassifierError);
        Ok(SemanticOutcome {
            target: decision.target,
            cause: decision.cause,
            classifier_model: model,
            failure,
        })
    }

    async fn vectors(&self, profile: &RouterProfileRow, cfg: &SemanticCfg) -> Vectors {
        match self.cached(profile.id, profile.version) {
            Some(Slot::Ready(_, routes)) => return Vectors::Ready(routes),
            Some(Slot::Pending(_, since)) if since.elapsed() < self.pending_recheck => {
                return Vectors::Pending;
            }
            _ => {}
        }
        let stored = match self.store.load(profile.id, profile.version).await {
            Ok(stored) => stored,
            Err(error) => {
                tracing::error!(event = "router_embeddings_unreadable", profile = %profile.id, %error);
                return Vectors::Unreadable;
            }
        };
        let expected: usize = cfg.routes.iter().map(|route| route.utterances.len()).sum();
        let slot = if stored.len() == expected && expected > 0 {
            Slot::Ready(profile.version, Arc::new(group(cfg, stored)))
        } else {
            tracing::warn!(
                event = "router_embeddings_pending",
                profile = %profile.id,
                version = profile.version
            );
            Slot::Pending(profile.version, Instant::now())
        };
        let result = match &slot {
            Slot::Ready(_, routes) => Vectors::Ready(Arc::clone(routes)),
            Slot::Pending(..) => Vectors::Pending,
        };
        self.slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(profile.id, slot);
        result
    }

    fn cached(&self, profile: RouterProfileId, version: u64) -> Option<Slot> {
        let slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        match slots.get(&profile)? {
            Slot::Ready(have, routes) if *have == version => {
                Some(Slot::Ready(*have, Arc::clone(routes)))
            }
            Slot::Pending(have, since) if *have == version => Some(Slot::Pending(*have, *since)),
            _ => None,
        }
    }
}

fn group(cfg: &SemanticCfg, stored: Vec<StoredVector>) -> Vec<RouteVectors> {
    cfg.routes
        .iter()
        .map(|route| RouteVectors {
            name: route.name.clone(),
            vectors: stored
                .iter()
                .filter(|row| row.route == route.name)
                .map(|row| row.vector.clone())
                .collect(),
            score_threshold: route.score_threshold,
        })
        .collect()
}

/// The semantic router as a strategy of step 0: its candidates are the routes and the default
/// target, and a matched route the caller may not use falls back to the default target.
pub struct SemanticStrategy<S, E> {
    router: SemanticRouter<S, E>,
    timeout: Duration,
}

impl<S: RouterEmbeddingStore, E: Embedder> SemanticStrategy<S, E> {
    /// `timeout` is how long the one embedding of the question may take.
    pub fn new(router: SemanticRouter<S, E>, timeout: Duration) -> SemanticStrategy<S, E> {
        SemanticStrategy { router, timeout }
    }
}

impl<S, E> SmartStrategy for SemanticStrategy<S, E>
where
    S: RouterEmbeddingStore + Send + Sync + 'static,
    E: Embedder + 'static,
{
    fn candidate_groups(&self, profile: &RouterProfileRow) -> Vec<String> {
        let routes = match &profile.config {
            Some(RouterProfileConfig::Semantic(cfg)) => {
                cfg.routes.iter().map(|route| route.name.clone()).collect()
            }
            _ => Vec::new(),
        };
        routes
            .into_iter()
            .chain(profile.default_target.clone())
            .collect()
    }

    fn route<'a>(
        &'a self,
        cx: &'a SmartCtx<'a>,
    ) -> BoxFuture<'a, Result<StrategyDecision, SmartError>> {
        Box::pin(async move {
            let RouterProfileConfig::Semantic(cfg) = cx.config else {
                return Err(SmartError::Config);
            };
            let parent = cx.parent(UsageOrigin::RouterEmbedding);
            let outcome = self
                .router
                .route(SemanticRequest {
                    profile: cx.profile,
                    cfg,
                    messages: cx.messages,
                    parent: &parent,
                    timeout: self.timeout,
                })
                .await
                .map_err(|_| SmartError::NoDefaultTarget)?;
            let default = cx
                .profile
                .default_target
                .as_deref()
                .ok_or(SmartError::NoDefaultTarget)?;
            let (target, cause) = if cx.available(&outcome.target) {
                (outcome.target, outcome.cause)
            } else {
                (default.to_owned(), Cause::DefaultFallback)
            };
            let mut decision = StrategyDecision::to(target, cause);
            decision.classifier_model = Some(outcome.classifier_model);
            Ok(decision)
        })
    }
}

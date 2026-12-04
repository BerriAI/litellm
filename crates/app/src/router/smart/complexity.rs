//! The complexity router as a strategy of step 0 (design §8.24.3). The newest human ask is first
//! read by the rules that decide before a classifier is asked (the plan-mode floor when nothing
//! outranks it, keyword tier rules, the housekeeping sentinel, a held `user_turn` tier), else the
//! profile's classifier decides. The tier then goes through the fixed placement rules of
//! `domain::smart_routing::complexity::post` (escalation keyword, stall, plan-mode floor, context
//! window, modality, health) with the facts of the groups, and the adaptive soft floor may
//! replace the picked group by a model of a nearby tier. A classifier that cannot answer never
//! leaves the request unrouted; see [`classification`].
//!
//! The model classifiers (llm, capability, llm_v2, heuristic_first, hybrid, oss_classifier) run
//! only when the strategy was given [`Classifiers`]; without them, and for an `oss_classifier`
//! profile that names no `deployment_name`, a profile is unavailable and is never routed by a
//! classifier it was not configured with.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::adaptive::bandit::{SplitMix64, apply, prior};
use litellm_domain::smart_routing::adaptive::request_type;
use litellm_domain::smart_routing::complexity::heuristic_v1::HeuristicCfg;
use litellm_domain::smart_routing::complexity::post::{
    GroupFacts, KeywordRules, Ladder, PlaceError, PlaceInput, Placed, can_hold, contains_image,
    conversation_of, detect_stalled_task, escalation_keywords, housekeeping_sentinel,
    human_asks_newest_first, matched_escalation_keyword, newest_turn_ask, newest_turn_is_human_ask,
    place, plan_mode_sentinel, reminder_markers, tier_output_cap,
};
use litellm_domain::smart_routing::complexity::soft_floor::{self, SoftCandidate, SoftInput};
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::{
    ClassificationMode, ComplexityCfg, MaxTokensFromTier, RouterProfileConfig,
};
use litellm_domain::smart_routing::semantic::{DEFAULT_TOP_K, RouteVectors, decide};
use litellm_domain::smart_routing::tiers::{TierParams, TierTarget};
use litellm_ports::config::RouterProfileRow;

use serde_json::Value;
use ulid::Ulid;

use crate::auth::Principal;
use crate::config::Snapshot;
use crate::inference::PromptCacheObservations;

use self::classification::{Classified, Conversation, classify};
use self::classifier::Classifiers;
use self::facts::{Facts, RouteEnv, count_tokens, group_facts, output_ceiling, prompt_text};
use self::session::{SessionScope, SessionState, SessionStates};
use super::Embedder;
use super::adaptive::{AdaptiveCellSource, MODEL_HEADER, prefs_of};
use super::affinity::is_stand_in;
use super::hook::{SmartCtx, SmartError, SmartStrategy, StrategyDecision, resolve_target};

pub mod cache_aware;
pub mod classification;
pub mod classifier;
pub mod compaction;
pub mod facts;
pub mod session;

/// What a profile version compiles to, once.
struct Compiled {
    scorer: HeuristicCfg,
    rules: KeywordRules,
}

/// The embedding model and bound of the semantic keyword rules.
struct SemanticKeywords {
    embedder: Arc<dyn Embedder>,
    timeout: Duration,
}

/// The route vectors of each profile and keyword set version.
type KeywordVectors = HashMap<(RouterProfileId, u64), Arc<Vec<RouteVectors>>>;

pub struct ComplexityStrategy {
    classifiers: Option<Classifiers>,
    env: Option<RouteEnv>,
    sessions: Option<SessionStates>,
    adaptive: Option<Arc<dyn AdaptiveCellSource>>,
    semantic: Option<SemanticKeywords>,
    prompt_cache: Option<Arc<PromptCacheObservations>>,
    compiled: Mutex<HashMap<(RouterProfileId, u64), Arc<Compiled>>>,
    keyword_vectors: Mutex<KeywordVectors>,
    draws: Mutex<SplitMix64>,
}

impl Default for ComplexityStrategy {
    fn default() -> ComplexityStrategy {
        ComplexityStrategy {
            classifiers: None,
            env: None,
            sessions: None,
            adaptive: None,
            semantic: None,
            prompt_cache: None,
            compiled: Mutex::new(HashMap::new()),
            keyword_vectors: Mutex::new(HashMap::new()),
            draws: Mutex::new(SplitMix64(Ulid::new().random() as u64)),
        }
    }
}

impl ComplexityStrategy {
    pub fn new() -> ComplexityStrategy {
        ComplexityStrategy::default()
    }

    /// Serves the model classifiers through `classifiers`.
    pub fn with_classifiers(mut self, classifiers: Classifiers) -> ComplexityStrategy {
        self.classifiers = Some(classifiers);
        self
    }

    /// The health of deployments and the tokenizer the placement rules read. Without it every
    /// group's facts are unknown and no request is counted.
    pub fn with_env(mut self, env: RouteEnv) -> ComplexityStrategy {
        self.env = Some(env);
        self
    }

    /// Where `classification_mode = user_turn` keeps the previous tier of a session.
    pub fn with_sessions(mut self, sessions: SessionStates) -> ComplexityStrategy {
        self.sessions = Some(sessions);
        self
    }

    /// The learned cells the adaptive soft floor reads. A profile with `adaptive` and no source is
    /// unavailable.
    pub fn with_adaptive(mut self, cells: Arc<dyn AdaptiveCellSource>) -> ComplexityStrategy {
        self.adaptive = Some(cells);
        self
    }

    /// Embeds the rules of a profile with `semantic_keyword_matching`; without it those rules
    /// match nothing and the classifier decides.
    pub fn with_semantic_keywords(
        mut self,
        embedder: Arc<dyn Embedder>,
        timeout: Duration,
    ) -> ComplexityStrategy {
        self.semantic = Some(SemanticKeywords { embedder, timeout });
        self
    }

    /// The observations of what each deployment's prompt cache holds for a caller, read by
    /// `cache_aware_routing`. Without them no profile routes on cache cost.
    pub fn with_prompt_cache(
        mut self,
        observations: Arc<PromptCacheObservations>,
    ) -> ComplexityStrategy {
        self.prompt_cache = Some(observations);
        self
    }

    /// The scorer and keyword rules a profile version describes, compiled once.
    fn compiled(
        &self,
        profile: &RouterProfileRow,
        cfg: &ComplexityCfg,
    ) -> Result<Arc<Compiled>, SmartError> {
        let key = (profile.id, profile.version);
        if let Some(compiled) = self
            .compiled
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(compiled));
        }
        let compiled = Arc::new(Compiled {
            scorer: HeuristicCfg::from_profile(cfg).map_err(|_| SmartError::Config)?,
            rules: KeywordRules::compile(cfg.keyword_tier_rules.as_deref().unwrap_or(&[]))
                .map_err(|_| SmartError::Config)?,
        });
        let mut all = self.compiled.lock().unwrap_or_else(PoisonError::into_inner);
        all.retain(|(id, version), _| *id != profile.id || *version == profile.version);
        all.insert(key, Arc::clone(&compiled));
        Ok(compiled)
    }

    /// The tier a keyword rule forces: the most severe literal match, or with
    /// `semantic_keyword_matching` the tier whose keywords are nearest to the ask. A semantic match
    /// that cannot be made (no embedder, a failed call) is no match, and the classifier decides.
    async fn keyword_tier(
        &self,
        cx: &SmartCtx<'_>,
        cfg: &ComplexityCfg,
        compiled: &Compiled,
        ladder: &Ladder,
        ask: &str,
    ) -> Option<(String, Cause)> {
        let rules = cfg
            .keyword_tier_rules
            .as_deref()
            .filter(|r| !r.is_empty())?;
        if !cfg.semantic_keyword_matching {
            let (tier, _) = compiled.rules.lexical_override(ask, ladder)?;
            return Some((tier, Cause::LiteralKeywordMatch));
        }
        let tier = self.semantic_tier(cx, cfg, rules, ask).await?;
        ladder
            .severity(&tier)
            .map(|_| (tier, Cause::SemanticKeywordMatch))
    }

    async fn semantic_tier(
        &self,
        cx: &SmartCtx<'_>,
        cfg: &ComplexityCfg,
        rules: &[litellm_domain::smart_routing::profile::KeywordTierRule],
        ask: &str,
    ) -> Option<String> {
        let semantic = self.semantic.as_ref()?;
        let model = cfg.embedding_model.as_deref()?;
        let parent = cx.parent(UsageOrigin::RouterClassifier);
        let key = (cx.profile.id, cx.profile.version);
        let known = self
            .keyword_vectors
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        let routes = match known {
            Some(routes) => routes,
            None => {
                let keywords: Vec<String> = rules
                    .iter()
                    .flat_map(|rule| rule.keywords.iter().cloned())
                    .collect();
                let reply = semantic
                    .embedder
                    .embed(&parent, model, keywords.clone(), semantic.timeout)
                    .await
                    .inspect_err(|error| {
                        tracing::warn!(event = "semantic_keyword_rules_unavailable", %error);
                    })
                    .ok()?;
                if reply.vectors.len() != keywords.len() {
                    return None;
                }
                let mut vectors = reply.vectors.into_iter();
                let mut by_tier: BTreeMap<&str, Vec<Vec<f32>>> = BTreeMap::new();
                for rule in rules {
                    for _ in &rule.keywords {
                        by_tier
                            .entry(rule.tier.as_str())
                            .or_default()
                            .extend(vectors.next());
                    }
                }
                let routes = Arc::new(
                    by_tier
                        .into_iter()
                        .map(|(tier, vectors)| RouteVectors {
                            name: tier.to_owned(),
                            vectors,
                            score_threshold: Some(cfg.match_threshold as f32),
                        })
                        .collect::<Vec<_>>(),
                );
                let mut all = self
                    .keyword_vectors
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                all.retain(|(id, version), _| {
                    *id != cx.profile.id || *version == cx.profile.version
                });
                all.insert(key, Arc::clone(&routes));
                routes
            }
        };
        let query = semantic
            .embedder
            .embed(&parent, model, vec![ask.to_owned()], semantic.timeout)
            .await
            .inspect_err(|error| tracing::warn!(event = "semantic_keyword_match_failed", %error))
            .ok()?
            .vectors
            .into_iter()
            .next()?;
        let decision = decide(&query, &routes, "", DEFAULT_TOP_K);
        (decision.cause == Cause::SemanticMatch && !decision.target.is_empty())
            .then_some(decision.target)
    }

    /// The tier a `user_turn` session held from its previous turn, when this turn only continues
    /// an agent loop and that tier is still one of the profile's.
    async fn held_tier(
        &self,
        cx: &SmartCtx<'_>,
        cfg: &ComplexityCfg,
        ladder: &Ladder,
        messages: &[Value],
        markers: &[(String, String)],
    ) -> Option<String> {
        if cfg.classification_mode != ClassificationMode::UserTurn
            || newest_turn_is_human_ask(messages, markers)
        {
            return None;
        }
        let state = self.sessions.as_ref()?.load(scope_of(cx)?).await?;
        ladder.severity(&state.tier).map(|_| state.tier)
    }

    /// The adaptive soft floor: a bandit pick among the models near the placed tier, or `None`
    /// when it keeps the placement.
    async fn soft_pick(
        &self,
        cx: &SmartCtx<'_>,
        cfg: &ComplexityCfg,
        inputs: &SoftPick<'_>,
    ) -> Result<Option<(String, String)>, SmartError> {
        let source = self.adaptive.as_ref().ok_or(SmartError::Config)?;
        let tier = inputs.placed_tier;
        let pools = &inputs.place.pools;
        let kind = request_type::classify(inputs.ask);
        let stored = source.cells(cx.profile.id).await;
        let mut names: Vec<&String> = Vec::new();
        for pool in pools.values() {
            for name in pool {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        let candidates: Vec<SoftCandidate> = names
            .into_iter()
            .filter(|name| {
                let facts = inputs
                    .place
                    .facts
                    .get(*name)
                    .copied()
                    .unwrap_or(GroupFacts::UNKNOWN);
                facts.healthy
                    && inputs
                        .place
                        .needed_tokens
                        .is_none_or(|needed| can_hold(facts, needed, inputs.place.window_buffer))
            })
            .filter_map(|name| {
                let group = cx.resolve(name)?.group;
                let row = crate::router::group_row(cx.snapshot, cx.principal, group)?;
                let base = prior(&prefs_of(row.routing_preferences.as_ref()), kind).ok()?;
                let learned = stored
                    .iter()
                    .find(|cell| cell.request_type == kind && cell.model == *name);
                let cell =
                    learned.map_or(base, |cell| apply(base, cell.alpha_delta, cell.beta_delta));
                Some(SoftCandidate {
                    model: name.clone(),
                    cell,
                    observed: learned.is_some_and(|cell| cell.total_samples > 0),
                    tiers: pools
                        .iter()
                        .filter(|(_, pool)| pool.contains(name))
                        .map(|(tier, _)| tier.clone())
                        .collect(),
                })
            })
            .collect();
        let input = SoftInput {
            ladder: inputs.place.ladder,
            classified_tier: tier,
            eligible: cfg.adaptive_eligible,
            weights: &cfg.adaptive_weights,
            tier_distance_penalty: cfg.tier_distance_penalty,
            hard_floor: inputs.hard_floor,
            hard_ceiling: inputs.hard_ceiling,
        };
        let picked = {
            let mut draws = self.draws.lock().unwrap_or_else(PoisonError::into_inner);
            soft_floor::pick(&candidates, &input, &mut *draws).cloned()
        };
        Ok(picked.map(|candidate| {
            let nearest = candidate
                .tiers
                .iter()
                .min_by_key(|name| {
                    inputs
                        .place
                        .ladder
                        .severity(name)
                        .zip(inputs.place.ladder.severity(tier))
                        .map_or(usize::MAX, |(at, from)| at.abs_diff(from))
                })
                .cloned()
                .unwrap_or_else(|| tier.to_owned());
            (candidate.model, nearest)
        }))
    }
}

/// What the soft floor reads besides the placement input.
struct SoftPick<'a> {
    place: &'a PlaceInput<'a>,
    placed_tier: &'a str,
    ask: &'a str,
    hard_floor: Option<&'a str>,
    hard_ceiling: Option<&'a str>,
}

fn scope_of<'a>(cx: &'a SmartCtx<'_>) -> Option<SessionScope<'a>> {
    Some(SessionScope {
        profile: cx.profile.id,
        org: cx.principal.org,
        team: cx.principal.team,
        session: cx.session_id?,
    })
}

/// The groups of each tier the caller may use, in the order the profile lists them.
fn pools_of(
    cx: &SmartCtx<'_>,
    cfg: &ComplexityCfg,
    ladder: &Ladder,
) -> BTreeMap<String, Vec<String>> {
    ladder
        .names()
        .iter()
        .filter_map(|tier| {
            let mut pool: Vec<String> = Vec::new();
            for name in cfg.tiers.get(tier)?.model_names() {
                if cx.available(name) && !pool.iter().any(|known| known == name) {
                    pool.push(name.to_owned());
                }
            }
            Some((tier.clone(), pool))
        })
        .collect()
}

/// The overrides written beside `group` in the entry of `tier`.
fn params_of(cfg: &ComplexityCfg, tier: &str, group: &str) -> TierParams {
    fn find(target: &TierTarget, group: &str) -> Option<TierParams> {
        match target {
            TierTarget::Model(name) => (name == group).then(TierParams::default),
            TierTarget::Object { model_name, params } => (model_name == group).then_some(*params),
            TierTarget::Pool(entries) => entries.iter().find_map(|entry| find(entry, group)),
        }
    }
    cfg.tiers
        .get(tier)
        .and_then(|target| find(target, group))
        .unwrap_or_default()
}

/// The output caps the tiers write beside their models, any of which may be above the caller's.
fn explicit_output_caps(target: &TierTarget) -> Vec<u64> {
    match target {
        TierTarget::Model(_) => Vec::new(),
        TierTarget::Object { params, .. } => params.max_tokens.map(u64::from).into_iter().collect(),
        TierTarget::Pool(entries) => entries.iter().flat_map(explicit_output_caps).collect(),
    }
}

fn decision_of(placed: &Placed, classified: &Classified, params: TierParams) -> StrategyDecision {
    let mut decision = StrategyDecision::to(placed.group.clone(), placed.cause);
    decision.tier = placed.tier.clone();
    decision.classifier_model = classified.classifier_model.clone();
    decision.classifier_cost = classified.classifier_cost;
    decision.classifier_failure = classified.failure;
    decision.params = params;
    decision
}

impl SmartStrategy for ComplexityStrategy {
    fn candidate_groups(&self, profile: &RouterProfileRow) -> Vec<String> {
        let tiers = match &profile.config {
            Some(RouterProfileConfig::Complexity(cfg)) => cfg
                .tiers
                .values()
                .flat_map(|target| target.model_names().into_iter().map(str::to_owned))
                .collect(),
            _ => Vec::new(),
        };
        tiers
            .into_iter()
            .chain(profile.default_target.clone())
            .collect()
    }

    fn route<'a>(
        &'a self,
        cx: &'a SmartCtx<'a>,
    ) -> BoxFuture<'a, Result<StrategyDecision, SmartError>> {
        Box::pin(async move {
            let RouterProfileConfig::Complexity(cfg) = cx.config else {
                return Err(SmartError::Config);
            };
            let default =
                |classified: Option<&Classified>| -> Result<StrategyDecision, SmartError> {
                    let name = cx
                        .profile
                        .default_target
                        .as_deref()
                        .ok_or(SmartError::NoDefaultTarget)?;
                    let mut decision = StrategyDecision::to(name, Cause::DefaultModelFallback);
                    if let Some(classified) = classified {
                        decision.classifier_model = classified.classifier_model.clone();
                        decision.classifier_cost = classified.classifier_cost;
                        decision.classifier_failure = classified.failure;
                    }
                    Ok(decision)
                };
            let messages = conversation_of(cx.body);
            let markers = reminder_markers(cfg);
            let Some(ask) = human_asks_newest_first(&messages, &markers)
                .into_iter()
                .next()
            else {
                return default(None);
            };
            let compiled = self.compiled(cx.profile, cfg)?;
            let ladder = Ladder::of(cfg);
            let newest = newest_turn_ask(&messages, &markers);
            let keywords = escalation_keywords(cfg);
            let escalation = newest
                .as_deref()
                .and_then(|text| matched_escalation_keyword(text, &keywords))
                .is_some();
            let stalled = cfg.stall_escalation_enabled
                && detect_stalled_task(
                    &messages,
                    cfg.stall_escalation_window,
                    cfg.stall_escalation_repeat_threshold,
                );
            let plan_extra = cfg.plan_mode_patterns.as_deref().unwrap_or(&[]);
            let plan_floor = plan_mode_sentinel(cx.body, &messages, plan_extra, &markers)
                .and(cfg.plan_mode_min_tier.as_deref())
                .filter(|tier| ladder.severity(tier).is_some());

            let classified =
                if let Some(tier) = self.held_tier(cx, cfg, &ladder, &messages, &markers).await {
                    Classified::local(tier, Cause::UserTurnContinuation)
                } else if let Some(floor) = plan_floor.filter(|floor| ladder.floor_is_top(floor)) {
                    Classified::local(floor.to_owned(), Cause::PlanMode)
                } else if let Some((tier, cause)) =
                    self.keyword_tier(cx, cfg, &compiled, &ladder, &ask).await
                {
                    Classified::local(tier, cause)
                } else if let Some(tier) = cfg
                    .route_housekeeping_to_cheapest_tier
                    .then(|| {
                        let extra = cfg.housekeeping_patterns.as_deref().unwrap_or(&[]);
                        newest
                            .as_deref()
                            .and_then(|text| housekeeping_sentinel(text, extra))
                            .and_then(|_| ladder.cheapest_configured().map(str::to_owned))
                    })
                    .flatten()
                {
                    Classified::local(tier, Cause::Housekeeping)
                } else {
                    let conversation = Conversation {
                        text: &ask,
                        messages: &messages,
                    };
                    classify(
                        cx,
                        cfg,
                        self.classifiers.as_ref(),
                        &compiled.scorer,
                        &conversation,
                    )
                    .await?
                };
            let tier = match (classified.tier.as_deref(), plan_floor) {
                (Some(tier), _) => tier.to_owned(),
                (None, Some(floor)) => floor.to_owned(),
                (None, None) => return default(Some(&classified)),
            };

            let pools = pools_of(cx, cfg, &ladder);
            let default_group = cx
                .profile
                .default_target
                .as_deref()
                .filter(|name| cx.available(name));
            let mut group_facts_of: BTreeMap<String, Facts> = BTreeMap::new();
            for name in pools
                .values()
                .flatten()
                .map(String::as_str)
                .chain(default_group)
            {
                if !group_facts_of.contains_key(name)
                    && let Some(found) = group_facts(self.env.as_ref(), cx, name).await
                {
                    group_facts_of.insert(name.to_owned(), found);
                }
            }
            let facts: BTreeMap<String, GroupFacts> = group_facts_of
                .iter()
                .map(|(name, found)| (name.clone(), found.group))
                .collect();
            let needed_tokens = if cfg.enable_context_window_escalation {
                let smallest = facts.values().filter_map(|facts| facts.window).min();
                let text = prompt_text(cx.body, &messages);
                let may_not_fit = smallest.is_some_and(|window| {
                    u64::try_from(text.len()).unwrap_or(u64::MAX)
                        > (window as f64 * cfg.context_window_escalation_buffer).trunc() as u64
                });
                if may_not_fit {
                    count_tokens(self.env.as_ref(), text).await
                } else {
                    None
                }
            } else {
                None
            };
            let input = PlaceInput {
                ladder: &ladder,
                pools: &pools,
                facts: &facts,
                fallback_tier: cfg.fallback_tier.as_deref(),
                default_group,
                escalation_keyword: escalation,
                stalled,
                plan_floor,
                needed_tokens,
                window_buffer: cfg.context_window_escalation_buffer,
                has_images: contains_image(&messages),
                modality_routing: cfg.modality_routing,
            };
            let mut placed =
                place(&tier, classified.cause, &input).map_err(|error| match error {
                    PlaceError::NoImageCapableGroup | PlaceError::NoGroup => SmartError::Forbidden,
                })?;
            let mut headers = Vec::new();
            if cfg.adaptive
                && let Some(placed_tier) = placed.tier.clone()
            {
                let capability_decided = matches!(
                    classified.cause,
                    Cause::CapabilityClassifier | Cause::CapabilityClassifierFallback
                );
                let hard_floor = (placed.context_original_tier.is_some() || capability_decided)
                    .then_some(placed_tier.as_str())
                    .or(plan_floor);
                let hard_ceiling =
                    (classified.cause == Cause::Housekeeping).then_some(placed_tier.as_str());
                let inputs = SoftPick {
                    place: &input,
                    placed_tier: &placed_tier,
                    ask: &ask,
                    hard_floor,
                    hard_ceiling,
                };
                if let Some((model, model_tier)) = self.soft_pick(cx, cfg, &inputs).await? {
                    headers.push((MODEL_HEADER.to_owned(), model.clone()));
                    placed.group = model;
                    placed.tier = Some(model_tier);
                }
            }
            if let Some(observations) = self.prompt_cache.as_deref() {
                let selection = cache_aware::Selection {
                    cx,
                    env: self.env.as_ref(),
                    observations,
                    cfg,
                    ladder: &ladder,
                    pools: &pools,
                    facts: &group_facts_of,
                    has_images: input.has_images,
                };
                if let Some(switch) = cache_aware::cheaper_model(&selection, &placed).await {
                    placed.group = switch.group;
                    placed.tier = Some(switch.tier);
                    placed.cause = Cause::PromptCacheCost;
                }
            }
            let mut params = placed
                .tier
                .as_deref()
                .map(|tier| params_of(cfg, tier, &placed.group))
                .unwrap_or_default();
            if params.max_tokens.is_none() {
                let ceiling = group_facts_of
                    .get(&placed.group)
                    .and_then(|found| found.output_ceiling);
                params.max_tokens = tier_output_cap(
                    cfg.max_tokens_from_tier_model,
                    cx.caller_max_tokens,
                    ceiling,
                )
                .and_then(|cap| u32::try_from(cap).ok());
            }
            let rewritten_body = match (cfg.context_compaction.as_ref(), self.classifiers.as_ref())
            {
                (Some(compaction_cfg), Some(classifiers)) => {
                    let placed_facts = group_facts_of.get(&placed.group);
                    let candidates = self.candidate_groups(cx.profile);
                    let placement = compaction::Placement {
                        window: placed_facts.and_then(|found| found.group.window),
                        output: params
                            .max_tokens
                            .map(u64::from)
                            .or(cx.caller_max_tokens)
                            .or(placed_facts.and_then(|found| found.output_ceiling)),
                        candidates: &candidates,
                    };
                    compaction::compacted_body(
                        cx,
                        self.env.as_ref(),
                        classifiers,
                        compaction_cfg,
                        &placement,
                    )
                    .await
                }
                _ => None,
            };
            if cfg.classification_mode == ClassificationMode::UserTurn
                && !cx.dry_run
                && !is_stand_in(placed.cause)
                && let (Some(sessions), Some(scope), Some(held)) =
                    (self.sessions.as_ref(), scope_of(cx), placed.tier.as_ref())
            {
                let state = SessionState { tier: held.clone() };
                sessions
                    .save(
                        scope,
                        &state,
                        Duration::from_secs(cfg.session_affinity_ttl_seconds),
                    )
                    .await;
            }
            let mut decision = decision_of(&placed, &classified, params);
            decision.response_headers = headers;
            decision.rewritten_body = rewritten_body;
            Ok(decision)
        })
    }

    fn displaces_pin<'a>(
        &'a self,
        cx: &'a SmartCtx<'a>,
        pinned: &'a StrategyDecision,
    ) -> BoxFuture<'a, bool> {
        Box::pin(async move {
            let RouterProfileConfig::Complexity(cfg) = cx.config else {
                return false;
            };
            if !(cfg.modality_pin_override
                && cfg.modality_routing
                && contains_image(&conversation_of(cx.body)))
            {
                return false;
            }
            // A group whose facts are unknown, or that does not declare vision on every
            // deployment, takes no image (fail closed).
            !group_facts(self.env.as_ref(), cx, &pinned.target)
                .await
                .is_some_and(|found| found.group.accepts_images)
        })
    }

    fn output_allowance(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        profile: &RouterProfileRow,
        caller: Option<u64>,
    ) -> Option<u64> {
        let Some(RouterProfileConfig::Complexity(cfg)) = &profile.config else {
            return None;
        };
        let written = cfg.tiers.values().flat_map(explicit_output_caps);
        // The tier model's cap only lowers a caller's cap, so it can exceed the request only when the
        // caller sent none.
        let from_tier = (cfg.max_tokens_from_tier_model != MaxTokensFromTier::Off
            && caller.is_none())
        .then(|| {
            self.candidate_groups(profile)
                .iter()
                .filter_map(|name| resolve_target(snapshot, principal, name))
                .filter_map(|resolved| output_ceiling(snapshot, principal, &resolved))
                .collect::<Vec<u64>>()
        })
        .into_iter()
        .flatten();
        written.chain(from_tier).max()
    }

    fn tier_params(&self, config: &RouterProfileConfig, tier: &str) -> TierParams {
        match config {
            RouterProfileConfig::Complexity(cfg) => match cfg.tiers.get(tier) {
                Some(TierTarget::Object { params, .. }) => *params,
                _ => TierParams::default(),
            },
            _ => TierParams::default(),
        }
    }
}

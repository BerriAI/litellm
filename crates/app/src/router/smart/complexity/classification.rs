//! The classifier types of the complexity router, as one decision per request (design §8.24.3):
//! what `classifier_type` asks, which local verdicts are accepted without a model call, how a
//! classifier's answer becomes a tier, and what a failed classifier means. A classifier that
//! cannot answer never leaves the request unrouted: the profile's `classifier_fallback` (llm,
//! heuristic_first, hybrid) or the fail-closed tier of the classifier (capability, llm_v2) answers.

use litellm_domain::money::Money;
use litellm_domain::smart_routing::adaptive::request_type;
use litellm_domain::smart_routing::complexity::capability;
use litellm_domain::smart_routing::complexity::classify::{
    LocalOutcome, heuristic_first_decides, hybrid_decides,
};
use litellm_domain::smart_routing::complexity::fuse;
use litellm_domain::smart_routing::complexity::heuristic_v1::{self, HeuristicCfg};
use litellm_domain::smart_routing::complexity::post::{Ladder, contains_image, reminder_markers};
use litellm_domain::smart_routing::complexity::{oss, rubric, tier_predictor};
use litellm_domain::smart_routing::decision::{Cause, ClassifierFailureReason};
use litellm_domain::smart_routing::profile::{
    ClassifierFallback, ClassifierLlmCfg, ClassifierType, ComplexityCfg, LocalHeuristic,
    OssClassifierCfg,
};
use serde_json::{Value, json};

use super::classifier::{
    ClassifierFailure, ClassifierReply, ClassifierRequest, Classifiers, DecisionRequest,
    breaker_of, classifier_parent, context_payload,
};
use crate::router::smart::hook::{SmartCtx, SmartError};
use std::time::Duration;

/// What the classifier decided. `tier` is `None` when the profile's fallback is its default
/// target: no tier was decided and the strategy goes to the default.
#[derive(Debug, Clone, PartialEq)]
pub struct Classified {
    pub tier: Option<String>,
    pub cause: Cause,
    pub classifier_model: Option<String>,
    pub classifier_cost: Option<Money>,
    pub failure: Option<ClassifierFailureReason>,
}

impl Classified {
    pub(super) fn local(tier: impl Into<String>, cause: Cause) -> Classified {
        Classified {
            tier: Some(tier.into()),
            cause,
            classifier_model: None,
            classifier_cost: None,
            failure: None,
        }
    }
}

/// The request as the classifiers read it.
pub struct Conversation<'a> {
    /// The newest user text, reminder blocks removed.
    pub text: &'a str,
    pub messages: &'a [Value],
}

fn local_v1(text: &str, scorer: &HeuristicCfg) -> (String, Cause, LocalOutcome) {
    let (score, classified) = heuristic_v1::classify(text, scorer);
    let cause = if classified.reasoning_override {
        Cause::ReasoningOverride
    } else {
        Cause::HeuristicScorer
    };
    let outcome = LocalOutcome::Scored {
        score: score.total,
        signals: !score.signals().is_empty(),
    };
    (classified.tier.name().to_owned(), cause, outcome)
}

fn local_v2(
    cfg: &ComplexityCfg,
    ladder: &Ladder,
    text: &str,
) -> Result<(String, LocalOutcome), SmartError> {
    let artifact = tier_predictor::embedded().map_err(|_| SmartError::Config)?;
    let threshold = cfg.heuristic_v2_success_threshold;
    let prediction = artifact.predict(text, request_type::classify(text), threshold);
    let tier = ladder
        .names()
        .get(usize::from(prediction.required_tier).saturating_sub(1))
        .cloned()
        .ok_or(SmartError::Config)?;
    let outcome = LocalOutcome::Predicted {
        probabilities: prediction.probabilities,
        threshold: threshold.unwrap_or_else(|| artifact.routing_threshold()),
        predicted_tier: prediction.required_tier,
    };
    Ok((tier, outcome))
}

/// The local verdict of the profile's `local_heuristic` (heuristic_first and hybrid) or of its
/// classifier type (the local classifiers themselves).
fn local_verdict(
    cfg: &ComplexityCfg,
    ladder: &Ladder,
    scorer: &HeuristicCfg,
    conversation: &Conversation<'_>,
    version2: bool,
) -> Result<(String, Cause, LocalOutcome), SmartError> {
    if version2 {
        let (tier, outcome) = local_v2(cfg, ladder, conversation.text)?;
        return Ok((tier, Cause::HeuristicV2, outcome));
    }
    Ok(local_v1(conversation.text, scorer))
}

fn llm_cfg(cfg: &ComplexityCfg) -> Result<&ClassifierLlmCfg, SmartError> {
    cfg.classifier_llm_config.as_ref().ok_or(SmartError::Config)
}

/// Runs the classifier the profile configures. `Err` only for a profile that cannot be served
/// (a missing section, a classifier type no contract exists for); a classifier that fails is an
/// answer, never an error.
pub async fn classify(
    cx: &SmartCtx<'_>,
    cfg: &ComplexityCfg,
    classifiers: Option<&Classifiers>,
    scorer: &HeuristicCfg,
    conversation: &Conversation<'_>,
) -> Result<Classified, SmartError> {
    let ladder = Ladder::of(cfg);
    let model = || classifiers.ok_or(SmartError::Config);
    match cfg.classifier_type {
        ClassifierType::Heuristic => {
            let (tier, cause, _) = local_v1(conversation.text, scorer);
            Ok(Classified::local(tier, cause))
        }
        ClassifierType::HeuristicV2 => {
            let (tier, _) = local_v2(cfg, &ladder, conversation.text)?;
            Ok(Classified::local(tier, Cause::HeuristicV2))
        }
        ClassifierType::Llm => {
            fallback_after(cx, cfg, model()?, scorer, conversation, &ladder, None).await
        }
        ClassifierType::HeuristicFirst | ClassifierType::Hybrid => {
            let llm = llm_cfg(cfg)?;
            let version2 = cfg.local_heuristic == Some(LocalHeuristic::HeuristicV2);
            let (tier, _, outcome) = local_verdict(cfg, &ladder, scorer, conversation, version2)?;
            let images = llm.vision.enabled && contains_image(conversation.messages);
            let (decided, cause) = match cfg.classifier_type {
                ClassifierType::HeuristicFirst => (
                    heuristic_first_decides(
                        &outcome,
                        &cfg.tier_boundaries,
                        ladder.severity(&tier).unwrap_or(usize::MAX),
                        cfg.heuristic_first_max_tier
                            .as_deref()
                            .and_then(|name| ladder.severity(name)),
                        images,
                    ),
                    Cause::HeuristicFirstShortCircuit,
                ),
                _ => (
                    hybrid_decides(
                        &outcome,
                        &cfg.tier_boundaries,
                        cfg.hybrid_boundary_margin,
                        images,
                    ),
                    Cause::HybridShortCircuit,
                ),
            };
            if decided {
                return Ok(Classified::local(tier, cause));
            }
            fallback_after(
                cx,
                cfg,
                model()?,
                scorer,
                conversation,
                &ladder,
                Some(version2),
            )
            .await
        }
        ClassifierType::Capability => capability_tier(cx, cfg, model()?, conversation).await,
        ClassifierType::LlmV2 => fuse_tier(cx, cfg, model()?, conversation).await,
        ClassifierType::OssClassifier => {
            oss_classified(cx, cfg, model()?, scorer, conversation, &ladder).await
        }
        ClassifierType::Custom => Err(SmartError::Config),
    }
}

/// The LLM tier classifier, and what the profile does when it cannot answer. `local_v2` is `Some`
/// for heuristic_first and hybrid, which fall back to the local heuristic they were configured
/// with; the plain `llm` type falls back to the v1 scorer.
async fn fallback_after(
    cx: &SmartCtx<'_>,
    cfg: &ComplexityCfg,
    classifiers: &Classifiers,
    scorer: &HeuristicCfg,
    conversation: &Conversation<'_>,
    ladder: &Ladder,
    local_v2_fallback: Option<bool>,
) -> Result<Classified, SmartError> {
    let llm = llm_cfg(cfg)?;
    match llm_tier(cx, cfg, llm, classifiers, conversation).await {
        Ok(classified) => Ok(classified),
        Err(failure) => stand_in(
            cfg,
            scorer,
            conversation,
            ladder,
            Failed {
                classifier: "llm",
                model: &llm.model,
                failure,
                local_v2: local_v2_fallback,
            },
        ),
    }
}

/// A model classifier that did not answer: its name, the model it asked, how it failed, and
/// whether the local heuristic to fall back to is the v2 one.
struct Failed<'a> {
    classifier: &'static str,
    model: &'a str,
    failure: ClassifierFailure,
    local_v2: Option<bool>,
}

/// What the profile does when its model classifier cannot answer: `classifier_fallback` names
/// the local heuristic or the default target.
fn stand_in(
    cfg: &ComplexityCfg,
    scorer: &HeuristicCfg,
    conversation: &Conversation<'_>,
    ladder: &Ladder,
    failed: Failed<'_>,
) -> Result<Classified, SmartError> {
    let Failed {
        classifier,
        model,
        failure,
        local_v2,
    } = failed;
    tracing::warn!(
        event = "classifier_failed",
        classifier,
        reason = ?failure.reason(),
        fallback = ?cfg.classifier_fallback,
    );
    match cfg.classifier_fallback {
        ClassifierFallback::DefaultModel => Ok(Classified {
            tier: None,
            cause: Cause::DefaultModelFallback,
            classifier_model: Some(model.to_owned()),
            classifier_cost: None,
            failure: Some(failure.reason()),
        }),
        ClassifierFallback::Heuristic => {
            let version2 = local_v2.unwrap_or(false);
            let (tier, _, _) = local_verdict(cfg, ladder, scorer, conversation, version2)?;
            Ok(Classified {
                tier: Some(tier),
                cause: Cause::ClassifierFallback,
                classifier_model: Some(model.to_owned()),
                classifier_cost: None,
                failure: Some(failure.reason()),
            })
        }
    }
}

fn oss_cfg(cfg: &ComplexityCfg) -> Result<&OssClassifierCfg, SmartError> {
    cfg.opensource_classifier_config
        .as_ref()
        .ok_or(SmartError::Config)
}

/// The `oss_classifier`: one SystemOne question to the group of `deployment_name`, and the
/// profile's `classifier_fallback` when it cannot answer. A profile without `deployment_name` is
/// unavailable: a direct call to a vendor needs credentials a profile does not carry, and a
/// platform credential is never used in its place.
async fn oss_classified(
    cx: &SmartCtx<'_>,
    cfg: &ComplexityCfg,
    classifiers: &Classifiers,
    scorer: &HeuristicCfg,
    conversation: &Conversation<'_>,
    ladder: &Ladder,
) -> Result<Classified, SmartError> {
    let oss = oss_cfg(cfg)?;
    let group = oss.deployment_name.as_deref().ok_or(SmartError::Config)?;
    match oss_tier(cx, cfg, oss, group, classifiers, conversation).await {
        Ok(classified) => Ok(classified),
        Err(failure) => stand_in(
            cfg,
            scorer,
            conversation,
            ladder,
            Failed {
                classifier: "oss",
                model: group,
                failure,
                local_v2: None,
            },
        ),
    }
}

/// The tier an `oss_classifier` chose. An answer that is not one of the profile's tier labels is
/// a failure, never a guess.
async fn oss_tier(
    cx: &SmartCtx<'_>,
    cfg: &ComplexityCfg,
    oss: &OssClassifierCfg,
    group: &str,
    classifiers: &Classifiers,
    conversation: &Conversation<'_>,
) -> Result<Classified, ClassifierFailure> {
    let markers = reminder_markers(cfg);
    let state = context_payload(cfg, conversation.messages, &markers);
    let request = DecisionRequest {
        group: group.to_owned(),
        body: oss::request_body(
            &state,
            oss.instructions
                .as_deref()
                .unwrap_or(oss::DEFAULT_INSTRUCTIONS),
            &oss::criteria(cfg),
        )
        .into_iter()
        .collect(),
        timeout: Duration::from_millis(u64::from(oss.timeout_ms)),
    };
    let breaker = breaker_of(
        cx,
        group,
        oss.circuit_breaker_enabled,
        oss.circuit_breaker_cooldown_seconds,
    );
    let reply = classifiers
        .decide(breaker.as_ref(), &classifier_parent(cx), &request)
        .await?;
    let tier = oss::tier_of(&reply.response, cfg).ok_or(ClassifierFailure::Error)?;
    Ok(Classified {
        tier: Some(tier),
        cause: Cause::JevClassifier,
        classifier_model: Some(group.to_owned()),
        classifier_cost: reply.cost,
        failure: None,
    })
}

fn request_of(
    cfg: &ComplexityCfg,
    llm: &ClassifierLlmCfg,
    conversation: &Conversation<'_>,
    system: String,
    response_format: Value,
    max_tokens: u32,
) -> ClassifierRequest {
    let markers = reminder_markers(cfg);
    let payload = context_payload(cfg, conversation.messages, &markers);
    let images = llm.vision.enabled.then(|| {
        newest_images(
            conversation.messages,
            usize::try_from(llm.vision.max_images).unwrap_or(usize::MAX),
        )
    });
    let user = match images {
        Some(parts) if !parts.is_empty() => {
            let mut content = vec![json!({ "type": "text", "text": payload })];
            content.extend(parts);
            Value::Array(content)
        }
        _ => Value::String(payload),
    };
    ClassifierRequest {
        group: llm.model.clone(),
        system,
        user,
        response_format: Some(response_format),
        max_tokens: Some(max_tokens),
        reasoning_effort: llm
            .reasoning_effort
            .and_then(|effort| serde_json::to_value(effort).ok()),
        timeout: Duration::from_millis(u64::from(llm.timeout_ms)),
    }
}

/// The image parts of the newest user message that has any, at most `limit`.
fn newest_images(messages: &[Value], limit: usize) -> Vec<Value> {
    messages
        .iter()
        .rev()
        .filter(|message| message.get("role").and_then(Value::as_str) == Some("user"))
        .find_map(|message| {
            let parts: Vec<Value> = message
                .get("content")
                .and_then(Value::as_array)?
                .iter()
                .filter(|part| part.get("type").and_then(Value::as_str) == Some("image_url"))
                .take(limit)
                .cloned()
                .collect();
            (!parts.is_empty()).then_some(parts)
        })
        .unwrap_or_default()
}

async fn ask(
    cx: &SmartCtx<'_>,
    llm: &ClassifierLlmCfg,
    classifiers: &Classifiers,
    request: &ClassifierRequest,
) -> Result<ClassifierReply, ClassifierFailure> {
    let breaker = breaker_of(
        cx,
        &llm.model,
        llm.circuit_breaker_enabled,
        llm.circuit_breaker_cooldown_seconds,
    );
    classifiers
        .call(breaker.as_ref(), &classifier_parent(cx), request)
        .await
}

/// The tier an `llm` classifier named. An answer that is not one of the profile's tier labels is
/// a failure, never a guess.
async fn llm_tier(
    cx: &SmartCtx<'_>,
    cfg: &ComplexityCfg,
    llm: &ClassifierLlmCfg,
    classifiers: &Classifiers,
    conversation: &Conversation<'_>,
) -> Result<Classified, ClassifierFailure> {
    let labels = rubric::wire_labels(cfg);
    let request = request_of(
        cfg,
        llm,
        conversation,
        rubric::system_prompt(cfg, llm),
        rubric::response_format(&labels),
        llm.max_tokens,
    );
    let reply = ask(cx, llm, classifiers, &request).await?;
    let answer = serde_json::from_str::<Value>(capability::extract_json(&reply.text))
        .ok()
        .and_then(|value| value.get("tier").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| reply.text.clone());
    let tier = rubric::resolve_label(cfg, &answer).ok_or(ClassifierFailure::Error)?;
    Ok(Classified {
        tier: Some(tier),
        cause: Cause::LlmClassifier,
        classifier_model: Some(llm.model.clone()),
        classifier_cost: reply.cost,
        failure: None,
    })
}

async fn capability_tier(
    cx: &SmartCtx<'_>,
    cfg: &ComplexityCfg,
    classifiers: &Classifiers,
    conversation: &Conversation<'_>,
) -> Result<Classified, SmartError> {
    let llm = llm_cfg(cfg)?;
    let capable = cfg
        .capability_classifier_config
        .as_ref()
        .ok_or(SmartError::Config)?;
    let request = request_of(
        cfg,
        llm,
        conversation,
        capability::system_prompt(capable.response_format),
        capability::response_format(capable.response_format),
        capable.max_output_tokens,
    );
    let verdict = ask(cx, llm, classifiers, &request).await.and_then(|reply| {
        let verdict =
            capability::parse_verdict(&reply.text).map_err(|_| ClassifierFailure::Error)?;
        Ok((verdict, reply.cost))
    });
    Ok(match verdict {
        Ok((verdict, cost)) => {
            let decision = capability::decide(&verdict, capable);
            let tier = if decision.use_efficient {
                &capable.efficient_tier
            } else {
                &capable.capable_tier
            };
            Classified {
                tier: Some(tier.clone()),
                cause: Cause::CapabilityClassifier,
                classifier_model: Some(llm.model.clone()),
                classifier_cost: cost,
                failure: None,
            }
        }
        Err(failure) => {
            tracing::warn!(
                event = "classifier_failed",
                classifier = "capability",
                reason = ?failure.reason(),
            );
            Classified {
                tier: Some(capable.capable_tier.clone()),
                cause: Cause::CapabilityClassifierFallback,
                classifier_model: Some(llm.model.clone()),
                classifier_cost: None,
                failure: Some(failure.reason()),
            }
        }
    })
}

async fn fuse_tier(
    cx: &SmartCtx<'_>,
    cfg: &ComplexityCfg,
    classifiers: &Classifiers,
    conversation: &Conversation<'_>,
) -> Result<Classified, SmartError> {
    let llm = llm_cfg(cfg)?;
    let v2 = cfg.llm_v2_config.as_ref().ok_or(SmartError::Config)?;
    let model_of = |tier: &str| {
        cfg.tiers
            .get(tier)
            .and_then(|target| target.model_names().first().copied())
            .map(str::to_owned)
    };
    let (Some(efficient), Some(capable)) =
        (model_of(&v2.efficient_tier), model_of(&v2.capable_tier))
    else {
        return Err(SmartError::Config);
    };
    let system =
        fuse::classifier_system_prompt(v2, &efficient, &capable).ok_or(SmartError::Config)?;
    let request = request_of(
        cfg,
        llm,
        conversation,
        system,
        fuse::response_format(v2.response_format),
        v2.max_output_tokens,
    );
    let verdict = ask(cx, llm, classifiers, &request).await.and_then(|reply| {
        let verdict = fuse::parse_verdict(&reply.text).map_err(|_| ClassifierFailure::Error)?;
        Ok((verdict, reply.cost))
    });
    Ok(match verdict {
        Ok((verdict, cost)) => {
            let decision = fuse::decide(&verdict, v2);
            let tier = if decision.use_efficient {
                &v2.efficient_tier
            } else {
                &v2.capable_tier
            };
            Classified {
                tier: Some(tier.clone()),
                cause: Cause::LlmV2Classifier,
                classifier_model: Some(llm.model.clone()),
                classifier_cost: cost,
                failure: None,
            }
        }
        Err(failure) => {
            tracing::warn!(
                event = "classifier_failed",
                classifier = "llm_v2",
                reason = ?failure.reason(),
            );
            Classified {
                tier: Some(v2.capable_tier.clone()),
                cause: Cause::LlmV2Fallback,
                classifier_model: Some(llm.model.clone()),
                classifier_cost: None,
                failure: Some(failure.reason()),
            }
        }
    })
}

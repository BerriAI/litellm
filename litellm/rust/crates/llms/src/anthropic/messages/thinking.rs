use litellm_host::raw_json;
use litellm_llms_types::{
    formats::{
        chat_completions::ReasoningEffort,
        messages::{
            AdaptiveThinking, ContextEdit, ContextManagement, DisabledThinking, EffortLevel,
            EnabledThinking, MessagesOptionalParams, MessagesRequest, OutputConfig, ThinkingConfig,
            ThinkingDisplay,
        },
    },
    recognized::{Recognized, is_one, python_str},
};
use litellm_python_compat::{
    BigInt, Value as PythonValue,
    json::{from_json, type_name as python_type_name},
    number,
    repr::repr,
    reprlib::reprlib,
    scalar::{python_number, python_value},
    truthy::truthy,
};
use serde_json::Value;

use crate::base_llm::messages::context::{
    MessagesModelCapabilities, ThinkingBudgets, ThinkingContext,
};
use crate::{
    Error,
    anthropic::common_utils::{accepts_effort, supports_effort_param},
};

pub const ANTHROPIC_MIN_THINKING_BUDGET_TOKENS: u64 = 1024;

fn budget_for_effort(budgets: &ThinkingBudgets, effort: ReasoningEffort) -> Option<u64> {
    match effort {
        ReasoningEffort::None => None,
        ReasoningEffort::Minimal => Some(budgets.minimal.max(ANTHROPIC_MIN_THINKING_BUDGET_TOKENS)),
        ReasoningEffort::Low => Some(budgets.low),
        ReasoningEffort::Medium => Some(budgets.medium),
        ReasoningEffort::High => Some(budgets.high),
        ReasoningEffort::Xhigh => Some(budgets.xhigh),
        ReasoningEffort::Max => Some(budgets.max),
    }
}

fn effort_for_budget(
    budgets: &ThinkingBudgets,
    budget_tokens: i64,
    capabilities: &MessagesModelCapabilities,
) -> EffortLevel {
    let reaches = |tier: u64| i128::from(budget_tokens) >= i128::from(tier);
    if reaches(budgets.xhigh) && capabilities.effort_tiers.xhigh {
        return EffortLevel::Xhigh;
    }
    if reaches(budgets.high) {
        return EffortLevel::High;
    }
    if reaches(budgets.medium) {
        return EffortLevel::Medium;
    }
    EffortLevel::Low
}

fn unmapped_effort(effort: &Value) -> Error {
    Error::InvalidRequest(crate::ErrorDetail::InvalidChoice {
        field: "reasoning effort",
        actual: repr(&from_json(effort.clone())),
        choices: vec!["minimal", "low", "medium", "high", "xhigh", "max", "none"],
    })
}

fn invalid_adaptive_effort(effort: &Value) -> Error {
    Error::InvalidRequest(crate::ErrorDetail::InvalidReasoningEffort {
        actual: repr(&from_json(effort.clone())),
    })
}

const NON_STRING_EFFORT_REASON: &str = "it is not a string. Send reasoning_effort as a level name such as 'high' to set a reasoning level.";
const NON_NUMERIC_BUDGET_REASON: &str =
    "it is not a number. Send budget_tokens as an integer to set a reasoning level.";

fn warn_dropped_reasoning(
    param: &str,
    value: &PythonValue,
    model: &str,
    reason: &str,
    drop_params_gated: bool,
) {
    let gate = if drop_params_gated {
        " (drop_params=True)"
    } else {
        ""
    };
    tracing::warn!(
        "Dropping {param}={} for model={}{gate} because {reason}",
        reprlib(value),
        repr(&PythonValue::Str(model.to_owned()))
    );
}

fn warn_non_string_reasoning_effort(effort: &Value, model: &str) {
    let value = python_value(effort);
    let requested = match &value {
        PythonValue::Str(_) => return,
        PythonValue::Dict(entries) => entries
            .iter()
            .find(|(key, _)| *key == PythonValue::Str("effort".to_owned()))
            .map(|(_, level)| level),
        other => Some(other),
    };
    if matches!(requested, None | Some(PythonValue::None)) {
        return;
    }
    warn_dropped_reasoning(
        "reasoning_effort",
        &value,
        model,
        NON_STRING_EFFORT_REASON,
        false,
    );
}

fn unsupported_effort(level: EffortLevel, model: &str) -> Error {
    Error::InvalidRequest(crate::ErrorDetail::UnsupportedValue {
        field: "effort",
        value: <&'static str>::from(level),
        model: model.into(),
    })
}

fn output_effort(effort: ReasoningEffort) -> Option<EffortLevel> {
    match effort {
        ReasoningEffort::None => None,
        ReasoningEffort::Minimal | ReasoningEffort::Low => Some(EffortLevel::Low),
        ReasoningEffort::Medium => Some(EffortLevel::Medium),
        ReasoningEffort::High => Some(EffortLevel::High),
        ReasoningEffort::Xhigh => Some(EffortLevel::Xhigh),
        ReasoningEffort::Max => Some(EffortLevel::Max),
    }
}

/// `cap_thinking_budget_to_max_tokens`, whose first comparison (`max_tokens <= 1024`) raises
/// `TypeError` for a `max_tokens` Python cannot order against an int, such as a string.
fn fit_budget_to_max_tokens(
    budget_tokens: u64,
    max_tokens: Option<&Recognized<u64>>,
) -> Result<Option<Recognized<u64>>, Error> {
    let max_tokens = match max_tokens {
        None => return Ok(Some(Recognized::Known(budget_tokens))),
        Some(Recognized::Known(max_tokens)) => *max_tokens,
        Some(Recognized::Unrecognized(other)) => {
            return fit_budget_to_python_number(budget_tokens, other);
        }
    };
    Ok((max_tokens > ANTHROPIC_MIN_THINKING_BUDGET_TOKENS)
        .then(|| Recognized::Known(budget_tokens.min(max_tokens - 1))))
}

fn enabled_thinking(budget_tokens: Recognized<u64>) -> ThinkingConfig {
    ThinkingConfig::Enabled(EnabledThinking {
        budget_tokens: Some(budget_tokens),
        ..EnabledThinking::default()
    })
}

fn fit_budget_to_python_number(
    budget_tokens: u64,
    max_tokens: &Value,
) -> Result<Option<Recognized<u64>>, Error> {
    let Some(max_tokens) = python_number(max_tokens) else {
        if max_tokens.is_null() {
            return Ok(Some(Recognized::Known(budget_tokens)));
        }
        return Err(Error::InvalidRequest(
            crate::ErrorDetail::UnorderableTypes {
                op: "<=",
                left: python_type_name(max_tokens),
                right: "int",
            },
        ));
    };
    if max_tokens <= ANTHROPIC_MIN_THINKING_BUDGET_TOKENS as f64 {
        return Ok(None);
    }
    if (budget_tokens as f64) < max_tokens {
        return Ok(Some(Recognized::Known(budget_tokens)));
    }
    Ok(Some(Recognized::Unrecognized(
        serde_json::Number::from_f64(max_tokens - 1.0)
            .map_or_else(|| Value::String(raw_json::encode("NaN")), Value::Number),
    )))
}

fn known_thinking(request: &MessagesRequest) -> Option<&ThinkingConfig> {
    request
        .params
        .thinking
        .as_ref()
        .and_then(Recognized::as_known)
}

fn known_effort(request: &MessagesRequest) -> Option<&Recognized<EffortLevel>> {
    request
        .params
        .output_config
        .as_ref()
        .and_then(Recognized::as_known)
        .and_then(|config| config.effort.as_ref())
        .filter(|effort| !matches!(effort, Recognized::Unrecognized(Value::Null)))
}

fn with_default_effort(
    output_config: Option<Recognized<OutputConfig>>,
    level: EffortLevel,
) -> Option<Recognized<OutputConfig>> {
    let config = match output_config {
        Some(Recognized::Known(config)) => config,
        _ => OutputConfig::default(),
    };
    Some(Recognized::Known(OutputConfig {
        effort: Some(config.effort.unwrap_or(Recognized::Known(level))),
        ..config
    }))
}

fn without_effort(
    output_config: Option<Recognized<OutputConfig>>,
) -> Option<Recognized<OutputConfig>> {
    let Some(Recognized::Known(config)) = output_config else {
        return output_config;
    };
    if config.effort.is_none() {
        return Some(Recognized::Known(config));
    }
    let residual = OutputConfig {
        effort: None,
        ..config
    };
    (!residual.is_empty()).then_some(Recognized::Known(residual))
}

fn legacy_reasoning_effort(
    effort: Option<&Recognized<EffortLevel>>,
) -> Result<ReasoningEffort, Error> {
    match effort {
        Some(Recognized::Known(level)) => Ok((*level).into()),
        Some(Recognized::Unrecognized(value)) if truthy(&from_json(value.clone())) => value
            .as_str()
            .and_then(|text| text.parse().ok())
            .ok_or_else(|| unmapped_effort(value)),
        None | Some(Recognized::Unrecognized(_)) => Ok(ReasoningEffort::Medium),
    }
}

fn is_clear_thinking_edit(edit: &Recognized<ContextEdit>) -> bool {
    match edit {
        Recognized::Known(ContextEdit::ClearThinking { .. }) => true,
        Recognized::Known(_) => false,
        Recognized::Unrecognized(value) => value
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|edit_type| edit_type.starts_with("clear_thinking_")),
    }
}

fn without_clear_thinking_edits(
    context_management: Option<Recognized<ContextManagement>>,
) -> Option<Recognized<ContextManagement>> {
    match context_management {
        Some(Recognized::Known(ContextManagement {
            edits: Some(Recognized::Known(edits)),
            extra,
        })) if edits.iter().any(is_clear_thinking_edit) => {
            let kept: Vec<_> = edits
                .into_iter()
                .filter(|edit| !is_clear_thinking_edit(edit))
                .collect();
            (!kept.is_empty() || !extra.is_empty()).then(|| {
                Recognized::Known(ContextManagement {
                    edits: Some(Recognized::Known(kept)),
                    extra,
                })
            })
        }
        other => other,
    }
}

fn has_clear_thinking_edit(request: &MessagesRequest) -> bool {
    matches!(
        &request.params.context_management,
        Some(Recognized::Known(ContextManagement {
            edits: Some(Recognized::Known(edits)),
            ..
        })) if edits.iter().any(is_clear_thinking_edit)
    )
}

fn warn_removed_clear_thinking_edit(
    had_edit: bool,
    effort_decided: bool,
    request: &MessagesRequest,
) {
    if !had_edit || has_clear_thinking_edit(request) {
        return;
    }
    let hint = if request.params.thinking.is_none() && !effort_decided {
        " If this model thinks by default, set model_info.thinking_on_by_default to true to keep the edit."
    } else {
        ""
    };
    tracing::warn!(
        "litellm removed the clear_thinking context-management edit for model {} because the request goes out with thinking off.{hint}",
        request.model
    );
}

#[derive(Clone, Copy)]
enum ThinkingOff {
    RequestedByClient,
    DroppedByLitellm,
}

fn edits_after_thinking_off(
    context_management: Option<Recognized<ContextManagement>>,
    off: ThinkingOff,
    context: &ThinkingContext,
) -> Option<Recognized<ContextManagement>> {
    let drops_edits = match off {
        ThinkingOff::RequestedByClient => context.drop_params,
        ThinkingOff::DroppedByLitellm => true,
    };
    if drops_edits && !context.keeps_clear_thinking_edits {
        without_clear_thinking_edits(context_management)
    } else {
        context_management
    }
}

fn with_thinking_off(
    params: MessagesOptionalParams,
    disabled: Option<DisabledThinking>,
    off: ThinkingOff,
    context: &ThinkingContext,
) -> MessagesOptionalParams {
    let capabilities = &context.capabilities;
    let effort_turns_thinking_off = matches!(
        params.reasoning_effort,
        Some(Recognized::Known(ReasoningEffort::None))
    );
    let still_thinks = capabilities.thinking_always_on
        || (disabled.is_none()
            && !effort_turns_thinking_off
            && capabilities.thinking_on_by_default);
    let context_management = if still_thinks {
        params.context_management
    } else {
        edits_after_thinking_off(params.context_management, off, context)
    };
    MessagesOptionalParams {
        thinking: disabled.map(|disabled| Recognized::Known(ThinkingConfig::Disabled(disabled))),
        context_management,
        ..params
    }
}

fn effort_none_thinking_off(thinking: Option<&Recognized<ThinkingConfig>>) -> ThinkingOff {
    match thinking {
        Some(Recognized::Known(ThinkingConfig::Enabled(_) | ThinkingConfig::Adaptive(_))) => {
            ThinkingOff::DroppedByLitellm
        }
        _ => ThinkingOff::RequestedByClient,
    }
}

fn without_thinking(
    params: MessagesOptionalParams,
    context: &ThinkingContext,
) -> MessagesOptionalParams {
    with_thinking_off(params, None, ThinkingOff::DroppedByLitellm, context)
}

pub fn without_dropped_thinking(
    request: MessagesRequest,
    context: &ThinkingContext,
) -> MessagesRequest {
    if effort_decides_thinking(&request, &context.capabilities) {
        return request;
    }
    let had_edit = has_clear_thinking_edit(&request);
    let effort_decided = request.params.reasoning_effort.is_some();
    let request = MessagesRequest {
        params: without_thinking(request.params, context),
        ..request
    };
    warn_removed_clear_thinking_edit(had_edit, effort_decided, &request);
    request
}

fn effort_decides_thinking(
    request: &MessagesRequest,
    capabilities: &MessagesModelCapabilities,
) -> bool {
    matches!(
        request.params.reasoning_effort,
        Some(Recognized::Known(effort)) if effort != ReasoningEffort::None
    ) || (known_effort(request).is_some()
        && !capabilities.supports_adaptive_thinking
        && !supports_effort_param(capabilities))
}

fn translate_reasoning_effort(
    request: MessagesRequest,
    context: &ThinkingContext,
) -> Result<MessagesRequest, Error> {
    let Some(reasoning_effort) = request.params.reasoning_effort else {
        return Ok(request);
    };
    let request = MessagesRequest {
        params: MessagesOptionalParams {
            reasoning_effort: None,
            ..request.params
        },
        ..request
    };
    let effort = match reasoning_effort {
        Recognized::Known(effort) => effort,
        Recognized::Unrecognized(value) if matches!(python_value(&value), PythonValue::Str(_)) => {
            return Err(if context.capabilities.supports_adaptive_thinking {
                invalid_adaptive_effort(&value)
            } else {
                unmapped_effort(&value)
            });
        }
        Recognized::Unrecognized(value) => {
            warn_non_string_reasoning_effort(&value, &request.model);
            return Ok(request);
        }
    };
    let (Some(level), Some(budget)) = (
        output_effort(effort),
        budget_for_effort(&context.budgets, effort),
    ) else {
        let off = effort_none_thinking_off(request.params.thinking.as_ref());
        if context.capabilities.thinking_always_on
            && context.capabilities.supports_between_tools_thinking
        {
            return Ok(MessagesRequest {
                params: MessagesOptionalParams {
                    thinking: Some(Recognized::Known(ThinkingConfig::BetweenTools(
                        DisabledThinking::default(),
                    ))),
                    output_config: None,
                    context_management: edits_after_thinking_off(
                        request.params.context_management,
                        off,
                        context,
                    ),
                    ..request.params
                },
                ..request
            });
        }
        if context.capabilities.thinking_always_on && !context.drop_params {
            return Err(Error::InvalidRequest(
                crate::ErrorDetail::UnsupportedParameter {
                    model: request.model.clone(),
                    param: "reasoning_effort".into(),
                    value: "none".into(),
                    hint: "This model cannot disable thinking. ".into(),
                },
            ));
        }
        let disabled = (context.capabilities.thinking_on_by_default
            && !context.capabilities.thinking_always_on)
            .then(DisabledThinking::default);
        return Ok(MessagesRequest {
            params: MessagesOptionalParams {
                output_config: None,
                ..with_thinking_off(request.params, disabled, off, context)
            },
            ..request
        });
    };
    let capabilities = &context.capabilities;
    if capabilities.supports_adaptive_thinking {
        if !accepts_effort(capabilities, level) {
            return Err(unsupported_effort(level, &request.model));
        }
        let adaptive = ThinkingConfig::adaptive(Some(ThinkingDisplay::Summarized));
        return Ok(MessagesRequest {
            params: MessagesOptionalParams {
                thinking: Some(
                    request
                        .params
                        .thinking
                        .unwrap_or(Recognized::Known(adaptive)),
                ),
                output_config: with_default_effort(request.params.output_config, level),
                ..request.params
            },
            ..request
        });
    }
    let Some(budget) = fit_budget_to_max_tokens(budget, request.params.max_tokens.as_ref())? else {
        tracing::warn!(
            "Dropping `thinking` mapped from reasoning_effort={} for model={}: max_tokens={} is too small to fit the minimum thinking budget.",
            <&'static str>::from(effort),
            request.model,
            request
                .params
                .max_tokens
                .as_ref()
                .map_or_else(|| "None".to_owned(), python_str)
        );
        if request.params.thinking.is_some() {
            return Ok(request);
        }
        return Ok(MessagesRequest {
            params: without_thinking(request.params, context),
            ..request
        });
    };
    let enabled = enabled_thinking(budget);
    Ok(MessagesRequest {
        params: MessagesOptionalParams {
            thinking: Some(
                request
                    .params
                    .thinking
                    .unwrap_or(Recognized::Known(enabled)),
            ),
            ..request.params
        },
        ..request
    })
}

fn disables_thinking(request: &MessagesRequest) -> bool {
    matches!(known_thinking(request), Some(ThinkingConfig::Disabled(_)))
}

fn goes_out_thinking(request: &MessagesRequest, capabilities: &MessagesModelCapabilities) -> bool {
    match known_thinking(request) {
        Some(ThinkingConfig::Enabled(_) | ThinkingConfig::Adaptive(_)) => true,
        Some(ThinkingConfig::Disabled(_) | ThinkingConfig::BetweenTools(_)) => false,
        None => capabilities.thinking_always_on || capabilities.thinking_on_by_default,
    }
}

fn edits_after_client_disabled_thinking(
    request: MessagesRequest,
    context: &ThinkingContext,
) -> MessagesRequest {
    if goes_out_thinking(&request, &context.capabilities) {
        return request;
    }
    MessagesRequest {
        params: MessagesOptionalParams {
            context_management: edits_after_thinking_off(
                request.params.context_management,
                ThinkingOff::RequestedByClient,
                context,
            ),
            ..request.params
        },
        ..request
    }
}

fn map_disabled_thinking(request: MessagesRequest, context: &ThinkingContext) -> MessagesRequest {
    if !disables_thinking(&request) || !context.capabilities.thinking_always_on {
        return request;
    }
    if context.capabilities.supports_between_tools_thinking {
        return MessagesRequest {
            params: MessagesOptionalParams {
                thinking: Some(Recognized::Known(ThinkingConfig::BetweenTools(
                    DisabledThinking::default(),
                ))),
                ..request.params
            },
            ..request
        };
    }
    if context.warns_dropped_disabled_thinking {
        tracing::warn!(
            "Dropping `thinking={{'type': 'disabled'}}` for model={}: thinking is always on for this model and cannot be disabled (the alternative is a provider 400). The model will still think adaptively, its response can contain thinking blocks, and those thinking tokens are billed as output tokens.",
            request.model
        );
    }
    MessagesRequest {
        params: MessagesOptionalParams {
            thinking: None,
            ..request.params
        },
        ..request
    }
}

/// `_numeric_budget_tokens`: Python reads any int, float (truncated) or int-parseable string
/// as a budget, and nothing else.
fn numeric_budget_tokens(budget: &Recognized<u64>) -> Option<i64> {
    let value = match budget {
        Recognized::Known(budget) => return Some(i64::try_from(*budget).unwrap_or(i64::MAX)),
        Recognized::Unrecognized(value) => value,
    };
    match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|float| float.trunc() as i64)),
        Value::String(text) => saturating_int(text),
        Value::Null | Value::Bool(_) | Value::Array(_) | Value::Object(_) => None,
    }
}

/// Python's `int(str)`, saturating at the `i64` bounds.
fn saturating_int(text: &str) -> Option<i64> {
    let value = number::int(text)?;
    Some(i64::try_from(&value).unwrap_or(if value < BigInt::from(0) {
        i64::MIN
    } else {
        i64::MAX
    }))
}

fn kept_display(
    display: Option<&Recognized<ThinkingDisplay>>,
    context: &ThinkingContext,
) -> Option<Recognized<ThinkingDisplay>> {
    match display? {
        Recognized::Known(ThinkingDisplay::Summarized | ThinkingDisplay::Omitted) => {
            display.cloned()
        }
        Recognized::Known(ThinkingDisplay::Updates) if context.keeps_display_updates => {
            display.cloned()
        }
        Recognized::Known(ThinkingDisplay::Updates) | Recognized::Unrecognized(_) => None,
    }
}

/// Keys Python's `carried_thinking_keys` keeps on the rebuilt adaptive config: the adaptive
/// keys always, and any other key unless `drop_params` is set.
fn carried_thinking_keys(
    extra: &serde_json::Map<String, Value>,
    context: &ThinkingContext,
) -> serde_json::Map<String, Value> {
    extra
        .iter()
        .filter(|(key, _)| key.as_str() == "block_binding" || !context.drop_params)
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// `AnthropicModelInfo.translate_legacy_thinking_for_adaptive_model_silently`.
fn translate_legacy_thinking_for_adaptive_model(
    request: MessagesRequest,
    context: &ThinkingContext,
) -> Result<MessagesRequest, Error> {
    let capabilities = &context.capabilities;
    if !capabilities.supports_adaptive_thinking || capabilities.supports_legacy_thinking {
        return Ok(request);
    }
    let Some(ThinkingConfig::Enabled(enabled)) = known_thinking(&request) else {
        return Ok(request);
    };
    let budget = match &enabled.budget_tokens {
        None => Some(0),
        Some(budget) => numeric_budget_tokens(budget),
    };
    if budget.is_none() && !context.drop_params {
        let actual = match &enabled.budget_tokens {
            Some(Recognized::Unrecognized(value)) => python_type_name(value),
            Some(Recognized::Known(_)) | None => "int",
        };
        return Err(Error::InvalidRequest(
            crate::ErrorDetail::NonNumericThinkingBudget { actual },
        ));
    }
    if let (None, Some(Recognized::Unrecognized(dropped))) = (budget, &enabled.budget_tokens) {
        warn_dropped_reasoning(
            "thinking.budget_tokens",
            &python_value(dropped),
            &request.model,
            NON_NUMERIC_BUDGET_REASON,
            true,
        );
    }
    let thinking = ThinkingConfig::Adaptive(AdaptiveThinking {
        display: kept_display(enabled.display.as_ref(), context),
        extra: carried_thinking_keys(&enabled.extra, context),
    });
    let output_config = match budget {
        Some(budget) => with_default_effort(
            request.params.output_config,
            effort_for_budget(&context.budgets, budget, capabilities),
        ),
        None => request.params.output_config,
    };
    Ok(MessagesRequest {
        params: MessagesOptionalParams {
            thinking: Some(Recognized::Known(thinking)),
            output_config,
            ..request.params
        },
        ..request
    })
}

fn translate_adaptive_effort_for_non_adaptive_model(
    request: MessagesRequest,
    context: &ThinkingContext,
) -> Result<MessagesRequest, Error> {
    let capabilities = &context.capabilities;
    if capabilities.supports_adaptive_thinking {
        return Ok(request);
    }
    let effort = known_effort(&request).cloned();
    let adaptive_thinking = matches!(known_thinking(&request), Some(ThinkingConfig::Adaptive(_)));
    if effort.is_none() && !adaptive_thinking {
        return Ok(request);
    }
    let level_accepted = match &effort {
        Some(Recognized::Known(level)) => accepts_effort(capabilities, *level),
        _ => true,
    };
    if supports_effort_param(capabilities) && (!adaptive_thinking || level_accepted) {
        if !adaptive_thinking {
            return Ok(request);
        }
        return Ok(MessagesRequest {
            params: without_thinking(request.params, context),
            ..request
        });
    }
    let budget = if capabilities.supports_reasoning {
        budget_for_effort(&context.budgets, legacy_reasoning_effort(effort.as_ref())?)
    } else {
        None
    };
    let thinking = match budget {
        Some(budget) => fit_budget_to_max_tokens(budget, request.params.max_tokens.as_ref())?
            .map(|budget| Recognized::Known(enabled_thinking(budget))),
        None => None,
    };
    if thinking.is_none() {
        tracing::warn!(
            "Dropping adaptive `thinking`/`output_config.effort` for model={}: the model does not support extended thinking, or max_tokens is too small to fit the minimum thinking budget.",
            request.model
        );
    }
    let params = MessagesOptionalParams {
        output_config: without_effort(request.params.output_config),
        ..request.params
    };
    Ok(MessagesRequest {
        params: match thinking {
            Some(_) => MessagesOptionalParams { thinking, ..params },
            None => without_thinking(params, context),
        },
        ..request
    })
}

pub(crate) fn drop_unsupported_effort(
    request: MessagesRequest,
    capabilities: &MessagesModelCapabilities,
) -> MessagesRequest {
    let rejected = |level: EffortLevel| !accepts_effort(capabilities, level);
    let drops_reasoning_effort = capabilities.supports_adaptive_thinking
        && matches!(
            &request.params.reasoning_effort,
            Some(Recognized::Known(effort)) if output_effort(*effort).is_some_and(rejected)
        );
    let reshaped_to_budget = !capabilities.supports_adaptive_thinking
        && matches!(known_thinking(&request), Some(ThinkingConfig::Adaptive(_)));
    let drops_output_effort = supports_effort_param(capabilities)
        && !reshaped_to_budget
        && matches!(known_effort(&request), Some(Recognized::Known(level)) if rejected(*level));
    MessagesRequest {
        params: MessagesOptionalParams {
            reasoning_effort: request
                .params
                .reasoning_effort
                .filter(|_| !drops_reasoning_effort),
            output_config: if drops_output_effort {
                without_effort(request.params.output_config)
            } else {
                request.params.output_config
            },
            ..request.params
        },
        ..request
    }
}

fn fit_client_budget_to_max_tokens(
    request: MessagesRequest,
    context: &ThinkingContext,
) -> Result<MessagesRequest, Error> {
    if !context.fits_client_thinking_budget {
        return Ok(request);
    }
    let (Some(ThinkingConfig::Enabled(enabled)), Some(Recognized::Known(max_tokens))) =
        (known_thinking(&request), request.params.max_tokens.as_ref())
    else {
        return Ok(request);
    };
    let Some(Recognized::Known(budget)) = enabled.budget_tokens else {
        return Ok(request);
    };
    let max_tokens = *max_tokens;
    let Some(fitted) = fit_budget_to_max_tokens(
        budget.max(ANTHROPIC_MIN_THINKING_BUDGET_TOKENS),
        Some(&Recognized::Known(max_tokens)),
    )?
    else {
        tracing::info!(
            "Dropping `thinking` for model={} (fit_thinking_budget_to_max_tokens=True): max_tokens={max_tokens} leaves no room for the minimum thinking budget of {ANTHROPIC_MIN_THINKING_BUDGET_TOKENS}.",
            request.model
        );
        return Ok(MessagesRequest {
            params: without_thinking(request.params, context),
            ..request
        });
    };
    if fitted == Recognized::Known(budget) {
        return Ok(request);
    }
    tracing::info!(
        "Fitting thinking.budget_tokens from {budget} to {} for model={} (fit_thinking_budget_to_max_tokens=True): the upstream requires {ANTHROPIC_MIN_THINKING_BUDGET_TOKENS} <= budget_tokens < max_tokens={max_tokens}.",
        python_str(&fitted),
        request.model
    );
    let thinking = ThinkingConfig::Enabled(EnabledThinking {
        budget_tokens: Some(fitted),
        ..enabled.clone()
    });
    Ok(MessagesRequest {
        params: MessagesOptionalParams {
            thinking: Some(Recognized::Known(thinking)),
            ..request.params
        },
        ..request
    })
}

fn drop_incompatible_temperature_for_thinking(
    request: MessagesRequest,
    context: &ThinkingContext,
) -> MessagesRequest {
    let pinned = request
        .params
        .temperature
        .as_ref()
        .is_some_and(|temperature| !is_one(temperature));
    let thinking_on = matches!(
        known_thinking(&request),
        Some(ThinkingConfig::Enabled(_) | ThinkingConfig::Adaptive(_))
    );
    let droppable = if context.capabilities.supports_adaptive_thinking {
        context.drop_params && thinking_on
    } else {
        thinking_on || known_effort(&request).is_some()
    };
    if !pinned || !droppable {
        return request;
    }
    MessagesRequest {
        params: MessagesOptionalParams {
            temperature: None,
            ..request.params
        },
        ..request
    }
}

pub fn translate_thinking(
    request: MessagesRequest,
    context: &ThinkingContext,
) -> Result<MessagesRequest, Error> {
    let had_edit = has_clear_thinking_edit(&request);
    let effort_decided = request.params.reasoning_effort.is_some();
    let request = translate_reasoning_effort(request, context)?;
    let client_disabled_thinking = disables_thinking(&request);
    let request = map_disabled_thinking(request, context);
    let request = translate_legacy_thinking_for_adaptive_model(request, context)?;
    let request = translate_adaptive_effort_for_non_adaptive_model(request, context)?;
    let request = fit_client_budget_to_max_tokens(request, context)?;
    let request = drop_incompatible_temperature_for_thinking(request, context);
    let request = if client_disabled_thinking {
        edits_after_client_disabled_thinking(request, context)
    } else {
        request
    };
    warn_removed_clear_thinking_edit(had_edit, effort_decided, &request);
    Ok(request)
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};

    use super::*;
    use crate::base_llm::messages::context::SupportedEffortTiers;

    const EFFORT_CHOICES: &str = "'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'none'";

    fn request(fields: Value) -> MessagesRequest {
        let mut body = serde_json::json!({"model": "claude", "messages": [{"role": "user", "content": "Hello"}]});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    }

    fn context(capabilities: MessagesModelCapabilities) -> ThinkingContext {
        ThinkingContext {
            capabilities,
            budgets: ThinkingBudgets::default(),
            ..ThinkingContext::default()
        }
    }

    fn translate(
        capabilities: MessagesModelCapabilities,
        fields: Value,
    ) -> Result<MessagesRequest, Error> {
        translate_thinking(request(fields), &context(capabilities))
    }

    fn translate_dropping_params(
        capabilities: MessagesModelCapabilities,
        fields: Value,
    ) -> Result<MessagesRequest, Error> {
        let context = ThinkingContext {
            drop_params: true,
            ..context(capabilities)
        };
        translate_thinking(request(fields), &context)
    }

    fn overridden_budgets(overrides: &[(&str, &str)]) -> ThinkingBudgets {
        let env = |name: &str| {
            overrides
                .iter()
                .find(|(tier, _)| {
                    name == format!("DEFAULT_REASONING_EFFORT_{tier}_THINKING_BUDGET")
                })
                .map(|(_, value)| value.to_string())
        };
        ThinkingBudgets::from_lookup(&env)
    }

    fn claude_code_payload(effort: &str, max_tokens: u64) -> Value {
        serde_json::json!({"max_tokens": max_tokens, "thinking": {"type": "adaptive"}, "output_config": {"effort": effort}})
    }

    fn with_temperature(fields: Value, temperature: f64) -> Value {
        let mut fields = fields;
        fields
            .as_object_mut()
            .unwrap()
            .insert("temperature".to_string(), serde_json::json!(temperature));
        fields
    }

    #[fixture]
    fn haiku_3_5() -> MessagesModelCapabilities {
        MessagesModelCapabilities::default()
    }

    #[fixture]
    fn haiku_4_5() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            supports_reasoning: true,
            ..Default::default()
        }
    }

    #[fixture]
    fn opus_4_5() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            supports_reasoning: true,
            supports_output_config: true,
            ..Default::default()
        }
    }

    #[fixture]
    fn sonnet_4_6() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            supports_reasoning: true,
            supports_adaptive_thinking: true,
            supports_legacy_thinking: true,
            supports_output_config: true,
            effort_tiers: SupportedEffortTiers {
                max: true,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[fixture]
    fn opus_4_7() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            supports_reasoning: true,
            supports_adaptive_thinking: true,
            supports_output_config: true,
            effort_tiers: SupportedEffortTiers {
                xhigh: true,
                max: true,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[fixture]
    fn fable_5_1() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            thinking_always_on: true,
            ..opus_4_7()
        }
    }

    #[fixture]
    fn sonnet_5() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            thinking_on_by_default: true,
            ..opus_4_7()
        }
    }

    #[fixture]
    fn newfamily_6() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            supports_reasoning: true,
            supports_adaptive_thinking: true,
            ..Default::default()
        }
    }

    #[rstest]
    #[case::minimal_maps_to_low(opus_4_7(), "minimal", "low")]
    #[case::low(opus_4_7(), "low", "low")]
    #[case::medium(opus_4_7(), "medium", "medium")]
    #[case::high(opus_4_7(), "high", "high")]
    #[case::xhigh_with_xhigh_tier(opus_4_7(), "xhigh", "xhigh")]
    #[case::max(opus_4_7(), "max", "max")]
    #[case::minimal_maps_to_low_on_4_6(sonnet_4_6(), "minimal", "low")]
    #[case::low_on_4_6(sonnet_4_6(), "low", "low")]
    #[case::max_without_max_tier_is_allowed_on_adaptive_models(newfamily_6(), "max", "max")]
    fn reasoning_effort_on_adaptive_model_becomes_summarized_adaptive_thinking_and_effort(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] reasoning_effort: &str,
        #[case] expected_effort: &str,
    ) {
        assert_eq!(
            translate(
                capabilities,
                serde_json::json!({"max_tokens": 1024, "reasoning_effort": reasoning_effort})
            ),
            Ok(request(serde_json::json!({
                "max_tokens": 1024,
                "thinking": {"type": "adaptive", "display": "summarized"},
                "output_config": {"effort": expected_effort}
            })))
        );
    }

    #[rstest]
    #[case::adaptive_shape_is_not_dropped_for_small_max_tokens(
        opus_4_7(),
        serde_json::json!({"max_tokens": 64, "reasoning_effort": "high"}),
        serde_json::json!({"max_tokens": 64, "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "high"}})
    )]
    #[case::caller_output_config_effort_wins(
        opus_4_7(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "low", "output_config": {"effort": "max"}}),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "max"}})
    )]
    #[case::caller_null_output_config_effort_is_kept(
        opus_4_7(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "low", "output_config": {"effort": null}}),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": null}})
    )]
    #[case::null_output_config_effort_is_not_an_effort_on_non_adaptive_model(
        opus_4_5(),
        serde_json::json!({"max_tokens": 1024, "temperature": 0.5, "output_config": {"effort": null}}),
        serde_json::json!({"max_tokens": 1024, "temperature": 0.5, "output_config": {"effort": null}})
    )]
    #[case::effort_merges_into_caller_output_config(
        opus_4_7(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "high", "output_config": {"format": {"type": "json_schema"}}}),
        serde_json::json!({
            "max_tokens": 1024,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"format": {"type": "json_schema"}, "effort": "high"}
        })
    )]
    #[case::non_object_output_config_is_replaced(
        opus_4_7(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "high", "output_config": "bogus"}),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "high"}})
    )]
    #[case::caller_thinking_and_output_config_win(
        sonnet_4_6(),
        serde_json::json!({
            "max_tokens": 16000,
            "reasoning_effort": "low",
            "thinking": {"type": "enabled", "budget_tokens": 8000},
            "output_config": {"effort": "high"}
        }),
        serde_json::json!({
            "max_tokens": 16000,
            "thinking": {"type": "enabled", "budget_tokens": 8000},
            "output_config": {"effort": "high"}
        })
    )]
    #[case::caller_legacy_thinking_is_then_translated_while_reasoning_effort_level_stays(
        opus_4_7(),
        serde_json::json!({"max_tokens": 16000, "reasoning_effort": "low", "thinking": {"type": "enabled", "budget_tokens": 8000}}),
        serde_json::json!({"max_tokens": 16000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}})
    )]
    #[case::caller_disabled_thinking_is_kept_then_omitted_on_always_on_model(
        fable_5_1(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "high", "thinking": {"type": "disabled"}}),
        serde_json::json!({"max_tokens": 1024, "output_config": {"effort": "high"}})
    )]
    #[case::non_adaptive_model_gets_no_output_config(
        opus_4_5(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "high"}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}})
    )]
    #[case::caller_thinking_wins_on_non_adaptive_model(
        opus_4_5(),
        serde_json::json!({"max_tokens": 16000, "reasoning_effort": "low", "thinking": {"type": "enabled", "budget_tokens": 8000}}),
        serde_json::json!({"max_tokens": 16000, "thinking": {"type": "enabled", "budget_tokens": 8000}})
    )]
    #[case::caller_thinking_survives_when_mapped_budget_cannot_fit(
        opus_4_5(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "low", "thinking": {"type": "enabled", "budget_tokens": 8000}}),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 8000}})
    )]
    #[case::missing_max_tokens_leaves_budget_uncapped(
        haiku_4_5(),
        serde_json::json!({"reasoning_effort": "high"}),
        serde_json::json!({"thinking": {"type": "enabled", "budget_tokens": 4096}})
    )]
    #[case::budget_below_max_tokens_is_kept(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 4097, "reasoning_effort": "high"}),
        serde_json::json!({"max_tokens": 4097, "thinking": {"type": "enabled", "budget_tokens": 4096}})
    )]
    #[case::budget_equal_to_max_tokens_is_capped(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 4096, "reasoning_effort": "high"}),
        serde_json::json!({"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 4095}})
    )]
    #[case::budget_above_max_tokens_is_capped(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 4000, "reasoning_effort": "xhigh"}),
        serde_json::json!({"max_tokens": 4000, "thinking": {"type": "enabled", "budget_tokens": 3999}})
    )]
    #[case::max_tokens_just_above_min_budget_caps_to_min_budget(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 1025, "reasoning_effort": "xhigh"}),
        serde_json::json!({"max_tokens": 1025, "thinking": {"type": "enabled", "budget_tokens": 1024}})
    )]
    #[case::max_tokens_at_min_budget_drops_thinking(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "xhigh"}),
        serde_json::json!({"max_tokens": 1024})
    )]
    #[case::pinned_temperature_is_dropped_after_thinking_is_synthesized(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "low", "temperature": 0}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 1024}})
    )]
    #[case::non_string_reasoning_effort_is_ignored(
        opus_4_7(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": 3, "thinking": {"type": "adaptive"}}),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "adaptive"}})
    )]
    #[case::unrecognized_thinking_is_forwarded(
        opus_4_5(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "high", "thinking": {"type": "future"}}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "future"}})
    )]
    #[case::caller_display_and_block_binding_survive_on_adaptive_model(
        opus_4_7(),
        serde_json::json!({
            "max_tokens": 1024,
            "reasoning_effort": "high",
            "thinking": {"type": "adaptive", "display": "omitted", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
        }),
        serde_json::json!({
            "max_tokens": 1024,
            "thinking": {"type": "adaptive", "display": "omitted", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            "output_config": {"effort": "high"}
        })
    )]
    fn reasoning_effort_is_translated(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] input: Value,
        #[case] expected: Value,
    ) {
        assert_eq!(translate(capabilities, input), Ok(request(expected)));
    }

    #[rstest]
    #[case::reasoning_effort_none(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "none"}),
        false
    )]
    #[case::reasoning_effort_high(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "high"}),
        true
    )]
    #[case::reasoning_effort_budget_cannot_fit(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "high"}),
        false
    )]
    #[case::caller_thinking_kept_when_budget_cannot_fit(
        haiku_4_5(),
        serde_json::json!({
            "max_tokens": 1024,
            "reasoning_effort": "high",
            "thinking": {"type": "enabled", "budget_tokens": 1000}
        }),
        true
    )]
    #[case::effort_model_drops_adaptive(opus_4_5(), claude_code_payload("high", 8192), false)]
    #[case::adaptive_model_keeps_adaptive(sonnet_4_6(), claude_code_payload("high", 8192), true)]
    #[case::non_reasoning_model(haiku_3_5(), claude_code_payload("high", 8192), false)]
    #[case::legacy_thinking_model(haiku_4_5(), claude_code_payload("high", 8192), true)]
    #[case::always_on_model_keeps_edit(
        fable_5_1(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "none"}),
        true
    )]
    #[case::default_thinking_model_drops_edit_when_effort_none_disables_thinking(
        sonnet_5(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "none"}),
        false
    )]
    #[case::default_thinking_model_keeps_edit_when_budget_cannot_fit(
        MessagesModelCapabilities { thinking_on_by_default: true, ..haiku_4_5() },
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "high"}),
        true
    )]
    #[case::adaptive_model_without_default_thinking_drops_edit(
        opus_4_7(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "none"}),
        false
    )]
    #[case::between_tools_model_drops_edit_when_effort_none_maps_to_between_tools(
        MessagesModelCapabilities { supports_between_tools_thinking: true, ..fable_5_1() },
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "none"}),
        false
    )]
    #[case::between_tools_model_drops_edit_when_disabled_thinking_maps_to_between_tools(
        MessagesModelCapabilities { supports_between_tools_thinking: true, ..fable_5_1() },
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}}),
        false
    )]
    #[case::optional_thinking_model_drops_edit_for_client_disabled_thinking(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}}),
        false
    )]
    #[case::default_thinking_model_drops_edit_for_client_disabled_thinking(
        sonnet_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}}),
        false
    )]
    #[case::optional_thinking_model_keeps_edit_when_effort_turns_disabled_thinking_back_on(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}, "output_config": {"effort": "high"}}),
        true
    )]
    fn clear_thinking_edit_is_kept_exactly_when_the_request_still_thinks(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] fields: Value,
        #[case] keeps_edit: bool,
    ) {
        let mut fields = fields;
        fields.as_object_mut().unwrap().insert(
            "context_management".into(),
            serde_json::json!({"edits": [{"type": "clear_thinking_20251015", "keep": "all"}, {"type": "clear_tool_uses_20250919"}]}),
        );
        let always_on = capabilities.thinking_always_on;
        let on_by_default = capabilities.thinking_on_by_default;
        let translated =
            serde_json::to_value(translate_dropping_params(capabilities, fields).unwrap()).unwrap();
        let edit_types: Vec<&str> = translated["context_management"]["edits"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|edit| edit["type"].as_str())
            .collect();
        let expected: &[&str] = if keeps_edit {
            &["clear_thinking_20251015", "clear_tool_uses_20250919"]
        } else {
            &["clear_tool_uses_20250919"]
        };
        assert_eq!(edit_types, expected);
        let still_thinks = match translated.get("thinking").map(|thinking| &thinking["type"]) {
            Some(thinking_type) if thinking_type == "between_tools" => false,
            Some(thinking_type) => always_on || thinking_type != "disabled",
            None => always_on || on_by_default,
        };
        assert_eq!(still_thinks, keeps_edit);
    }

    #[rstest]
    #[case::effort_none_on_default_thinking_model(
        sonnet_5(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "none"})
    )]
    #[case::effort_none_on_optional_thinking_model(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "none"})
    )]
    #[case::effort_none_mapped_to_between_tools(
        MessagesModelCapabilities { supports_between_tools_thinking: true, ..fable_5_1() },
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "none"})
    )]
    #[case::disabled_thinking_mapped_to_between_tools(
        MessagesModelCapabilities { supports_between_tools_thinking: true, ..fable_5_1() },
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}})
    )]
    #[case::disabled_thinking_on_optional_thinking_model(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}})
    )]
    fn client_turning_thinking_off_keeps_clear_thinking_edit_without_drop_params(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] fields: Value,
    ) {
        let mut fields = fields;
        let context_management =
            serde_json::json!({"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]});
        fields
            .as_object_mut()
            .unwrap()
            .insert("context_management".into(), context_management.clone());
        let translated = serde_json::to_value(translate(capabilities, fields).unwrap()).unwrap();
        assert_eq!(translated["context_management"], context_management);
    }

    #[rstest]
    #[case::adaptive_on_default_thinking_model(sonnet_5(), serde_json::json!({"type": "adaptive"}))]
    #[case::enabled_on_optional_thinking_model(
        haiku_4_5(),
        serde_json::json!({"type": "enabled", "budget_tokens": 2048})
    )]
    #[case::adaptive_mapped_to_between_tools(
        MessagesModelCapabilities { supports_between_tools_thinking: true, ..fable_5_1() },
        serde_json::json!({"type": "adaptive"})
    )]
    fn effort_none_overriding_requested_thinking_drops_clear_thinking_edit_without_drop_params(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] thinking: Value,
    ) {
        let translated = translate(
            capabilities,
            serde_json::json!({
                "max_tokens": 8192,
                "thinking": thinking,
                "reasoning_effort": "none",
                "context_management": {"edits": [
                    {"type": "clear_thinking_20251015", "keep": "all"},
                    {"type": "clear_tool_uses_20250919"},
                ]},
            }),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(translated).unwrap()["context_management"],
            serde_json::json!({"edits": [{"type": "clear_tool_uses_20250919"}]})
        );
    }

    #[rstest]
    #[case::only_clear_thinking_is_removed_whole(
        serde_json::json!({"edits": [{"type": "clear_thinking_20251015"}]}),
        None
    )]
    #[case::any_clear_thinking_version(
        serde_json::json!({"edits": [{"type": "clear_thinking_20990101"}, {"type": "compact_20260112"}]}),
        Some(serde_json::json!({"edits": [{"type": "compact_20260112"}]}))
    )]
    #[case::other_keys_kept(
        serde_json::json!({"edits": [{"type": "clear_thinking_20251015"}], "extra": 1}),
        Some(serde_json::json!({"edits": [], "extra": 1}))
    )]
    #[case::no_clear_thinking_untouched(
        serde_json::json!({"edits": []}),
        Some(serde_json::json!({"edits": []}))
    )]
    #[case::openai_list_untouched(
        serde_json::json!([{"type": "compaction"}]),
        Some(serde_json::json!([{"type": "compaction"}]))
    )]
    fn clear_thinking_edits_are_removed(
        #[case] context_management: Value,
        #[case] expected: Option<Value>,
    ) {
        let translated = translate_dropping_params(
            haiku_4_5(),
            serde_json::json!({"max_tokens": 8192, "reasoning_effort": "none", "context_management": context_management}),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(translated)
                .unwrap()
                .get("context_management")
                .cloned(),
            expected
        );
    }

    #[rstest]
    #[case::minimal_floors_at_min_budget("minimal", 1024)]
    #[case::low("low", 1024)]
    #[case::medium("medium", 2048)]
    #[case::high("high", 4096)]
    #[case::xhigh("xhigh", 8192)]
    #[case::max("max", 16384)]
    fn reasoning_effort_on_non_adaptive_model_uses_the_tier_budget(
        haiku_4_5: MessagesModelCapabilities,
        #[case] reasoning_effort: &str,
        #[case] expected_budget: u64,
    ) {
        assert_eq!(
            translate(
                haiku_4_5,
                serde_json::json!({"max_tokens": 32000, "reasoning_effort": reasoning_effort})
            ),
            Ok(request(serde_json::json!({
                "max_tokens": 32000,
                "thinking": {"type": "enabled", "budget_tokens": expected_budget}
            })))
        );
    }

    #[rstest]
    #[case::default_thinking(true, false, Some(serde_json::json!({"type": "disabled"}))) ]
    #[case::legacy(false, false, None)]
    fn none_disables_only_optional_default_thinking(
        #[case] thinking_on_by_default: bool,
        #[case] thinking_always_on: bool,
        #[case] thinking: Option<Value>,
    ) {
        let capabilities = MessagesModelCapabilities {
            thinking_on_by_default,
            thinking_always_on,
            ..opus_4_7()
        };
        let expected = match thinking {
            Some(thinking) => serde_json::json!({"max_tokens": 1024, "thinking": thinking}),
            None => serde_json::json!({"max_tokens": 1024}),
        };
        assert_eq!(
            translate(
                capabilities,
                serde_json::json!({"max_tokens": 1024, "reasoning_effort": "none"})
            ),
            Ok(request(expected))
        );
    }

    #[rstest]
    #[case::reject(false)]
    #[case::drop(true)]
    fn always_on_none_requires_drop_params(#[case] drop_params: bool) {
        let context = ThinkingContext {
            drop_params,
            capabilities: MessagesModelCapabilities {
                thinking_always_on: true,
                thinking_on_by_default: true,
                ..opus_4_7()
            },
            ..ThinkingContext::default()
        };
        let result = translate_thinking(
            request(serde_json::json!({"max_tokens": 1024, "reasoning_effort": "none"})),
            &context,
        );
        if drop_params {
            assert_eq!(result, Ok(request(serde_json::json!({"max_tokens": 1024}))));
        } else {
            assert!(matches!(
                result,
                Err(Error::InvalidRequest(
                    crate::ErrorDetail::UnsupportedParameter { .. }
                ))
            ));
        }
    }

    #[rstest]
    #[case::without_dropping(false)]
    #[case::with_dropping(true)]
    fn none_uses_between_tools_without_effort(#[case] drop_params: bool) {
        let context = ThinkingContext {
            drop_params,
            capabilities: MessagesModelCapabilities {
                thinking_always_on: true,
                supports_between_tools_thinking: true,
                ..opus_4_7()
            },
            ..ThinkingContext::default()
        };
        let result = translate_thinking(
            request(
                serde_json::json!({"max_tokens": 64, "reasoning_effort": "none",
                "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}),
            ),
            &context,
        );
        assert_eq!(
            result,
            Ok(request(
                serde_json::json!({"max_tokens": 64, "thinking": {"type": "between_tools"}})
            ))
        );
    }

    #[rstest]
    #[case::adaptive_model(opus_4_7())]
    #[case::effort_capable_model(opus_4_5())]
    #[case::budget_model(haiku_4_5())]
    fn reasoning_effort_none_clears_thinking_and_output_config(
        #[case] capabilities: MessagesModelCapabilities,
    ) {
        assert_eq!(
            translate(
                capabilities,
                serde_json::json!({
                    "max_tokens": 1024,
                    "reasoning_effort": "none",
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": "high"}
                })
            ),
            Ok(request(serde_json::json!({"max_tokens": 1024})))
        );
    }

    #[rstest]
    #[case::bogus_on_budget_model(
        opus_4_5(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "bogus"}),
        format!("Unmapped reasoning effort: 'bogus'. Must be one of: {EFFORT_CHOICES}.")
    )]
    #[case::disabled_on_budget_model(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "disabled"}),
        format!("Unmapped reasoning effort: 'disabled'. Must be one of: {EFFORT_CHOICES}.")
    )]
    #[case::empty_on_budget_model(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": ""}),
        format!("Unmapped reasoning effort: ''. Must be one of: {EFFORT_CHOICES}.")
    )]
    #[case::invalid_on_adaptive_model(
        opus_4_7(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "invalid"}),
        format!("Invalid reasoning_effort: 'invalid'. Must be one of: {EFFORT_CHOICES}")
    )]
    #[case::disabled_on_adaptive_model(
        opus_4_7(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "disabled"}),
        format!("Invalid reasoning_effort: 'disabled'. Must be one of: {EFFORT_CHOICES}")
    )]
    #[case::empty_on_adaptive_model(
        opus_4_7(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": ""}),
        format!("Invalid reasoning_effort: ''. Must be one of: {EFFORT_CHOICES}")
    )]
    #[case::xhigh_without_xhigh_tier_on_4_6(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "xhigh"}),
        "effort='xhigh' is not supported by this model. Got model: claude".to_string()
    )]
    #[case::xhigh_without_xhigh_tier_on_unmapped_adaptive_model(
        newfamily_6(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "xhigh"}),
        "effort='xhigh' is not supported by this model. Got model: claude".to_string()
    )]
    #[case::unrecognized_adaptive_effort_on_budget_model(
        haiku_4_5(),
        claude_code_payload("turbo", 8192),
        format!("Unmapped reasoning effort: 'turbo'. Must be one of: {EFFORT_CHOICES}.")
    )]
    #[case::unrecognized_output_config_effort_on_budget_model(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}, "output_config": {"effort": 5}}),
        format!("Unmapped reasoning effort: 5. Must be one of: {EFFORT_CHOICES}.")
    )]
    #[case::quote_in_effort_is_reprd_like_python(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 1024, "reasoning_effort": "it's"}),
        format!("Unmapped reasoning effort: \"it's\". Must be one of: {EFFORT_CHOICES}.")
    )]
    fn unsupported_effort_is_a_request_error(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] input: Value,
        #[case] expected_message: String,
    ) {
        let Error::InvalidRequest(detail) = translate(capabilities, input).unwrap_err() else {
            panic!("expected an invalid request");
        };
        assert_eq!(detail.to_string(), expected_message);
    }

    #[rstest]
    #[case::omitted_on_always_on_model(fable_5_1(), serde_json::json!({"type": "disabled"}), None)]
    #[case::between_tools_on_always_on_model_that_has_it(
        MessagesModelCapabilities { supports_between_tools_thinking: true, ..fable_5_1() },
        serde_json::json!({"type": "disabled"}),
        Some(serde_json::json!({"type": "between_tools"}))
    )]
    #[case::kept_on_adaptive_model(opus_4_7(), serde_json::json!({"type": "disabled"}), Some(serde_json::json!({"type": "disabled"})))]
    #[case::kept_on_budget_model(haiku_4_5(), serde_json::json!({"type": "disabled"}), Some(serde_json::json!({"type": "disabled"})))]
    #[case::adaptive_kept_on_always_on_model(
        fable_5_1(),
        serde_json::json!({"type": "adaptive"}),
        Some(serde_json::json!({"type": "adaptive"}))
    )]
    fn disabled_thinking_maps_only_on_always_on_models(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] thinking: Value,
        #[case] expected_thinking: Option<Value>,
    ) {
        let expected = match expected_thinking {
            Some(thinking) => serde_json::json!({"max_tokens": 64, "thinking": thinking}),
            None => serde_json::json!({"max_tokens": 64}),
        };
        assert_eq!(
            translate(
                capabilities,
                serde_json::json!({"max_tokens": 64, "thinking": thinking})
            ),
            Ok(request(expected))
        );
    }

    #[rstest]
    #[case::far_above_xhigh_budget(opus_4_7(), serde_json::json!(16384), "xhigh")]
    #[case::at_xhigh_budget(opus_4_7(), serde_json::json!(8192), "xhigh")]
    #[case::below_xhigh_budget(opus_4_7(), serde_json::json!(8191), "high")]
    #[case::xhigh_budget_without_xhigh_tier(newfamily_6(), serde_json::json!(8192), "high")]
    #[case::large_budget_without_xhigh_tier(newfamily_6(), serde_json::json!(31999), "high")]
    #[case::at_high_budget(opus_4_7(), serde_json::json!(4096), "high")]
    #[case::below_high_budget(opus_4_7(), serde_json::json!(4095), "medium")]
    #[case::at_medium_budget(opus_4_7(), serde_json::json!(2048), "medium")]
    #[case::below_medium_budget(opus_4_7(), serde_json::json!(2047), "low")]
    #[case::tiny_budget(opus_4_7(), serde_json::json!(1), "low")]
    #[case::missing_budget(opus_4_7(), Value::Null, "low")]
    #[case::always_on_model(fable_5_1(), serde_json::json!(24000), "xhigh")]
    fn legacy_thinking_is_bucketed_into_adaptive_effort_on_adaptive_only_models(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] budget_tokens: Value,
        #[case] expected_effort: &str,
    ) {
        let thinking = match budget_tokens {
            Value::Null => serde_json::json!({"type": "enabled"}),
            budget_tokens => serde_json::json!({"type": "enabled", "budget_tokens": budget_tokens}),
        };
        assert_eq!(
            translate(
                capabilities,
                serde_json::json!({"max_tokens": 1024, "thinking": thinking})
            ),
            Ok(request(serde_json::json!({
                "max_tokens": 1024,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": expected_effort}
            })))
        );
    }

    #[rstest]
    #[case::verbatim_on_model_accepting_legacy_thinking(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 31999}}),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 31999}})
    )]
    #[case::verbatim_with_explicit_output_config_on_model_accepting_legacy_thinking(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 31999}, "output_config": {"effort": "low"}}),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 31999}, "output_config": {"effort": "low"}})
    )]
    #[case::verbatim_on_non_adaptive_model(
        opus_4_5(),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 31999}}),
        serde_json::json!({"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 31999}})
    )]
    #[case::caller_output_config_effort_wins(
        opus_4_7(),
        serde_json::json!({
            "max_tokens": 32000,
            "thinking": {"type": "enabled", "budget_tokens": 31999},
            "output_config": {"effort": "low", "format": {"type": "json_schema"}}
        }),
        serde_json::json!({
            "max_tokens": 32000,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low", "format": {"type": "json_schema"}}
        })
    )]
    #[case::effort_merges_into_caller_output_config(
        opus_4_7(),
        serde_json::json!({
            "max_tokens": 32000,
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "output_config": {"format": {"type": "json_schema"}}
        }),
        serde_json::json!({
            "max_tokens": 32000,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high", "format": {"type": "json_schema"}}
        })
    )]
    #[case::adaptive_thinking_is_left_alone(
        opus_4_7(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive", "display": "summarized"}}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive", "display": "summarized"}})
    )]
    fn legacy_thinking_on_adaptive_capable_models(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] input: Value,
        #[case] expected: Value,
    ) {
        assert_eq!(translate(capabilities, input), Ok(request(expected)));
    }

    #[rstest]
    #[case::bare_adaptive_becomes_medium_budget_on_budget_model(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}})
    )]
    #[case::medium_effort_becomes_medium_budget_on_budget_model(
        haiku_4_5(),
        claude_code_payload("medium", 8192),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}})
    )]
    #[case::empty_effort_becomes_medium_budget_on_budget_model(
        haiku_4_5(),
        claude_code_payload("", 8192),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}})
    )]
    #[case::high_effort_becomes_high_budget_on_budget_model(
        haiku_4_5(),
        claude_code_payload("high", 8192),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}})
    )]
    #[case::effort_only_becomes_budget_on_budget_model(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "high"}}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}})
    )]
    #[case::effort_replaces_caller_legacy_budget_on_budget_model(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 3000}, "output_config": {"effort": "high"}}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}})
    )]
    #[case::residual_output_config_survives_effort_translation(
        haiku_4_5(),
        serde_json::json!({
            "max_tokens": 8192,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "medium", "format": {"type": "json_schema"}}
        }),
        serde_json::json!({
            "max_tokens": 8192,
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "output_config": {"format": {"type": "json_schema"}}
        })
    )]
    #[case::effortless_output_config_is_kept(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}, "output_config": {"format": {"type": "json_schema"}}}),
        serde_json::json!({
            "max_tokens": 8192,
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "output_config": {"format": {"type": "json_schema"}}
        })
    )]
    #[case::empty_output_config_is_kept(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}, "output_config": {}}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}, "output_config": {}})
    )]
    #[case::missing_max_tokens_leaves_budget_uncapped(
        haiku_4_5(),
        serde_json::json!({"thinking": {"type": "adaptive"}}),
        serde_json::json!({"thinking": {"type": "enabled", "budget_tokens": 2048}})
    )]
    #[case::budget_is_capped_below_max_tokens(
        haiku_4_5(),
        claude_code_payload("high", 3000),
        serde_json::json!({"max_tokens": 3000, "thinking": {"type": "enabled", "budget_tokens": 2999}})
    )]
    #[case::max_tokens_just_above_min_budget_caps_to_min_budget(
        haiku_4_5(),
        claude_code_payload("medium", 1025),
        serde_json::json!({"max_tokens": 1025, "thinking": {"type": "enabled", "budget_tokens": 1024}})
    )]
    #[case::max_tokens_at_min_budget_drops_thinking_and_effort(
        haiku_4_5(),
        claude_code_payload("medium", 1024),
        serde_json::json!({"max_tokens": 1024})
    )]
    #[case::max_tokens_below_min_budget_drops_thinking_and_effort(
        haiku_4_5(),
        claude_code_payload("medium", 512),
        serde_json::json!({"max_tokens": 512})
    )]
    #[case::bare_adaptive_is_dropped_on_non_reasoning_model(
        haiku_3_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}}),
        serde_json::json!({"max_tokens": 8192})
    )]
    #[case::adaptive_and_effort_are_dropped_on_non_reasoning_model(
        haiku_3_5(),
        claude_code_payload("medium", 8192),
        serde_json::json!({"max_tokens": 8192})
    )]
    #[case::effort_only_is_dropped_on_non_reasoning_model(
        haiku_3_5(),
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "high", "format": {"type": "json_schema"}}}),
        serde_json::json!({"max_tokens": 8192, "output_config": {"format": {"type": "json_schema"}}})
    )]
    #[case::supported_effort_is_kept_and_adaptive_thinking_dropped_on_effort_model(
        opus_4_5(),
        claude_code_payload("medium", 8192),
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "medium"}})
    )]
    #[case::bare_adaptive_is_dropped_on_effort_model(
        opus_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}}),
        serde_json::json!({"max_tokens": 8192})
    )]
    #[case::effort_only_is_left_alone_on_effort_model(
        opus_4_5(),
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "high"}}),
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "high"}})
    )]
    #[case::unsupported_effort_only_is_left_for_provider_normalization(
        opus_4_5(),
        serde_json::json!({"max_tokens": 4096, "output_config": {"effort": "xhigh"}}),
        serde_json::json!({"max_tokens": 4096, "output_config": {"effort": "xhigh"}})
    )]
    #[case::legacy_thinking_is_kept_beside_native_effort_on_effort_model(
        opus_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}, "output_config": {"effort": "high"}}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}, "output_config": {"effort": "high"}})
    )]
    #[case::unsupported_xhigh_with_adaptive_thinking_falls_back_to_budget(
        opus_4_5(),
        claude_code_payload("xhigh", 64000),
        serde_json::json!({"max_tokens": 64000, "thinking": {"type": "enabled", "budget_tokens": 8192}})
    )]
    #[case::unsupported_max_with_adaptive_thinking_falls_back_to_budget(
        opus_4_5(),
        claude_code_payload("max", 64000),
        serde_json::json!({"max_tokens": 64000, "thinking": {"type": "enabled", "budget_tokens": 16384}})
    )]
    #[case::bare_adaptive_is_native_on_4_6(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}})
    )]
    #[case::adaptive_payload_is_native_on_4_6(
        sonnet_4_6(),
        claude_code_payload("high", 8192),
        claude_code_payload("high", 8192)
    )]
    #[case::request_without_adaptive_interface_is_left_alone(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 1024}),
        serde_json::json!({"max_tokens": 1024})
    )]
    #[case::falsy_non_string_effort_becomes_medium_budget_on_budget_model(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}, "output_config": {"effort": 0}}),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}})
    )]
    #[case::minimal_effort_becomes_floored_minimal_budget_on_budget_model(
        haiku_4_5(),
        claude_code_payload("minimal", 8192),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 1024}})
    )]
    #[case::none_effort_drops_thinking_on_budget_model(
        haiku_4_5(),
        claude_code_payload("none", 8192),
        serde_json::json!({"max_tokens": 8192})
    )]
    #[case::unrecognized_effort_is_native_on_effort_model(
        opus_4_5(),
        claude_code_payload("turbo", 8192),
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "turbo"}})
    )]
    #[case::task_budget_survives_effort_translation(
        haiku_4_5(),
        serde_json::json!({
            "max_tokens": 8192,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high", "task_budget": {"type": "tokens", "total": 4096}}
        }),
        serde_json::json!({
            "max_tokens": 8192,
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "output_config": {"task_budget": {"type": "tokens", "total": 4096}}
        })
    )]
    fn adaptive_interface_is_reshaped_for_non_adaptive_models(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] input: Value,
        #[case] expected: Value,
    ) {
        assert_eq!(translate(capabilities, input), Ok(request(expected)));
    }

    #[rstest]
    #[case::adaptive_downgraded_to_enabled_thinking(
        haiku_4_5(),
        claude_code_payload("medium", 8192),
        0.0,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}})
    )]
    #[case::bare_adaptive_downgraded_to_enabled_thinking(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}}),
        0.0,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}})
    )]
    #[case::reasoning_effort_synthesized_enabled_thinking(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "high"}),
        0.2,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}})
    )]
    #[case::above_one_with_enabled_thinking(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}}),
        1.5,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}})
    )]
    #[case::native_effort_kept_on_effort_model(
        opus_4_5(),
        claude_code_payload("medium", 8192),
        0.0,
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "medium"}})
    )]
    #[case::effort_only_on_effort_model(
        opus_4_5(),
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "high"}}),
        0.0,
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "high"}})
    )]
    fn pinned_temperature_is_dropped_when_thinking_or_effort_survives_on_non_adaptive_model(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] input: Value,
        #[case] temperature: f64,
        #[case] expected: Value,
    ) {
        assert_eq!(
            translate(capabilities, with_temperature(input, temperature)),
            Ok(request(expected))
        );
    }

    #[rstest]
    #[case::claude_code_payload(
        opus_4_7(),
        claude_code_payload("medium", 8192),
        0.0,
        claude_code_payload("medium", 8192)
    )]
    #[case::legacy_thinking_kept_on_legacy_capable_model(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}}),
        0.5,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}})
    )]
    #[case::bare_adaptive_thinking(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}}),
        0.5,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}})
    )]
    #[case::reasoning_effort_synthesized_adaptive_thinking(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 8192, "reasoning_effort": "high"}),
        0.0,
        serde_json::json!({
            "max_tokens": 8192,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": "high"}
        })
    )]
    fn pinned_temperature_is_dropped_under_drop_params_when_thinking_survives_on_adaptive_model(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] input: Value,
        #[case] temperature: f64,
        #[case] expected: Value,
    ) {
        assert_eq!(
            translate_dropping_params(capabilities, with_temperature(input, temperature)),
            Ok(request(expected))
        );
    }

    #[rstest]
    #[case::temperature_one_with_enabled_thinking(
        haiku_4_5(),
        claude_code_payload("medium", 8192),
        1.0,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 2048}})
    )]
    #[case::thinking_dropped_for_small_max_tokens(
        haiku_4_5(),
        claude_code_payload("medium", 512),
        0.0,
        serde_json::json!({"max_tokens": 512})
    )]
    #[case::thinking_dropped_on_non_reasoning_model(
        haiku_3_5(),
        claude_code_payload("medium", 8192),
        0.0,
        serde_json::json!({"max_tokens": 8192})
    )]
    #[case::disabled_thinking(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}}),
        0.0,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}})
    )]
    #[case::no_thinking(haiku_4_5(), serde_json::json!({"max_tokens": 8192}), 0.0, serde_json::json!({"max_tokens": 8192}))]
    #[case::output_config_without_effort(
        haiku_4_5(),
        serde_json::json!({"max_tokens": 8192, "output_config": {"format": {"type": "json_schema"}}}),
        0.0,
        serde_json::json!({"max_tokens": 8192, "output_config": {"format": {"type": "json_schema"}}})
    )]
    #[case::claude_code_payload_on_adaptive_model_without_drop_params(
        opus_4_7(),
        claude_code_payload("medium", 8192),
        0.0,
        claude_code_payload("medium", 8192)
    )]
    #[case::adaptive_thinking_without_drop_params(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}}),
        0.5,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}})
    )]
    #[case::legacy_thinking_on_adaptive_model_without_drop_params(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}}),
        0.0,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": 4096}})
    )]
    #[case::effort_without_thinking_on_adaptive_model(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "high"}}),
        0.5,
        serde_json::json!({"max_tokens": 8192, "output_config": {"effort": "high"}})
    )]
    #[case::disabled_thinking_on_adaptive_model(
        sonnet_4_6(),
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}}),
        0.5,
        serde_json::json!({"max_tokens": 8192, "thinking": {"type": "disabled"}})
    )]
    fn temperature_is_kept(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] input: Value,
        #[case] temperature: f64,
        #[case] expected: Value,
    ) {
        assert_eq!(
            translate(capabilities, with_temperature(input, temperature)),
            Ok(request(with_temperature(expected, temperature)))
        );
    }

    #[rstest]
    #[case::minimal("MINIMAL", ThinkingBudgets { minimal: 5000, ..ThinkingBudgets::default() })]
    #[case::low("LOW", ThinkingBudgets { low: 5000, ..ThinkingBudgets::default() })]
    #[case::medium("MEDIUM", ThinkingBudgets { medium: 5000, ..ThinkingBudgets::default() })]
    #[case::high("HIGH", ThinkingBudgets { high: 5000, ..ThinkingBudgets::default() })]
    #[case::xhigh("XHIGH", ThinkingBudgets { xhigh: 5000, ..ThinkingBudgets::default() })]
    #[case::max("MAX", ThinkingBudgets { max: 5000, ..ThinkingBudgets::default() })]
    fn each_tier_budget_reads_only_its_own_environment_override(
        #[case] tier: &str,
        #[case] expected: ThinkingBudgets,
    ) {
        assert_eq!(overridden_budgets(&[(tier, "5000")]), expected);
    }

    #[rstest]
    #[case::whitespace_is_trimmed(" 6000 ", 6000)]
    #[case::unparseable_value_keeps_default("lots", 4096)]
    fn environment_override_parsing(#[case] raw: &str, #[case] expected_high: u64) {
        assert_eq!(
            overridden_budgets(&[("HIGH", raw)]),
            ThinkingBudgets {
                high: expected_high,
                ..ThinkingBudgets::default()
            }
        );
    }

    #[rstest]
    #[case::reasoning_effort_uses_overridden_budget(
        &[("HIGH", "6000")],
        haiku_4_5(),
        serde_json::json!({"max_tokens": 32000, "reasoning_effort": "high"}),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "enabled", "budget_tokens": 6000}})
    )]
    #[case::minimal_override_below_min_budget_is_floored(
        &[("MINIMAL", "512")],
        haiku_4_5(),
        serde_json::json!({"max_tokens": 32000, "reasoning_effort": "minimal"}),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "enabled", "budget_tokens": 1024}})
    )]
    #[case::minimal_override_above_min_budget_is_used(
        &[("MINIMAL", "2000")],
        haiku_4_5(),
        serde_json::json!({"max_tokens": 32000, "reasoning_effort": "minimal"}),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "enabled", "budget_tokens": 2000}})
    )]
    #[case::adaptive_fallback_uses_overridden_medium_budget(
        &[("MEDIUM", "3000")],
        haiku_4_5(),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "adaptive"}}),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "enabled", "budget_tokens": 3000}})
    )]
    #[case::legacy_bucket_below_overridden_high_budget(
        &[("HIGH", "6000")],
        opus_4_7(),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "enabled", "budget_tokens": 5999}}),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}})
    )]
    #[case::legacy_bucket_at_overridden_high_budget(
        &[("HIGH", "6000")],
        opus_4_7(),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "enabled", "budget_tokens": 6000}}),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})
    )]
    #[case::legacy_bucket_below_overridden_xhigh_budget(
        &[("XHIGH", "20000")],
        opus_4_7(),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "enabled", "budget_tokens": 19999}}),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})
    )]
    #[case::legacy_bucket_at_overridden_medium_budget(
        &[("MEDIUM", "3000")],
        opus_4_7(),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "enabled", "budget_tokens": 3000}}),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}})
    )]
    #[case::legacy_bucket_below_overridden_medium_budget(
        &[("MEDIUM", "3000")],
        opus_4_7(),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "enabled", "budget_tokens": 2999}}),
        serde_json::json!({"max_tokens": 32000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}})
    )]
    fn translation_honors_budget_overrides(
        #[case] overrides: &[(&str, &str)],
        #[case] capabilities: MessagesModelCapabilities,
        #[case] input: Value,
        #[case] expected: Value,
    ) {
        let context = ThinkingContext {
            capabilities,
            budgets: overridden_budgets(overrides),
            ..ThinkingContext::default()
        };
        assert_eq!(
            translate_thinking(request(input), &context),
            Ok(request(expected))
        );
    }

    use serde_json::json;

    fn legacy_context(drop_params: bool, keeps_display_updates: bool) -> ThinkingContext {
        ThinkingContext {
            drop_params,
            keeps_display_updates,
            ..context(opus_4_7())
        }
    }

    #[rstest]
    #[case::float_budget(json!(8192.0), "xhigh")]
    #[case::float_below_a_tier(json!(1023.9), "low")]
    #[case::string_budget(json!(" 16_000 "), "xhigh")]
    #[case::negative_budget(json!(-5), "low")]
    fn legacy_budgets_read_like_python_numbers(#[case] budget: Value, #[case] effort: &str) {
        let translated = translate_thinking(
            request(
                json!({"max_tokens": 64000, "thinking": {"type": "enabled", "budget_tokens": budget}}),
            ),
            &legacy_context(false, false),
        );
        assert_eq!(
            translated,
            Ok(request(json!({
                "max_tokens": 64000,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": effort},
            })))
        );
    }

    #[rstest]
    #[case::text(json!("lots"), "str")]
    #[case::list(json!([1]), "list")]
    #[case::null(Value::Null, "NoneType")]
    #[case::boolean(json!(true), "bool")]
    fn a_non_numeric_legacy_budget_is_rejected_unless_dropped(
        #[case] budget: Value,
        #[case] actual: &'static str,
    ) {
        let fields =
            json!({"max_tokens": 8192, "thinking": {"type": "enabled", "budget_tokens": budget}});
        assert_eq!(
            translate_thinking(request(fields.clone()), &legacy_context(false, false)),
            Err(Error::InvalidRequest(
                crate::ErrorDetail::NonNumericThinkingBudget { actual }
            ))
        );
        assert_eq!(
            translate_thinking(request(fields), &legacy_context(true, false)),
            Ok(request(
                json!({"max_tokens": 8192, "thinking": {"type": "adaptive"}})
            ))
        );
    }

    #[rstest]
    #[case::reasoning_effort(json!({"max_tokens": "8192", "reasoning_effort": "high"}), "str")]
    #[case::caller_thinking(
        json!({"max_tokens": "8192", "reasoning_effort": "low", "thinking": {"type": "enabled", "budget_tokens": 2048}}),
        "str"
    )]
    #[case::adaptive_interface(
        json!({"max_tokens": "8192", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}),
        "str"
    )]
    #[case::list(json!({"max_tokens": [8192], "reasoning_effort": "high"}), "list")]
    fn an_unorderable_max_tokens_raises_python_type_error_while_capping_the_budget(
        haiku_4_5: MessagesModelCapabilities,
        #[case] fields: Value,
        #[case] left: &'static str,
    ) {
        assert_eq!(
            translate(haiku_4_5, fields),
            Err(Error::InvalidRequest(
                crate::ErrorDetail::UnorderableTypes {
                    op: "<=",
                    left,
                    right: "int",
                }
            ))
        );
    }

    #[rstest]
    #[case::summarized("summarized", false, Some("summarized"))]
    #[case::updates_kept("updates", true, Some("updates"))]
    #[case::updates_dropped("updates", false, None)]
    #[case::unknown("verbose", true, None)]
    fn legacy_display_survives_only_where_python_keeps_it(
        #[case] display: &str,
        #[case] keeps_display_updates: bool,
        #[case] kept: Option<&str>,
    ) {
        let translated = translate_thinking(
            request(json!({"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 2048, "display": display}})),
            &legacy_context(false, keeps_display_updates),
        )
        .unwrap();
        let thinking = serde_json::to_value(translated.params.thinking).unwrap();
        assert_eq!(thinking.get("display").and_then(Value::as_str), kept);
    }

    #[rstest]
    #[case::budget_above_max_tokens_is_lowered(
        haiku_4_5(),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 8000}}),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1499}})
    )]
    #[case::budget_equal_to_max_tokens_is_lowered(
        haiku_4_5(),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1500}}),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1499}})
    )]
    #[case::other_thinking_keys_survive_the_lowered_budget(
        sonnet_4_6(),
        json!({"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 8000, "display": "updates", "block_binding": "strict"}}),
        json!({"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 4095, "display": "updates", "block_binding": "strict"}})
    )]
    #[case::max_tokens_at_min_budget_drops_thinking(
        haiku_4_5(),
        json!({"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 8000}}),
        json!({"max_tokens": 1024})
    )]
    #[case::dropped_thinking_takes_its_clear_thinking_edit(
        haiku_4_5(),
        json!({
            "max_tokens": 1000,
            "thinking": {"type": "enabled", "budget_tokens": 8000},
            "context_management": {"edits": [{"type": "clear_thinking_20251015"}, {"type": "clear_tool_uses_20250919"}]}
        }),
        json!({"max_tokens": 1000, "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}})
    )]
    #[case::dropped_thinking_keeps_the_temperature(
        haiku_4_5(),
        json!({"max_tokens": 1000, "temperature": 0.5, "thinking": {"type": "enabled", "budget_tokens": 8000}}),
        json!({"max_tokens": 1000, "temperature": 0.5})
    )]
    #[case::budget_below_max_tokens_is_kept(
        haiku_4_5(),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1499}}),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1499}})
    )]
    #[case::budget_below_the_minimum_is_raised(
        haiku_4_5(),
        json!({"max_tokens": 4000, "thinking": {"type": "enabled", "budget_tokens": 512, "display": "summarized"}}),
        json!({"max_tokens": 4000, "thinking": {"type": "enabled", "budget_tokens": 1024, "display": "summarized"}})
    )]
    #[case::budget_below_the_minimum_is_raised_under_a_small_max_tokens(
        haiku_4_5(),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 512}}),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1024}})
    )]
    #[case::budget_just_below_the_minimum_is_raised_below_max_tokens(
        haiku_4_5(),
        json!({"max_tokens": 1025, "thinking": {"type": "enabled", "budget_tokens": 1023}}),
        json!({"max_tokens": 1025, "thinking": {"type": "enabled", "budget_tokens": 1024}})
    )]
    #[case::budget_below_the_minimum_is_dropped_with_no_room(
        haiku_4_5(),
        json!({"max_tokens": 1000, "thinking": {"type": "enabled", "budget_tokens": 512}}),
        json!({"max_tokens": 1000})
    )]
    #[case::non_integer_budget_is_kept(
        haiku_4_5(),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": "8000"}}),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": "8000"}})
    )]
    #[case::non_integer_max_tokens_is_kept(
        haiku_4_5(),
        json!({"max_tokens": 1500.5, "thinking": {"type": "enabled", "budget_tokens": 8000}}),
        json!({"max_tokens": 1500.5, "thinking": {"type": "enabled", "budget_tokens": 8000}})
    )]
    #[case::adaptive_thinking_is_kept(
        sonnet_4_6(),
        json!({"max_tokens": 1000, "thinking": {"type": "adaptive"}}),
        json!({"max_tokens": 1000, "thinking": {"type": "adaptive"}})
    )]
    #[case::legacy_budget_translated_to_adaptive_is_untouched(
        opus_4_7(),
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 8000}}),
        json!({"max_tokens": 1500, "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})
    )]
    #[case::legacy_budget_translated_to_adaptive_on_always_on_model_is_untouched(
        fable_5_1(),
        json!({"max_tokens": 1000, "thinking": {"type": "enabled", "budget_tokens": 8000}}),
        json!({"max_tokens": 1000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})
    )]
    fn the_fit_setting_fits_the_client_budget_under_max_tokens(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] input: Value,
        #[case] expected: Value,
    ) {
        let fitting = ThinkingContext {
            fits_client_thinking_budget: true,
            ..context(capabilities)
        };
        assert_eq!(
            translate_thinking(request(input), &fitting),
            Ok(request(expected))
        );
    }

    #[rstest]
    #[case::budget_above_max_tokens(
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 8000}})
    )]
    #[case::budget_equal_to_max_tokens(
        json!({"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1500, "display": "updates"}})
    )]
    #[case::max_tokens_at_min_budget_with_a_clear_thinking_edit(json!({
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": 8000},
        "context_management": {"edits": [{"type": "clear_thinking_20251015"}]}
    }))]
    #[case::max_tokens_below_min_budget(
        json!({"max_tokens": 1000, "thinking": {"type": "enabled", "budget_tokens": 8000}})
    )]
    #[case::budget_below_the_minimum(
        json!({"max_tokens": 4000, "thinking": {"type": "enabled", "budget_tokens": 512}})
    )]
    fn without_the_fit_setting_the_client_budget_is_forwarded(
        haiku_4_5: MessagesModelCapabilities,
        #[case] input: Value,
    ) {
        assert_eq!(translate(haiku_4_5, input.clone()), Ok(request(input)));
    }

    #[rstest]
    #[case::kept(false, json!({"type": "adaptive", "block_binding": "strict", "note": "x"}))]
    #[case::dropped(true, json!({"type": "adaptive", "block_binding": "strict"}))]
    fn legacy_extra_keys_follow_drop_params(#[case] drop_params: bool, #[case] expected: Value) {
        let translated = translate_thinking(
            request(json!({"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 2048, "block_binding": "strict", "note": "x"}})),
            &legacy_context(drop_params, false),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(translated.params.thinking).unwrap(),
            expected
        );
    }
}

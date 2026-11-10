//! Provider usage wire formats and their normalization into [`Usage`] (spec §6.4 table).
//!
//! Missing numeric fields mean "not reported" and count as 0. Every subtraction
//! is checked and fails closed with a [`UsageError`].

use serde::Deserialize;

use crate::usage::{ServiceTier, Usage};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UsageError {
    #[error("cached tokens {cached} exceed prompt tokens {prompt}")]
    CachedExceedsPrompt { prompt: u64, cached: u64 },
    #[error("reasoning tokens {reasoning} exceed completion tokens {completion}")]
    ReasoningExceedsCompletion { completion: u64, reasoning: u64 },
    #[error("cache hit {hit} + miss {miss} != prompt tokens {prompt}")]
    HitMissMismatch { prompt: u64, hit: u64, miss: u64 },
    #[error("unknown service tier `{0}`")]
    UnknownServiceTier(String),
    #[error("cache write total {total} != 5m {five_m} + 1h {one_h}")]
    CacheWriteMismatch { total: u64, five_m: u64, one_h: u64 },
    #[error("provider did not report required field `{0}`")]
    MissingField(&'static str),
    #[error(
        "xai total {total} matches neither input {prompt} + output {output} nor that plus reasoning {reasoning}"
    )]
    XaiTotalMismatch {
        prompt: u64,
        output: u64,
        reasoning: u64,
        total: u64,
    },
    #[error("token count overflow")]
    Overflow,
}

/// The normalization a provider spec names in `usage.mapping` (§7.4.3 rule 5): one per wire
/// format below.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UsageMapping {
    OpenAiChat,
    OpenAiResponses,
    Anthropic,
    Gemini,
    BedrockConverse,
    DeepSeek,
    Xai,
    CohereV2,
}

persisted_names!(UsageMapping, id, {
    OpenAiChat => "openai_chat",
    OpenAiResponses => "openai_responses",
    Anthropic => "anthropic",
    Gemini => "gemini",
    BedrockConverse => "bedrock_converse",
    DeepSeek => "deepseek",
    Xai => "xai",
    CohereV2 => "cohere_v2",
});

/// TTL of a Bedrock `cachePoint`, which `cacheWriteInputTokens` does not report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheWriteTtl {
    FiveMinutes,
    OneHour,
}

fn upstream(f: impl FnOnce(&mut Usage)) -> Usage {
    let mut usage = Usage {
        requests: 1,
        ..Usage::default()
    };
    f(&mut usage);
    usage
}

fn required(value: Option<u64>, field: &'static str) -> Result<u64, UsageError> {
    value.ok_or(UsageError::MissingField(field))
}

/// The one place a wire `service_tier` becomes a [`ServiceTier`]. Absent, `standard`, `default` and
/// `auto` are Standard and `fast` is Priority; an unrecognized tier would be billed at the wrong
/// price, so it is an error.
pub fn service_tier(raw: Option<&str>) -> Result<ServiceTier, UsageError> {
    match raw {
        None | Some("standard" | "default" | "auto") => Ok(ServiceTier::Standard),
        Some("priority" | "fast") => Ok(ServiceTier::Priority),
        Some("batch") => Ok(ServiceTier::Batch),
        Some("flex") => Ok(ServiceTier::Flex),
        Some(other) => Err(UsageError::UnknownServiceTier(other.to_owned())),
    }
}

fn uncached(prompt: u64, cached: u64) -> Result<u64, UsageError> {
    prompt
        .checked_sub(cached)
        .ok_or(UsageError::CachedExceedsPrompt { prompt, cached })
}

fn text_output(completion: u64, reasoning: u64) -> Result<u64, UsageError> {
    completion
        .checked_sub(reasoning)
        .ok_or(UsageError::ReasoningExceedsCompletion {
            completion,
            reasoning,
        })
}

/// OpenAI-style subtraction shared by chat, Responses and DeepSeek output.
fn openai_style(
    prompt: u64,
    cached: u64,
    completion: u64,
    reasoning: u64,
    tier: ServiceTier,
) -> Result<Usage, UsageError> {
    let input_uncached = uncached(prompt, cached)?;
    let output_text = text_output(completion, reasoning)?;
    Ok(upstream(|u| {
        u.input_uncached = input_uncached;
        u.cache_read = cached;
        u.output_text = output_text;
        u.output_reasoning = reasoning;
        u.service_tier = tier;
    }))
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicCacheCreation {
    ephemeral_5m_input_tokens: Option<u64>,
    ephemeral_1h_input_tokens: Option<u64>,
}

/// Anthropic Messages usage; also returned by Bedrock Invoke and Vertex AI Claude.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
    cache_creation: Option<AnthropicCacheCreation>,
    service_tier: Option<String>,
}

impl AnthropicUsage {
    pub fn normalize(&self) -> Result<Usage, UsageError> {
        let input = required(self.input_tokens, "input_tokens")?;
        let output = required(self.output_tokens, "output_tokens")?;
        let (write_5m, write_1h) = match &self.cache_creation {
            Some(detail) => {
                let five_m = detail.ephemeral_5m_input_tokens.unwrap_or_default();
                let one_h = detail.ephemeral_1h_input_tokens.unwrap_or_default();
                let sum = five_m.checked_add(one_h).ok_or(UsageError::Overflow)?;
                if let Some(total) = self.cache_creation_input_tokens
                    && total != sum
                {
                    return Err(UsageError::CacheWriteMismatch {
                        total,
                        five_m,
                        one_h,
                    });
                }
                (five_m, one_h)
            }
            None => (self.cache_creation_input_tokens.unwrap_or_default(), 0),
        };
        let tier = service_tier(self.service_tier.as_deref())?;
        Ok(upstream(|u| {
            u.input_uncached = input;
            u.cache_read = self.cache_read_input_tokens.unwrap_or_default();
            u.cache_write_5m = write_5m;
            u.cache_write_1h = write_1h;
            u.output_text = output;
            u.service_tier = tier;
        }))
    }
}

/// `prompt_tokens_details` (chat) and `input_tokens_details` (Responses).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct PromptTokensDetails {
    cached_tokens: Option<u64>,
}

/// `completion_tokens_details` (chat) and `output_tokens_details` (Responses).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct CompletionTokensDetails {
    reasoning_tokens: Option<u64>,
}

fn cached_of(details: &Option<PromptTokensDetails>) -> u64 {
    details
        .as_ref()
        .and_then(|d| d.cached_tokens)
        .unwrap_or_default()
}

fn reasoning_of(details: &Option<CompletionTokensDetails>) -> u64 {
    details
        .as_ref()
        .and_then(|d| d.reasoning_tokens)
        .unwrap_or_default()
}

/// OpenAI chat completions usage (also the default for openai_compat providers).
#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiChatUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    prompt_tokens_details: Option<PromptTokensDetails>,
    completion_tokens_details: Option<CompletionTokensDetails>,
}

impl OpenAiChatUsage {
    /// `tier` is the `service_tier` of the response body, which is not part of `usage`.
    pub fn normalize(&self, tier: Option<&str>) -> Result<Usage, UsageError> {
        openai_style(
            required(self.prompt_tokens, "prompt_tokens")?,
            cached_of(&self.prompt_tokens_details),
            required(self.completion_tokens, "completion_tokens")?,
            reasoning_of(&self.completion_tokens_details),
            service_tier(tier)?,
        )
    }
}

/// OpenAI Responses API usage.
#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiResponsesUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    input_tokens_details: Option<PromptTokensDetails>,
    output_tokens_details: Option<CompletionTokensDetails>,
}

impl OpenAiResponsesUsage {
    /// `tier` is the `service_tier` of the response, which is not part of `usage`.
    pub fn normalize(&self, tier: Option<&str>) -> Result<Usage, UsageError> {
        openai_style(
            required(self.input_tokens, "input_tokens")?,
            cached_of(&self.input_tokens_details),
            required(self.output_tokens, "output_tokens")?,
            reasoning_of(&self.output_tokens_details),
            service_tier(tier)?,
        )
    }
}

/// Gemini `usageMetadata`; `candidatesTokenCount` excludes thoughts and is
/// omitted by Gemini when zero (the Python reference reads it with default 0).
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiUsageMetadata {
    prompt_token_count: Option<u64>,
    #[serde(default)]
    cached_content_token_count: u64,
    #[serde(default)]
    candidates_token_count: u64,
    #[serde(default)]
    thoughts_token_count: u64,
    service_tier: Option<String>,
}

impl GeminiUsageMetadata {
    pub fn normalize(&self) -> Result<Usage, UsageError> {
        let prompt = required(self.prompt_token_count, "promptTokenCount")?;
        let input_uncached = uncached(prompt, self.cached_content_token_count)?;
        let tier = service_tier(self.service_tier.as_deref())?;
        Ok(upstream(|u| {
            u.input_uncached = input_uncached;
            u.cache_read = self.cached_content_token_count;
            u.output_text = self.candidates_token_count;
            u.output_reasoning = self.thoughts_token_count;
            u.service_tier = tier;
        }))
    }
}

/// Bedrock Converse `usage`; `cacheWriteInputTokens` carries no TTL, so the
/// adapter must pass the cache TTL it requested in `cachePoint` to `normalize`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BedrockConverseUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    #[serde(default)]
    cache_read_input_tokens: u64,
    #[serde(default)]
    cache_write_input_tokens: u64,
}

impl BedrockConverseUsage {
    pub fn normalize(&self, ttl: CacheWriteTtl) -> Result<Usage, UsageError> {
        let input = required(self.input_tokens, "inputTokens")?;
        let output = required(self.output_tokens, "outputTokens")?;
        Ok(upstream(|u| {
            u.input_uncached = input;
            u.cache_read = self.cache_read_input_tokens;
            match ttl {
                CacheWriteTtl::FiveMinutes => u.cache_write_5m = self.cache_write_input_tokens,
                CacheWriteTtl::OneHour => u.cache_write_1h = self.cache_write_input_tokens,
            }
            u.output_text = output;
        }))
    }
}

/// DeepSeek chat usage; requires `hit + miss = prompt_tokens`.
#[derive(Debug, Clone, Deserialize)]
pub struct DeepSeekUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    prompt_cache_hit_tokens: Option<u64>,
    prompt_cache_miss_tokens: Option<u64>,
    completion_tokens_details: Option<CompletionTokensDetails>,
}

impl DeepSeekUsage {
    pub fn normalize(&self) -> Result<Usage, UsageError> {
        let prompt = required(self.prompt_tokens, "prompt_tokens")?;
        let completion = required(self.completion_tokens, "completion_tokens")?;
        let hit = self.prompt_cache_hit_tokens.unwrap_or_default();
        let miss = self.prompt_cache_miss_tokens.unwrap_or_default();
        let total = hit.checked_add(miss).ok_or(UsageError::Overflow)?;
        if total != prompt {
            return Err(UsageError::HitMissMismatch { prompt, hit, miss });
        }
        let reasoning = reasoning_of(&self.completion_tokens_details);
        let output_text = text_output(completion, reasoning)?;
        Ok(upstream(|u| {
            u.input_uncached = miss;
            u.cache_read = hit;
            u.output_text = output_text;
            u.output_reasoning = reasoning;
        }))
    }
}

/// xAI counts reasoning tokens beside the output: `completion_tokens` (`output_tokens`) is the
/// visible text only and `total_tokens` is input + output + reasoning, while the OpenAI shape
/// counts reasoning inside the output. A total that matches neither is not guessed at.
fn xai_style(
    prompt: u64,
    cached: u64,
    output: u64,
    reasoning: u64,
    total: Option<u64>,
) -> Result<Usage, UsageError> {
    let visible = prompt.checked_add(output).ok_or(UsageError::Overflow)?;
    let separate = visible.checked_add(reasoning).ok_or(UsageError::Overflow)?;
    let folded = reasoning > 0 && total == Some(visible);
    if reasoning > 0 && !folded && total.is_some_and(|total| total != separate) {
        return Err(UsageError::XaiTotalMismatch {
            prompt,
            output,
            reasoning,
            total: total.unwrap_or_default(),
        });
    }
    let completion = if folded {
        output
    } else {
        output.checked_add(reasoning).ok_or(UsageError::Overflow)?
    };
    openai_style(prompt, cached, completion, reasoning, ServiceTier::Standard)
}

/// xAI chat usage.
#[derive(Debug, Clone, Deserialize)]
pub struct XaiChatUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
    prompt_tokens_details: Option<PromptTokensDetails>,
    completion_tokens_details: Option<CompletionTokensDetails>,
}

impl XaiChatUsage {
    pub fn normalize(&self) -> Result<Usage, UsageError> {
        xai_style(
            required(self.prompt_tokens, "prompt_tokens")?,
            cached_of(&self.prompt_tokens_details),
            required(self.completion_tokens, "completion_tokens")?,
            reasoning_of(&self.completion_tokens_details),
            self.total_tokens,
        )
    }
}

/// xAI Responses usage, with the same reasoning accounting as chat.
#[derive(Debug, Clone, Deserialize)]
pub struct XaiResponsesUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    total_tokens: Option<u64>,
    input_tokens_details: Option<PromptTokensDetails>,
    output_tokens_details: Option<CompletionTokensDetails>,
}

impl XaiResponsesUsage {
    pub fn normalize(&self) -> Result<Usage, UsageError> {
        xai_style(
            required(self.input_tokens, "input_tokens")?,
            cached_of(&self.input_tokens_details),
            required(self.output_tokens, "output_tokens")?,
            reasoning_of(&self.output_tokens_details),
            self.total_tokens,
        )
    }
}

/// Cohere v2 `meta.billed_units` (authoritative over `meta.tokens`).
#[derive(Debug, Clone, Deserialize)]
pub struct CohereBilledUnits {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

impl CohereBilledUnits {
    pub fn normalize(&self) -> Result<Usage, UsageError> {
        let input = required(self.input_tokens, "input_tokens")?;
        Ok(upstream(|u| {
            u.input_uncached = input;
            u.output_text = self.output_tokens.unwrap_or_default();
        }))
    }
}

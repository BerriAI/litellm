//! Provider usage wire formats and their normalization into [`Usage`] (spec §6.4 table).
//!
//! Missing numeric fields mean "not reported" and count as 0. Every subtraction
//! is checked and fails closed with a [`UsageError`].

use serde::Deserialize;

use crate::usage::{ServiceTier, Usage};

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UsageError {
    #[error("cached tokens {cached} exceed prompt tokens {prompt}")]
    CachedExceedsPrompt { prompt: u64, cached: u64 },
    #[error("reasoning tokens {reasoning} exceed completion tokens {completion}")]
    ReasoningExceedsCompletion { completion: u64, reasoning: u64 },
    #[error("cache hit {hit} + miss {miss} != prompt tokens {prompt}")]
    HitMissMismatch { prompt: u64, hit: u64, miss: u64 },
    #[error("token count overflow")]
    Overflow,
}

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
) -> Result<Usage, UsageError> {
    let input_uncached = uncached(prompt, cached)?;
    let output_text = text_output(completion, reasoning)?;
    Ok(upstream(|u| {
        u.input_uncached = input_uncached;
        u.cache_read = cached;
        u.output_text = output_text;
        u.output_reasoning = reasoning;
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
        let (write_5m, write_1h) = match &self.cache_creation {
            Some(detail) => (
                detail.ephemeral_5m_input_tokens.unwrap_or_default(),
                detail.ephemeral_1h_input_tokens.unwrap_or_default(),
            ),
            None => (self.cache_creation_input_tokens.unwrap_or_default(), 0),
        };
        let service_tier = match self.service_tier.as_deref() {
            Some("priority") => ServiceTier::Priority,
            Some("batch") => ServiceTier::Batch,
            Some("flex") => ServiceTier::Flex,
            _ => ServiceTier::Standard,
        };
        Ok(upstream(|u| {
            u.input_uncached = self.input_tokens.unwrap_or_default();
            u.cache_read = self.cache_read_input_tokens.unwrap_or_default();
            u.cache_write_5m = write_5m;
            u.cache_write_1h = write_1h;
            u.output_text = self.output_tokens.unwrap_or_default();
            u.service_tier = service_tier;
        }))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PromptTokensDetails {
    cached_tokens: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionTokensDetails {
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
    pub fn normalize(&self) -> Result<Usage, UsageError> {
        openai_style(
            self.prompt_tokens.unwrap_or_default(),
            cached_of(&self.prompt_tokens_details),
            self.completion_tokens.unwrap_or_default(),
            reasoning_of(&self.completion_tokens_details),
        )
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct InputTokensDetails {
    cached_tokens: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OutputTokensDetails {
    reasoning_tokens: Option<u64>,
}

/// OpenAI Responses API usage.
#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiResponsesUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    input_tokens_details: Option<InputTokensDetails>,
    output_tokens_details: Option<OutputTokensDetails>,
}

impl OpenAiResponsesUsage {
    pub fn normalize(&self) -> Result<Usage, UsageError> {
        openai_style(
            self.input_tokens.unwrap_or_default(),
            self.input_tokens_details
                .as_ref()
                .and_then(|d| d.cached_tokens)
                .unwrap_or_default(),
            self.output_tokens.unwrap_or_default(),
            self.output_tokens_details
                .as_ref()
                .and_then(|d| d.reasoning_tokens)
                .unwrap_or_default(),
        )
    }
}

/// Gemini `usageMetadata`; `candidatesTokenCount` excludes thoughts.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiUsageMetadata {
    #[serde(default)]
    prompt_token_count: u64,
    #[serde(default)]
    cached_content_token_count: u64,
    #[serde(default)]
    candidates_token_count: u64,
    #[serde(default)]
    thoughts_token_count: u64,
}

impl GeminiUsageMetadata {
    pub fn normalize(&self) -> Result<Usage, UsageError> {
        let input_uncached = uncached(self.prompt_token_count, self.cached_content_token_count)?;
        Ok(upstream(|u| {
            u.input_uncached = input_uncached;
            u.cache_read = self.cached_content_token_count;
            u.output_text = self.candidates_token_count;
            u.output_reasoning = self.thoughts_token_count;
        }))
    }
}

/// Bedrock Converse `usage`; `cacheWriteInputTokens` carries no TTL.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BedrockConverseUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    cache_read_input_tokens: u64,
    #[serde(default)]
    cache_write_input_tokens: u64,
}

impl BedrockConverseUsage {
    pub fn normalize(&self, ttl: CacheWriteTtl) -> Result<Usage, UsageError> {
        Ok(upstream(|u| {
            u.input_uncached = self.input_tokens;
            u.cache_read = self.cache_read_input_tokens;
            match ttl {
                CacheWriteTtl::FiveMinutes => u.cache_write_5m = self.cache_write_input_tokens,
                CacheWriteTtl::OneHour => u.cache_write_1h = self.cache_write_input_tokens,
            }
            u.output_text = self.output_tokens;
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
        let prompt = self.prompt_tokens.unwrap_or_default();
        let hit = self.prompt_cache_hit_tokens.unwrap_or_default();
        let miss = self.prompt_cache_miss_tokens.unwrap_or_default();
        let total = hit.checked_add(miss).ok_or(UsageError::Overflow)?;
        if total != prompt {
            return Err(UsageError::HitMissMismatch { prompt, hit, miss });
        }
        let reasoning = reasoning_of(&self.completion_tokens_details);
        let output_text = text_output(self.completion_tokens.unwrap_or_default(), reasoning)?;
        Ok(upstream(|u| {
            u.input_uncached = miss;
            u.cache_read = hit;
            u.output_text = output_text;
            u.output_reasoning = reasoning;
        }))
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
        Ok(upstream(|u| {
            u.input_uncached = self.input_tokens.unwrap_or_default();
            u.output_text = self.output_tokens.unwrap_or_default();
        }))
    }
}

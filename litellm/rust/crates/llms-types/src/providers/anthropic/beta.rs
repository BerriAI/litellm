use std::{
    cmp::Ordering,
    collections::BTreeSet,
    convert::Infallible,
    fmt,
    hash::{Hash, Hasher},
    str::FromStr,
};

use strum::VariantArray;

const DANGEROUS_TOOL_USE_PREFIX: &str = "dangerous-tool-use-";

/// A provider column of `litellm/anthropic_beta_headers_config.json`: which betas a host accepts
/// and under which name.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    strum::AsRefStr,
    strum::Display,
    strum::EnumString,
    strum::VariantArray,
)]
pub enum BetaProvider {
    #[strum(serialize = "anthropic")]
    Anthropic,
    #[strum(serialize = "azure_ai")]
    AzureAi,
    #[strum(serialize = "bedrock_converse")]
    BedrockConverse,
    #[strum(serialize = "bedrock")]
    Bedrock,
    #[strum(serialize = "bedrock_mantle")]
    BedrockMantle,
    #[strum(serialize = "vertex_ai")]
    VertexAi,
    #[strum(serialize = "databricks")]
    Databricks,
}

/// One value of the `anthropic-beta` header. Equality, ordering and hashing follow the wire
/// string, so a value parsed from a caller's header never disagrees with the matching variant.
#[derive(Clone, Debug, strum::AsRefStr, strum::Display, strum::EnumString)]
pub enum AnthropicBeta {
    #[strum(serialize = "oauth-2025-04-20")]
    Oauth20250420,
    #[strum(serialize = "web-fetch-2025-09-10")]
    WebFetch20250910,
    #[strum(serialize = "web-search-2025-03-05")]
    WebSearch20250305,
    #[strum(serialize = "context-management-2025-06-27")]
    ContextManagement20250627,
    #[strum(serialize = "compact-2026-01-12")]
    Compact20260112,
    #[strum(serialize = "compact-2026-09-04")]
    Compact20260904,
    #[strum(serialize = "structured-outputs-2025-11-13")]
    StructuredOutputs20251113,
    #[strum(serialize = "advanced-tool-use-2025-11-20")]
    AdvancedToolUse20251120,
    #[strum(serialize = "fast-mode-2026-02-01")]
    FastMode20260201,
    #[strum(serialize = "advisor-tool-2026-03-01")]
    AdvisorTool20260301,
    #[strum(serialize = "per-turn-control-2026-07-01")]
    PerTurnControl20260701,
    #[strum(serialize = "dangerous-tool-use-2026-09-03")]
    DangerousToolUse20260903,
    #[strum(serialize = "bash_20241022")]
    Bash20241022,
    #[strum(serialize = "bash_20250124")]
    Bash20250124,
    #[strum(serialize = "claude-code-20250219")]
    ClaudeCode20250219,
    #[strum(serialize = "code-execution-2025-08-25")]
    CodeExecution20250825,
    #[strum(serialize = "computer-use-2025-01-24")]
    ComputerUse20250124,
    #[strum(serialize = "computer-use-2025-11-24")]
    ComputerUse20251124,
    #[strum(serialize = "context-1m-2025-08-07")]
    Context1m20250807,
    #[strum(serialize = "effort-2025-11-24")]
    Effort20251124,
    #[strum(serialize = "files-api-2025-04-14")]
    FilesApi20250414,
    #[strum(serialize = "fine-grained-tool-streaming-2025-05-14")]
    FineGrainedToolStreaming20250514,
    #[strum(serialize = "interleaved-thinking-2025-05-14")]
    InterleavedThinking20250514,
    #[strum(serialize = "mcp-client-2025-04-04")]
    McpClient20250404,
    #[strum(serialize = "mcp-client-2025-11-20")]
    McpClient20251120,
    #[strum(serialize = "mcp-servers-2025-12-04")]
    McpServers20251204,
    #[strum(serialize = "mid-conversation-output-config-2026-07-01")]
    MidConversationOutputConfig20260701,
    #[strum(serialize = "mid-conversation-tool-changes-2026-07-01")]
    MidConversationToolChanges20260701,
    #[strum(serialize = "output-128k-2025-02-19")]
    Output128k20250219,
    #[strum(serialize = "prompt-caching-scope-2026-01-05")]
    PromptCachingScope20260105,
    #[strum(serialize = "skills-2025-10-02")]
    Skills20251002,
    #[strum(serialize = "structured-output-2024-03-01")]
    StructuredOutput20240301,
    #[strum(serialize = "text_editor_20241022")]
    TextEditor20241022,
    #[strum(serialize = "text_editor_20250124")]
    TextEditor20250124,
    #[strum(serialize = "thinking-binding-controls-2026-08-01")]
    ThinkingBindingControls20260801,
    #[strum(serialize = "thinking-display-titles-2026-12-01")]
    ThinkingDisplayTitles20261201,
    #[strum(serialize = "thinking-display-updates-2026-08-18")]
    ThinkingDisplayUpdates20260818,
    #[strum(serialize = "token-efficient-tools-2025-02-19")]
    TokenEfficientTools20250219,
    #[strum(serialize = "tool-examples-2025-10-29")]
    ToolExamples20251029,
    #[strum(serialize = "tool-search-tool-2025-10-19")]
    ToolSearchTool20251019,
    #[strum(serialize = "inline-tools-2026-09-15")]
    InlineTools20260915,
    #[strum(serialize = "afk-mode-2026-01-31")]
    AfkMode20260131,
    #[strum(serialize = "agent-memory-2026-07-22")]
    AgentMemory20260722,
    #[strum(serialize = "analytics-usage-cost-2026-08-24")]
    AnalyticsUsageCost20260824,
    #[strum(serialize = "cache-diagnosis-2026-04-07")]
    CacheDiagnosis20260407,
    #[strum(serialize = "ce-plugins-2026-09-01")]
    CePlugins20260901,
    #[strum(serialize = "ce-user-management-2026-07-13")]
    CeUserManagement20260713,
    #[strum(serialize = "code-execution-2025-05-22")]
    CodeExecution20250522,
    #[strum(serialize = "computer-use-2024-10-22")]
    ComputerUse20241022,
    #[strum(serialize = "dev-full-thinking-2025-05-14")]
    DevFullThinking20250514,
    #[strum(serialize = "dreaming-2026-04-21")]
    Dreaming20260421,
    #[strum(serialize = "experimental-claude-tag-2026-10-21")]
    ExperimentalClaudeTag20261021,
    #[strum(serialize = "extended-cache-ttl-2025-04-11")]
    ExtendedCacheTtl20250411,
    #[strum(serialize = "fallback-credit-2026-06-01")]
    FallbackCredit20260601,
    #[strum(serialize = "fallback-credit-2026-07-01")]
    FallbackCredit20260701,
    #[strum(serialize = "managed-agents-2026-04-01")]
    ManagedAgents20260401,
    #[strum(serialize = "mcp-client-2026-09-15")]
    McpClient20260915,
    #[strum(serialize = "mcp-client-2026-11-21")]
    McpClient20261121,
    #[strum(serialize = "mcp-tunnels-2026-06-22")]
    McpTunnels20260622,
    #[strum(serialize = "message-batches-2024-09-24")]
    MessageBatches20240924,
    #[strum(serialize = "message-threads-2026-08-12")]
    MessageThreads20260812,
    #[strum(serialize = "mid-conversation-system-clear-at-2026-08-21")]
    MidConversationSystemClearAt20260821,
    #[strum(serialize = "model-context-window-exceeded-2025-08-26")]
    ModelContextWindowExceeded20250826,
    #[strum(serialize = "output-300k-2026-03-24")]
    Output300k20260324,
    #[strum(serialize = "pdfs-2024-09-25")]
    Pdfs20240925,
    #[strum(serialize = "prompt-caching-2024-07-31")]
    PromptCaching20240731,
    #[strum(serialize = "redact-thinking-2026-02-12")]
    RedactThinking20260212,
    #[strum(serialize = "resumption-2026-10-08")]
    Resumption20261008,
    #[strum(serialize = "server-side-fallback-2026-06-01")]
    ServerSideFallback20260601,
    #[strum(serialize = "server-side-fallback-2026-07-01")]
    ServerSideFallback20260701,
    #[strum(serialize = "spend-limit-reads-2026-09-26")]
    SpendLimitReads20260926,
    #[strum(serialize = "structured-outputs-2025-12-15")]
    StructuredOutputs20251215,
    #[strum(serialize = "task-budgets-2026-03-13")]
    TaskBudgets20260313,
    #[strum(serialize = "telemetry-destinations-2026-08-11")]
    TelemetryDestinations20260811,
    #[strum(serialize = "thinking-token-count-2026-05-13")]
    ThinkingTokenCount20260513,
    #[strum(serialize = "token-counting-2024-11-01")]
    TokenCounting20241101,
    #[strum(serialize = "user-profiles-2026-03-24")]
    UserProfiles20260324,
    #[strum(serialize = "user-profiles-2026-08-18")]
    UserProfiles20260818,
    #[strum(serialize = "user-profiles-2026-09-04")]
    UserProfiles20260904,
    #[strum(serialize = "webhooks-2026-10-07")]
    Webhooks20261007,
    #[strum(default, transparent)]
    Other(String),
}

impl AnthropicBeta {
    pub const KNOWN: [Self; 80] = [
        Self::Oauth20250420,
        Self::WebFetch20250910,
        Self::WebSearch20250305,
        Self::ContextManagement20250627,
        Self::Compact20260112,
        Self::Compact20260904,
        Self::StructuredOutputs20251113,
        Self::AdvancedToolUse20251120,
        Self::FastMode20260201,
        Self::AdvisorTool20260301,
        Self::PerTurnControl20260701,
        Self::DangerousToolUse20260903,
        Self::Bash20241022,
        Self::Bash20250124,
        Self::ClaudeCode20250219,
        Self::CodeExecution20250825,
        Self::ComputerUse20250124,
        Self::ComputerUse20251124,
        Self::Context1m20250807,
        Self::Effort20251124,
        Self::FilesApi20250414,
        Self::FineGrainedToolStreaming20250514,
        Self::InterleavedThinking20250514,
        Self::McpClient20250404,
        Self::McpClient20251120,
        Self::McpServers20251204,
        Self::MidConversationOutputConfig20260701,
        Self::MidConversationToolChanges20260701,
        Self::Output128k20250219,
        Self::PromptCachingScope20260105,
        Self::Skills20251002,
        Self::StructuredOutput20240301,
        Self::TextEditor20241022,
        Self::TextEditor20250124,
        Self::ThinkingBindingControls20260801,
        Self::ThinkingDisplayTitles20261201,
        Self::ThinkingDisplayUpdates20260818,
        Self::TokenEfficientTools20250219,
        Self::ToolExamples20251029,
        Self::ToolSearchTool20251019,
        Self::InlineTools20260915,
        Self::AfkMode20260131,
        Self::AgentMemory20260722,
        Self::AnalyticsUsageCost20260824,
        Self::CacheDiagnosis20260407,
        Self::CePlugins20260901,
        Self::CeUserManagement20260713,
        Self::CodeExecution20250522,
        Self::ComputerUse20241022,
        Self::DevFullThinking20250514,
        Self::Dreaming20260421,
        Self::ExperimentalClaudeTag20261021,
        Self::ExtendedCacheTtl20250411,
        Self::FallbackCredit20260601,
        Self::FallbackCredit20260701,
        Self::ManagedAgents20260401,
        Self::McpClient20260915,
        Self::McpClient20261121,
        Self::McpTunnels20260622,
        Self::MessageBatches20240924,
        Self::MessageThreads20260812,
        Self::MidConversationSystemClearAt20260821,
        Self::ModelContextWindowExceeded20250826,
        Self::Output300k20260324,
        Self::Pdfs20240925,
        Self::PromptCaching20240731,
        Self::RedactThinking20260212,
        Self::Resumption20261008,
        Self::ServerSideFallback20260601,
        Self::ServerSideFallback20260701,
        Self::SpendLimitReads20260926,
        Self::StructuredOutputs20251215,
        Self::TaskBudgets20260313,
        Self::TelemetryDestinations20260811,
        Self::ThinkingTokenCount20260513,
        Self::TokenCounting20241101,
        Self::UserProfiles20260324,
        Self::UserProfiles20260818,
        Self::UserProfiles20260904,
        Self::Webhooks20261007,
    ];

    pub fn as_str(&self) -> &str {
        self.as_ref()
    }

    pub fn is_dangerous_tool_use(&self) -> bool {
        self.as_str().starts_with(DANGEROUS_TOOL_USE_PREFIX)
    }

    pub fn on(&self, provider: BetaProvider) -> Option<Self> {
        let resolved = match self {
            Self::Other(raw) => raw.parse().unwrap(),
            _ => self.clone(),
        };
        if resolved.rejected_by().contains(&provider) {
            return None;
        }
        Some(match (resolved, provider) {
            (
                Self::AdvancedToolUse20251120,
                BetaProvider::Bedrock | BetaProvider::BedrockMantle | BetaProvider::VertexAi,
            ) => Self::ToolSearchTool20251019,
            (beta, _) => beta,
        })
    }

    fn rejected_by(&self) -> &'static [BetaProvider] {
        match self {
            Self::AdvancedToolUse20251120 | Self::ToolSearchTool20251019 => {
                &[BetaProvider::BedrockConverse, BetaProvider::Databricks]
            }
            Self::AdvisorTool20260301 | Self::Resumption20261008 => &[
                BetaProvider::AzureAi,
                BetaProvider::BedrockConverse,
                BetaProvider::Bedrock,
                BetaProvider::BedrockMantle,
                BetaProvider::VertexAi,
                BetaProvider::Databricks,
            ],
            Self::AfkMode20260131
            | Self::CePlugins20260901
            | Self::CeUserManagement20260713
            | Self::Dreaming20260421
            | Self::ExperimentalClaudeTag20261021
            | Self::ExtendedCacheTtl20250411
            | Self::FallbackCredit20260601
            | Self::FallbackCredit20260701
            | Self::ManagedAgents20260401
            | Self::McpTunnels20260622
            | Self::MidConversationSystemClearAt20260821
            | Self::ModelContextWindowExceeded20250826
            | Self::Oauth20250420
            | Self::Pdfs20240925
            | Self::PromptCaching20240731
            | Self::PromptCachingScope20260105
            | Self::RedactThinking20260212
            | Self::SpendLimitReads20260926
            | Self::StructuredOutputs20251215
            | Self::TaskBudgets20260313
            | Self::TelemetryDestinations20260811
            | Self::ThinkingTokenCount20260513
            | Self::TokenCounting20241101
            | Self::UserProfiles20260324
            | Self::UserProfiles20260818
            | Self::UserProfiles20260904 => &[
                BetaProvider::BedrockConverse,
                BetaProvider::Bedrock,
                BetaProvider::BedrockMantle,
                BetaProvider::Databricks,
            ],
            Self::AgentMemory20260722
            | Self::Bash20241022
            | Self::Bash20250124
            | Self::DevFullThinking20250514
            | Self::McpServers20251204
            | Self::StructuredOutput20240301
            | Self::TextEditor20241022
            | Self::TextEditor20250124 => BetaProvider::VARIANTS,
            Self::AnalyticsUsageCost20260824
            | Self::CacheDiagnosis20260407
            | Self::CodeExecution20250522
            | Self::CodeExecution20250825
            | Self::ComputerUse20241022
            | Self::FastMode20260201
            | Self::FilesApi20250414
            | Self::McpClient20250404
            | Self::McpClient20251120
            | Self::McpClient20260915
            | Self::McpClient20261121
            | Self::MessageBatches20240924
            | Self::MessageThreads20260812
            | Self::Output300k20260324
            | Self::ServerSideFallback20260701
            | Self::Skills20251002
            | Self::WebFetch20250910
            | Self::Webhooks20261007 => &[
                BetaProvider::BedrockConverse,
                BetaProvider::Bedrock,
                BetaProvider::BedrockMantle,
                BetaProvider::VertexAi,
                BetaProvider::Databricks,
            ],
            Self::ClaudeCode20250219
            | Self::PerTurnControl20260701
            | Self::ToolExamples20251029 => &[
                BetaProvider::BedrockConverse,
                BetaProvider::Bedrock,
                BetaProvider::Databricks,
            ],
            Self::Compact20260112
            | Self::ContextManagement20250627
            | Self::DangerousToolUse20260903
            | Self::ServerSideFallback20260601 => &[BetaProvider::BedrockConverse],
            Self::ComputerUse20250124
            | Self::ComputerUse20251124
            | Self::Context1m20250807
            | Self::Effort20251124
            | Self::FineGrainedToolStreaming20250514
            | Self::ThinkingBindingControls20260801
            | Self::ThinkingDisplayTitles20261201
            | Self::ThinkingDisplayUpdates20260818 => &[],
            Self::InterleavedThinking20250514
            | Self::Output128k20250219
            | Self::TokenEfficientTools20250219
            | Self::WebSearch20250305 => &[BetaProvider::BedrockConverse, BetaProvider::Bedrock],
            Self::Compact20260904
            | Self::InlineTools20260915
            | Self::MidConversationOutputConfig20260701
            | Self::MidConversationToolChanges20260701 => &[
                BetaProvider::BedrockConverse,
                BetaProvider::BedrockMantle,
                BetaProvider::Databricks,
            ],
            Self::StructuredOutputs20251113 => &[BetaProvider::Bedrock],
            Self::Other(_) if self.is_dangerous_tool_use() => {
                Self::DangerousToolUse20260903.rejected_by()
            }
            Self::Other(_) => BetaProvider::VARIANTS,
        }
    }
}

impl PartialEq for AnthropicBeta {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for AnthropicBeta {}

impl Hash for AnthropicBeta {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

impl PartialOrd for AnthropicBeta {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AnthropicBeta {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}

/// The values of one `anthropic-beta` header: sorted, deduplicated, comma-joined on the wire.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BetaSet(BTreeSet<AnthropicBeta>);

impl BetaSet {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn contains(&self, beta: &AnthropicBeta) -> bool {
        self.0.contains(beta)
    }

    pub fn iter(&self) -> impl Iterator<Item = &AnthropicBeta> {
        self.0.iter()
    }

    pub fn union(self, other: Self) -> Self {
        self.0.into_iter().chain(other.0).collect()
    }
}

impl FromIterator<AnthropicBeta> for BetaSet {
    fn from_iter<I: IntoIterator<Item = AnthropicBeta>>(betas: I) -> Self {
        Self(betas.into_iter().collect())
    }
}

impl IntoIterator for BetaSet {
    type Item = AnthropicBeta;
    type IntoIter = std::collections::btree_set::IntoIter<AnthropicBeta>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl FromStr for BetaSet {
    type Err = Infallible;

    fn from_str(header: &str) -> Result<Self, Infallible> {
        Ok(header
            .split(',')
            .map(str::trim)
            .filter(|piece| !piece.is_empty())
            .map(|piece| AnthropicBeta::from_str(piece).unwrap_or_else(|never| match never {}))
            .collect())
    }
}

impl fmt::Display for BetaSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut betas = self.0.iter();
        let Some(first) = betas.next() else {
            return Ok(());
        };
        f.write_str(first.as_str())?;
        betas.try_for_each(|beta| write!(f, ",{beta}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use indexmap::IndexMap;
    use rstest::rstest;
    use std::collections::BTreeSet;

    fn beta_headers_config() -> IndexMap<String, serde_json::Value> {
        serde_json::from_str(include_str!(
            "../../../../../../anthropic_beta_headers_config.json"
        ))
        .unwrap()
    }

    fn set(header: &str) -> BetaSet {
        header.parse().unwrap_or_else(|never| match never {})
    }

    #[rstest]
    fn every_known_beta_parses_back_to_itself(
        #[values(
            AnthropicBeta::Oauth20250420,
            AnthropicBeta::WebFetch20250910,
            AnthropicBeta::WebSearch20250305,
            AnthropicBeta::ContextManagement20250627,
            AnthropicBeta::Compact20260112,
            AnthropicBeta::Compact20260904,
            AnthropicBeta::StructuredOutputs20251113,
            AnthropicBeta::AdvancedToolUse20251120,
            AnthropicBeta::FastMode20260201,
            AnthropicBeta::AdvisorTool20260301,
            AnthropicBeta::PerTurnControl20260701,
            AnthropicBeta::DangerousToolUse20260903,
            AnthropicBeta::Bash20241022,
            AnthropicBeta::Bash20250124,
            AnthropicBeta::ClaudeCode20250219,
            AnthropicBeta::CodeExecution20250825,
            AnthropicBeta::ComputerUse20250124,
            AnthropicBeta::ComputerUse20251124,
            AnthropicBeta::Context1m20250807,
            AnthropicBeta::Effort20251124,
            AnthropicBeta::FilesApi20250414,
            AnthropicBeta::FineGrainedToolStreaming20250514,
            AnthropicBeta::InterleavedThinking20250514,
            AnthropicBeta::McpClient20250404,
            AnthropicBeta::McpClient20251120,
            AnthropicBeta::McpServers20251204,
            AnthropicBeta::MidConversationOutputConfig20260701,
            AnthropicBeta::MidConversationToolChanges20260701,
            AnthropicBeta::Output128k20250219,
            AnthropicBeta::PromptCachingScope20260105,
            AnthropicBeta::Skills20251002,
            AnthropicBeta::StructuredOutput20240301,
            AnthropicBeta::TextEditor20241022,
            AnthropicBeta::TextEditor20250124,
            AnthropicBeta::ThinkingBindingControls20260801,
            AnthropicBeta::ThinkingDisplayTitles20261201,
            AnthropicBeta::ThinkingDisplayUpdates20260818,
            AnthropicBeta::TokenEfficientTools20250219,
            AnthropicBeta::ToolExamples20251029,
            AnthropicBeta::ToolSearchTool20251019,
            AnthropicBeta::InlineTools20260915,
            AnthropicBeta::AfkMode20260131,
            AnthropicBeta::AgentMemory20260722,
            AnthropicBeta::AnalyticsUsageCost20260824,
            AnthropicBeta::CacheDiagnosis20260407,
            AnthropicBeta::CePlugins20260901,
            AnthropicBeta::CeUserManagement20260713,
            AnthropicBeta::CodeExecution20250522,
            AnthropicBeta::ComputerUse20241022,
            AnthropicBeta::DevFullThinking20250514,
            AnthropicBeta::Dreaming20260421,
            AnthropicBeta::ExperimentalClaudeTag20261021,
            AnthropicBeta::ExtendedCacheTtl20250411,
            AnthropicBeta::FallbackCredit20260601,
            AnthropicBeta::FallbackCredit20260701,
            AnthropicBeta::ManagedAgents20260401,
            AnthropicBeta::McpClient20260915,
            AnthropicBeta::McpClient20261121,
            AnthropicBeta::McpTunnels20260622,
            AnthropicBeta::MessageBatches20240924,
            AnthropicBeta::MessageThreads20260812,
            AnthropicBeta::MidConversationSystemClearAt20260821,
            AnthropicBeta::ModelContextWindowExceeded20250826,
            AnthropicBeta::Output300k20260324,
            AnthropicBeta::Pdfs20240925,
            AnthropicBeta::PromptCaching20240731,
            AnthropicBeta::RedactThinking20260212,
            AnthropicBeta::Resumption20261008,
            AnthropicBeta::ServerSideFallback20260601,
            AnthropicBeta::ServerSideFallback20260701,
            AnthropicBeta::SpendLimitReads20260926,
            AnthropicBeta::StructuredOutputs20251215,
            AnthropicBeta::TaskBudgets20260313,
            AnthropicBeta::TelemetryDestinations20260811,
            AnthropicBeta::ThinkingTokenCount20260513,
            AnthropicBeta::TokenCounting20241101,
            AnthropicBeta::UserProfiles20260324,
            AnthropicBeta::UserProfiles20260818,
            AnthropicBeta::UserProfiles20260904,
            AnthropicBeta::Webhooks20261007
        )]
        beta: AnthropicBeta,
    ) {
        let parsed: AnthropicBeta = beta.as_str().parse().unwrap();
        assert!(!matches!(parsed, AnthropicBeta::Other(_)));
        assert_eq!(parsed, beta);
        assert!(AnthropicBeta::KNOWN.contains(&beta));
    }

    #[rstest]
    fn known_betas_are_exactly_the_config_keys() {
        let config = beta_headers_config();
        let config_keys: BTreeSet<String> = config
            .iter()
            .filter(|(provider, _)| provider.as_str() != "description")
            .flat_map(|(_, column)| {
                column
                    .as_object()
                    .into_iter()
                    .flat_map(|values| values.keys().cloned())
            })
            .collect();
        let known_keys: BTreeSet<String> = AnthropicBeta::KNOWN
            .iter()
            .map(|beta| beta.as_str().to_string())
            .collect();
        assert_eq!(known_keys, config_keys);
    }

    #[rstest]
    #[case::anthropic(BetaProvider::Anthropic)]
    #[case::azure_ai(BetaProvider::AzureAi)]
    #[case::bedrock_converse(BetaProvider::BedrockConverse)]
    #[case::bedrock(BetaProvider::Bedrock)]
    #[case::bedrock_mantle(BetaProvider::BedrockMantle)]
    #[case::vertex_ai(BetaProvider::VertexAi)]
    #[case::databricks(BetaProvider::Databricks)]
    fn provider_columns_match_beta_provider_variants(#[case] provider: BetaProvider) {
        let config = beta_headers_config();
        let config_columns: Vec<String> = config
            .keys()
            .filter(|column| column.as_str() != "description" && !column.ends_with("_header_only"))
            .cloned()
            .collect();
        let beta_provider_columns: Vec<String> = BetaProvider::VARIANTS
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(config_columns, beta_provider_columns);
        assert_eq!(
            provider.to_string().parse::<BetaProvider>().unwrap(),
            provider
        );
    }

    #[rstest]
    fn on_matches_every_config_cell() {
        let config = beta_headers_config();
        for provider in BetaProvider::VARIANTS {
            for beta in &AnthropicBeta::KNOWN {
                let cell = |column: &str| {
                    config
                        .get(column)
                        .and_then(serde_json::Value::as_object)
                        .and_then(|values| values.get(beta.as_str()))
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_string)
                };
                let expected =
                    cell(&format!("{provider}_header_only")).or_else(|| cell(provider.as_ref()));
                let actual = beta.on(*provider).map(|name| name.to_string());
                assert_eq!(actual, expected, "provider {provider}, beta {beta}");
                if matches!(beta, AnthropicBeta::AdvancedToolUse20251120)
                    && matches!(
                        provider,
                        BetaProvider::Bedrock
                            | BetaProvider::BedrockMantle
                            | BetaProvider::VertexAi
                    )
                {
                    let parsed: AnthropicBeta = actual.as_deref().unwrap().parse().unwrap();
                    assert!(AnthropicBeta::KNOWN.contains(&parsed));
                    assert!(!matches!(parsed, AnthropicBeta::Other(_)));
                }
            }
        }
    }

    #[rstest]
    #[case::renamed(
        "advanced-tool-use-2025-11-20",
        BetaProvider::Bedrock,
        Some(AnthropicBeta::ToolSearchTool20251019)
    )]
    #[case::kept(
        "oauth-2025-04-20",
        BetaProvider::Anthropic,
        Some(AnthropicBeta::Oauth20250420)
    )]
    #[case::rejected("skills-2025-10-02", BetaProvider::VertexAi, None)]
    #[case::unknown("example-beta-2099-01-01", BetaProvider::Anthropic, None)]
    fn on_resolves_known_spellings_held_as_other(
        #[case] raw: &str,
        #[case] provider: BetaProvider,
        #[case] expected: Option<AnthropicBeta>,
    ) {
        let actual = AnthropicBeta::Other(raw.to_string()).on(provider);
        assert_eq!(actual, expected);
        assert!(!matches!(actual, Some(AnthropicBeta::Other(_))));
    }

    #[rstest]
    #[case::anthropic(BetaProvider::Anthropic)]
    #[case::azure_ai(BetaProvider::AzureAi)]
    #[case::bedrock_converse(BetaProvider::BedrockConverse)]
    #[case::bedrock(BetaProvider::Bedrock)]
    #[case::bedrock_mantle(BetaProvider::BedrockMantle)]
    #[case::vertex_ai(BetaProvider::VertexAi)]
    #[case::databricks(BetaProvider::Databricks)]
    fn unknown_beta_is_rejected_by_every_provider(#[case] provider: BetaProvider) {
        assert_eq!(
            AnthropicBeta::Other("example-beta-2099-01-01".into()).on(provider),
            None
        );
    }

    #[rstest]
    #[case::anthropic(BetaProvider::Anthropic, true)]
    #[case::azure_ai(BetaProvider::AzureAi, true)]
    #[case::bedrock_converse(BetaProvider::BedrockConverse, false)]
    #[case::bedrock(BetaProvider::Bedrock, true)]
    #[case::bedrock_mantle(BetaProvider::BedrockMantle, true)]
    #[case::vertex_ai(BetaProvider::VertexAi, true)]
    #[case::databricks(BetaProvider::Databricks, true)]
    fn a_newer_dangerous_tool_use_beta_follows_the_default_cell_unchanged(
        #[case] provider: BetaProvider,
        #[case] forwarded: bool,
    ) {
        let newer = AnthropicBeta::Other("dangerous-tool-use-2099-01-01".into());
        assert_eq!(
            newer.on(provider).map(|beta| beta.to_string()),
            forwarded.then(|| "dangerous-tool-use-2099-01-01".to_string())
        );
        assert_eq!(
            AnthropicBeta::DangerousToolUse20260903
                .on(provider)
                .is_some(),
            forwarded
        );
    }

    #[rstest]
    #[case::default(AnthropicBeta::DangerousToolUse20260903, true)]
    #[case::newer(AnthropicBeta::Other("dangerous-tool-use-2099-01-01".into()), true)]
    #[case::unrelated(AnthropicBeta::Context1m20250807, false)]
    #[case::prefix_without_dash(AnthropicBeta::Other("dangerous-tool-use".into()), false)]
    fn dangerous_tool_use_family_is_the_prefix(
        #[case] beta: AnthropicBeta,
        #[case] expected: bool,
    ) {
        assert_eq!(beta.is_dangerous_tool_use(), expected);
    }

    #[test]
    fn unknown_values_are_kept_verbatim() {
        let parsed: AnthropicBeta = "example-beta-2099-01-01".parse().unwrap();
        assert!(
            matches!(&parsed, AnthropicBeta::Other(value) if value == "example-beta-2099-01-01")
        );
        assert_eq!(parsed.to_string(), "example-beta-2099-01-01");
    }

    #[test]
    fn a_known_value_spelled_as_other_is_the_same_beta() {
        let spelled_out = AnthropicBeta::Other("compact-2026-01-12".to_string());
        assert_eq!(spelled_out, AnthropicBeta::Compact20260112);
        assert_eq!(
            spelled_out.cmp(&AnthropicBeta::Compact20260112),
            Ordering::Equal
        );
        assert_eq!(
            BetaSet::from_iter([spelled_out, AnthropicBeta::Compact20260112]).to_string(),
            "compact-2026-01-12"
        );
    }

    #[rstest]
    #[case::empty("", "")]
    #[case::blank_pieces(" , ,", "")]
    #[case::single("b", "b")]
    #[case::sorted("c,a", "a,c")]
    #[case::trimmed_and_deduplicated("b, a ,b", "a,b")]
    #[case::blank_pieces_skipped("a,,b", "a,b")]
    #[case::known_and_unknown_sort_together(
        "web-search-2025-03-05,claude-code-20250219,fast-mode-2026-02-01",
        "claude-code-20250219,fast-mode-2026-02-01,web-search-2025-03-05"
    )]
    fn header_values_round_trip_sorted_and_deduplicated(#[case] header: &str, #[case] wire: &str) {
        assert_eq!(set(header).to_string(), wire);
        assert_eq!(set(header).is_empty(), wire.is_empty());
    }

    #[rstest]
    #[case::disjoint("a,c", "b", "a,b,c")]
    #[case::overlapping("a,b", "b,c", "a,b,c")]
    #[case::empty_right("a", "", "a")]
    #[case::empty_left("", "a", "a")]
    fn union_merges_both_sides(#[case] left: &str, #[case] right: &str, #[case] wire: &str) {
        assert_eq!(set(left).union(set(right)).to_string(), wire);
    }

    #[test]
    fn contains_matches_by_wire_value() {
        let betas = set("oauth-2025-04-20,claude-code-20250219");
        assert!(betas.contains(&AnthropicBeta::Oauth20250420));
        assert!(betas.contains(&AnthropicBeta::Other("claude-code-20250219".into())));
        assert!(!betas.contains(&AnthropicBeta::FastMode20260201));
    }
}

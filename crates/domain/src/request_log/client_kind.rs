//! The client behind a request, from its `User-Agent` (design §8.26.5; the design names
//! claude-code, codex and cursor, the other classes are this module's ruling).

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClientKind {
    ClaudeCode,
    Codex,
    Cursor,
    OpenAiSdk,
    AnthropicSdk,
    Browser,
    Curl,
    Other,
}

persisted_names!(ClientKind, name, {
    ClaudeCode => "claude_code",
    Codex => "codex",
    Cursor => "cursor",
    OpenAiSdk => "openai_sdk",
    AnthropicSdk => "anthropic_sdk",
    Browser => "browser",
    Curl => "curl",
    Other => "other",
});

/// The first matching class, most specific first.
pub fn classify_client(user_agent: &str) -> ClientKind {
    let ua = user_agent.to_ascii_lowercase();
    let has = |needle: &str| ua.contains(needle);
    if has("claude-code") || has("claude-cli") || has("claude_code") {
        ClientKind::ClaudeCode
    } else if has("codex") {
        ClientKind::Codex
    } else if has("cursor") {
        ClientKind::Cursor
    } else if has("anthropic") {
        ClientKind::AnthropicSdk
    } else if has("openai") {
        ClientKind::OpenAiSdk
    } else if has("curl/") {
        ClientKind::Curl
    } else if has("mozilla/") {
        ClientKind::Browser
    } else {
        ClientKind::Other
    }
}

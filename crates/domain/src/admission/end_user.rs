//! Where a request's end-user identity is read from (design §6.1 "EndUser 识别来源").

/// A request field that may carry the caller's end-user identifier; stored by name in
/// `teams.end_user_sources` and `api_keys.end_user_sources`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EndUserSource {
    /// The end-user request header (header parsing is in P3).
    Header,
    /// The OpenAI-style body field `user`.
    BodyUser,
    /// Anthropic `metadata.user_id`.
    AnthropicMetadataUserId,
    /// Responses `safety_identifier`.
    SafetyIdentifier,
}

persisted_names!(EndUserSource, name, {
    Header => "header",
    BodyUser => "body_user",
    AnthropicMetadataUserId => "anthropic_metadata_user_id",
    SafetyIdentifier => "safety_identifier",
});

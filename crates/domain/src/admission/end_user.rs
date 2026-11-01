//! Where a request's end-user identity is read from (design §6.1 "EndUser 识别来源").

use crate::ids::EndUserRef;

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

/// Sources used when neither the key nor the team configures any (design §6.1): Anthropic
/// `metadata.user_id` and `safety_identifier` are opt-in.
pub const DEFAULT_SOURCES: [EndUserSource; 2] = [EndUserSource::Header, EndUserSource::BodyUser];

/// The end-user candidates a request carries, one per source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestIdentities {
    pub header: Option<String>,
    pub body_user: Option<String>,
    pub anthropic_user_id: Option<String>,
    pub safety_identifier: Option<String>,
}

impl RequestIdentities {
    fn get(&self, source: EndUserSource) -> Option<&String> {
        match source {
            EndUserSource::Header => self.header.as_ref(),
            EndUserSource::BodyUser => self.body_user.as_ref(),
            EndUserSource::AnthropicMetadataUserId => self.anthropic_user_id.as_ref(),
            EndUserSource::SafetyIdentifier => self.safety_identifier.as_ref(),
        }
    }
}

/// The first non-empty value in `sources` order.
pub fn pick_end_user(sources: &[EndUserSource], ids: &RequestIdentities) -> Option<EndUserRef> {
    sources
        .iter()
        .find_map(|s| ids.get(*s).and_then(|v| EndUserRef::new(v.as_str()).ok()))
}

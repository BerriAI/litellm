//! Where a request's end-user identity is read from (design §6.1 "EndUser 识别来源").

use crate::ids::EndUserRef;
use crate::limits::LimitPolicy;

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

/// The policy an end user is held to (plan D15-a): its own when one was set explicitly, else the
/// organization's default end-user policy (auto-created end users store none and inherit).
pub fn effective_policy<'a>(
    own: Option<&'a LimitPolicy>,
    org_default: Option<&'a LimitPolicy>,
) -> Option<&'a LimitPolicy> {
    own.or(org_default)
}

/// The `policy_version` of an end user's budget-account limit copies (D5, D15-a): the sum of the
/// end user's and its organization's row versions. Both only grow, so the sum grows whenever
/// either the end user's own policy or the inherited organization default can have changed,
/// including a switch between inheriting and an explicit policy.
pub fn policy_version(end_user_version: u64, org_version: u64) -> u64 {
    end_user_version.saturating_add(org_version)
}

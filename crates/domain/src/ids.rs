//! Typed identifiers: ULID newtypes, prefixed request/response ids, external end-user refs.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use ulid::Ulid;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IdError {
    #[error("identifier is empty")]
    Empty,
    #[error("missing prefix `{expected}`")]
    MissingPrefix { expected: &'static str },
    #[error("invalid ulid")]
    InvalidUlid,
}

macro_rules! define_prefixed_id {
    ($(#[$meta:meta])* $name:ident, $prefix:literal) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(Ulid);

        impl $name {
            pub const PREFIX: &'static str = $prefix;

            pub fn from_ulid(ulid: Ulid) -> $name {
                $name(ulid)
            }

            pub fn ulid(&self) -> Ulid {
                self.0
            }

            pub fn timestamp_ms(&self) -> u64 {
                self.0.timestamp_ms()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", $prefix, self.0)
            }
        }

        impl FromStr for $name {
            type Err = IdError;

            fn from_str(s: &str) -> Result<$name, IdError> {
                let rest = s
                    .strip_prefix($prefix)
                    .ok_or(IdError::MissingPrefix { expected: $prefix })?;
                Ulid::from_string(rest)
                    .map($name)
                    .map_err(|_| IdError::InvalidUlid)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_str(self)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<$name, D::Error> {
                let s = String::deserialize(deserializer)?;
                s.parse().map_err(serde::de::Error::custom)
            }
        }
    };
}

define_prefixed_id!(
    /// Gateway request id: `req_` + 26-char ULID (spec §4.3).
    RequestId,
    "req_"
);
define_prefixed_id!(
    /// Responses API id: `resp_` + 26-char ULID (spec §8.15).
    ResponseId,
    "resp_"
);

macro_rules! define_ulid_id {
    ($($name:ident),* $(,)?) => {$(
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(Ulid);

        impl $name {
            pub fn new(ulid: Ulid) -> $name {
                $name(ulid)
            }

            pub fn ulid(&self) -> Ulid {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }

        impl FromStr for $name {
            type Err = IdError;

            fn from_str(s: &str) -> Result<$name, IdError> {
                Ulid::from_string(s)
                    .map($name)
                    .map_err(|_| IdError::InvalidUlid)
            }
        }
    )*};
}

define_ulid_id!(
    OrgId,
    TeamId,
    ProjectId,
    UserId,
    ApiKeyId,
    ServiceAccountId,
    TagId,
    ModelGroupId,
    DeploymentId,
    CredentialId,
    McpServerId,
    McpToolId,
    McpToolsetId,
    McpStdioSpecId,
    McpOpenapiSpecId,
    OAuthClientId,
    OAuthGrantId,
    SearchToolId,
    VectorStoreId,
    GuardrailId,
    ContentFilterListId,
    AgentId,
    PassthroughEndpointId,
    SandboxProfileId,
    ContainerId,
    OperationId,
    EventId,
    CatalogVersionId,
    InstanceId,
    IntegrationId,
    EndUserId,
    ChannelId,
    MembershipId,
    GrantId,
    LicenseId,
    IdentityProviderId,
    RoleMappingId,
    UserIdentityId,
    ScimTokenId,
    InvitationId,
    ScimGroupId,
    EmailDomainClaimId,
    JwtKeyMappingId,
    KeyStorageTargetId,
    PromptId,
    PromptVersionId,
    PolicyId,
    PolicyAttachmentId,
    SkillId,
    BlobId,
    MemoryId,
    HarnessSessionId,
    RouterProfileId,
    WorkflowRunId,
    ShadowEvalJobId,
    SandboxToolId,
    AccessGroupId,
    ToolId,
    LimitTemplateId,
    PluginId,
    ClaudeCodePluginId,
    UiPluginId,

    SubscriptionAccountId,

    ProviderBudgetId,
);

/// External end-user identifier supplied by the caller (spec §6.1).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EndUserRef(String);

impl EndUserRef {
    pub fn new(id: impl Into<String>) -> Result<EndUserRef, IdError> {
        let id = id.into();
        if id.is_empty() {
            return Err(IdError::Empty);
        }
        Ok(EndUserRef(id))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

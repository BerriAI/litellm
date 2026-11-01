//! Configuration revision vector and change notifications (design §8.12, plan D14).

use std::collections::BTreeMap;

use litellm_domain::ids::OrgId;
use serde::{Deserialize, Serialize};

pub use litellm_domain::scope::ConfigScope;

/// PostgreSQL `LISTEN`/`NOTIFY` channel carrying [`ConfigNotification`] payloads.
pub const NOTIFY_CHANNEL: &str = "litellm_config";

/// Revision of every configuration scope; `orgs` is keyed by the organization's ULID string.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionVector {
    pub global: u64,
    pub orgs: BTreeMap<OrgId, u64>,
}

impl RevisionVector {
    /// The revision of `scope`, if the vector knows it.
    pub fn get(&self, s: &ConfigScope) -> Option<u64> {
        match s {
            ConfigScope::Global => Some(self.global),
            ConfigScope::Org(id) => self.orgs.get(id).copied(),
        }
    }
}

/// A committed configuration change: the scope that changed and its new revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfigNotification {
    pub scope: ConfigScope,
    pub revision: u64,
}

/// A `NOTIFY` payload that is not a valid [`ConfigNotification`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum NotificationError {
    #[error("notification payload is not valid JSON: {0}")]
    Json(String),
    #[error("unknown notification scope `{0}`")]
    UnknownScope(String),
    #[error("invalid organization id in notification: {0}")]
    InvalidOrgId(String),
}

#[derive(Deserialize)]
struct WireIncoming {
    scope: String,
    org_id: Option<String>,
    revision: u64,
}

impl ConfigNotification {
    /// JSON payload: `{"scope":"global","revision":N}` or `{"scope":"org","org_id":"<ulid>","revision":N}`.
    pub fn to_payload(&self) -> String {
        match self.scope {
            ConfigScope::Global => format!(r#"{{"scope":"global","revision":{}}}"#, self.revision),
            ConfigScope::Org(id) => format!(
                r#"{{"scope":"org","org_id":"{id}","revision":{}}}"#,
                self.revision
            ),
        }
    }

    pub fn from_payload(s: &str) -> Result<ConfigNotification, NotificationError> {
        let wire: WireIncoming =
            serde_json::from_str(s).map_err(|e| NotificationError::Json(e.to_string()))?;
        let scope = match (wire.scope.as_str(), wire.org_id) {
            ("global", _) => ConfigScope::Global,
            ("org", Some(raw)) => {
                let id = raw
                    .parse::<OrgId>()
                    .map_err(|e| NotificationError::InvalidOrgId(format!("{raw}: {e}")))?;
                ConfigScope::Org(id)
            }
            ("org", None) => {
                return Err(NotificationError::InvalidOrgId("missing org_id".to_owned()));
            }
            (other, _) => return Err(NotificationError::UnknownScope(other.to_owned())),
        };
        Ok(ConfigNotification {
            scope,
            revision: wire.revision,
        })
    }
}

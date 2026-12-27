mod queries;
mod repository;

use chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::RawJson;
pub use repository::DiscoveryRepository;

pub struct DiscoveryState {
    pub setting: Option<RawJson>,
    pub initialized: bool,
    pub sources: Vec<RawJson>,
    pub now: DateTime<Utc>,
}

pub struct DiscoveryPage {
    pub agents: Vec<RawJson>,
    pub counts: Vec<(Uuid, i64)>,
}

pub struct ObservedAgent {
    pub external_id: String,
    pub name: String,
    pub version: Option<String>,
}

pub struct NewDiscoverySource {
    pub source_id: Uuid,
    pub name: String,
    pub credential_name: String,
    pub scope: String,
    pub provider: String,
    pub account: Option<String>,
    pub project: Option<String>,
    pub region: Option<String>,
    pub project_number: Option<String>,
    pub interval_seconds: i32,
    pub due: DateTime<Utc>,
}

pub struct DiscoveryEdit {
    pub name: String,
    pub interval_seconds: i32,
    pub credential_name: String,
    pub state: String,
    pub moved: bool,
    pub due: DateTime<Utc>,
    pub source_id: Uuid,
}

pub struct DiscoveryCompletion {
    pub outcome: String,
    pub failure: Option<String>,
    pub due: DateTime<Utc>,
    pub failures: i32,
    pub crashes: i32,
    pub retry_after: Option<DateTime<Utc>>,
    pub pause: bool,
    pub succeeded: bool,
    pub source_id: Uuid,
}

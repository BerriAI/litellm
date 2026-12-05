//! External log replay, `POST /admin/v1/external-logs` (design §8.19.5, ruling 53; legacy
//! `/v1/rust_control_plane/logs`): an outside producer hands back finished
//! `StandardLoggingPayload` records, and each accepted one becomes an `external_log` integration
//! event. Only `platform_admin` may call it
//! (`Action::IngestExternalLogs`). Only allowlisted, non-content fields are copied into the event;
//! nothing reaches the ledger, `spend_events` or `request_logs`, and the `response_cost` a
//! producer claims is carried as `reported_cost` for display only.

use std::future::Future;

use litellm_domain::authz::{Action, Decision, Target, authorize};
use litellm_domain::ids::{EventId, OrgId, TeamId};
use litellm_ports::clock::IdGen;
use litellm_ports::integration::{ExternalLogRecord, ExternalLogRepo, ExternalScopeRefusal};
use litellm_ports::tenancy::Actor;
use serde::Serialize;
use serde_json::{Map, Value, json};

use super::failure::{AdminFailure, FieldError};
use super::tenancy::audit_entry;

/// The most records one request may carry (Python `MAX_CALLBACK_LOG_RECORDS`).
pub const MAX_RECORDS: usize = 1000;
/// The largest serialized event metadata one record may produce.
pub const MAX_RECORD_BYTES: usize = 64 * 1024;
/// The longest error text kept, in characters.
const MAX_ERROR_CHARS: usize = 1024;

/// The top-level payload fields an event keeps; `response_cost` is renamed `reported_cost`.
const PAYLOAD_FIELDS: [&str; 18] = [
    "id",
    "trace_id",
    "call_type",
    "stream",
    "status",
    "custom_llm_provider",
    "model",
    "model_id",
    "model_group",
    "startTime",
    "endTime",
    "completionStartTime",
    "response_time",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cache_hit",
    "request_tags",
];

/// The payload `metadata` fields an event keeps.
const METADATA_FIELDS: [&str; 4] = [
    "user_api_key_hash",
    "user_api_key_alias",
    "user_api_key_user_id",
    "user_api_key_end_user_id",
];

const RECORD_KEYS: [&str; 3] = ["status", "standard_logging_payload", "error"];

/// One refused record of a request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RecordFailure {
    pub index: usize,
    pub error: &'static str,
}

/// The answer to one request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct IngestReply {
    pub processed: usize,
    pub failed: usize,
    pub failures: Vec<RecordFailure>,
}

fn malformed(reason: &str) -> AdminFailure {
    AdminFailure::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// The records of `body`: `{"records": [...]}` with 1 to [`MAX_RECORDS`] entries (422 otherwise,
/// never cut), each an object of `status` (`success` or `failure`), an object
/// `standard_logging_payload` and an optional string `error` (400 otherwise).
pub fn records_of(body: &Value) -> Result<&[Value], AdminFailure> {
    let object = body
        .as_object()
        .filter(|object| object.keys().all(|key| key == "records"))
        .ok_or_else(|| malformed("the body is `{\"records\": [...]}`"))?;
    let records = object
        .get("records")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("`records` is a list"))?;
    if records.is_empty() || records.len() > MAX_RECORDS {
        return Err(AdminFailure::Validation {
            fields: vec![FieldError {
                path: "records".to_owned(),
                reason: format!("holds 1 to {MAX_RECORDS} records"),
            }],
        });
    }
    for record in records {
        let fields = record
            .as_object()
            .filter(|fields| fields.keys().all(|key| RECORD_KEYS.contains(&key.as_str())))
            .ok_or_else(|| {
                malformed("a record is an object of status, standard_logging_payload and error")
            })?;
        if !matches!(
            fields.get("status").and_then(Value::as_str),
            Some("success" | "failure")
        ) {
            return Err(malformed("a record's status is success or failure"));
        }
        if !fields
            .get("standard_logging_payload")
            .is_some_and(Value::is_object)
        {
            return Err(malformed(
                "a record's standard_logging_payload is an object",
            ));
        }
        if !fields
            .get("error")
            .is_none_or(|error| error.is_string() || error.is_null())
        {
            return Err(malformed("a record's error is a string"));
        }
    }
    Ok(records)
}

fn copied(source: Option<&Map<String, Value>>, names: &[&str]) -> Map<String, Value> {
    names
        .iter()
        .filter_map(|name| {
            source
                .and_then(|fields| fields.get(*name))
                .map(|value| ((*name).to_owned(), value.clone()))
        })
        .collect()
}

fn text<'a>(fields: Option<&'a Map<String, Value>>, name: &str) -> Option<&'a str> {
    fields
        .and_then(|fields| fields.get(name))
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

/// The accepted form of one record whose shape [`records_of`] checked, or the code it is refused
/// with: `org_required` without a valid organization id, `team_unknown` for a team id that is
/// not one, `payload_too_large` past [`MAX_RECORD_BYTES`].
pub fn accepted_record(index: usize, record: &Value) -> Result<ExternalLogRecord, &'static str> {
    let payload = record
        .get("standard_logging_payload")
        .and_then(Value::as_object);
    let metadata = payload
        .and_then(|fields| fields.get("metadata"))
        .and_then(Value::as_object);
    let org = text(metadata, "user_api_key_org_id")
        .and_then(|id| id.parse::<OrgId>().ok())
        .ok_or("org_required")?;
    let team = text(metadata, "user_api_key_team_id")
        .map(|id| id.parse::<TeamId>().map_err(|_| "team_unknown"))
        .transpose()?;
    let mut kept = copied(payload, &PAYLOAD_FIELDS);
    if let Some(cost) = payload.and_then(|fields| fields.get("response_cost")) {
        kept.insert("reported_cost".to_owned(), cost.clone());
    }
    let kept_metadata = copied(metadata, &METADATA_FIELDS);
    if !kept_metadata.is_empty() {
        kept.insert("metadata".to_owned(), Value::Object(kept_metadata));
    }
    let error = text(record.as_object(), "error")
        .or_else(|| text(payload, "error_str"))
        .map(|error| error.chars().take(MAX_ERROR_CHARS).collect::<String>());
    let event = json!({
        "source": "external",
        "status": record.get("status").cloned().unwrap_or(Value::Null),
        "error": error,
        "record": kept,
    });
    if serde_json::to_vec(&event).map_or(true, |bytes| bytes.len() > MAX_RECORD_BYTES) {
        return Err("payload_too_large");
    }
    Ok(ExternalLogRecord {
        index,
        org,
        team,
        metadata: event,
    })
}

pub trait ExternalLogFlows: Send + Sync + 'static {
    fn ingest(
        &self,
        actor: &Actor,
        body: &Value,
    ) -> impl Future<Output = Result<IngestReply, AdminFailure>> + Send;
}

/// The replay use case.
pub struct ExternalLogs<R, G> {
    repo: R,
    ids: G,
}

impl<R: ExternalLogRepo, G: IdGen> ExternalLogs<R, G> {
    pub fn new(repo: R, ids: G) -> ExternalLogs<R, G> {
        ExternalLogs { repo, ids }
    }

    /// Authorizes, checks the request shape, then accepts or refuses each record on its own; the
    /// accepted ones and the audit row are written in one transaction.
    pub async fn ingest(&self, actor: &Actor, body: &Value) -> Result<IngestReply, AdminFailure> {
        if authorize(
            &actor.subject,
            &Action::IngestExternalLogs,
            &Target::default(),
        ) != Decision::Allow
        {
            return Err(AdminFailure::Forbidden);
        }
        let records = records_of(body)?;
        let mut accepted = Vec::with_capacity(records.len());
        let mut failures = Vec::new();
        for (index, record) in records.iter().enumerate() {
            match accepted_record(index, record) {
                Ok(record) => accepted.push(record),
                Err(error) => failures.push(RecordFailure { index, error }),
            }
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let refused = self
            .repo
            .ingest(&audit, &accepted, failures.len())
            .await
            .map_err(|error| {
                tracing::error!(%error, "external_logs_write_failed");
                AdminFailure::Persistence
            })?;
        let processed = accepted.len() - refused.len();
        failures.extend(refused.into_iter().map(|(index, refusal)| RecordFailure {
            index,
            error: match refusal {
                ExternalScopeRefusal::OrgUnknown => "org_unknown",
                ExternalScopeRefusal::TeamUnknown => "team_unknown",
            },
        }));
        failures.sort_by_key(|failure| failure.index);
        tracing::info!(
            processed,
            failed = failures.len(),
            actor = %actor.audit_id,
            "external_logs_ingested"
        );
        Ok(IngestReply {
            processed,
            failed: failures.len(),
            failures,
        })
    }
}

impl<R, G> ExternalLogFlows for ExternalLogs<R, G>
where
    R: ExternalLogRepo + 'static,
    G: IdGen + 'static,
{
    async fn ingest(&self, actor: &Actor, body: &Value) -> Result<IngestReply, AdminFailure> {
        ExternalLogs::ingest(self, actor, body).await
    }
}

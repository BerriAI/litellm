//! Compliance checks of one request (design §8.23.22). The rules are the pure functions of
//! `domain::platform::compliance`; this use case rebuilds their input for a request the actor may
//! read: the visibility is the one of spend event detail (`SpendFlows::events`, so a request the
//! actor cannot see is `NotFound` and a roleless actor is `Forbidden`), the audit fields come from
//! those events, and the model group and guardrail runs from the stored evidence.

use std::future::Future;

use litellm_domain::ids::RequestId;
use litellm_domain::platform::compliance::{
    ComplianceInput, ComplianceReport, GuardrailRecord, Regulation,
};
use litellm_ports::platform::{ComplianceRepo, StoredGuardrailRun};
use litellm_ports::spend::SpendEventRow;
use litellm_ports::tenancy::Actor;
use serde_json::Value;

use crate::admin::failure::AdminFailure;
use crate::admin::spend::SpendFlows;

/// What the HTTP layer calls.
pub trait ComplianceFlows: Send + Sync + 'static {
    fn check_request(
        &self,
        actor: &Actor,
        regulation: Regulation,
        request_id: &str,
    ) -> impl Future<Output = Result<ComplianceReport, AdminFailure>> + Send;
}

pub struct ComplianceAdmin<S, R> {
    spend: S,
    repo: R,
}

impl<S, R> ComplianceAdmin<S, R> {
    pub fn new(spend: S, repo: R) -> ComplianceAdmin<S, R> {
        ComplianceAdmin { spend, repo }
    }
}

/// The status word of the gateway's guardrail log in the vocabulary of the rule (the reference's
/// spend log): a failure either way is "failed to respond", which is neither an intervention nor
/// a pass.
fn log_status(stored: &str) -> &str {
    match stored {
        "flagged" => "guardrail_flagged",
        "intervened" => "guardrail_intervened",
        "failed_open" | "failed_closed" => "guardrail_failed_to_respond",
        other => other,
    }
}

fn record_of(run: StoredGuardrailRun) -> GuardrailRecord {
    GuardrailRecord {
        status: Some(log_status(&run.status).to_owned()),
        mode: Some(Value::String(run.mode)),
    }
}

/// The audit fields of the request: the first event that names a user, the time of the first
/// event.
fn audit_fields(events: &[SpendEventRow]) -> (Option<String>, Option<String>) {
    let user = events
        .iter()
        .find_map(|event| event.user)
        .map(|user| user.to_string());
    (user, events.first().map(|event| event.event_at.clone()))
}

impl<S, R> ComplianceAdmin<S, R>
where
    S: SpendFlows,
    R: ComplianceRepo,
{
    async fn input_of(
        &self,
        actor: &Actor,
        request_id: &str,
    ) -> Result<ComplianceInput, AdminFailure> {
        let events = self.spend.events(actor, request_id).await?;
        let request: RequestId = request_id.parse().map_err(|_| AdminFailure::NotFound)?;
        let org = events.first().ok_or(AdminFailure::NotFound)?.org;
        let evidence = self.repo.evidence(org, request).await.map_err(|error| {
            tracing::error!(%error, "the compliance evidence of a request could not be read");
            AdminFailure::Persistence
        })?;
        let (user_id, timestamp) = audit_fields(&events);
        Ok(ComplianceInput {
            user_id,
            model: evidence.model,
            timestamp,
            guardrails: evidence.guardrails.into_iter().map(record_of).collect(),
        })
    }
}

impl<S, R> ComplianceFlows for ComplianceAdmin<S, R>
where
    S: SpendFlows,
    R: ComplianceRepo + 'static,
{
    async fn check_request(
        &self,
        actor: &Actor,
        regulation: Regulation,
        request_id: &str,
    ) -> Result<ComplianceReport, AdminFailure> {
        let input = self.input_of(actor, request_id).await?;
        tracing::debug!(
            regulation = ?regulation,
            guardrails = input.guardrails.len(),
            "compliance_check_run"
        );
        Ok(regulation.check(&input))
    }
}

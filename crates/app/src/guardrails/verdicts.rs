//! Guardrail usage (design §8.20.5, §8.22.6). A request records what its checks ended with after
//! it is done, through a writer outside every request transaction, and the `guardrail_logging`
//! consumer turns those events into result rows and rollups. Usage is best-effort: a failed write
//! never touches the request, and a crash between settlement and write loses the row.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::mounts::MountSource;
use litellm_domain::ids::{OrgId, RequestId, TeamId};
use litellm_domain::integrations::{DeliveryError, EventBody, EventKind, IntegrationEvent};
use litellm_ports::guardrail::{GuardrailResultSink, GuardrailVerdict, GuardrailVerdictWriter};
use litellm_ports::telemetry::{DeliveryOutcome, ServiceMetrics};

use crate::integrations::InternalConsumer;

use super::runner::GuardrailResult;

pub const CONSUMER_NAME: &str = "guardrail_logging";
const METRIC_KIND: &str = "guardrail_verdict";

const CONSUMED: &[EventKind] = &[EventKind::GuardrailVerdict];

/// Where the verdicts of one request go once it is done.
#[derive(Clone)]
pub struct VerdictRecorder {
    writer: Arc<dyn GuardrailVerdictWriter>,
    metrics: Arc<dyn ServiceMetrics>,
    pub request: RequestId,
    pub org: OrgId,
    pub team: TeamId,
}

/// The services every request's recorder shares.
#[derive(Clone)]
pub struct VerdictSink {
    pub writer: Arc<dyn GuardrailVerdictWriter>,
    pub metrics: Arc<dyn ServiceMetrics>,
}

impl VerdictSink {
    pub fn recorder(&self, request: RequestId, org: OrgId, team: TeamId) -> VerdictRecorder {
        VerdictRecorder {
            writer: Arc::clone(&self.writer),
            metrics: Arc::clone(&self.metrics),
            request,
            org,
            team,
        }
    }
}

impl VerdictRecorder {
    /// The verdict of one check of this request: how it ended, what it took and which units the
    /// vendor billed, with the sources the guardrail was mounted from.
    pub(super) fn verdict(
        &self,
        mode: Mode,
        result: &GuardrailResult,
        sources: Vec<MountSource>,
    ) -> GuardrailVerdict {
        GuardrailVerdict {
            request: self.request,
            guardrail: result.guardrail,
            mode,
            status: result.status,
            took_ms: u64::try_from(result.took.as_millis()).unwrap_or(u64::MAX),
            units: result
                .units
                .iter()
                .map(|(unit, count)| (unit.as_str().to_owned(), *count))
                .collect(),
            sources,
            score: result
                .detection
                .as_ref()
                .and_then(|detection| detection.score)
                .map(|score| f64::from(score.get())),
            org: self.org,
            team: self.team,
        }
    }

    /// Writes the verdicts in the background. A write that fails is counted and logged without
    /// content, and the verdict is lost.
    pub(super) fn spawn(&self, verdicts: Vec<GuardrailVerdict>) {
        if verdicts.is_empty() {
            return;
        }
        let writer = Arc::clone(&self.writer);
        let metrics = Arc::clone(&self.metrics);
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            lost(metrics.as_ref(), verdicts.len());
            return;
        };
        runtime.spawn(async move {
            for verdict in &verdicts {
                if let Err(error) = writer.write(verdict).await {
                    tracing::warn!(
                        guardrail = %verdict.guardrail,
                        request = %verdict.request,
                        %error,
                        "guardrail verdict was not recorded"
                    );
                    lost(metrics.as_ref(), 1);
                }
            }
        });
    }
}

fn lost(metrics: &dyn ServiceMetrics, count: usize) {
    tracing::warn!(
        count,
        "guardrail verdicts were dropped before they were written"
    );
    for _ in 0..count {
        metrics.integration_delivery(METRIC_KIND, DeliveryOutcome::PermanentEvent);
    }
}

/// The internal consumer that writes `guardrail_results` and `guardrail_rollups` from the
/// verdict events.
pub struct GuardrailLogging {
    sink: Arc<dyn GuardrailResultSink>,
}

impl GuardrailLogging {
    pub fn new(sink: Arc<dyn GuardrailResultSink>) -> GuardrailLogging {
        GuardrailLogging { sink }
    }
}

fn verdict_of(event: &IntegrationEvent) -> Option<(GuardrailVerdict, i64)> {
    let (EventBody::Other(metadata), Some(org), Some(team)) = (&event.body, event.org, event.team)
    else {
        return None;
    };
    GuardrailVerdict::from_metadata(metadata, org, team)
}

impl InternalConsumer for GuardrailLogging {
    fn name(&self) -> &'static str {
        CONSUMER_NAME
    }

    fn consumes(&self) -> &'static [EventKind] {
        CONSUMED
    }

    fn handle<'a>(
        &'a self,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            let verdicts: Vec<(GuardrailVerdict, i64)> = batch
                .iter()
                .filter_map(|event| {
                    let verdict = verdict_of(event);
                    if verdict.is_none() {
                        tracing::warn!(seq = event.seq, "a guardrail verdict event was skipped");
                    }
                    verdict
                })
                .collect();
            if verdicts.is_empty() {
                return Ok(());
            }
            self.sink.store(&verdicts).await.map_err(|error| {
                tracing::warn!(%error, "guardrail results were not stored");
                DeliveryError::Retryable { retry_after: None }
            })
        })
    }
}

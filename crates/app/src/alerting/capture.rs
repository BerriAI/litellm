//! The daily spend capture check (design §8.22.2 `failed_tracking_spend` source ③): what the
//! gateway captured for a provider against the provider's own bill of the previous UTC day.

use std::sync::Arc;

use jiff::civil::Time;
use jiff::{Span, tz::TimeZone};
use litellm_domain::alerting::{AlertType, Level};
use litellm_ports::alerting::{BillingSource, OpsAlert, OpsAlertWriter, SpendAlertSource};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::telemetry::ServiceMetrics;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use serde_json::json;

use super::detectors::emit;
use crate::jobs::{Job, Schedule};

pub const CAPTURE_JOB: JobName = JobName("spend_capture_check");

/// The daily run time, UTC.
pub const CAPTURE_AT: Time = Time::constant(1, 15, 0, 0);

/// A provider of the gateway and, when it has a billing credential, its bill.
pub struct ProviderBill {
    pub provider: String,
    pub source: Option<Arc<dyn BillingSource>>,
}

pub struct SpendCaptureCheck {
    spend: Arc<dyn SpendAlertSource>,
    providers: Vec<ProviderBill>,
    ops: Arc<dyn OpsAlertWriter>,
    metrics: Arc<dyn ServiceMetrics>,
    clock: Arc<dyn Clock>,
    threshold: Decimal,
}

impl SpendCaptureCheck {
    /// `threshold` is the capture share below which the check alerts.
    pub fn new(
        spend: Arc<dyn SpendAlertSource>,
        providers: Vec<ProviderBill>,
        ops: Arc<dyn OpsAlertWriter>,
        metrics: Arc<dyn ServiceMetrics>,
        clock: Arc<dyn Clock>,
        threshold: Decimal,
    ) -> SpendCaptureCheck {
        SpendCaptureCheck {
            spend,
            providers,
            ops,
            metrics,
            clock,
            threshold,
        }
    }

    async fn alert(&self, summary: String, detail: serde_json::Value) {
        emit(
            self.ops.as_ref(),
            OpsAlert {
                alert_type: AlertType::FailedTrackingSpend,
                level: Level::High,
                org: None,
                summary,
                detail,
            },
        )
        .await;
    }

    async fn check(&self, bill: &ProviderBill, source: &dyn BillingSource, day: jiff::civil::Date) {
        let provider = bill.provider.as_str();
        let billed = match source.billed(day).await {
            Ok(billed) => billed,
            Err(error) => {
                tracing::warn!(provider, %day, %error, "provider bill could not be read");
                self.alert(
                    format!("the {provider} bill of {day} could not be read for the capture check"),
                    json!({ "reason": "bill_unreadable", "provider": provider, "day": day.to_string() }),
                )
                .await;
                return;
            }
        };
        let captured = match self.spend.captured(day, provider).await {
            Ok(captured) => captured,
            Err(error) => {
                tracing::warn!(provider, %day, %error, "captured spend could not be read");
                return;
            }
        };
        let ratio = (billed > Decimal::ZERO)
            .then(|| captured.checked_div(billed))
            .flatten();
        if let Err(error) = self
            .spend
            .record_capture(day, provider, captured, billed, ratio)
            .await
        {
            tracing::warn!(provider, %day, %error, "capture check row was not written");
        }
        let Some(ratio) = ratio else {
            self.metrics.spend_capture_rate(provider, None);
            return;
        };
        self.metrics.spend_capture_rate(provider, ratio.to_f64());
        if ratio < self.threshold {
            self.alert(
                format!("spend capture for {provider} on {day} is below the threshold"),
                json!({
                    "reason": "capture_rate_low",
                    "provider": provider,
                    "day": day.to_string(),
                    "captured": captured.to_string(),
                    "billed": billed.to_string(),
                    "ratio": ratio.to_string(),
                    "threshold": self.threshold.to_string(),
                }),
            )
            .await;
        }
    }

    pub async fn run(&self) -> Result<(), JobError> {
        let today = self.clock.now().to_zoned(TimeZone::UTC).date();
        let day = today
            .checked_sub(Span::new().days(1))
            .map_err(|error| JobError::Job(error.to_string()))?;
        for bill in &self.providers {
            match &bill.source {
                Some(source) => self.check(bill, source.as_ref(), day).await,
                None => self.metrics.spend_capture_rate(&bill.provider, None),
            }
        }
        Ok(())
    }
}

impl Job for SpendCaptureCheck {
    fn name(&self) -> JobName {
        CAPTURE_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(CAPTURE_AT)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.run().await
    }
}

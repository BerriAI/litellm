//! Where a closed window goes. Every report is POSTed as JSON to LiteLLM's collector, and the
//! answer decides whether the window is kept for the next flush.

use std::time::Duration;

use futures_util::future::BoxFuture;

use crate::report::Report;

/// TODO(telemetry): replace with LiteLLM's collector once it exists. The `.invalid` host never
/// resolves, so an opted-in instance retries instead of sending anywhere until then.
pub const COLLECTOR_URL: &str = "https://telemetry.litellm.invalid/v1/reports";

const TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportOutcome {
    Sent,
    /// The collector refused the report, so sending it again would not help.
    Rejected,
    /// The report may be accepted later, so its window is kept.
    Retry,
}

impl ExportOutcome {
    fn of_status(status: u16) -> Self {
        match status {
            200..=299 => Self::Sent,
            408 | 409 | 429 | 500.. => Self::Retry,
            _ => Self::Rejected,
        }
    }
}

pub trait Exporter: Send + Sync {
    fn export<'a>(&'a self, report: &'a Report) -> BoxFuture<'a, ExportOutcome>;
}

pub struct HttpExporter {
    client: litellm_http::Client,
    url: String,
}

impl HttpExporter {
    pub fn new(client: litellm_http::Client, url: impl Into<String>) -> Self {
        Self {
            client,
            url: url.into(),
        }
    }
}

impl Exporter for HttpExporter {
    fn export<'a>(&'a self, report: &'a Report) -> BoxFuture<'a, ExportOutcome> {
        Box::pin(async move {
            let sent = self
                .client
                .post(&self.url)
                .header("content-type", "application/json")
                .timeout(TIMEOUT)
                .body(report.to_json())
                .send()
                .await;
            match sent {
                Ok(response) => ExportOutcome::of_status(response.status().as_u16()),
                Err(error) if error.is_builder() => ExportOutcome::Rejected,
                Err(_) => ExportOutcome::Retry,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use rstest::rstest;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{body_json, header, method, path},
    };

    use super::*;
    use crate::records::{InstanceInfo, TelemetryGroup};

    fn report() -> Report {
        Report {
            instance: InstanceInfo {
                instance_id: "instance".to_owned(),
                litellm_version: "1.0.0".to_owned(),
                groups: BTreeSet::from([TelemetryGroup::Heartbeat]),
                config_keys: BTreeSet::new(),
            },
            window_start: 0.0,
            window_end: 300.0,
            requests: Default::default(),
            attempts: Default::default(),
            ui_events: Default::default(),
            dropped_records: 0,
        }
    }

    #[rstest]
    #[case::accepted(202, ExportOutcome::Sent)]
    #[case::bad_request(400, ExportOutcome::Rejected)]
    #[case::not_found(404, ExportOutcome::Rejected)]
    #[case::request_timeout(408, ExportOutcome::Retry)]
    #[case::conflict(409, ExportOutcome::Retry)]
    #[case::rate_limited(429, ExportOutcome::Retry)]
    #[case::server_error(503, ExportOutcome::Retry)]
    #[tokio::test]
    async fn the_collectors_status_decides_whether_the_window_is_kept(
        #[case] status: u16,
        #[case] expected: ExportOutcome,
    ) {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/reports"))
            .and(header("content-type", "application/json"))
            .and(body_json(serde_json::json!({
                "schema_version": 1,
                "instance": {"instance_id": "instance", "litellm_version": "1.0.0", "groups": ["heartbeat"]},
                "window_start": 0.0,
                "window_end": 300.0,
                "dropped_records": 0,
            })))
            .respond_with(ResponseTemplate::new(status))
            .expect(1)
            .mount(&server)
            .await;
        let exporter = HttpExporter::new(
            litellm_http::Client::for_test(),
            format!("{}/v1/reports", server.uri()),
        );
        assert_eq!(exporter.export(&report()).await, expected);
    }

    #[rstest]
    #[case::unreachable("http://127.0.0.1:1/v1/reports", ExportOutcome::Retry)]
    #[case::not_a_url("not a url", ExportOutcome::Rejected)]
    #[tokio::test]
    async fn a_failed_send_is_retried_unless_the_url_cannot_work(
        #[case] url: &str,
        #[case] expected: ExportOutcome,
    ) {
        let exporter = HttpExporter::new(litellm_http::Client::for_test(), url);
        assert_eq!(exporter.export(&report()).await, expected);
    }
}

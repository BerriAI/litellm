//! Privacy-scoped usage and stability telemetry. Nothing is recorded unless an operator turns
//! groups on with `LITELLM_TELEMETRY_GROUPS`, and every record is stripped to those groups before
//! it is aggregated. Each window becomes one report of counts and fixed-bucket histograms, sent to
//! LiteLLM's collector every [`FLUSH_INTERVAL`], never prompts, responses, keys, ids or header
//! values.

mod aggregate;
mod blocks;
mod consent;
mod export;
mod histogram;
mod records;
mod report;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use hmac::{Hmac, Mac};
use litellm_env::Lookup;
use litellm_python_compat::{Value, pydantic::validate_bool};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};

pub use aggregate::DEFAULT_MAX_ROWS;
pub use blocks::{Message, count_blocks};
pub use consent::{Consent, ConsentError};
pub use export::{COLLECTOR_URL, ExportOutcome, Exporter, HttpExporter};
pub use records::{
    AttemptRecord, BlockCounts, BlockType, InstanceInfo, RequestRecord, StatusClass,
    TelemetryGroup, TokenCounts, UiAction, UiEvent,
};
pub use report::Report;

use aggregate::Window;

pub const FLUSH_INTERVAL: Duration = Duration::from_secs(300);
pub const DISABLED_VARIABLE: &str = "LITELLM_TELEMETRY_DISABLED";
pub const GROUPS_VARIABLE: &str = "LITELLM_TELEMETRY_GROUPS";
/// Where the Python proxy sends reports, the operator's own collector or database table.
const DESTINATION_VARIABLES: [&str; 2] = [
    "LITELLM_TELEMETRY_ENDPOINT",
    "LITELLM_TELEMETRY_DESTINATION",
];
/// Failed exports in a row before each further failure is logged as an error.
const QUIET_RETRIES: u32 = 3;

#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    #[error("{DISABLED_VARIABLE} is not a boolean")]
    Disabled,
    #[error("{GROUPS_VARIABLE} is invalid")]
    Groups(#[source] ConsentError),
    #[error("{0} sends reports to the operator, which is no consent to send them to LiteLLM")]
    OperatorDestination(&'static str),
}

/// A variable by its name in either case, since the Python proxy reads these case-insensitively and
/// an opt-out it honors must hold here too.
fn read(environment: &dyn Lookup, name: &str) -> Option<String> {
    environment
        .get(name)
        .or_else(|| environment.get(&name.to_ascii_lowercase()))
}

/// The groups the environment turns on: none when `LITELLM_TELEMETRY_DISABLED` is true or
/// `LITELLM_TELEMETRY_GROUPS` is unset. Groups an operator turned on for reports to their own
/// destination are refused.
pub fn consent_from(environment: &dyn Lookup) -> Result<Consent, SettingsError> {
    let disabled = match read(environment, DISABLED_VARIABLE) {
        None => false,
        Some(text) => validate_bool(&Value::from(text.as_str())).ok_or(SettingsError::Disabled)?,
    };
    let consent = match read(environment, GROUPS_VARIABLE) {
        None => Consent::default(),
        Some(names) => Consent::parse(&names).map_err(SettingsError::Groups)?,
    };
    if disabled || consent.is_off() {
        return Ok(Consent::default());
    }
    let own_destination = DESTINATION_VARIABLES
        .into_iter()
        .find(|name| read(environment, name).is_some());
    match own_destination {
        Some(name) => Err(SettingsError::OperatorDestination(name)),
        None => Ok(consent),
    }
}

/// Replaces a deployment's id with a keyed hash, so a report can tell deployments apart without
/// naming them.
pub struct DeploymentHasher(Hmac<Sha256>);

impl DeploymentHasher {
    pub fn new(secret: &[u8]) -> Self {
        let key = Sha256::new()
            .chain_update(b"litellm-telemetry-deployment:")
            .chain_update(secret)
            .finalize();
        Self(Hmac::new_from_slice(&key).expect("HMAC takes a key of any length"))
    }

    pub fn random() -> Self {
        Self::new(&rand::random::<[u8; 32]>())
    }

    pub fn hash(&self, model_id: &str) -> String {
        let digest = self
            .0
            .clone()
            .chain_update(model_id)
            .finalize()
            .into_bytes();
        hex::encode(&digest[..8])
    }
}

pub fn system_clock() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// One process's telemetry: the groups it may record, the open window, and where windows go.
pub struct Telemetry {
    consent: Consent,
    instance: InstanceInfo,
    window: Mutex<Window>,
    exporter: Box<dyn Exporter>,
    hasher: DeploymentHasher,
    clock: fn() -> f64,
    flushing: AtomicBool,
    failed_exports: AtomicU32,
}

pub struct TelemetryParts {
    pub consent: Consent,
    pub litellm_version: String,
    pub exporter: Box<dyn Exporter>,
    pub hasher: DeploymentHasher,
    pub clock: fn() -> f64,
    pub max_rows: usize,
}

impl Telemetry {
    /// `None` when `parts.consent` turns everything off, so nothing is held or sent.
    pub fn new(parts: TelemetryParts) -> Option<Arc<Self>> {
        if parts.consent.is_off() {
            return None;
        }
        Some(Arc::new(Self {
            instance: InstanceInfo {
                instance_id: uuid::Uuid::new_v4().simple().to_string(),
                litellm_version: parts.litellm_version,
                groups: parts.consent.groups(),
                config_keys: Default::default(),
            },
            consent: parts.consent,
            window: Mutex::new(Window::new((parts.clock)(), parts.max_rows)),
            exporter: parts.exporter,
            hasher: parts.hasher,
            clock: parts.clock,
            flushing: AtomicBool::new(false),
            failed_exports: AtomicU32::new(0),
        }))
    }

    pub fn allows(&self, group: TelemetryGroup) -> bool {
        self.consent.allows(group)
    }

    pub fn hash_deployment(&self, model_id: &str) -> String {
        self.hasher.hash(model_id)
    }

    pub fn record_request(&self, record: RequestRecord) {
        if !self.allows(TelemetryGroup::RequestSuccess) {
            return;
        }
        let gated = self.consent.gate(record);
        self.window.lock().record_request(&gated);
    }

    pub fn record_attempt(&self, record: &AttemptRecord) {
        if self.allows(TelemetryGroup::RequestTaxonomy) {
            self.window.lock().record_attempt(record);
        }
    }

    pub fn record_ui_event(&self, event: UiEvent) {
        if self.allows(TelemetryGroup::PageNavigation) {
            self.window.lock().record_ui_event(event, 1);
        }
    }

    /// Closes the open window and sends it. A window the collector may still take is folded back
    /// into the next one. A flush already running makes this one a no-op.
    pub async fn flush(&self) {
        if self.flushing.swap(true, Ordering::AcqRel) {
            return;
        }
        let report = self.window.lock().close(&self.instance, (self.clock)());
        let outcome = self.exporter.export(&report).await;
        if outcome == ExportOutcome::Retry {
            let failed = self.failed_exports.fetch_add(1, Ordering::AcqRel) + 1;
            if failed >= QUIET_RETRIES {
                tracing::error!(
                    failed,
                    "telemetry: report export failed repeatedly, keeping the window for the next flush"
                );
            }
            self.window.lock().restore(report);
        } else {
            self.failed_exports.store(0, Ordering::Release);
        }
        self.flushing.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use futures_util::future::BoxFuture;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::unset(&[], Ok(vec![]))]
    #[case::groups(&[(GROUPS_VARIABLE, "heartbeat,request_success")], Ok(vec![TelemetryGroup::Heartbeat, TelemetryGroup::RequestSuccess]))]
    #[case::veto_wins(&[(GROUPS_VARIABLE, "heartbeat"), (DISABLED_VARIABLE, "yes")], Ok(vec![]))]
    #[case::not_disabled(&[(GROUPS_VARIABLE, "heartbeat"), (DISABLED_VARIABLE, "false")], Ok(vec![TelemetryGroup::Heartbeat]))]
    #[case::bad_veto(&[(GROUPS_VARIABLE, "heartbeat"), (DISABLED_VARIABLE, "maybe")], Err("LITELLM_TELEMETRY_DISABLED is not a boolean"))]
    #[case::bad_groups(&[(GROUPS_VARIABLE, "token_info")], Err("LITELLM_TELEMETRY_GROUPS is invalid"))]
    fn the_environment_turns_groups_on(
        #[case] variables: &'static [(&'static str, &'static str)],
        #[case] expected: Result<Vec<TelemetryGroup>, &str>,
    ) {
        let lookup = |name: &str| {
            variables
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        };
        assert_eq!(
            consent_from(&lookup)
                .map(|consent| consent.groups().into_iter().collect::<Vec<_>>())
                .map_err(|error| error.to_string()),
            expected.map_err(str::to_owned)
        );
    }

    #[rstest]
    #[case::own_endpoint("LITELLM_TELEMETRY_ENDPOINT", "https://collector.example")]
    #[case::own_table("LITELLM_TELEMETRY_DESTINATION", "local_table")]
    #[case::lower_case("litellm_telemetry_destination", "local_table")]
    fn groups_chosen_for_the_operators_own_destination_send_nothing_to_litellm(
        #[case] variable: &str,
        #[case] value: &str,
    ) {
        let lookup = |name: &str| match name {
            GROUPS_VARIABLE => Some("heartbeat".to_owned()),
            name => (name == variable).then(|| value.to_owned()),
        };
        assert!(matches!(
            consent_from(&lookup),
            Err(SettingsError::OperatorDestination(_))
        ));
    }

    #[rstest]
    fn a_lower_case_opt_out_is_honored() {
        let lookup = |name: &str| match name {
            GROUPS_VARIABLE => Some("heartbeat".to_owned()),
            "litellm_telemetry_disabled" => Some("true".to_owned()),
            _ => None,
        };
        assert!(consent_from(&lookup).unwrap().is_off());
    }

    #[rstest]
    fn a_deployment_hash_is_stable_per_secret_and_hides_the_id() {
        let hasher = DeploymentHasher::new(b"salt");
        let hash = hasher.hash("deployment-1");
        assert_eq!(
            (
                hash.len(),
                hash == hasher.hash("deployment-1"),
                hash == hasher.hash("deployment-2"),
                hash == DeploymentHasher::new(b"other").hash("deployment-1"),
            ),
            (16, true, false, false)
        );
    }

    struct Scripted {
        outcomes: Mutex<Vec<ExportOutcome>>,
        sent: Mutex<Vec<(f64, u64)>>,
    }

    impl Exporter for Arc<Scripted> {
        fn export<'a>(&'a self, report: &'a Report) -> BoxFuture<'a, ExportOutcome> {
            let requests = report.requests.values().map(|row| row.request_count).sum();
            self.sent.lock().push((report.window_start, requests));
            let outcome = self.outcomes.lock().remove(0);
            Box::pin(async move { outcome })
        }
    }

    static NOW: AtomicU64 = AtomicU64::new(0);

    fn clock() -> f64 {
        NOW.fetch_add(300, Ordering::Relaxed) as f64
    }

    fn telemetry(groups: &str, outcomes: Vec<ExportOutcome>) -> (Arc<Telemetry>, Arc<Scripted>) {
        let exporter = Arc::new(Scripted {
            outcomes: Mutex::new(outcomes),
            sent: Mutex::new(vec![]),
        });
        let telemetry = Telemetry::new(TelemetryParts {
            consent: Consent::parse(groups).unwrap(),
            litellm_version: "1.0.0".to_owned(),
            exporter: Box::new(exporter.clone()),
            hasher: DeploymentHasher::new(b"salt"),
            clock,
            max_rows: DEFAULT_MAX_ROWS,
        })
        .unwrap();
        (telemetry, exporter)
    }

    fn request() -> RequestRecord {
        RequestRecord {
            endpoint: "/v1/messages".to_owned(),
            ..RequestRecord::default()
        }
    }

    #[rstest]
    fn no_groups_builds_nothing() {
        assert!(
            Telemetry::new(TelemetryParts {
                consent: Consent::default(),
                litellm_version: "1.0.0".to_owned(),
                exporter: Box::new(Arc::new(Scripted {
                    outcomes: Mutex::new(vec![]),
                    sent: Mutex::new(vec![]),
                })),
                hasher: DeploymentHasher::new(b"salt"),
                clock,
                max_rows: DEFAULT_MAX_ROWS,
            })
            .is_none()
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_window_the_collector_may_take_later_is_sent_again_with_the_next_one() {
        let (telemetry, exporter) = telemetry(
            "heartbeat,request_success",
            vec![
                ExportOutcome::Retry,
                ExportOutcome::Sent,
                ExportOutcome::Sent,
            ],
        );
        telemetry.record_request(request());
        telemetry.flush().await;
        telemetry.record_request(request());
        telemetry.flush().await;
        telemetry.flush().await;
        let sent = exporter.sent.lock().clone();
        assert_eq!(
            sent.iter()
                .map(|(_, requests)| *requests)
                .collect::<Vec<_>>(),
            vec![1, 2, 0]
        );
        assert_eq!(sent[0].0, sent[1].0);
    }

    #[rstest]
    #[tokio::test]
    async fn a_rejected_window_is_dropped() {
        let (telemetry, exporter) = telemetry(
            "heartbeat,request_success",
            vec![ExportOutcome::Rejected, ExportOutcome::Sent],
        );
        telemetry.record_request(request());
        telemetry.flush().await;
        telemetry.flush().await;
        let requests: Vec<u64> = exporter.sent.lock().iter().map(|(_, n)| *n).collect();
        assert_eq!(requests, vec![1, 0]);
    }

    struct Capture(Mutex<Option<Report>>);

    impl Exporter for Arc<Capture> {
        fn export<'a>(&'a self, report: &'a Report) -> BoxFuture<'a, ExportOutcome> {
            *self.0.lock() = Some(report.clone());
            Box::pin(async { ExportOutcome::Sent })
        }
    }

    fn sample_requests() -> [RequestRecord; 2] {
        [
            RequestRecord {
                endpoint: "/chat/completions".to_owned(),
                stream: true,
                litellm_status: StatusClass::Success,
                provider: Some("openai".to_owned()),
                deployment_hash: Some("3f9a1c0d2b7e4a61".to_owned()),
                provider_status: StatusClass::Success,
                provider_cache_hit: true,
                provider_attempts: 1,
                tokens: TokenCounts {
                    input: 1200,
                    output: 340,
                    cache_read: 1024,
                },
                latency_to_headers_ms: Some(210.0),
                latency_to_first_byte_ms: Some(420.0),
                blocks: Some(BlockCounts {
                    total: 3,
                    by_type: vec![(BlockType::Text, 2), (BlockType::Image, 1)],
                }),
                header_keys: ["x-stainless-lang", "x-request-id"]
                    .map(str::to_owned)
                    .into(),
                ..RequestRecord::default()
            },
            RequestRecord {
                endpoint: "/messages".to_owned(),
                litellm_status: StatusClass::ServerError,
                provider: Some("anthropic".to_owned()),
                deployment_hash: Some("8c2e5b9f01d34a77".to_owned()),
                provider_status: StatusClass::ServerError,
                handled_by_rust: true,
                provider_attempts: 3,
                latency_to_headers_ms: Some(9150.0),
                latency_to_first_byte_ms: Some(9180.0),
                blocks: Some(BlockCounts {
                    total: 2,
                    by_type: vec![(BlockType::Text, 1), (BlockType::ToolResult, 1)],
                }),
                header_keys: ["anthropic-version", "anthropic-beta"]
                    .map(str::to_owned)
                    .into(),
                ..RequestRecord::default()
            },
        ]
    }

    fn sample_attempts() -> Vec<AttemptRecord> {
        let failed = AttemptRecord {
            provider: "anthropic".to_owned(),
            provider_status: StatusClass::ServerError,
            stream: false,
            deployment_hash: Some("8c2e5b9f01d34a77".to_owned()),
            latency_to_first_token_ms: None,
        };
        vec![
            AttemptRecord {
                provider: "openai".to_owned(),
                provider_status: StatusClass::Success,
                stream: true,
                deployment_hash: Some("3f9a1c0d2b7e4a61".to_owned()),
                latency_to_first_token_ms: Some(380.0),
            },
            failed.clone(),
            failed.clone(),
            failed,
        ]
    }

    /// The fixtures are `report_to_json(sample_report(...))` from the Python telemetry this crate
    /// replaces, so the collector receives the same bytes from either.
    #[rstest]
    #[case::all_groups(
        "heartbeat,request_success,token_info,request_taxonomy,event_details,instance_configuration,page_navigation",
        include_str!("../tests/fixtures/sample-all.json")
    )]
    #[case::request_success("heartbeat,request_success", include_str!("../tests/fixtures/sample-request-success.json"))]
    #[case::heartbeat("heartbeat", include_str!("../tests/fixtures/sample-heartbeat.json"))]
    #[tokio::test]
    async fn the_sample_report_matches_the_python_wire_format(
        #[case] groups: &str,
        #[case] expected: &str,
    ) {
        let capture = Arc::new(Capture(Mutex::new(None)));
        let telemetry = Telemetry::new(TelemetryParts {
            consent: Consent::parse(groups).unwrap(),
            litellm_version: "1.0.0".to_owned(),
            exporter: Box::new(capture.clone()),
            hasher: DeploymentHasher::new(b"salt"),
            clock,
            max_rows: DEFAULT_MAX_ROWS,
        })
        .unwrap();
        let [first, second] = sample_requests();
        telemetry.record_request(first);
        telemetry.record_request(second);
        sample_attempts()
            .iter()
            .for_each(|attempt| telemetry.record_attempt(attempt));
        telemetry.record_ui_event(UiEvent {
            page: "models".to_owned(),
            action: UiAction::View,
            target: None,
        });
        telemetry.record_ui_event(UiEvent {
            page: "playground".to_owned(),
            action: UiAction::Click,
            target: Some("tab=compare".to_owned()),
        });
        telemetry.flush().await;
        let mut report = capture.0.lock().take().unwrap();
        report.instance.instance_id = "0".repeat(32);
        report.instance.config_keys =
            ["litellm_settings.cache", "router_settings.routing_strategy"]
                .map(str::to_owned)
                .into();
        report.window_start = 0.0;
        report.window_end = 300.0;
        assert_eq!(
            String::from_utf8(report.to_json()).unwrap(),
            expected.trim_end()
        );
    }

    #[rstest]
    #[tokio::test]
    async fn requests_are_not_recorded_with_only_the_heartbeat() {
        let (telemetry, exporter) = telemetry("heartbeat", vec![ExportOutcome::Sent]);
        telemetry.record_request(request());
        telemetry.flush().await;
        assert_eq!(exporter.sent.lock().clone()[0].1, 0);
    }
}

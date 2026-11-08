//! The vendor presets of the `otlp` driver (design §8.19.2 A, §8.19.7, plan Task 22): where a
//! preset sends, which headers it builds from the tenant's secrets, what it refuses, and the
//! token exchange of the vendor that mints a JWT. Vendor facts come from the reference
//! implementation, listed in `fixtures/integrations/tracing/otlp_presets/SOURCE.toml`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::Timestamp;
use litellm_app::integrations::{ConfigActor, ConfigValidator, IntegrationConfigError};
use litellm_domain::ids::{IntegrationId, OrgId};
use litellm_domain::integrations::{
    DeliveryError, EventContent, IntegrationEvent, IntegrationFamily, IntegrationKind,
    IntegrationScope, LegacyTarget, legacy_target,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_tracing::otlp::presets::{self, Preset, PresetConfig};
use litellm_infra_integrations_tracing::otlp::{self, OtlpDriver};
use litellm_ports::egress::{Egress, EgressProvider};
use litellm_ports::integration::{
    ConfigError, ConfigSchemas, DeliveryCx, IntegrationDriver, ResolvedConfig,
};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received};
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use opentelemetry_proto::tonic::collector::trace::v1::{
    ExportTracePartialSuccess, ExportTraceServiceResponse,
};
use prost::Message;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::otlp::{decode, factory, header, usage_batch, wire_spans};
use crate::support::bounded;

const PRESETS: usize = 13;
const TENANT_HOST: &str = "https://collector.example.org";

struct Case {
    id: &'static str,
    preset: &'static Preset,
    settings: Vec<(&'static str, String)>,
    secrets: &'static [(&'static str, &'static str)],
    headers: &'static [(&'static str, &'static str)],
    path: &'static str,
    needs: &'static [&'static str],
}

fn token_reply(exp: i64) -> Vec<u8> {
    let part = |json: Value| URL_SAFE_NO_PAD.encode(json.to_string());
    let token = format!(
        "{}.{}.{}",
        part(json!({ "alg": "none" })),
        part(json!({ "exp": exp })),
        URL_SAFE_NO_PAD.encode("signature")
    );
    json!({ "token": token }).to_string().into_bytes()
}

fn far_future() -> i64 {
    Timestamp::now().as_second() + 86_400
}

fn cases(dest: &FakeDestination) -> Vec<Case> {
    let langfuse_headers: &'static [(&'static str, &'static str)] = &[
        ("authorization", "Basic cGstbGYtMTpzay1sZi0y"),
        ("x-langfuse-ingestion-version", "4"),
    ];
    let langfuse_secrets: &'static [(&'static str, &'static str)] =
        &[("public_key", "pk-lf-1"), ("secret_key", "sk-lf-2")];
    vec![
        Case {
            id: "arize",
            preset: &presets::ARIZE,
            settings: vec![],
            secrets: &[("space_id", "space-7"), ("api_key", "arize-key")],
            headers: &[("space_id", "space-7"), ("api_key", "arize-key")],
            path: "/v1/traces",
            needs: &["space_id", "api_key"],
        },
        Case {
            id: "arize_phoenix",
            preset: &presets::ARIZE_PHOENIX,
            settings: vec![("project_name", "phoenix-project".to_owned())],
            secrets: &[("api_key", "phoenix-key")],
            headers: &[
                ("authorization", "Bearer phoenix-key"),
                ("x-project-name", "phoenix-project"),
            ],
            path: "/v1/traces",
            needs: &[],
        },
        Case {
            id: "langfuse",
            preset: &presets::LANGFUSE,
            settings: vec![],
            secrets: langfuse_secrets,
            headers: langfuse_headers,
            path: "/api/public/otel/v1/traces",
            needs: &["public_key", "secret_key"],
        },
        Case {
            id: "langfuse_otel",
            preset: &presets::LANGFUSE_OTEL,
            settings: vec![],
            secrets: langfuse_secrets,
            headers: langfuse_headers,
            path: "/api/public/otel/v1/traces",
            needs: &["public_key", "secret_key"],
        },
        Case {
            id: "langtrace",
            preset: &presets::LANGTRACE,
            settings: vec![],
            secrets: &[("api_key", "langtrace-key")],
            headers: &[("x-api-key", "langtrace-key")],
            path: "/api/trace",
            needs: &["api_key"],
        },
        Case {
            id: "logfire",
            preset: &presets::LOGFIRE,
            settings: vec![],
            secrets: &[("token", "logfire-token")],
            headers: &[("authorization", "logfire-token")],
            path: "/v1/traces",
            needs: &["token"],
        },
        Case {
            id: "weave_otel",
            preset: &presets::WEAVE_OTEL,
            settings: vec![("project_id", "entity/project".to_owned())],
            secrets: &[("api_key", "wandb-key-9")],
            headers: &[
                ("authorization", "Basic YXBpOndhbmRiLWtleS05"),
                ("project_id", "entity/project"),
            ],
            path: "/otel/v1/traces",
            needs: &["api_key"],
        },
        Case {
            id: "levo",
            preset: &presets::LEVO,
            settings: vec![
                ("org_id", "org-3".to_owned()),
                ("workspace_id", "workspace-4".to_owned()),
            ],
            secrets: &[("api_key", "levo-key")],
            headers: &[
                ("authorization", "Bearer levo-key"),
                ("x-levo-organization-id", "org-3"),
                ("x-levo-workspace-id", "workspace-4"),
            ],
            path: "/",
            needs: &["api_key"],
        },
        Case {
            id: "signoz",
            preset: &presets::SIGNOZ,
            settings: vec![],
            secrets: &[("ingestion_key", "signoz-key")],
            headers: &[("signoz-ingestion-key", "signoz-key")],
            path: "/v1/traces",
            needs: &["ingestion_key"],
        },
        Case {
            id: "agentops",
            preset: &presets::AGENTOPS,
            settings: vec![("auth_endpoint", dest.url("/v3/auth/token"))],
            secrets: &[("api_key", "agentops-key")],
            headers: &[],
            path: "/v1/traces",
            needs: &["api_key"],
        },
        Case {
            id: "newrelic",
            preset: &presets::NEWRELIC,
            settings: vec![],
            secrets: &[("license_key", "newrelic-key")],
            headers: &[("api-key", "newrelic-key")],
            path: "/v1/traces",
            needs: &["license_key"],
        },
        Case {
            id: "mlflow",
            preset: &presets::MLFLOW,
            settings: vec![("experiment_id", "42".to_owned())],
            secrets: &[],
            headers: &[("x-mlflow-experiment-id", "42")],
            path: "/v1/traces",
            needs: &[],
        },
        Case {
            id: "traceloop",
            preset: &presets::TRACELOOP,
            settings: vec![],
            secrets: &[("api_key", "traceloop-key")],
            headers: &[("authorization", "Bearer traceloop-key")],
            path: "/v1/traces",
            needs: &["api_key"],
        },
    ]
}

async fn fresh(index: usize) -> (Case, FakeDestination) {
    let dest = FakeDestination::start().await.unwrap();
    let case = cases(&dest).swap_remove(index);
    (case, dest)
}

impl Case {
    fn config(&self, endpoint: &str) -> Value {
        let mut config = json!({ "endpoint": endpoint });
        for (key, value) in &self.settings {
            config[*key] = json!(value);
        }
        config
    }

    fn tenant_config(&self) -> Value {
        let mut config = self.config(TENANT_HOST);
        if self.exchanges_tokens() {
            config["auth_endpoint"] = json!(format!("{TENANT_HOST}/v3/auth/token"));
        }
        config
    }

    fn driver(&self) -> OtlpDriver {
        OtlpDriver::preset(self.preset)
    }

    fn kind(&self) -> IntegrationKind {
        self.preset.kind
    }

    fn exchanges_tokens(&self) -> bool {
        self.preset.exchange().is_some()
    }

    fn script(&self, steps: Vec<Behavior>) -> Behavior {
        let mut script = Vec::new();
        if self.exchanges_tokens() {
            script.push(Behavior::Reply(200, token_reply(far_future())));
        }
        script.extend(steps);
        Behavior::Script(script)
    }

    fn resolved(
        &self,
        scope: IntegrationScope,
        endpoint: &str,
        secrets: &[(&str, &str)],
    ) -> ResolvedConfig {
        resolved(self.kind(), scope, &self.config(endpoint), secrets)
    }
}

fn resolved(
    kind: IntegrationKind,
    scope: IntegrationScope,
    config: &Value,
    secrets: &[(&str, &str)],
) -> ResolvedConfig {
    ResolvedConfig {
        id: IntegrationId::new(Ulid::new()),
        kind,
        scope,
        config: config.clone(),
        secrets: secrets
            .iter()
            .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
            .collect(),
    }
}

fn egress_to(dest: &FakeDestination) -> Arc<dyn Egress> {
    factory()
        .egress_for(
            &IntegrationScope::Global,
            &Url::parse(&dest.url("/")).unwrap(),
            None,
        )
        .unwrap()
}

async fn send(
    driver: &OtlpDriver,
    egress: &dyn Egress,
    cfg: &ResolvedConfig,
    batch: &[IntegrationEvent],
    now: Timestamp,
) -> Result<(), DeliveryError> {
    let cx = DeliveryCx { cfg, egress, now };
    bounded(driver.send(&cx, batch)).await
}

async fn deliver(
    case: &Case,
    dest: &FakeDestination,
    secrets: &[(&str, &str)],
    batch: &[IntegrationEvent],
) -> Result<(), DeliveryError> {
    let cfg = case.resolved(IntegrationScope::Global, &dest.url("/"), secrets);
    send(
        &case.driver(),
        egress_to(dest).as_ref(),
        &cfg,
        batch,
        Timestamp::now(),
    )
    .await
}

async fn validate(
    kind: IntegrationKind,
    scope: IntegrationScope,
    config: &Value,
    secrets: &[(&str, &str)],
) -> Result<(), ConfigError> {
    let preset = Preset::of(kind).unwrap();
    let cfg = resolved(kind, scope, config, secrets);
    let idle = factory()
        .egress_for(
            &IntegrationScope::Global,
            &Url::parse("http://127.0.0.1:9/").unwrap(),
            None,
        )
        .unwrap();
    let cx = DeliveryCx {
        cfg: &cfg,
        egress: idle.as_ref(),
        now: Timestamp::now(),
    };
    bounded(OtlpDriver::preset(preset).validate(&cx)).await
}

fn tenant_scope() -> IntegrationScope {
    IntegrationScope::Org(OrgId::new(Ulid::new()))
}

fn at_path<'a>(requests: &'a [Received], path: &str) -> Vec<&'a Received> {
    requests
        .iter()
        .filter(|request| request.uri == path)
        .collect()
}

fn manifest_entry(id: &str) -> xtask::gen_integrations::IntegrationEntry {
    let text = std::fs::read_to_string(
        workspace_root().join("crates/infra-integrations-core/manifest.toml"),
    )
    .unwrap();
    xtask::gen_integrations::parse_integration_manifest(&text)
        .unwrap()
        .integration
        .into_iter()
        .find(|entry| entry.id == id)
        .unwrap()
}

fn partial(rejected: i64) -> Vec<u8> {
    ExportTraceServiceResponse {
        partial_success: Some(ExportTracePartialSuccess {
            rejected_spans: rejected,
            error_message: String::new(),
        }),
    }
    .encode_to_vec()
}

#[tokio::test]
async fn every_preset_resolves_to_the_otlp_driver() {
    let deps = DriverDeps::default();
    let drivers: [OtlpDriver; PRESETS] = [
        otlp::Arize::new(&deps),
        otlp::ArizePhoenix::new(&deps),
        otlp::Langfuse::new(&deps),
        otlp::LangfuseOtel::new(&deps),
        otlp::Langtrace::new(&deps),
        otlp::Logfire::new(&deps),
        otlp::WeaveOtel::new(&deps),
        otlp::Levo::new(&deps),
        otlp::Signoz::new(&deps),
        otlp::Agentops::new(&deps),
        otlp::Newrelic::new(&deps),
        otlp::Mlflow::new(&deps),
        otlp::Traceloop::new(&deps),
    ];
    let dest = FakeDestination::start().await.unwrap();
    let cases = cases(&dest);
    assert_eq!(cases.len(), PRESETS);
    for (case, driver) in cases.iter().zip(&drivers) {
        let kind = IntegrationKind::resolve(case.id).unwrap();
        assert_eq!(driver.kind(), kind, "{}", case.id);
        assert_eq!(case.kind(), kind, "{}", case.id);
        assert_eq!(kind.family(), IntegrationFamily::Tracing, "{}", case.id);
        assert_eq!(kind.feature(), None, "{}", case.id);
        let entry = manifest_entry(case.id);
        assert_eq!(
            entry.crate_name.as_deref(),
            Some("infra-integrations-tracing")
        );
        assert!(
            entry
                .driver
                .as_deref()
                .is_some_and(|d| d.starts_with("otlp::"))
        );
    }
    assert_eq!(
        IntegrationKind::resolve("wandb"),
        Some(IntegrationKind::WeaveOtel)
    );
    assert!(Preset::of(IntegrationKind::Otel).is_none());
    assert_eq!(presets::ALL.len(), PRESETS);
}

#[tokio::test]
async fn request_construction_matches_manifest() {
    for index in 0..PRESETS {
        let (case, dest) = fresh(index).await;
        dest.set(case.script(vec![Behavior::Ok]));
        deliver(&case, &dest, case.secrets, &usage_batch(2))
            .await
            .unwrap();
        let received = dest.received();
        let sent = at_path(&received, case.path);
        assert_eq!(sent.len(), 1, "{}", case.id);
        let request = sent[0];
        assert_eq!(request.method, http::Method::POST, "{}", case.id);
        assert_eq!(
            header(request, "content-type"),
            Some("application/x-protobuf"),
            "{}",
            case.id
        );
        for (name, value) in case.headers {
            assert_eq!(header(request, name), Some(*value), "{} {name}", case.id);
        }
        let named: BTreeSet<&str> = case
            .headers
            .iter()
            .map(|(name, _)| *name)
            .chain(case.exchanges_tokens().then_some("authorization"))
            .collect();
        for (name, value) in &request.headers {
            let text = value.to_str().unwrap_or_default();
            if case.secrets.iter().any(|(_, secret)| text.contains(secret)) {
                assert!(
                    named.contains(name.as_str()),
                    "{} puts a secret into {name}",
                    case.id
                );
            }
        }
        assert!(!wire_spans(&decode(request)).is_empty(), "{}", case.id);
        if case.exchanges_tokens() {
            assert_eq!(received.len(), 2);
            assert_eq!(received[0].uri, "/v3/auth/token");
            assert_eq!(received[0].method, http::Method::POST);
            let body: Value = serde_json::from_slice(&received[0].body).unwrap();
            assert_eq!(body, json!({ "api_key": "agentops-key" }));
            assert!(
                header(request, "authorization")
                    .unwrap()
                    .starts_with("Bearer ")
            );
        }

        let entry = manifest_entry(case.id);
        assert_eq!(entry.consumes, ["usage", "usage_failed"], "{}", case.id);
        let batch = entry.batch.as_ref().unwrap();
        assert_eq!(
            (
                batch.max_events,
                batch.max_bytes.as_str(),
                batch.max_linger.as_str()
            ),
            (512, "4MiB", "5s"),
            "{}",
            case.id
        );
        assert!(!entry.legacy_names.is_empty(), "{}", case.id);
        for name in &entry.legacy_names {
            assert_eq!(
                legacy_target(name),
                Some(LegacyTarget::Driver(case.kind())),
                "{name}"
            );
        }
    }
}

#[tokio::test]
async fn event_id_is_the_idempotency_key() {
    for index in 0..PRESETS {
        let (case, dest) = fresh(index).await;
        dest.set(case.script(vec![Behavior::Ok]));
        let batch = usage_batch(3);
        let driver = case.driver();
        let cfg = case.resolved(IntegrationScope::Global, &dest.url("/"), case.secrets);
        let egress = egress_to(&dest);
        for _ in 0..2 {
            send(&driver, egress.as_ref(), &cfg, &batch, Timestamp::now())
                .await
                .unwrap();
        }
        let received = dest.received();
        let sent = at_path(&received, case.path);
        let id = batch[0].event_id.to_string();
        assert_eq!(sent.len(), 2, "{}", case.id);
        for request in &sent {
            assert_eq!(header(request, "idempotency-key"), Some(id.as_str()));
            assert_eq!(header(request, "x-litellm-event-id"), Some(id.as_str()));
        }
        assert_eq!(sent[0].body, sent[1].body, "{}", case.id);
    }
}

#[tokio::test]
async fn status_classification() {
    let retryable = |wait: Option<u64>| DeliveryError::Retryable {
        retry_after: wait.map(Duration::from_secs),
    };
    let unauthorized = DeliveryError::PermanentBatch {
        reason: "destination_unauthorized",
    };
    let rows: Vec<(Behavior, DeliveryError)> = vec![
        (
            Behavior::StatusRetryAfter(429, "7".to_owned()),
            retryable(Some(7)),
        ),
        (Behavior::Status(503), retryable(None)),
        (Behavior::Status(408), retryable(None)),
        (Behavior::Status(401), unauthorized),
        (Behavior::Status(403), unauthorized),
        (
            Behavior::Status(404),
            DeliveryError::PermanentBatch {
                reason: "destination_not_found",
            },
        ),
        (
            Behavior::Reply(400, br#"{"index": 1}"#.to_vec()),
            DeliveryError::PermanentEvent { index: Some(1) },
        ),
        (
            Behavior::Reply(200, partial(2)),
            DeliveryError::PermanentEvent { index: None },
        ),
    ];
    for index in 0..PRESETS {
        for (behavior, expected) in &rows {
            let (case, dest) = fresh(index).await;
            dest.set(case.script(vec![behavior.clone()]));
            assert_eq!(
                deliver(&case, &dest, case.secrets, &usage_batch(2)).await,
                Err(*expected),
                "{} {behavior:?}",
                case.id
            );
        }
    }
}

#[tokio::test]
async fn secrets_absent_from_debug_error_and_logs() {
    const CANARY: &str = "preset-secret-canary-5521";
    for index in 0..PRESETS {
        let (case, dest) = fresh(index).await;
        let secrets: Vec<(&str, &str)> = case
            .secrets
            .iter()
            .map(|(name, _)| (*name, CANARY))
            .collect();
        dest.set(case.script(vec![Behavior::Status(401)]));
        let cfg = case.resolved(IntegrationScope::Global, &dest.url("/"), &secrets);
        let error = send(
            &case.driver(),
            egress_to(&dest).as_ref(),
            &cfg,
            &usage_batch(1),
            Timestamp::now(),
        )
        .await
        .unwrap_err();
        for text in [format!("{error:?}"), error.to_string(), format!("{cfg:?}")] {
            assert!(!text.contains(CANARY), "{} {text}", case.id);
        }
        let parsed = PresetConfig::parse(case.preset, &cfg.config, &cfg.scope).unwrap();
        assert!(!format!("{parsed:?}").contains(CANARY), "{}", case.id);
        let headers = parsed.headers(&cfg.secrets).unwrap();
        assert!(!format!("{headers:?}").contains(CANARY), "{}", case.id);
        for request in dest
            .received()
            .iter()
            .filter(|request| request.uri != "/v3/auth/token")
        {
            assert!(
                !String::from_utf8_lossy(&request.body).contains(CANARY),
                "{} a header secret never reaches the body",
                case.id
            );
        }
    }
}

#[test]
fn batch_limits_are_respected() {
    let deps = DriverDeps::default();
    for preset in presets::ALL {
        let policy = OtlpDriver::preset(preset).batch_policy();
        assert_eq!(
            (policy.max_events, policy.max_bytes, policy.max_linger),
            (512, 4 * 1024 * 1024, Duration::from_secs(5)),
            "{:?}",
            preset.kind
        );
    }
    assert_eq!(otlp::Arize::new(&deps).kind(), IntegrationKind::Arize);
}

#[tokio::test]
async fn content_none_sends_no_content() {
    let mut batch = usage_batch(2);
    for event in &mut batch {
        event.content = Some(EventContent {
            messages: json!([{ "role": "user", "content": "CANARY-PROMPT" }]),
            response: json!({ "text": "CANARY-RESPONSE" }),
            redaction_version: 1,
        });
    }
    for index in 0..PRESETS {
        let (case, dest) = fresh(index).await;
        dest.set(case.script(vec![Behavior::Ok]));
        deliver(&case, &dest, case.secrets, &batch).await.unwrap();
        let received = dest.received();
        let request = at_path(&received, case.path)[0];
        let text = String::from_utf8_lossy(&request.body);
        for canary in [
            "CANARY-PROMPT",
            "CANARY-RESPONSE",
            "CANARY-TAG",
            "gen_ai.prompt",
        ] {
            assert!(!text.contains(canary), "{} {canary}", case.id);
        }
    }
}

#[tokio::test]
async fn validate_rejects_bad_config_with_field_path() {
    for index in 0..PRESETS {
        let (case, dest) = fresh(index).await;
        let kind = case.kind();
        let base = case.config(&dest.url("/"));
        let with = |key: &str, value: Value| {
            let mut config = base.clone();
            config[key] = value;
            config
        };
        let mut rows: Vec<(Value, String)> = vec![
            (json!({}), "endpoint".to_owned()),
            (with("endpoint", json!(5)), "endpoint".to_owned()),
            (with("endpoint", json!("not a url")), "endpoint".to_owned()),
            (with("protocol", json!("udp")), "protocol".to_owned()),
            (with("surprise", json!(1)), "surprise".to_owned()),
            (with("mapper", json!("genai")), "mapper".to_owned()),
            (
                with("legacy_span_names", json!(true)),
                "legacy_span_names".to_owned(),
            ),
            (with("metrics", json!(true)), "metrics".to_owned()),
            (with("headers", json!(5)), "headers".to_owned()),
            (
                with("headers", json!({ "X-A": "{{x}}" })),
                "headers.X-A".to_owned(),
            ),
        ];
        for (key, _) in &case.settings {
            if *key != "project_name" {
                let mut missing = base.clone();
                missing.as_object_mut().unwrap().remove(*key);
                rows.push((missing, (*key).to_owned()));
            }
            for bad in [
                json!(" padded"),
                json!(""),
                json!(7),
                json!("line\nbreak"),
                json!("x".repeat(300)),
            ] {
                rows.push((with(key, bad), (*key).to_owned()));
            }
        }
        for (config, path) in rows {
            assert_eq!(
                validate(kind, IntegrationScope::Global, &config, case.secrets).await,
                Err(ConfigError::InvalidField { path: path.clone() }),
                "{} {config}",
                case.id
            );
        }
        let tenant = case.tenant_config();
        assert_eq!(
            validate(kind, tenant_scope(), &tenant, case.secrets).await,
            Ok(()),
            "{}",
            case.id
        );
        for need in case.needs {
            let present: Vec<(&str, &str)> = case
                .secrets
                .iter()
                .filter(|(name, _)| name != need)
                .copied()
                .collect();
            assert_eq!(
                validate(kind, tenant_scope(), &tenant, &present).await,
                Err(ConfigError::MissingSecret {
                    name: (*need).to_owned()
                }),
                "{} {need}",
                case.id
            );
        }
    }
}

#[tokio::test]
async fn presets_refuse_plain_http_for_tenants_and_accept_it_for_the_platform() {
    for index in 0..PRESETS {
        let (case, dest) = fresh(index).await;
        let plain = case.config(&dest.url("/"));
        for scope in [
            tenant_scope(),
            IntegrationScope::Team {
                org: OrgId::new(Ulid::new()),
                team: litellm_domain::ids::TeamId::new(Ulid::new()),
            },
        ] {
            assert_eq!(
                PresetConfig::parse(case.preset, &plain, &scope).unwrap_err(),
                ConfigError::UrlRefused,
                "{}",
                case.id
            );
        }
        assert!(PresetConfig::parse(case.preset, &plain, &IntegrationScope::Global).is_ok());
        let ftp = case.config("ftp://collector.example.org/x");
        assert_eq!(
            PresetConfig::parse(case.preset, &ftp, &IntegrationScope::Global).unwrap_err(),
            ConfigError::UrlRefused,
            "{}",
            case.id
        );
    }
}

#[tokio::test]
async fn grpc_is_an_unsupported_transport_for_every_preset() {
    let dest = FakeDestination::start().await.unwrap();
    for case in cases(&dest) {
        let scope = tenant_scope();
        let tenant = case.tenant_config();
        for endpoint in [
            "grpc://collector.example.org",
            "grpcs://collector.example.org",
            "https://collector.example.org:4317",
            "https://collector.example.org:4317/custom",
        ] {
            let mut config = tenant.clone();
            config["endpoint"] = json!(endpoint);
            assert_eq!(
                PresetConfig::parse(case.preset, &config, &scope).unwrap_err(),
                ConfigError::UnsupportedTransport,
                "{} {endpoint}",
                case.id
            );
        }
        let mut http_on_the_grpc_port = tenant.clone();
        http_on_the_grpc_port["endpoint"] = json!("https://collector.example.org:4317/v1/traces");
        if case.exchanges_tokens() {
            http_on_the_grpc_port["auth_endpoint"] =
                json!("https://collector.example.org:4317/auth");
        }
        assert!(
            PresetConfig::parse(case.preset, &http_on_the_grpc_port, &scope).is_ok(),
            "{}",
            case.id
        );
        let mut config = tenant;
        config["protocol"] = json!("grpc");
        assert_eq!(
            PresetConfig::parse(case.preset, &config, &scope).unwrap_err(),
            ConfigError::UnsupportedTransport,
            "{}",
            case.id
        );
    }
}

#[test]
fn the_traces_path_is_added_once_and_only_where_missing() {
    let parse = |preset: &'static Preset, endpoint: &str| {
        let config = json!({
            "endpoint": endpoint,
            "auth_endpoint": "https://c.example.org/auth",
            "org_id": "o",
            "workspace_id": "w",
            "project_id": "p",
            "experiment_id": "e",
        });
        let config: serde_json::Map<String, Value> = config
            .as_object()
            .unwrap()
            .iter()
            .filter(|(key, _)| *key == "endpoint" || preset.setting_keys().contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        PresetConfig::parse(preset, &Value::Object(config), &IntegrationScope::Global)
            .unwrap()
            .endpoint
            .to_string()
    };
    for (preset, endpoint, expected) in [
        (
            &presets::ARIZE,
            "https://c.example.org",
            "https://c.example.org/v1/traces",
        ),
        (
            &presets::ARIZE,
            "https://c.example.org/",
            "https://c.example.org/v1/traces",
        ),
        (
            &presets::ARIZE,
            "https://c.example.org/v1",
            "https://c.example.org/v1/traces",
        ),
        (
            &presets::ARIZE,
            "https://c.example.org/v1/traces",
            "https://c.example.org/v1/traces",
        ),
        (
            &presets::ARIZE,
            "https://c.example.org/proxy",
            "https://c.example.org/proxy/v1/traces",
        ),
        (
            &presets::ARIZE,
            "https://c.example.org/proxy/v1",
            "https://c.example.org/proxy/v1/traces",
        ),
        (
            &presets::LANGFUSE,
            "https://c.example.org",
            "https://c.example.org/api/public/otel/v1/traces",
        ),
        (
            &presets::LANGFUSE,
            "https://c.example.org/api/public/otel",
            "https://c.example.org/api/public/otel/v1/traces",
        ),
        (
            &presets::LANGFUSE_OTEL,
            "https://c.example.org/api/public/otel/v1/traces",
            "https://c.example.org/api/public/otel/v1/traces",
        ),
        (
            &presets::LANGTRACE,
            "https://c.example.org",
            "https://c.example.org/api/trace",
        ),
        (
            &presets::LANGTRACE,
            "https://c.example.org/api/trace",
            "https://c.example.org/api/trace",
        ),
        (
            &presets::WEAVE_OTEL,
            "https://c.example.org",
            "https://c.example.org/otel/v1/traces",
        ),
        (
            &presets::LEVO,
            "https://c.example.org/collector",
            "https://c.example.org/collector",
        ),
        (
            &presets::ARIZE,
            "https://c.example.org/v1?tenant=a",
            "https://c.example.org/v1/traces?tenant=a",
        ),
    ] {
        assert_eq!(parse(preset, endpoint), expected, "{endpoint}");
    }
}

#[tokio::test]
async fn tenant_headers_extend_a_preset_and_never_replace_its_headers() {
    for index in 0..PRESETS {
        let (case, dest) = fresh(index).await;
        let owned = case
            .headers
            .first()
            .map(|(name, _)| (*name).to_owned())
            .unwrap_or_else(|| "authorization".to_owned());
        let mut config = case.config(&dest.url("/"));
        config["headers"] = json!({ owned.to_ascii_uppercase(): "x" });
        assert_eq!(
            PresetConfig::parse(case.preset, &config, &IntegrationScope::Global).unwrap_err(),
            ConfigError::InvalidField {
                path: format!("headers.{}", owned.to_ascii_uppercase())
            },
            "{}",
            case.id
        );

        dest.set(case.script(vec![Behavior::Ok]));
        let mut secrets: Vec<(&str, &str)> = case.secrets.to_vec();
        secrets.push(("extra", "tenant-extra-secret"));
        let cfg = resolved(
            case.kind(),
            IntegrationScope::Global,
            &{
                let mut with_extra = case.config(&dest.url("/"));
                with_extra["headers"] =
                    json!({ "X-Tenant": "a", "X-Token": "t-{{secrets.extra}}" });
                with_extra
            },
            &secrets,
        );
        send(
            &case.driver(),
            egress_to(&dest).as_ref(),
            &cfg,
            &usage_batch(1),
            Timestamp::now(),
        )
        .await
        .unwrap();
        let received = dest.received();
        let request = at_path(&received, case.path)[0];
        assert_eq!(header(request, "x-tenant"), Some("a"), "{}", case.id);
        assert_eq!(header(request, "x-token"), Some("t-tenant-extra-secret"));
        for (name, value) in case.headers {
            assert_eq!(header(request, name), Some(*value), "{} {name}", case.id);
        }
    }
}

#[tokio::test]
async fn presets_agree_with_their_manifest_blocks() {
    let dest = FakeDestination::start().await.unwrap();
    let schemas = ManifestSchemas::load().unwrap();
    for case in cases(&dest) {
        let entry = manifest_entry(case.id);
        let secrets: BTreeSet<&str> = entry.secrets.iter().map(String::as_str).collect();
        let used: BTreeSet<&str> = case.preset.secret_names().into_iter().collect();
        assert_eq!(secrets, used, "{}", case.id);
        let properties: BTreeSet<String> = entry
            .schema
            .get("properties")
            .and_then(|node| node.as_table())
            .unwrap()
            .keys()
            .cloned()
            .collect();
        let mut expected: BTreeSet<String> = ["endpoint", "protocol", "headers"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        expected.extend(case.preset.setting_keys().into_iter().map(str::to_owned));
        assert_eq!(properties, expected, "{}", case.id);

        let documented = case.config("https://collector.example.org");
        assert_eq!(
            schemas.check(case.kind(), &documented),
            Ok(()),
            "{}",
            case.id
        );
        for refused in [
            json!({ "mapper": "genai" }),
            json!({ "protocol": "grpc" }),
            json!({ "metrics": true }),
        ] {
            let mut config = documented.clone();
            config
                .as_object_mut()
                .unwrap()
                .extend(refused.as_object().unwrap().clone());
            assert!(
                schemas.check(case.kind(), &config).is_err(),
                "{} {config}",
                case.id
            );
        }
    }
}

#[tokio::test]
async fn langfuse_masking_applies_to_every_destination_not_only_langfuse() {
    let dest = FakeDestination::start().await.unwrap();
    for case in cases(&dest) {
        for option in ["mask_input", "mask_output"] {
            let mut config = case.config(&dest.url("/"));
            config[option] = json!(true);
            assert_eq!(
                validate(case.kind(), IntegrationScope::Global, &config, case.secrets).await,
                Err(ConfigError::InvalidField {
                    path: option.to_owned()
                }),
                "{} {option}",
                case.id
            );
            assert!(
                ManifestSchemas::load()
                    .unwrap()
                    .check(case.kind(), &config)
                    .is_err(),
                "{} {option}",
                case.id
            );
        }
    }
}

#[tokio::test]
async fn phoenix_cloud_host_requires_a_key() {
    let case = fresh(1).await.0;
    assert_eq!(case.id, "arize_phoenix");
    let cloud = json!({ "endpoint": "https://app.phoenix.arize.com/s/space" });
    assert_eq!(
        validate(case.kind(), tenant_scope(), &cloud, &[]).await,
        Err(ConfigError::MissingSecret {
            name: "api_key".to_owned()
        })
    );
    assert_eq!(
        validate(case.kind(), tenant_scope(), &cloud, &[("api_key", "k")]).await,
        Ok(())
    );
    let parsed = PresetConfig::parse(case.preset, &cloud, &tenant_scope()).unwrap();
    assert_eq!(
        parsed.endpoint.path(),
        "/s/space",
        "the cloud url is used as written"
    );
    let own = json!({ "endpoint": "https://phoenix.example.org/s" });
    assert_eq!(
        PresetConfig::parse(case.preset, &own, &tenant_scope())
            .unwrap()
            .endpoint
            .path(),
        "/s/v1/traces"
    );
    assert_eq!(
        validate(case.kind(), tenant_scope(), &own, &[]).await,
        Ok(())
    );

    let (case, dest) = fresh(1).await;
    dest.set(Behavior::Ok);
    deliver(&case, &dest, &[], &usage_batch(1)).await.unwrap();
    let received = dest.received();
    let request = at_path(&received, "/v1/traces")[0];
    assert!(request.headers.get("authorization").is_none());
    assert_eq!(header(request, "x-project-name"), Some("phoenix-project"));
}

#[tokio::test]
async fn signoz_key_is_required_for_tenants_only() {
    let (case, dest) = fresh(8).await;
    assert_eq!(case.id, "signoz");
    let config = case.config(&dest.url("/"));
    assert_eq!(
        validate(case.kind(), IntegrationScope::Global, &config, &[]).await,
        Ok(())
    );
    assert_eq!(
        validate(case.kind(), tenant_scope(), &case.config(TENANT_HOST), &[]).await,
        Err(ConfigError::MissingSecret {
            name: "ingestion_key".to_owned()
        })
    );
    dest.set(Behavior::Ok);
    deliver(&case, &dest, &[], &usage_batch(1)).await.unwrap();
    let received = dest.received();
    assert!(
        at_path(&received, "/v1/traces")[0]
            .headers
            .get("signoz-ingestion-key")
            .is_none()
    );
}

#[tokio::test]
async fn signoz_host_must_be_allowlisted() {
    let validator = ConfigValidator::new(
        Arc::new(ManifestSchemas::load().unwrap()),
        Arc::new(factory()),
        BTreeMap::from([(
            IntegrationKind::Signoz,
            vec![
                "ingest.example.org".to_owned(),
                ".signoz.example.net".to_owned(),
            ],
        )]),
    );
    let check = |kind: IntegrationKind, endpoint: &str| {
        validator
            .validate_integration(
                ConfigActor::PlatformAdmin,
                &IntegrationScope::Global,
                kind,
                &json!({ "endpoint": endpoint }),
                None,
            )
            .map(|_| ())
    };
    assert_eq!(
        check(IntegrationKind::Signoz, "https://ingest.example.org"),
        Ok(())
    );
    assert_eq!(
        check(IntegrationKind::Signoz, "https://eu.signoz.example.net"),
        Ok(())
    );
    assert_eq!(
        check(IntegrationKind::Signoz, "https://evil.example.org"),
        Err(IntegrationConfigError::HostNotAllowed)
    );
    assert_eq!(
        check(IntegrationKind::Signoz, "https://signoz.example.net"),
        Err(IntegrationConfigError::HostNotAllowed),
        "a suffix entry names subdomains only"
    );
    assert_eq!(
        check(IntegrationKind::Arize, "https://evil.example.org"),
        Ok(()),
        "the list restricts the kind it is written for"
    );
}

#[test]
fn mlflow_basic_auth_is_all_or_nothing() {
    let config = json!({ "endpoint": "http://127.0.0.1:5000", "experiment_id": "42" });
    let parsed = PresetConfig::parse(&presets::MLFLOW, &config, &IntegrationScope::Global).unwrap();
    let secrets = |pairs: &[(&str, &str)]| -> BTreeMap<String, SecretValue> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
            .collect()
    };
    let names = |headers: Vec<(http::HeaderName, http::HeaderValue)>| -> Vec<String> {
        headers.iter().map(|(name, _)| name.to_string()).collect()
    };
    assert_eq!(
        names(parsed.headers(&secrets(&[])).unwrap()),
        ["x-mlflow-experiment-id"]
    );
    let both = parsed
        .headers(&secrets(&[
            ("username", "mlflow-user"),
            ("password", "mlflow-pass"),
        ]))
        .unwrap();
    assert_eq!(
        both.iter()
            .find(|(name, _)| name == "authorization")
            .and_then(|(_, value)| value.to_str().ok()),
        Some("Basic bWxmbG93LXVzZXI6bWxmbG93LXBhc3M=")
    );
    for only in [("username", "u"), ("password", "p")] {
        let missing = if only.0 == "username" {
            "password"
        } else {
            "username"
        };
        assert_eq!(
            parsed.headers(&secrets(&[only])).unwrap_err(),
            litellm_infra_integrations_core::destination::RenderError::MissingSecret(
                missing.to_owned()
            )
        );
    }
}

#[tokio::test]
async fn agentops_requires_explicit_host_until_vendor_docs_confirm() {
    let (case, dest) = fresh(9).await;
    assert_eq!(case.id, "agentops");
    let kind = case.kind();
    let secrets = case.secrets;
    for config in [
        json!({}),
        json!({ "auth_endpoint": dest.url("/v3/auth/token") }),
    ] {
        assert_eq!(
            validate(kind, IntegrationScope::Global, &config, secrets).await,
            Err(ConfigError::InvalidField {
                path: "endpoint".to_owned()
            })
        );
    }
    assert_eq!(
        validate(
            kind,
            IntegrationScope::Global,
            &json!({ "endpoint": dest.url("/") }),
            secrets
        )
        .await,
        Err(ConfigError::InvalidField {
            path: "auth_endpoint".to_owned()
        })
    );
    assert_eq!(
        validate(
            kind,
            IntegrationScope::Global,
            &case.config(&dest.url("/")),
            &[]
        )
        .await,
        Err(ConfigError::MissingSecret {
            name: "api_key".to_owned()
        })
    );
}

#[tokio::test]
async fn agentops_exchange_never_leaves_the_destination_origin() {
    let case = fresh(9).await.0;
    for scope in [IntegrationScope::Global, tenant_scope()] {
        let config = json!({
            "endpoint": "https://otlp.example.org",
            "auth_endpoint": "https://api.example.org/v3/auth/token",
        });
        assert_eq!(
            PresetConfig::parse(case.preset, &config, &scope).unwrap_err(),
            ConfigError::UrlRefused
        );
        let same = json!({
            "endpoint": "https://otlp.example.org",
            "auth_endpoint": "https://otlp.example.org/v3/auth/token",
        });
        assert!(PresetConfig::parse(case.preset, &same, &scope).is_ok());
    }
    let plain = json!({
        "endpoint": "https://otlp.example.org",
        "auth_endpoint": "http://otlp.example.org/v3/auth/token",
    });
    assert_eq!(
        PresetConfig::parse(case.preset, &plain, &tenant_scope()).unwrap_err(),
        ConfigError::UrlRefused
    );
}

#[tokio::test]
async fn agentops_exchanges_token_once_and_refreshes_before_expiry() {
    let (case, dest) = fresh(9).await;
    let driver = case.driver();
    let cfg = case.resolved(IntegrationScope::Global, &dest.url("/"), case.secrets);
    let egress = egress_to(&dest);
    let now = Timestamp::now();
    let far = now.as_second() + 86_400;

    dest.set(Behavior::Script(vec![
        Behavior::Reply(200, token_reply(far)),
        Behavior::Ok,
    ]));
    for _ in 0..3 {
        send(&driver, egress.as_ref(), &cfg, &usage_batch(1), now)
            .await
            .unwrap();
    }
    let received = dest.received();
    assert_eq!(
        at_path(&received, "/v3/auth/token").len(),
        1,
        "one exchange for three sends"
    );
    assert_eq!(at_path(&received, "/v1/traces").len(), 3);
    let tokens: BTreeSet<&str> = at_path(&received, "/v1/traces")
        .iter()
        .filter_map(|request| header(request, "authorization"))
        .collect();
    assert_eq!(tokens.len(), 1);

    let (case, dest) = fresh(9).await;
    let driver = case.driver();
    let cfg = case.resolved(IntegrationScope::Global, &dest.url("/"), case.secrets);
    let egress = egress_to(&dest);
    dest.set(Behavior::Script(vec![
        Behavior::Reply(200, token_reply(now.as_second() + 30)),
        Behavior::Ok,
        Behavior::Reply(200, token_reply(far)),
        Behavior::Ok,
    ]));
    for _ in 0..3 {
        send(&driver, egress.as_ref(), &cfg, &usage_batch(1), now)
            .await
            .unwrap();
    }
    let received = dest.received();
    let order: Vec<&str> = received
        .iter()
        .map(|request| request.uri.as_str())
        .collect();
    assert_eq!(
        order,
        [
            "/v3/auth/token",
            "/v1/traces",
            "/v3/auth/token",
            "/v1/traces",
            "/v1/traces"
        ],
        "a token that expires within a minute is replaced before it is used again"
    );
    let used: Vec<&str> = at_path(&received, "/v1/traces")
        .iter()
        .filter_map(|request| header(request, "authorization"))
        .collect();
    assert_ne!(used[0], used[1]);
    assert_eq!(used[1], used[2]);
}

#[tokio::test]
async fn agentops_keeps_a_token_that_carries_no_expiry_until_the_collector_refuses_it() {
    let (case, dest) = fresh(9).await;
    let driver = case.driver();
    let cfg = case.resolved(IntegrationScope::Global, &dest.url("/"), case.secrets);
    let egress = egress_to(&dest);
    dest.set(Behavior::Script(vec![
        Behavior::Reply(200, br#"{"token":"opaque-token"}"#.to_vec()),
        Behavior::Ok,
    ]));
    for _ in 0..3 {
        send(
            &driver,
            egress.as_ref(),
            &cfg,
            &usage_batch(1),
            Timestamp::now(),
        )
        .await
        .unwrap();
    }
    let received = dest.received();
    assert_eq!(at_path(&received, "/v3/auth/token").len(), 1);
    assert_eq!(at_path(&received, "/v1/traces").len(), 3);
}

#[tokio::test]
async fn agentops_tokens_are_never_shared_between_api_keys() {
    let (case, dest) = fresh(9).await;
    let driver = case.driver();
    let egress = egress_to(&dest);
    let now = Timestamp::now();
    let far = now.as_second() + 86_400;
    dest.set(Behavior::Script(vec![
        Behavior::Reply(200, token_reply(far)),
        Behavior::Ok,
        Behavior::Reply(200, token_reply(far + 1)),
        Behavior::Ok,
    ]));
    for key in ["first-key", "second-key"] {
        let cfg = case.resolved(
            IntegrationScope::Global,
            &dest.url("/"),
            &[("api_key", key)],
        );
        send(&driver, egress.as_ref(), &cfg, &usage_batch(1), now)
            .await
            .unwrap();
    }
    let received = dest.received();
    let exchanged: Vec<Value> = at_path(&received, "/v3/auth/token")
        .iter()
        .map(|request| serde_json::from_slice(&request.body).unwrap())
        .collect();
    assert_eq!(
        exchanged,
        [
            json!({ "api_key": "first-key" }),
            json!({ "api_key": "second-key" })
        ],
        "each api key is exchanged for its own token"
    );
}

#[tokio::test]
async fn agentops_mints_again_after_a_401_and_never_loops() {
    let (case, dest) = fresh(9).await;
    let driver = case.driver();
    let cfg = case.resolved(IntegrationScope::Global, &dest.url("/"), case.secrets);
    let egress = egress_to(&dest);
    let now = Timestamp::now();
    let far = now.as_second() + 86_400;
    dest.set(Behavior::Script(vec![
        Behavior::Reply(200, token_reply(far)),
        Behavior::Ok,
        Behavior::Status(401),
        Behavior::Reply(200, token_reply(far + 1)),
        Behavior::Ok,
    ]));
    for _ in 0..2 {
        send(&driver, egress.as_ref(), &cfg, &usage_batch(1), now)
            .await
            .unwrap();
    }
    let received = dest.received();
    let order: Vec<&str> = received
        .iter()
        .map(|request| request.uri.as_str())
        .collect();
    assert_eq!(
        order,
        [
            "/v3/auth/token",
            "/v1/traces",
            "/v1/traces",
            "/v3/auth/token",
            "/v1/traces"
        ]
    );
    let used: Vec<&str> = at_path(&received, "/v1/traces")
        .iter()
        .filter_map(|request| header(request, "authorization"))
        .collect();
    assert_eq!(used[0], used[1], "the 401 was answered to the kept token");
    assert_ne!(used[1], used[2], "the retry carries the new token");

    let (case, dest) = fresh(9).await;
    dest.set(Behavior::Script(vec![
        Behavior::Reply(200, token_reply(far)),
        Behavior::Status(401),
    ]));
    assert_eq!(
        deliver(&case, &dest, case.secrets, &usage_batch(1)).await,
        Err(DeliveryError::PermanentBatch {
            reason: "destination_unauthorized"
        })
    );
    assert_eq!(
        dest.received().len(),
        2,
        "a token that was just minted is not minted again"
    );
}

#[tokio::test]
async fn agentops_exchange_failures_are_classified_and_send_no_spans() {
    let rows: [(Behavior, DeliveryError); 4] = [
        (
            Behavior::Status(401),
            DeliveryError::PermanentBatch {
                reason: "destination_unauthorized",
            },
        ),
        (
            Behavior::Status(503),
            DeliveryError::Retryable { retry_after: None },
        ),
        (
            Behavior::Reply(200, br#"{"project":"p"}"#.to_vec()),
            DeliveryError::PermanentBatch {
                reason: "auth_token_invalid",
            },
        ),
        (
            Behavior::Reply(200, br#"{"token":""}"#.to_vec()),
            DeliveryError::PermanentBatch {
                reason: "auth_token_invalid",
            },
        ),
    ];
    for (behavior, expected) in rows {
        let (case, dest) = fresh(9).await;
        dest.set(behavior.clone());
        assert_eq!(
            deliver(&case, &dest, case.secrets, &usage_batch(1)).await,
            Err(expected),
            "{behavior:?}"
        );
        let received = dest.received();
        assert!(at_path(&received, "/v1/traces").is_empty());
    }
}

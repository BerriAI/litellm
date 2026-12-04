use std::collections::BTreeSet;
use std::time::Duration;

use litellm_domain::ids::OrgId;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_infra_telemetry::metrics::{MetricsRegistry, endpoint_family_label};
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::{
    Metrics, RequestLabels, RequestOutcome, RoutingEvent, ServiceMetrics, ShapeLabel, StatusClass,
    Surface, TenantDims, TokenDirections,
};
use rust_decimal::Decimal;
use ulid::Ulid;

fn labels(org: Option<OrgId>) -> RequestLabels {
    RequestLabels {
        org,
        model_group: "gpt-4o".to_owned(),
        provider: "openai".to_owned(),
        surface: Surface::Call(Protocol::Chat),
        tenant: TenantDims::default(),
    }
}

fn outcome(status_class: StatusClass) -> RequestOutcome {
    RequestOutcome {
        status_class,
        e2e: Duration::from_millis(5),
        upstream: None,
        ttft: None,
        overhead: Duration::ZERO,
        tokens_in: 1,
        tokens_out: 2,
        cost: Decimal::ZERO,
        extra_tokens: Default::default(),
    }
}

const GLOBAL: &str = r#"model_group="gpt-4o",org="global",protocol="chat",provider="openai""#;
const SERIES: &str = r#"{model_group="gpt-4o",protocol="chat",provider="openai"}"#;
/// The labels of a chat request in the request counters: the endpoint family sorts first.
const REQUEST_GLOBAL: &str =
    r#"endpoint_family="chat",model_group="gpt-4o",org="global",protocol="chat",provider="openai""#;
const REQUEST_SERIES: &str =
    r#"{endpoint_family="chat",model_group="gpt-4o",protocol="chat",provider="openai"}"#;

#[test]
fn request_counter_increments() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(&labels(None), &outcome(StatusClass::Success));
    registry.request(&labels(None), &outcome(StatusClass::Success));
    let text = registry.render();
    assert!(
        text.contains(&format!(
            r#"litellm_requests_total{{{REQUEST_GLOBAL},status_class="2xx"}} 2"#
        )),
        "{text}"
    );
    assert!(!text.contains("litellm_request_failures_total{"), "{text}");
}

#[test]
fn failures_count_only_error_classes() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(&labels(None), &outcome(StatusClass::ServerError));
    registry.request(&labels(None), &outcome(StatusClass::ClientError));
    registry.request(&labels(None), &outcome(StatusClass::Success));
    let text = registry.render();
    for class in ["5xx", "4xx"] {
        assert!(
            text.contains(&format!(
                r#"litellm_request_failures_total{{{REQUEST_GLOBAL},status_class="{class}"}} 1"#
            )),
            "{text}"
        );
    }
    assert!(
        !text.contains(&format!(
            r#"litellm_request_failures_total{{{REQUEST_GLOBAL},status_class="2xx"}}"#
        )),
        "{text}"
    );
}

#[test]
fn private_resources_fold_to_org_private() {
    let listed = OrgId::new(Ulid::new());
    let other = OrgId::new(Ulid::new());
    let registry = MetricsRegistry::new(BTreeSet::from([listed])).unwrap();
    registry.request(&labels(Some(listed)), &outcome(StatusClass::Success));
    registry.request(&labels(Some(other)), &outcome(StatusClass::Success));
    registry.routing(&labels(Some(other)), RoutingEvent::Fallback);
    registry.cache(&labels(Some(other)), true);
    let text = registry.render();
    assert!(
        text.contains(&format!(
            r#"model_group="gpt-4o",org="{listed}",protocol="chat",provider="openai",status_class="2xx"}} 1"#
        )),
        "{text}"
    );
    assert!(
        text.contains(
            r#"litellm_requests_total{endpoint_family="chat",model_group="org_private",org="other",protocol="chat",provider="org_private",status_class="2xx"} 1"#
        ),
        "{text}"
    );
    assert!(
        text.contains(
            r#"litellm_fallbacks_total{model_group="org_private",protocol="chat",provider="org_private"} 1"#
        ),
        "{text}"
    );
    assert!(
        text.contains(
            r#"litellm_cache_hits_total{model_group="org_private",protocol="chat",provider="org_private"} 1"#
        ),
        "{text}"
    );
    assert!(!text.contains(&other.to_string()), "{text}");
}

#[test]
fn no_tenant_labels_by_default() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    let org = Some(OrgId::new(Ulid::new()));
    let served = RequestOutcome {
        upstream: Some(Duration::from_millis(3)),
        ttft: Some(Duration::from_millis(1)),
        cost: Decimal::ONE,
        ..outcome(StatusClass::Success)
    };
    registry.request(&labels(org), &served);
    registry.request(&labels(None), &served);
    registry.routing(&labels(org), RoutingEvent::AffinityMiss);
    registry.cache(&labels(org), false);
    registry.bridge_lossy("b1", "metadata");
    registry.control_rejected("mock");
    let text = registry.render();
    let allowed: BTreeSet<&str> = [
        "org",
        "model_group",
        "endpoint_family",
        "provider",
        "protocol",
        "status_class",
        "direction",
        "bridge",
        "field",
        "control",
        "le",
    ]
    .into();
    let used: BTreeSet<&str> = text
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.split_once('{')?.1.split_once('}'))
        .flat_map(|(inside, _)| inside.split(',').filter_map(|pair| pair.split_once('=')))
        .map(|(name, _)| name)
        .collect();
    assert!(used.is_subset(&allowed), "{used:?} in {text}");
    assert!(
        !text.contains("team") && !text.contains("request_id"),
        "{text}"
    );
}

#[test]
fn only_a_whitelisted_org_is_named() {
    let listed = OrgId::new(Ulid::new());
    let other = OrgId::new(Ulid::new());
    let registry = MetricsRegistry::new(BTreeSet::from([listed])).unwrap();
    registry.request(&labels(Some(listed)), &outcome(StatusClass::Success));
    registry.request(&labels(Some(other)), &outcome(StatusClass::Success));
    registry.request(&labels(None), &outcome(StatusClass::Success));
    let text = registry.render();
    assert!(text.contains(&format!(r#"org="{listed}""#)), "{text}");
    assert!(text.contains(r#"org="other""#), "{text}");
    assert!(text.contains(r#"org="global""#), "{text}");
    assert!(!text.contains(&other.to_string()), "{text}");
}

#[test]
fn durations_tokens_and_spend_are_recorded_from_the_outcome() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(
        &labels(None),
        &RequestOutcome {
            e2e: Duration::from_millis(400),
            upstream: Some(Duration::from_millis(300)),
            ttft: Some(Duration::from_millis(100)),
            overhead: Duration::from_millis(100),
            tokens_in: 7,
            tokens_out: 11,
            cost: Decimal::new(25, 2),
            ..outcome(StatusClass::Success)
        },
    );
    let text = registry.render();
    assert!(
        text.contains(&format!(
            "litellm_request_duration_seconds_count{REQUEST_SERIES} 1"
        )),
        "{text}"
    );
    for histogram in [
        "litellm_upstream_duration_seconds",
        "litellm_ttft_seconds",
        "litellm_gateway_overhead_seconds",
    ] {
        assert!(
            text.contains(&format!("{histogram}_count{SERIES} 1")),
            "{histogram}: {text}"
        );
    }
    assert!(
        text.contains(&format!(
            r#"litellm_request_duration_seconds_sum{REQUEST_SERIES} 0.4"#
        )),
        "{text}"
    );
    assert!(
        text.contains(
            r#"litellm_ttft_seconds_bucket{model_group="gpt-4o",protocol="chat",provider="openai",le="0.1"} 1"#
        ),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            r#"litellm_tokens_total{{direction="input",{}}} 7"#,
            GLOBAL.replace(r#"org="global","#, "")
        )),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            r#"litellm_tokens_total{{direction="output",{}}} 11"#,
            GLOBAL.replace(r#"org="global","#, "")
        )),
        "{text}"
    );
    assert!(
        text.contains(&format!("litellm_spend_total{SERIES} 0.25")),
        "{text}"
    );
}

#[test]
fn a_stage_the_request_never_had_is_not_observed() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(&labels(None), &outcome(StatusClass::Success));
    let text = registry.render();
    assert!(
        !text.contains("litellm_upstream_duration_seconds_count"),
        "{text}"
    );
    assert!(!text.contains("litellm_ttft_seconds_count"), "{text}");
    assert!(
        text.contains(&format!("litellm_gateway_overhead_seconds_count{SERIES} 1")),
        "{text}"
    );
}

#[test]
fn a_negative_cost_never_lowers_the_spend_counter() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(
        &labels(None),
        &RequestOutcome {
            cost: Decimal::new(-5, 0),
            ..outcome(StatusClass::Success)
        },
    );
    let text = registry.render();
    assert!(
        text.contains(&format!("litellm_spend_total{SERIES} 0")),
        "{text}"
    );
}

#[test]
fn a_token_count_has_its_own_protocol_label() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    let counted = RequestLabels {
        surface: Surface::CountTokens,
        ..labels(None)
    };
    registry.request(&counted, &outcome(StatusClass::Success));
    registry.request(&labels(None), &outcome(StatusClass::Success));
    let text = registry.render();
    assert!(
        text.contains(
            r#"litellm_requests_total{endpoint_family="other",model_group="gpt-4o",org="global",protocol="count_tokens",provider="openai",status_class="2xx"} 1"#
        ),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            r#"litellm_requests_total{{{REQUEST_GLOBAL},status_class="2xx"}} 1"#
        )),
        "{text}"
    );
}

#[test]
fn every_routing_event_has_its_own_counter() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    let events = [
        (RoutingEvent::Fallback, "litellm_fallbacks_total"),
        (RoutingEvent::AffinityHit, "litellm_affinity_hits_total"),
        (RoutingEvent::AffinityMiss, "litellm_affinity_misses_total"),
        (
            RoutingEvent::ProvenanceInvalid,
            "litellm_continuity_provenance_invalid_total",
        ),
    ];
    for (event, _) in events {
        registry.routing(&labels(None), event);
    }
    registry.routing(&labels(None), RoutingEvent::Fallback);
    let text = registry.render();
    for (event, name) in events {
        let expected = if event == RoutingEvent::Fallback {
            2
        } else {
            1
        };
        assert!(
            text.contains(&format!("{name}{SERIES} {expected}")),
            "{name}: {text}"
        );
    }
}

#[test]
fn bridge_lossy_counter_increments() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.bridge_lossy("b1", "top_k");
    registry.bridge_lossy("b1", "top_k");
    registry.bridge_lossy("b3", "cache_control");
    let text = registry.render();
    assert!(
        text.contains(r#"litellm_bridge_lossy_total{bridge="b1",field="top_k"} 2"#),
        "{text}"
    );
    assert!(
        text.contains(r#"litellm_bridge_lossy_total{bridge="b3",field="cache_control"} 1"#),
        "{text}"
    );
}

#[test]
fn control_rejections_and_cache_lookups_are_counted() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.control_rejected("mock");
    registry.cache(&labels(None), true);
    registry.cache(&labels(None), false);
    registry.cache(&labels(None), false);
    let text = registry.render();
    assert!(
        text.contains(r#"litellm_request_control_rejected_total{control="mock"} 1"#),
        "{text}"
    );
    assert!(
        text.contains(&format!("litellm_cache_hits_total{SERIES} 1")),
        "{text}"
    );
    assert!(
        text.contains(&format!("litellm_cache_misses_total{SERIES} 2")),
        "{text}"
    );
}

#[test]
fn a_cancelled_request_is_counted_but_is_not_a_failure() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(&labels(None), &outcome(StatusClass::Cancelled));
    let text = registry.render();
    assert!(
        text.contains(&format!(
            r#"litellm_requests_total{{{REQUEST_GLOBAL},status_class="cancelled"}} 1"#
        )),
        "{text}"
    );
    assert!(!text.contains("litellm_request_failures_total{"), "{text}");
}

#[derive(Clone, Default)]
struct LogBuf(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for LogBuf {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogBuf {
    type Writer = LogBuf;

    fn make_writer(&'a self) -> LogBuf {
        self.clone()
    }
}

#[test]
fn a_clamped_negative_cost_is_warned_once_per_window_without_tenant_data() {
    let logs = LogBuf::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(logs.clone())
        .with_ansi(false)
        .finish();
    let _guard = litellm_test_suite::spans::set_thread_default(subscriber);
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    let tenant = Some(OrgId::new(Ulid::new()));
    let negative = RequestOutcome {
        cost: Decimal::new(-5, 0),
        ..outcome(StatusClass::Success)
    };
    for _ in 0..3 {
        registry.request(&labels(tenant), &negative);
    }
    let text = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
    assert_eq!(
        text.matches("metrics_negative_cost_clamped").count(),
        1,
        "{text}"
    );
    assert!(
        !text.contains("gpt-4o") && !text.contains("openai"),
        "{text}"
    );
}

#[test]
fn every_protocol_has_its_own_label() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    let protocols = [
        (Protocol::Chat, "chat", "chat"),
        (Protocol::Messages, "messages", "messages"),
        (Protocol::Responses, "responses", "responses"),
        (
            Protocol::TextCompletion,
            "text_completion",
            "text_completion",
        ),
        (
            Protocol::GenerateContent,
            "generate_content",
            "generate_content",
        ),
        (Protocol::Interactions, "interactions", "interactions"),
        (Protocol::A2a, "a2a", "a2a"),
        (Protocol::Embeddings, "embeddings", "embeddings"),
        (Protocol::ImageGeneration, "image_generation", "images"),
        (Protocol::ImageEdit, "image_edit", "images"),
        (Protocol::ImageVariation, "image_variation", "images"),
        (Protocol::Transcription, "transcription", "audio"),
        (Protocol::Translation, "translation", "audio"),
        (Protocol::Speech, "speech", "audio"),
        (Protocol::Moderations, "moderations", "moderations"),
        (Protocol::Rerank, "rerank", "rerank"),
        (Protocol::Ocr, "ocr", "ocr"),
    ];
    for (protocol, _, _) in protocols {
        let labels = RequestLabels {
            surface: Surface::Call(protocol),
            ..labels(None)
        };
        registry.request(&labels, &outcome(StatusClass::Success));
    }
    let text = registry.render();
    for (_, label, family) in protocols {
        assert!(
            text.contains(&format!(
                r#"litellm_requests_total{{endpoint_family="{family}",model_group="gpt-4o",org="global",protocol="{label}",provider="openai",status_class="2xx"}} 1"#
            )),
            "{label}: {text}"
        );
    }
}

#[test]
fn status_classes_follow_the_http_status() {
    let cases = [
        (200, StatusClass::Success, "2xx"),
        (399, StatusClass::Success, "2xx"),
        (400, StatusClass::ClientError, "4xx"),
        (499, StatusClass::ClientError, "4xx"),
        (500, StatusClass::ServerError, "5xx"),
        (599, StatusClass::ServerError, "5xx"),
    ];
    for (status, class, label) in cases {
        assert_eq!(StatusClass::of(status), class, "{status}");
        assert_eq!(class.label(), label);
    }
    assert_eq!(StatusClass::Cancelled.label(), "cancelled");
}

#[test]
fn the_extra_token_directions_are_counted_when_present() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(
        &labels(None),
        &RequestOutcome {
            extra_tokens: TokenDirections {
                cache_read: 1,
                cache_write: 2,
                reasoning: 3,
                audio_in: 4,
                audio_out: 5,
            },
            ..outcome(StatusClass::Success)
        },
    );
    let text = registry.render();
    let series = GLOBAL.replace(r#"org="global","#, "");
    for (direction, value) in [
        ("cache_read", 1),
        ("cache_write", 2),
        ("reasoning", 3),
        ("audio_in", 4),
        ("audio_out", 5),
    ] {
        assert!(
            text.contains(&format!(
                r#"litellm_tokens_total{{direction="{direction}",{series}}} {value}"#
            )),
            "{direction}: {text}"
        );
    }
}

#[test]
fn a_direction_with_no_tokens_has_no_series() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(&labels(None), &outcome(StatusClass::Success));
    let text = registry.render();
    for direction in [
        "cache_read",
        "cache_write",
        "reasoning",
        "audio_in",
        "audio_out",
    ] {
        assert!(
            !text.contains(&format!(r#"direction="{direction}""#)),
            "{direction}: {text}"
        );
    }
}

#[test]
fn request_log_stream_bodies_over_the_bound_are_counted() {
    use litellm_ports::telemetry::ServiceMetrics;
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request_log_stream_body_over_bound();
    registry.request_log_stream_body_over_bound();
    let text = registry.render();
    assert!(
        text.contains("litellm_request_log_stream_body_over_bound_total 2"),
        "{text}"
    );
}

#[test]
fn request_log_drops_are_read_back_from_the_counter_over_every_reason() {
    use litellm_ports::telemetry::ServiceMetrics;
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    assert_eq!(registry.request_log_dropped_total(), 0);
    registry.request_log_dropped("queue_full", 3);
    registry.request_log_dropped("write_failed", 2);
    registry.request_log_dropped("shutdown", 1);
    assert_eq!(registry.request_log_dropped_total(), 6);
    let text = registry.render();
    assert!(
        text.contains("litellm_request_log_dropped_total{reason=\"queue_full\"} 3"),
        "{text}"
    );
}

#[test]
fn mcp_families_are_exposed_by_the_registry_with_bounded_labels() {
    use litellm_ports::telemetry::McpMetrics;
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.upstream_latency("files", Duration::from_millis(120));
    registry.upstream_latency("files", Duration::from_millis(3));
    registry.upstream_latency("org_private", Duration::from_millis(40));
    registry.tool_call("files", "ok");
    registry.tool_call("files", "error");
    registry.tool_call("org_private", "ok");
    registry.session_opened();
    registry.session_opened();
    registry.session_closed();
    registry.stream_handoff();
    registry.replay_gap();
    registry.replay_gap();
    registry.oauth_refresh("ok");
    registry.oauth_refresh("failed");
    let text = registry.render();
    // The latency histogram counts every observation of a server and buckets them.
    assert!(
        text.contains(r#"litellm_mcp_upstream_latency_seconds_count{server="files"} 2"#),
        "{text}"
    );
    assert!(
        text.contains(
            r#"litellm_mcp_upstream_latency_seconds_bucket{server="files",le="0.005"} 1"#
        )
    );
    assert!(
        text.contains(r#"litellm_mcp_upstream_latency_seconds_bucket{server="files",le="0.25"} 2"#)
    );
    assert!(text.contains(r#"litellm_mcp_upstream_latency_seconds_count{server="org_private"} 1"#));
    assert!(text.contains(r#"litellm_mcp_tool_calls_total{outcome="ok",server="files"} 1"#));
    assert!(text.contains("litellm_mcp_sessions_active 1"));
    assert!(text.contains("litellm_mcp_stream_handoffs_total 1"));
    assert!(text.contains("litellm_mcp_replay_gap_total 2"));
    assert!(text.contains(r#"litellm_mcp_oauth_refresh_total{result="failed"} 1"#));
    // Series by server are the servers that were reported, nothing else.
    let servers: BTreeSet<&str> = text
        .lines()
        .filter(|line| line.starts_with("litellm_mcp_tool_calls_total{"))
        .filter_map(|line| line.split("server=\"").nth(1))
        .filter_map(|rest| rest.split('"').next())
        .collect();
    assert_eq!(servers, BTreeSet::from(["files", "org_private"]));
}

#[test]
fn subcall_and_policy_families_carry_only_closed_label_values() {
    use litellm_domain::billing::UsageOrigin;
    use litellm_ports::telemetry::{PolicyResolutionOutcome, ServiceMetrics, SubCallOutcome};

    const ORIGINS: [UsageOrigin; 12] = [
        UsageOrigin::User,
        UsageOrigin::RouterClassifier,
        UsageOrigin::RouterEmbedding,
        UsageOrigin::Compaction,
        UsageOrigin::ShadowEval,
        UsageOrigin::Judge,
        UsageOrigin::Harness,
        UsageOrigin::RagSubcall,
        UsageOrigin::Estimator,
        UsageOrigin::Probe,
        UsageOrigin::PolicyTemplateAssist,
        UsageOrigin::System,
    ];
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    for origin in ORIGINS {
        for outcome in SubCallOutcome::ALL {
            registry.subcall(origin, outcome);
        }
    }
    for outcome in PolicyResolutionOutcome::ALL {
        registry.policy_resolution(outcome);
    }
    let text = registry.render();

    let subcalls: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("litellm_subcall_total{"))
        .collect();
    assert_eq!(
        subcalls.len(),
        ORIGINS.len() * SubCallOutcome::ALL.len(),
        "{text}"
    );
    for line in subcalls {
        let labels = line
            .strip_prefix("litellm_subcall_total{")
            .and_then(|rest| rest.split_once('}'))
            .map(|(labels, _)| labels)
            .unwrap();
        let [origin, outcome] = labels.split(',').collect::<Vec<_>>()[..] else {
            panic!("origin and outcome are the only labels: {line}");
        };
        let origin = origin
            .strip_prefix(r#"origin=""#)
            .and_then(|value| value.strip_suffix('"'))
            .unwrap();
        let outcome = outcome
            .strip_prefix(r#"outcome=""#)
            .and_then(|value| value.strip_suffix('"'))
            .unwrap();
        assert!(ORIGINS.iter().any(|known| known.name() == origin), "{line}");
        assert!(
            SubCallOutcome::ALL
                .iter()
                .any(|known| known.name() == outcome),
            "{line}"
        );
    }
    for outcome in PolicyResolutionOutcome::ALL {
        assert!(
            text.contains(&format!(
                r#"litellm_policy_resolution_total{{outcome="{}"}} 1"#,
                outcome.name()
            )),
            "{text}"
        );
    }
}

/// The values of `label` on the series of `metric` in `text`.
fn label_values(text: &str, metric: &str, label: &str) -> BTreeSet<String> {
    let key = format!("{label}=\"");
    text.lines()
        .filter(|line| line.starts_with(&format!("{metric}{{")))
        .filter_map(|line| {
            let start = line.find(&key)? + key.len();
            let end = line[start..].find('"')?;
            Some(line[start..start + end].to_owned())
        })
        .collect()
}

#[test]
fn every_protocol_maps_to_an_endpoint_family_and_a_token_count_folds_to_other() {
    for protocol in Protocol::ALL {
        let family = endpoint_family_label(Surface::Call(protocol));
        let parsed: Result<EndpointFamily, _> = serde_json::from_value(serde_json::json!(family));
        assert!(
            parsed.is_ok(),
            "{protocol:?} maps to {family}, not an endpoint family"
        );
    }
    assert_eq!(endpoint_family_label(Surface::CountTokens), "other");
}

#[test]
fn the_endpoint_family_label_carries_only_closed_set_values_and_no_tenant_text() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    for protocol in Protocol::ALL {
        let labels = RequestLabels {
            model_group: "tenant-group-secret".to_owned(),
            provider: "tenant-provider".to_owned(),
            surface: Surface::Call(protocol),
            ..labels(None)
        };
        registry.request(&labels, &outcome(StatusClass::ServerError));
    }
    registry.request(
        &RequestLabels {
            surface: Surface::CountTokens,
            ..labels(None)
        },
        &outcome(StatusClass::Success),
    );
    let text = registry.render();
    let mut allowed: BTreeSet<String> = Protocol::ALL
        .iter()
        .map(|protocol| endpoint_family_label(Surface::Call(*protocol)).to_owned())
        .collect();
    allowed.insert("other".to_owned());
    for metric in [
        "litellm_requests_total",
        "litellm_request_failures_total",
        "litellm_request_duration_seconds_count",
    ] {
        let seen = label_values(&text, metric, "endpoint_family");
        assert!(!seen.is_empty(), "{metric}: {text}");
        assert!(seen.is_subset(&allowed), "{metric}: {seen:?}");
        assert!(
            seen.iter().all(|value| !value.contains("tenant")),
            "{metric}: {seen:?}"
        );
    }
}

#[test]
fn the_shape_label_carries_only_closed_set_values() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    for shape in ShapeLabel::ALL {
        registry.ratelimit_rejected("team", shape);
    }
    let text = registry.render();
    let allowed: BTreeSet<String> = ShapeLabel::ALL
        .iter()
        .map(|shape| shape.label().to_owned())
        .collect();
    assert_eq!(allowed.len(), ShapeLabel::ALL.len(), "shape labels repeat");
    assert!(
        allowed
            .iter()
            .all(|label| label.chars().all(|c| c.is_ascii_lowercase() || c == '_'))
    );
    assert_eq!(
        label_values(&text, "litellm_ratelimit_rejections_total", "shape"),
        allowed,
        "{text}"
    );
}

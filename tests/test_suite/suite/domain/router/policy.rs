use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU16, NonZeroU32, NonZeroU64, NonZeroUsize};
use std::str::FromStr;
use std::time::Duration;

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::admission::tags::TagNameError;
use litellm_domain::cache::CachePolicy;
use litellm_domain::controls::rules::GroupFlag;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::FallbackPolicy;
use litellm_domain::router::Timeouts;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::affinity::AffinityMode;
use litellm_domain::router::budget_window::{BudgetPeriod, RoutingBudget};
use litellm_domain::router::continuity::ContinuityPolicy;
use litellm_domain::router::policy::{
    AffinityPolicy, ClientCredentials, ClientCredentialsMode, CooldownPolicy, DeploymentParams,
    DeploymentTagRouting, Endpoint, FailedJobBilling, Hedge, K8sEndpoint, K8sScheme, PodSelection,
    PolicyError, PromptTemplate, RoleAffixes, RoutingPolicy, TimeoutPolicy, UnsupportedPolicy,
    validate_deployment_tags, validate_upstream_model,
};
use litellm_domain::router::retry::RetryPolicy;
use litellm_domain::router::strategy::Strategy;
use litellm_domain::usage::detail::EndpointFamily;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::json;
use ulid::Ulid;
use url::Url;

fn nz(v: u32) -> NonZeroU32 {
    NonZeroU32::new(v).unwrap()
}

fn roundtrip<T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(v: &T) {
    let stored = serde_json::to_value(v).unwrap();
    assert_eq!(&serde_json::from_value::<T>(stored).unwrap(), v);
}

/// Every field set to a non-default value.
pub(crate) fn full_routing_policy() -> RoutingPolicy {
    RoutingPolicy {
        strategy: Strategy::UsageBasedV2,
        retry: RetryPolicy {
            per_class: BTreeMap::from([(UpstreamErrorClass::Overloaded, 4)]),
            base_ms: 100,
            max_ms: 1_000,
        },
        fallbacks: FallbackPolicy {
            generic: vec![ModelGroupId::new(Ulid::from(1u128))],
            context_window: vec![ModelGroupId::new(Ulid::from(2u128))],
            content_policy: vec![ModelGroupId::new(Ulid::from(3u128))],
            budget: vec![ModelGroupId::new(Ulid::from(4u128))],
        },
        cooldown: CooldownPolicy {
            cooldown_ms: NonZeroU64::new(9_000).unwrap(),
            allowed_fails: Some(3),
            allowed_fails_per_class: BTreeMap::from([(UpstreamErrorClass::RateLimited, 7)]),
        },
        affinity: Some(AffinityPolicy {
            mode: AffinityMode::PromptPrefix,
            ttl_s: nz(60),
            prefix_messages: NonZeroUsize::new(3).unwrap(),
        }),
        timeouts: TimeoutPolicy {
            timeouts: Timeouts {
                connect: Duration::from_millis(1_500),
                ttft: Duration::from_secs(20),
                idle: Duration::from_secs(30),
                total_non_stream: Duration::from_secs(120),
            },
            max_retries: 5,
        },
        continuity_unavailable: ContinuityPolicy::Strip,
        allow_lossy_fallback: true,
        flags: BTreeSet::from([GroupFlag::RequestFallbacks, GroupFlag::SmartRoutingHints]),
        fastest_response: Some(Hedge {
            max_parallel: 2,
            hedge_delay_ms: 250,
        }),
        probe_interval_s: Some(nz(30)),
        mid_stream_continuation: true,
        strategy_args: serde_json::json!({"confidence_threshold_low": 0.2})
            .as_object()
            .cloned()
            .unwrap_or_default(),
        agentic_cli_drop_params: false,
    }
}

pub(crate) fn k8s_endpoint() -> K8sEndpoint {
    K8sEndpoint {
        scheme: K8sScheme::Https,
        service_host: "vllm.inference.svc.cluster.local".to_owned(),
        port: NonZeroU16::new(8443).unwrap(),
        path_prefix: "/v1".to_owned(),
        selection: PodSelection::SessionAffinity,
        refresh_secs: nz(7),
        idle_evict_secs: nz(90),
        dns_timeout_ms: nz(500),
        allowed_cidrs: vec!["10.0.0.0/8".parse().unwrap()],
    }
}

/// Every field set to a non-default value.
pub(crate) fn full_deployment_params() -> DeploymentParams {
    DeploymentParams {
        unsupported_params: UnsupportedPolicy::Drop,
        params_remove: BTreeSet::from(["logit_bias".to_owned()]),
        extra_endpoints: BTreeSet::from([EndpointFamily::Images]),
        forward_headers: BTreeSet::from(["x-trace-id".to_owned()]),
        clientside_credentials: Some(ClientCredentials {
            mode: ClientCredentialsMode::ApiKeyAndBase,
            allowed_origins: vec![
                "https://api.example.com".to_owned(),
                ".tenant.example".to_owned(),
            ],
        }),
        prompt_template: Some(PromptTemplate {
            roles: BTreeMap::from([(
                "user".to_owned(),
                RoleAffixes {
                    pre_message: "### Instruction:\n".to_owned(),
                    post_message: "\n\n".to_owned(),
                },
            )]),
            initial_prompt_value: "<s>".to_owned(),
            final_prompt_value: "### Response:".to_owned(),
            bos_token: "<s>".to_owned(),
            eos_token: "</s>".to_owned(),
        }),
        client_api_versions: BTreeSet::from(["2024-10-21".to_owned()]),
        forward_end_user_as_user: true,
        embeddings_max_batch: Some(nz(16)),
        provider: BTreeMap::from([("region".to_owned(), "eastus2".to_owned())]),
        webrtc_allowed: true,
        max_call_seconds: Some(nz(900)),
        compact: true,
        conversation_store: true,
        max_response_output_tokens: Some(nz(2048)),
        realtime_transcription_models: BTreeSet::from(["gpt-4o-transcribe".to_owned()]),
        agent_max_cost: Some(rust_decimal::Decimal::new(25, 1)),
        failed_job_billing: Some(FailedJobBilling::Charged),
        tag_routing: DeploymentTagRouting {
            enable_tag_filtering: true,
            tag_regex: vec!["^claude-code".to_owned()],
            allow_fail_open: true,
        },
        budget: Some(RoutingBudget {
            max_budget: rust_decimal::Decimal::new(100, 0),
            period: BudgetPeriod::from_str("1d").unwrap(),
        }),
    }
}

#[test]
fn empty_stored_objects_decode_to_the_defaults() {
    let routing: RoutingPolicy = serde_json::from_value(json!({})).unwrap();
    assert_eq!(routing, RoutingPolicy::default());
    assert_eq!(routing.strategy, Strategy::WeightedRandom);
    assert_eq!(routing.continuity_unavailable, ContinuityPolicy::Fail);
    assert_eq!(routing.cooldown.cooldown_ms.get(), 5_000);
    assert_eq!(routing.timeouts.max_retries, 2);
    assert_eq!(routing.timeouts.timeouts.connect, Duration::from_secs(5));
    assert_eq!(
        routing.retry.per_class.keys().copied().collect::<Vec<_>>(),
        [
            UpstreamErrorClass::RateLimited,
            UpstreamErrorClass::Auth,
            UpstreamErrorClass::Timeout,
            UpstreamErrorClass::Server,
            UpstreamErrorClass::Overloaded,
            UpstreamErrorClass::Connection,
        ]
    );
    assert!(routing.retry.per_class.values().all(|n| *n == 2));
    assert!(routing.timeouts.timeouts.all_positive());
    assert!(routing.validate().is_ok());
    let params: DeploymentParams = serde_json::from_value(json!({})).unwrap();
    assert_eq!(params, DeploymentParams::default());
    assert_eq!(params.unsupported_params, UnsupportedPolicy::Reject);
    let cache: CachePolicy = serde_json::from_value(json!({})).unwrap();
    assert_eq!(cache.ttl(), None);
}

#[test]
fn policies_roundtrip_every_field() {
    let routing = full_routing_policy();
    assert!(routing.validate().is_ok());
    roundtrip(&routing);
    let params = full_deployment_params();
    assert!(params.validate().is_ok());
    roundtrip(&params);
    roundtrip(&Endpoint::K8sService(k8s_endpoint()));
    roundtrip(&Endpoint::Url {
        base_url: Url::parse("https://api.openai.com/v1").unwrap(),
    });
}

#[test]
fn partial_objects_keep_the_other_defaults() {
    let routing: RoutingPolicy = serde_json::from_value(json!({
        "retry": {"base_ms": 50},
        "timeouts": {"timeouts": {"ttft_ms": 1500}},
        "affinity": {"mode": "session"}
    }))
    .unwrap();
    assert_eq!(routing.retry.base_ms, 50);
    assert_eq!(routing.retry.max_ms, RetryPolicy::default().max_ms);
    assert_eq!(routing.retry.per_class, RetryPolicy::default().per_class);
    assert_eq!(routing.timeouts.timeouts.ttft, Duration::from_millis(1500));
    assert_eq!(
        routing.timeouts.timeouts.connect,
        Timeouts::default().connect
    );
    let affinity = routing.affinity.unwrap();
    assert_eq!(affinity.mode, AffinityMode::Session);
    assert_eq!(affinity.ttl_s.get(), 300);
    assert_eq!(affinity.prefix_messages.get(), 1);
}

#[test]
fn timeouts_persist_as_whole_milliseconds() {
    let stored = serde_json::to_value(Timeouts {
        connect: Duration::from_millis(1),
        ttft: Duration::from_secs(2),
        idle: Duration::from_secs(3),
        total_non_stream: Duration::from_secs(4),
    })
    .unwrap();
    assert_eq!(
        stored,
        json!({"connect_ms": 1, "ttft_ms": 2000, "idle_ms": 3000, "total_non_stream_ms": 4000})
    );
}

#[test]
fn unknown_fields_fail_at_every_level() {
    for bad in [
        json!({"stratgy": "least_busy"}),
        json!({"retry": {"base": 1}}),
        json!({"timeouts": {"timeouts": {"connect": 1}}}),
        json!({"affinity": {"mode": "key", "ttl": 3}}),
        json!({"fastest_response": {"max_parallel": 2, "hedge_delay_ms": 0, "x": 1}}),
        json!({"strategy": "simple-shuffle"}),
        json!({"flags": ["no_such_flag"]}),
        json!({"probe_interval_s": 0}),
    ] {
        assert!(
            serde_json::from_value::<RoutingPolicy>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    for bad in [
        json!({"kind": "url", "base_url": "https://a.example", "deployment": "x"}),
        json!({"base_url": "https://a.example"}),
        json!({"kind": "k8s_service", "scheme": "http", "service_host": "a.svc", "port": 80,
               "allowed_cidrs": ["10.0.0.0/8"], "pods": 2}),
        json!({"kind": "k8s_service", "scheme": "http", "service_host": "a.svc", "port": 0,
               "allowed_cidrs": ["10.0.0.0/8"]}),
    ] {
        assert!(
            serde_json::from_value::<Endpoint>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    for bad in [
        json!({"forward_header": []}),
        json!({"clientside_credentials": {"mode": "api_key", "origins": []}}),
        json!({"prompt_template": {"roles": {"user": {"prefix": ""}}}}),
        json!({"embeddings_max_batch": 0}),
    ] {
        assert!(
            serde_json::from_value::<DeploymentParams>(bad.clone()).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn enum_persisted_names_match_their_serde_names() {
    fn check<T: Serialize + FromStr + PartialEq + std::fmt::Debug>(v: T, name: &str)
    where
        T::Err: std::fmt::Debug,
    {
        assert_eq!(serde_json::to_value(&v).unwrap(), json!(name));
        assert_eq!(T::from_str(name).unwrap(), v);
    }
    for s in [
        Strategy::WeightedRandom,
        Strategy::LeastBusy,
        Strategy::LowestLatency,
        Strategy::UsageBased,
        Strategy::UsageBasedV2,
        Strategy::LowestCost,
    ] {
        check(s, s.name());
    }
    for m in [
        AffinityMode::Key,
        AffinityMode::Session,
        AffinityMode::PromptPrefix,
    ] {
        check(m, m.name());
    }
    for c in [ContinuityPolicy::Strip, ContinuityPolicy::Fail] {
        check(c, c.name());
    }
    for f in [
        GroupFlag::RequestFallbacks,
        GroupFlag::ClientKeepalive,
        GroupFlag::ClientDropParams,
        GroupFlag::SmartRoutingHints,
    ] {
        check(f, f.name());
    }
    assert_eq!(Strategy::UsageBasedV2.name(), "usage_based_v2");
    assert_eq!(AffinityMode::PromptPrefix.name(), "prompt_prefix");
}

#[test]
fn routing_policy_validation() {
    let with = |f: fn(&mut RoutingPolicy)| {
        let mut p = RoutingPolicy::default();
        f(&mut p);
        p.validate()
    };
    assert_eq!(
        with(|p| {
            p.retry.base_ms = 9;
            p.retry.max_ms = 8;
        }),
        Err(PolicyError::RetryBackoff {
            base_ms: 9,
            max_ms: 8
        })
    );
    assert!(
        with(|p| {
            p.retry.base_ms = 8;
            p.retry.max_ms = 8;
        })
        .is_ok()
    );
    assert_eq!(
        with(|p| p.timeouts.timeouts.idle = Duration::ZERO),
        Err(PolicyError::ZeroTimeout)
    );
    assert_eq!(
        with(|p| {
            p.fastest_response = Some(Hedge {
                max_parallel: 1,
                hedge_delay_ms: 0,
            })
        }),
        Err(PolicyError::HedgeParallel(1))
    );
    assert_eq!(
        with(|p| {
            p.fastest_response = Some(Hedge {
                max_parallel: 6,
                hedge_delay_ms: 0,
            })
        }),
        Err(PolicyError::HedgeParallel(6))
    );
    assert_eq!(
        with(|p| {
            p.fastest_response = Some(Hedge {
                max_parallel: 2,
                hedge_delay_ms: u64::MAX,
            })
        }),
        Err(PolicyError::HedgeDelay(u64::MAX))
    );
    assert_eq!(
        with(|p| p.probe_interval_s = NonZeroU32::new(29)),
        Err(PolicyError::ProbeInterval(29)),
        "a probe is a billed call to a failing deployment, never more often than every 30 s"
    );
    assert!(with(|p| p.probe_interval_s = NonZeroU32::new(30)).is_ok());
    assert!(
        with(|p| {
            p.fastest_response = Some(Hedge {
                max_parallel: 2,
                hedge_delay_ms: 600_000,
            })
        })
        .is_ok()
    );
    assert!(
        with(|p| {
            p.fastest_response = Some(Hedge {
                max_parallel: 5,
                hedge_delay_ms: 0,
            })
        })
        .is_ok()
    );
    assert!(with(|p| p.mid_stream_continuation = true).is_ok());
}

#[test]
fn endpoint_validation() {
    let url = |s: &str| Endpoint::Url {
        base_url: Url::parse(s).unwrap(),
    };
    assert!(url("https://api.openai.com/v1").validate(false).is_ok());
    assert!(url("http://10.0.0.5:8000").validate(true).is_ok());
    for bad in [
        "ftp://files.example",
        "https://user:pw@api.example.com",
        "https://api.example.com/v1?key=x",
        "https://api.example.com/#frag",
    ] {
        assert_eq!(
            url(bad).validate(true),
            Err(PolicyError::EndpointUrl),
            "{bad}"
        );
    }
    let k8s = |f: fn(&mut K8sEndpoint)| {
        let mut ep = k8s_endpoint();
        f(&mut ep);
        Endpoint::K8sService(ep)
    };
    assert!(k8s(|_| ()).validate(true).is_ok());
    assert!(k8s(|e| e.path_prefix.clear()).validate(true).is_ok());
    assert_eq!(k8s(|_| ()).validate(false), Err(PolicyError::K8sPrivate));
    assert_eq!(
        k8s(|e| e.allowed_cidrs.clear()).validate(true),
        Err(PolicyError::K8sNoCidrs)
    );
    for host in ["10.0.0.1", "Vllm.svc", "", "a b.svc", "a.svc:80"] {
        let mut ep = k8s_endpoint();
        ep.service_host = host.to_owned();
        assert_eq!(
            Endpoint::K8sService(ep).validate(true),
            Err(PolicyError::K8sHost),
            "{host}"
        );
    }
    for prefix in ["v1", "/v1?x=1", "/v1#a", "/a b"] {
        let mut ep = k8s_endpoint();
        ep.path_prefix = prefix.to_owned();
        assert_eq!(
            Endpoint::K8sService(ep).validate(true),
            Err(PolicyError::K8sPathPrefix),
            "{prefix}"
        );
    }
    let stored = serde_json::to_value(Endpoint::K8sService(k8s_endpoint())).unwrap();
    assert_eq!(stored["kind"], "k8s_service");
    assert_eq!(stored["selection"], "session_affinity");
    let defaults: Endpoint = serde_json::from_value(json!({
        "kind": "k8s_service", "scheme": "http", "service_host": "a.svc", "port": 80,
        "allowed_cidrs": ["10.0.0.0/8"]
    }))
    .unwrap();
    let Endpoint::K8sService(ep) = defaults else {
        panic!("not a k8s endpoint")
    };
    assert_eq!(
        (
            ep.selection,
            ep.refresh_secs.get(),
            ep.idle_evict_secs.get(),
            ep.dns_timeout_ms.get(),
            ep.path_prefix.as_str()
        ),
        (PodSelection::RoundRobin, 5, 300, 2000, "")
    );
}

#[test]
fn forward_headers_cannot_allowlist_never_forwarded_headers() {
    let with_header = |name: &str| DeploymentParams {
        forward_headers: BTreeSet::from([name.to_owned()]),
        ..DeploymentParams::default()
    };
    assert!(with_header("x-trace-id").validate().is_ok());
    for name in [
        "authorization",
        "x-api-key",
        "cookie",
        "x-forwarded-for",
        "proxy-authorization",
        "x-litellm-tags",
        "x-amz-security-token",
        "host",
    ] {
        assert_eq!(
            with_header(name).validate(),
            Err(PolicyError::NeverForwarded(name.to_owned())),
            "{name}"
        );
    }
    for name in ["X-Trace-Id", "bad header", "", "x-a\r\n"] {
        assert_eq!(
            with_header(name).validate(),
            Err(PolicyError::HeaderName(name.to_owned())),
            "{name:?}"
        );
    }
}

#[test]
fn clientside_credential_origins() {
    let creds = |mode, origins: &[&str]| DeploymentParams {
        clientside_credentials: Some(ClientCredentials {
            mode,
            allowed_origins: origins.iter().map(|o| (*o).to_owned()).collect(),
        }),
        ..DeploymentParams::default()
    };
    assert!(creds(ClientCredentialsMode::ApiKey, &[]).validate().is_ok());
    assert_eq!(
        creds(ClientCredentialsMode::ApiKeyAndBase, &[]).validate(),
        Err(PolicyError::NoOrigins)
    );
    assert!(
        creds(
            ClientCredentialsMode::ApiKeyAndBase,
            &[
                "https://api.example.com",
                "http://10.1.2.3:8080",
                ".example.org"
            ]
        )
        .validate()
        .is_ok()
    );
    for bad in [
        "https://api.example.com/",
        "https://api.example.com/v1",
        "api.example.com",
        "ftp://api.example.com",
        ".",
        ".Example.org",
        "*.example.org",
        "https://API.example.com",
    ] {
        assert_eq!(
            creds(ClientCredentialsMode::ApiKeyAndBase, &[bad]).validate(),
            Err(PolicyError::Origin(bad.to_owned())),
            "{bad}"
        );
    }
}

#[test]
fn deployment_params_narrowing_rules() {
    let removing_empty = DeploymentParams {
        params_remove: BTreeSet::from([String::new()]),
        ..DeploymentParams::default()
    };
    assert_eq!(removing_empty.validate(), Err(PolicyError::EmptyParam));
    let provisioned = DeploymentParams {
        extra_endpoints: BTreeSet::from([EndpointFamily::Provisioned]),
        ..DeploymentParams::default()
    };
    assert_eq!(provisioned.validate(), Err(PolicyError::ExtraEndpoint));
}

#[test]
fn upstream_model_template_follows_the_group_kind() {
    use ModelGroupKind::{Exact, Wildcard};
    assert!(validate_upstream_model(Exact, "gpt-4o").is_ok());
    assert!(validate_upstream_model(Wildcard, "{capture}").is_ok());
    assert!(validate_upstream_model(Wildcard, "accounts/fireworks/models/{capture}").is_ok());
    for (kind, model) in [
        (Exact, "{capture}"),
        (Exact, ""),
        (Wildcard, "gpt-4o"),
        (Wildcard, "{capture}-{capture}"),
        (Wildcard, ""),
    ] {
        assert_eq!(
            validate_upstream_model(kind, model),
            Err(PolicyError::UpstreamModel),
            "{kind:?} {model}"
        );
    }
}

#[test]
fn deployment_tags_follow_tag_name_rules() {
    assert!(validate_deployment_tags(&["gpu".to_owned()]).is_ok());
    assert_eq!(
        validate_deployment_tags(&["ok".to_owned(), String::new()]),
        Err(PolicyError::Tag {
            field: "tags",
            tag: String::new(),
            error: TagNameError::Empty
        })
    );
}

#[test]
fn cache_policy_ttl_is_never_zero() {
    assert!(serde_json::from_value::<CachePolicy>(json!({"enabled": true, "ttl_s": 0})).is_err());
    let on: CachePolicy = serde_json::from_value(json!({"enabled": true, "ttl_s": 30})).unwrap();
    assert_eq!(on.ttl(), Some(nz(30)));
    let defaulted: CachePolicy = serde_json::from_value(json!({"enabled": true})).unwrap();
    assert_eq!(defaulted.ttl(), Some(nz(600)));
    let off: CachePolicy = serde_json::from_value(json!({"ttl_s": 30})).unwrap();
    assert_eq!(off.ttl(), None);
    assert!(serde_json::from_value::<CachePolicy>(json!({"ttl": 30})).is_err());
}

#[test]
fn organization_url_endpoints_refuse_internal_hosts() {
    let at = |host: &str| Endpoint::Url {
        base_url: Url::parse(&format!("http://{host}:8000/v1")).unwrap(),
    };
    for host in [
        "127.0.0.1",
        "127.9.8.7",
        "[::1]",
        "0.0.0.0",
        "[::]",
        "10.1.2.3",
        "172.16.0.1",
        "172.31.255.255",
        "192.168.1.1",
        "[fc00::1]",
        "[fd12:3456::1]",
        "169.254.169.254",
        "169.254.0.1",
        "[fe80::1]",
        "100.64.0.1",
        "100.127.255.254",
        "[::ffff:127.0.0.1]",
        "[::ffff:10.0.0.1]",
        "[::ffff:169.254.169.254]",
        "localhost",
        "LOCALHOST",
        "localhost.",
        "2130706433",
        "0x7f.1",
    ] {
        assert_eq!(
            at(host).validate(false),
            Err(PolicyError::InternalAddress),
            "{host}"
        );
        assert_eq!(at(host).validate(true), Ok(()), "global may use {host}");
    }
    for host in [
        "api.openai.com",
        "8.8.8.8",
        "172.32.0.1",
        "100.128.0.1",
        "[2606:4700::1111]",
        "localhost.example.com",
        "mylocalhost",
    ] {
        assert_eq!(at(host).validate(false), Ok(()), "{host}");
    }
}

#[test]
fn url_errors_never_quote_the_base_url() {
    let err = serde_json::from_value::<Endpoint>(json!({
        "kind": "url",
        "base_url": "https://user:hunter2@exa mple.com"
    }))
    .unwrap_err()
    .to_string();
    assert!(!err.contains("hunter2"), "{err}");
    assert!(err.contains("invalid base_url"), "{err}");
}

#[test]
fn k8s_service_url_spells_scheme_host_port_and_prefix() {
    let mut endpoint = k8s_endpoint();
    endpoint.path_prefix = "/v1".to_owned();
    for (scheme, expected) in [(K8sScheme::Http, "http"), (K8sScheme::Https, "https")] {
        endpoint.scheme = scheme;
        let url = endpoint.service_url().unwrap();
        assert_eq!(
            url.as_str(),
            format!(
                "{expected}://{}:{}/v1",
                endpoint.service_host, endpoint.port
            )
        );
    }
    endpoint.service_host = "bad host".to_owned();
    assert!(endpoint.service_url().is_err());
}

#[test]
fn policy_error_messages_name_the_offending_setting() {
    let empty_tag = format!("tags `x`: {}", TagNameError::Empty);
    let table = [
        (
            PolicyError::RetryBackoff {
                base_ms: 9,
                max_ms: 8,
            },
            "retry base_ms 9 exceeds max_ms 8",
        ),
        (PolicyError::ZeroTimeout, "every timeout must be positive"),
        (
            PolicyError::HedgeParallel(7),
            "fastest_response.max_parallel must be in 2..=5, got 7",
        ),
        (
            PolicyError::HedgeDelay(700_000),
            "fastest_response.hedge_delay_ms must be at most 600000, got 700000",
        ),
        (
            PolicyError::ProbeInterval(10),
            "probe_interval_s must be at least 30, got 10",
        ),
        (
            PolicyError::Tag {
                field: "tags",
                tag: "x".to_owned(),
                error: TagNameError::Empty,
            },
            empty_tag.as_str(),
        ),
        (
            PolicyError::K8sHost,
            "k8s service_host must be a lowercase DNS name",
        ),
        (
            PolicyError::K8sPathPrefix,
            "k8s path_prefix must be empty or an absolute path",
        ),
        (
            PolicyError::K8sNoCidrs,
            "k8s allowed_cidrs must not be empty",
        ),
        (
            PolicyError::K8sPrivate,
            "a k8s service endpoint is only allowed on a global deployment",
        ),
        (
            PolicyError::InternalAddress,
            "an organization deployment must not target an internal address or localhost",
        ),
        (
            PolicyError::HeaderName("X-A".to_owned()),
            "forward_headers entry `X-A` is not a lowercase header name",
        ),
        (
            PolicyError::NeverForwarded("cookie".to_owned()),
            "forward_headers entry `cookie` is never forwarded upstream",
        ),
        (
            PolicyError::Origin("ftp://a".to_owned()),
            "clientside_credentials origin `ftp://a` is neither an http(s) origin nor a `.suffix`",
        ),
        (
            PolicyError::NoOrigins,
            "clientside_credentials mode api_key_and_base needs allowed_origins",
        ),
        (
            PolicyError::ExtraEndpoint,
            "`provisioned` is not an endpoint",
        ),
        (
            PolicyError::EmptyParam,
            "params_remove entries must not be empty",
        ),
        (
            PolicyError::UpstreamModel,
            "upstream_model must contain `{capture}` exactly once in a wildcard group and never in an exact one",
        ),
        (
            PolicyError::CallSecondsWithoutWebrtc,
            "max_call_seconds needs webrtc_allowed",
        ),
        (
            PolicyError::AgentMaxCost,
            "agent_max_cost must be greater than zero",
        ),
        (
            PolicyError::EndpointUrl,
            "endpoint base_url must be http(s) with a host and without userinfo, query or fragment",
        ),
    ];
    for (error, message) in table {
        assert_eq!(error.to_string(), message);
    }
}

#[test]
fn routing_policy_reports_the_first_broken_rule() {
    let broken = |hedge: Hedge| {
        let mut p = RoutingPolicy::default();
        p.retry.base_ms = 9;
        p.retry.max_ms = 8;
        p.timeouts.timeouts.idle = Duration::ZERO;
        p.fastest_response = Some(hedge);
        p.probe_interval_s = NonZeroU32::new(1);
        p
    };
    let hedge = Hedge {
        max_parallel: 9,
        hedge_delay_ms: u64::MAX,
    };
    let mut p = broken(hedge);
    assert!(matches!(
        p.validate(),
        Err(PolicyError::RetryBackoff { .. })
    ));
    p.retry.base_ms = 1;
    assert_eq!(p.validate(), Err(PolicyError::ZeroTimeout));
    p.timeouts.timeouts.idle = Duration::from_secs(1);
    assert_eq!(p.validate(), Err(PolicyError::HedgeParallel(9)));
    p.fastest_response = Some(Hedge {
        max_parallel: 3,
        ..hedge
    });
    assert_eq!(p.validate(), Err(PolicyError::HedgeDelay(u64::MAX)));
    p.fastest_response = Some(Hedge {
        max_parallel: 3,
        hedge_delay_ms: 600_001,
    });
    assert_eq!(p.validate(), Err(PolicyError::HedgeDelay(600_001)));
    p.fastest_response = None;
    assert_eq!(p.validate(), Err(PolicyError::ProbeInterval(1)));
}

#[test]
fn deployment_params_report_the_first_broken_rule() {
    let mut params = DeploymentParams {
        params_remove: BTreeSet::from([String::new()]),
        extra_endpoints: BTreeSet::from([EndpointFamily::Provisioned]),
        forward_headers: BTreeSet::from(["Bad".to_owned()]),
        clientside_credentials: Some(ClientCredentials {
            mode: ClientCredentialsMode::ApiKeyAndBase,
            allowed_origins: vec![],
        }),
        ..DeploymentParams::default()
    };
    assert_eq!(params.validate(), Err(PolicyError::EmptyParam));
    params.params_remove.clear();
    assert_eq!(params.validate(), Err(PolicyError::ExtraEndpoint));
    params.extra_endpoints.clear();
    assert_eq!(
        params.validate(),
        Err(PolicyError::HeaderName("Bad".to_owned()))
    );
    params.forward_headers.clear();
    assert_eq!(params.validate(), Err(PolicyError::NoOrigins));
}

#[test]
fn api_key_mode_still_checks_the_origins_it_is_given() {
    let params = DeploymentParams {
        clientside_credentials: Some(ClientCredentials {
            mode: ClientCredentialsMode::ApiKey,
            allowed_origins: vec!["api.example.com".to_owned()],
        }),
        ..DeploymentParams::default()
    };
    assert_eq!(
        params.validate(),
        Err(PolicyError::Origin("api.example.com".to_owned()))
    );
}

#[test]
fn endpoint_shape_is_checked_before_the_internal_address_rule() {
    let internal_with_userinfo = Endpoint::Url {
        base_url: Url::parse("http://user@127.0.0.1:8000").unwrap(),
    };
    for global in [true, false] {
        assert_eq!(
            internal_with_userinfo.validate(global),
            Err(PolicyError::EndpointUrl)
        );
    }
}

#[test]
fn k8s_endpoint_reports_host_then_prefix_then_cidrs() {
    let mut ep = k8s_endpoint();
    ep.service_host = "A".to_owned();
    ep.path_prefix = "v1".to_owned();
    ep.allowed_cidrs.clear();
    assert_eq!(
        Endpoint::K8sService(ep.clone()).validate(true),
        Err(PolicyError::K8sHost)
    );
    ep.service_host = "a.svc".to_owned();
    assert_eq!(
        Endpoint::K8sService(ep.clone()).validate(true),
        Err(PolicyError::K8sPathPrefix)
    );
    ep.path_prefix = String::new();
    assert_eq!(
        Endpoint::K8sService(ep).validate(true),
        Err(PolicyError::K8sNoCidrs)
    );
}

#[test]
fn lar1_strategy_arguments_must_keep_the_confidence_thresholds_ordered() {
    let lar1 = |args: serde_json::Value| {
        let mut p = RoutingPolicy {
            strategy: Strategy::Lar1,
            ..RoutingPolicy::default()
        };
        p.strategy_args = args.as_object().cloned().unwrap_or_default();
        p.validate()
    };
    assert_eq!(lar1(json!({})), Ok(()), "the defaults are ordered");
    assert_eq!(
        lar1(json!({
            "confidence_threshold_low": 0.1,
            "confidence_threshold_medium": 0.5,
            "confidence_threshold_high": 0.9
        })),
        Ok(())
    );
    for bad in [
        json!({"confidence_threshold_low": 0.0}),
        json!({"confidence_threshold_low": 0.95}),
        json!({"confidence_threshold_low": 0.5, "confidence_threshold_medium": 0.5}),
        json!({"confidence_threshold_high": 1.0}),
        json!({"confidence_threshold_low": -0.1}),
    ] {
        assert_eq!(lar1(bad.clone()), Err(PolicyError::Lar1Thresholds), "{bad}");
    }
    let other_strategy = RoutingPolicy {
        strategy_args: json!({"confidence_threshold_low": 0.95})
            .as_object()
            .cloned()
            .unwrap_or_default(),
        ..RoutingPolicy::default()
    };
    assert_eq!(
        other_strategy.validate(),
        Ok(()),
        "thresholds are only checked for the lar1 strategy"
    );
}

#[test]
fn a_deployment_routing_budget_must_be_positive() {
    let budget = |max: i64| DeploymentParams {
        budget: Some(RoutingBudget {
            max_budget: rust_decimal::Decimal::new(max, 0),
            period: BudgetPeriod::from_str("1d").unwrap(),
        }),
        ..DeploymentParams::default()
    };
    assert_eq!(budget(1).validate(), Ok(()));
    for bad in [0, -3] {
        assert_eq!(
            budget(bad).validate(),
            Err(PolicyError::RoutingBudget),
            "{bad}"
        );
    }
}

#[test]
fn a_tag_regex_that_does_not_compile_is_refused_with_its_pattern() {
    let patterns = |list: &[&str]| DeploymentParams {
        tag_routing: DeploymentTagRouting {
            tag_regex: list.iter().map(|p| (*p).to_owned()).collect(),
            ..DeploymentTagRouting::default()
        },
        ..DeploymentParams::default()
    };
    assert_eq!(patterns(&["^claude-code", "curl/.*"]).validate(), Ok(()));
    assert_eq!(
        patterns(&["^ok", "(unclosed", "[also-bad"]).validate(),
        Err(PolicyError::TagRegex("(unclosed".to_owned())),
        "the first pattern that does not compile is named"
    );
}

#[test]
fn deployment_params_check_budget_then_tag_regex_then_credentials() {
    let mut params = DeploymentParams {
        budget: Some(RoutingBudget {
            max_budget: rust_decimal::Decimal::ZERO,
            period: BudgetPeriod::from_str("1d").unwrap(),
        }),
        tag_routing: DeploymentTagRouting {
            tag_regex: vec!["(".to_owned()],
            ..DeploymentTagRouting::default()
        },
        clientside_credentials: Some(ClientCredentials {
            mode: ClientCredentialsMode::ApiKeyAndBase,
            allowed_origins: vec![],
        }),
        ..DeploymentParams::default()
    };
    assert_eq!(params.validate(), Err(PolicyError::RoutingBudget));
    params.budget = None;
    assert_eq!(
        params.validate(),
        Err(PolicyError::TagRegex("(".to_owned()))
    );
    params.tag_routing.tag_regex.clear();
    assert_eq!(params.validate(), Err(PolicyError::NoOrigins));
}

#[test]
fn the_remaining_policy_errors_name_the_offending_setting() {
    let table = [
        (
            PolicyError::ExtraEndpointUnpriced(EndpointFamily::Rerank),
            format!("extra endpoint {:?} has no price", EndpointFamily::Rerank),
        ),
        (
            PolicyError::RoutingBudget,
            "budget.max_budget must be greater than zero".to_owned(),
        ),
        (
            PolicyError::TagRegex("(".to_owned()),
            "tag_regex `(` is not a valid pattern".to_owned(),
        ),
        (
            PolicyError::Lar1Thresholds,
            "lar1 thresholds must satisfy 0 < low < medium < high < 1".to_owned(),
        ),
    ];
    for (error, message) in table {
        assert_eq!(error.to_string(), message);
    }
}

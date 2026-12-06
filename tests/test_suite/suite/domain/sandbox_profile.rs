use std::collections::{BTreeMap, BTreeSet};

use litellm_domain::cost::apply::apply;
use litellm_domain::cost::backfill::parse_model_prices;
use litellm_domain::cost::lower::{lower_entry, lower_override_entry};
use litellm_domain::cost::meter::{Feature, Meter};
use litellm_domain::ids::SandboxProfileId;
use litellm_domain::money::Quantity;
use litellm_domain::sandbox::harness::{
    Harness, Permission, PrecheckError, SessionRequest, precheck,
};
use litellm_domain::sandbox::profile::{
    Backend, DeriveError, DeriveRequest, EgressInvalid, EgressPolicy, ImageDigest, ProfileInvalid,
    SandboxPrice, SandboxProfile, ToolConfigInvalid, check_derived, derive, price_entry_name,
    validate_tool_config,
};
use litellm_domain::sandbox::session::{HarnessSessionState, SessionEvent, transition};
use litellm_domain::usage::{ServiceUnit, Usage};
use rust_decimal::Decimal;
use serde_json::{Map, json};
use ulid::Ulid;

use super::cost_apply::{AT_PEAK, ctx, dec};

fn digest() -> ImageDigest {
    ImageDigest::parse(&format!("sha256:{}", "ab".repeat(32))).unwrap()
}

fn allowlist(targets: serde_json::Value) -> EgressPolicy {
    EgressPolicy::from_json(&json!({"mode": "allowlist", "targets": targets})).unwrap()
}

fn parent() -> SandboxProfile {
    SandboxProfile {
        backend: Backend::Kubernetes,
        image: Some(digest()),
        cpu: Some(dec("4")),
        memory_mib: Some(8192),
        disk_mib: Some(20_480),
        pids: Some(512),
        max_session_seconds: 7200,
        max_turn_seconds: 600,
        egress: allowlist(json!([
            {"host": "api.example.com", "port": 443},
            {"cidr": "8.8.0.0/16"},
        ])),
        allowed_harnesses: BTreeSet::from([Harness::ClaudeCode, Harness::Codex, Harness::Pi]),
        price: SandboxPrice {
            per_second: dec("0.001"),
            per_session: dec("0.5"),
        },
    }
}

/// A derive request that keeps every setting of `parent()` and restates its price.
fn keep() -> DeriveRequest {
    DeriveRequest {
        image: None,
        cpu: None,
        memory_mib: None,
        disk_mib: None,
        pids: None,
        max_session_seconds: None,
        max_turn_seconds: None,
        egress: None,
        allowed_harnesses: None,
        price: parent().price,
    }
}

#[test]
fn derive_keeps_everything_when_nothing_is_asked() {
    let child = derive(&parent(), &keep()).unwrap();
    assert_eq!(child, parent());
}

#[test]
fn derive_can_only_tighten_every_resource_and_the_egress_set() {
    let tighter = DeriveRequest {
        cpu: Some(dec("2")),
        memory_mib: Some(4096),
        disk_mib: Some(10_240),
        pids: Some(128),
        max_session_seconds: Some(3600),
        max_turn_seconds: Some(300),
        egress: Some(allowlist(json!([
            {"host": "API.example.com.", "port": 443},
            {"cidr": "8.8.8.0/24"},
            {"host": "8.8.4.4", "port": 53},
        ]))),
        allowed_harnesses: Some(BTreeSet::from([Harness::Pi])),
        ..keep()
    };
    let child = derive(&parent(), &tighter).unwrap();
    assert_eq!(child.cpu, Some(dec("2")));
    assert_eq!(child.allowed_harnesses, BTreeSet::from([Harness::Pi]));

    let looser: [(DeriveRequest, DeriveError); 9] = [
        (
            DeriveRequest {
                cpu: Some(dec("4.5")),
                ..keep()
            },
            DeriveError::Exceeds("cpu"),
        ),
        (
            DeriveRequest {
                memory_mib: Some(8193),
                ..keep()
            },
            DeriveError::Exceeds("memory_mib"),
        ),
        (
            DeriveRequest {
                disk_mib: Some(20_481),
                ..keep()
            },
            DeriveError::Exceeds("disk_mib"),
        ),
        (
            DeriveRequest {
                pids: Some(513),
                ..keep()
            },
            DeriveError::Exceeds("pids"),
        ),
        (
            DeriveRequest {
                max_session_seconds: Some(7201),
                ..keep()
            },
            DeriveError::Exceeds("max_session_seconds"),
        ),
        (
            DeriveRequest {
                max_turn_seconds: Some(601),
                ..keep()
            },
            DeriveError::Exceeds("max_turn_seconds"),
        ),
        (
            DeriveRequest {
                allowed_harnesses: Some(BTreeSet::from([Harness::Pi, Harness::Opencode])),
                ..keep()
            },
            DeriveError::HarnessNotSubset,
        ),
        (
            DeriveRequest {
                egress: Some(allowlist(
                    json!([{"host": "other.example.com", "port": 443}]),
                )),
                ..keep()
            },
            DeriveError::EgressNotSubset,
        ),
        (
            DeriveRequest {
                egress: Some(allowlist(
                    json!([{"host": "api.example.com", "port": 8443}]),
                )),
                ..keep()
            },
            DeriveError::EgressNotSubset,
        ),
    ];
    for (request, expected) in looser {
        assert_eq!(derive(&parent(), &request), Err(expected));
    }
}

#[test]
fn derive_cannot_loosen_by_dropping_a_limit_or_widening_the_network() {
    let mut unbounded_parent = parent();
    unbounded_parent.egress = EgressPolicy::DenyAllExceptGateway;
    let widened = DeriveRequest {
        egress: Some(allowlist(json!([{"host": "api.example.com", "port": 443}]))),
        ..keep()
    };
    assert_eq!(
        derive(&unbounded_parent, &widened),
        Err(DeriveError::EgressNotSubset)
    );
    let child = SandboxProfile {
        cpu: None,
        ..parent()
    };
    assert_eq!(
        check_derived(&parent(), &child),
        Err(DeriveError::Exceeds("cpu"))
    );
    let open_parent = SandboxProfile {
        cpu: None,
        ..parent()
    };
    let capped = DeriveRequest {
        cpu: Some(dec("1")),
        ..keep()
    };
    assert!(derive(&open_parent, &capped).is_ok());
}

#[test]
fn a_host_only_parent_cannot_be_narrowed_to_a_cidr() {
    let mut host_only = parent();
    host_only.egress = allowlist(json!([{"host": "8.8.8.8", "port": 53}]));
    let request = DeriveRequest {
        egress: Some(allowlist(json!([{"cidr": "8.8.8.0/24"}]))),
        ..keep()
    };
    assert_eq!(
        derive(&host_only, &request),
        Err(DeriveError::EgressNotSubset)
    );
}

#[test]
fn derive_cannot_change_image_or_lower_price() {
    let other = ImageDigest::parse(&format!("sha256:{}", "cd".repeat(32))).unwrap();
    let swapped = DeriveRequest {
        image: Some(other),
        ..keep()
    };
    assert_eq!(derive(&parent(), &swapped), Err(DeriveError::ImageChanged));
    let same = DeriveRequest {
        image: Some(digest()),
        ..keep()
    };
    assert!(derive(&parent(), &same).is_ok());

    for price in [
        SandboxPrice {
            per_second: dec("0.0009"),
            per_session: dec("0.5"),
        },
        SandboxPrice {
            per_second: dec("0.001"),
            per_session: Decimal::ZERO,
        },
    ] {
        let cheaper = DeriveRequest { price, ..keep() };
        assert_eq!(derive(&parent(), &cheaper), Err(DeriveError::PriceLowered));
    }
    let dearer = DeriveRequest {
        price: SandboxPrice {
            per_second: dec("0.002"),
            per_session: dec("0.5"),
        },
        ..keep()
    };
    assert!(derive(&parent(), &dearer).is_ok());

    let mut other_backend = parent();
    other_backend.backend = Backend::Docker;
    assert_eq!(
        check_derived(&parent(), &other_backend),
        Err(DeriveError::BackendChanged)
    );
}

#[test]
fn image_without_digest_is_rejected() {
    for bad in [
        "ubuntu:latest",
        "registry.example.test/runner@sha256:abc",
        &format!("sha256:{}", "AB".repeat(32)),
        &format!("sha256:{}", "ab".repeat(31)),
        "",
    ] {
        assert_eq!(
            ImageDigest::parse(bad),
            Err(ProfileInvalid::BadDigest),
            "{bad}"
        );
    }
    let mut profile = parent();
    profile.image = None;
    assert_eq!(profile.validate(), Err(ProfileInvalid::MissingImage));
    profile.backend = Backend::E2b;
    assert_eq!(profile.validate(), Ok(()));
}

#[test]
fn egress_allowlist_with_metadata_or_cluster_range_is_rejected_even_for_platform_admin() {
    let refused_hosts = [
        "169.254.169.254",
        "100.100.100.200",
        "10.0.0.5",
        "192.168.1.1",
        "127.0.0.1",
        "localhost",
        "metadata.google.internal",
        "[fd00:ec2::254]",
    ];
    for host in refused_hosts {
        let policy = allowlist(json!([{"host": host, "port": 80}]));
        assert_eq!(
            policy.validate(),
            Err(EgressInvalid::TargetNotAllowed),
            "{host}"
        );
    }
    for cidr in ["10.0.0.0/8", "172.16.0.0/12", "169.254.0.0/16", "8.0.0.0/6"] {
        let policy = allowlist(json!([{ "cidr": cidr }]));
        assert!(policy.validate().is_err(), "{cidr}");
    }
    assert_eq!(
        allowlist(json!([{"cidr": "172.0.0.0/8"}])).validate(),
        Err(EgressInvalid::CidrInternal)
    );
    assert_eq!(
        allowlist(json!([{"cidr": "0.0.0.0/0"}])).validate(),
        Err(EgressInvalid::CidrShape)
    );
    assert_eq!(
        EgressPolicy::Allowlist(Vec::new()).validate(),
        Err(EgressInvalid::RuleCount)
    );
    assert_eq!(
        allowlist(json!([{"host": "api.example.com", "port": 443}, {"cidr": "8.8.8.0/24"}]))
            .validate(),
        Ok(())
    );
    let mut profile = parent();
    profile.egress = allowlist(json!([{"host": "10.1.2.3", "port": 22}]));
    assert_eq!(
        profile.validate(),
        Err(ProfileInvalid::Egress(EgressInvalid::TargetNotAllowed))
    );
}

#[test]
fn egress_policy_round_trips_and_refuses_unknown_shapes() {
    let policy = parent().egress;
    assert_eq!(EgressPolicy::from_json(&policy.to_json()), Ok(policy));
    for bad in [
        json!("allowlist"),
        json!({"mode": "allow_all"}),
        json!({"mode": "deny_all_except_gateway", "targets": []}),
        json!({"mode": "allowlist"}),
        json!({"mode": "allowlist", "targets": [{"host": "a.example.com"}]}),
        json!({"mode": "allowlist", "targets": [{"host": "a.example.com", "port": 70000}]}),
        json!({"mode": "allowlist", "targets": [{"cidr": "8.8.8.0/24", "port": 1}]}),
        json!({"mode": "allowlist", "targets": [{"cidr": "2001:db8::/32"}]}),
    ] {
        assert!(EgressPolicy::from_json(&bad).is_err(), "{bad}");
    }
}

#[test]
fn a_profile_session_longer_than_the_session_ttl_is_refused_and_one_at_the_ttl_is_not() {
    let profile = parent();
    let at = std::time::Duration::from_secs(u64::from(profile.max_session_seconds));
    assert_eq!(profile.within_session_ttl(at), Ok(()));
    let shorter = at - std::time::Duration::from_secs(1);
    assert_eq!(
        profile.within_session_ttl(shorter),
        Err(ProfileInvalid::SessionLongerThanTtl {
            ttl_secs: shorter.as_secs()
        })
    );
}

#[test]
fn profile_limits_and_prices_are_validated() {
    let mut profile = parent();
    profile.max_turn_seconds = profile.max_session_seconds + 1;
    assert_eq!(
        profile.validate(),
        Err(ProfileInvalid::TurnLongerThanSession)
    );
    profile = parent();
    profile.pids = Some(0);
    assert_eq!(profile.validate(), Err(ProfileInvalid::ZeroLimit("pids")));
    profile = parent();
    profile.price.per_session = dec("-1");
    assert_eq!(profile.validate(), Err(ProfileInvalid::NegativePrice));
    assert!(parent().permits_harness(Harness::Codex));
    assert!(!parent().permits_harness(Harness::Deepagents));
    let mut none = parent();
    none.allowed_harnesses.clear();
    assert!(
        Harness::ALL
            .iter()
            .all(|harness| !none.permits_harness(*harness))
    );
}

type Mutate = fn(&mut SessionRequest);

fn request(harness: Harness, permissions: Permission) -> SessionRequest {
    SessionRequest {
        harness,
        permissions,
        max_turns: None,
        timeout_seconds: None,
        structured_output: false,
        custom_tools: false,
        skills: false,
        disable_tools: false,
        resume: false,
    }
}

#[test]
fn harness_precheck_matrix_matches_the_reference_runtime() {
    use Harness::{ClaudeCode, Codex, Deepagents, Opencode, Pi, ToolLoop};
    use Permission::{Ask, Edit, Full, ReadOnly};
    let permissions = [
        (ClaudeCode, [true, false, true, true]),
        (Opencode, [true, false, true, true]),
        (Pi, [true, false, true, true]),
        (Codex, [true, false, false, true]),
        (Deepagents, [true, true, true, true]),
        (ToolLoop, [false, true, false, true]),
    ];
    for (harness, expected) in permissions {
        for (permission, allowed) in [ReadOnly, Ask, Edit, Full].into_iter().zip(expected) {
            let outcome = precheck(&request(harness, permission), &harness.capabilities());
            assert_eq!(outcome.is_ok(), allowed, "{harness} {permission}");
        }
    }

    let mut resume = request(ToolLoop, Full);
    resume.resume = true;
    assert_eq!(
        precheck(&resume, &ToolLoop.capabilities()),
        Err(PrecheckError::ResumeUnsupported(ToolLoop))
    );
    resume.harness = Codex;
    assert_eq!(precheck(&resume, &Codex.capabilities()), Ok(()));

    let cases: [(Harness, Mutate, PrecheckError); 4] = [
        (
            ToolLoop,
            |r| r.skills = true,
            PrecheckError::SkillsUnsupported(ToolLoop),
        ),
        (
            ClaudeCode,
            |r| r.custom_tools = true,
            PrecheckError::CustomToolsUnsupported(ClaudeCode),
        ),
        (
            Codex,
            |r| r.disable_tools = true,
            PrecheckError::ToolFilteringUnsupported(Codex),
        ),
        (
            Pi,
            |r| r.max_turns = Some(0),
            PrecheckError::MaxTurnsBelowOne,
        ),
    ];
    for (harness, mutate, expected) in cases {
        let mut asked = request(harness, Full);
        mutate(&mut asked);
        assert_eq!(precheck(&asked, &harness.capabilities()), Err(expected));
    }
    let mut zero = request(Pi, Full);
    zero.timeout_seconds = Some(0);
    assert_eq!(
        precheck(&zero, &Pi.capabilities()),
        Err(PrecheckError::TimeoutNotPositive)
    );
    let mut fine = request(Deepagents, Ask);
    fine.max_turns = Some(1);
    fine.timeout_seconds = Some(1);
    fine.structured_output = true;
    fine.custom_tools = true;
    fine.skills = true;
    fine.disable_tools = true;
    fine.resume = true;
    assert_eq!(precheck(&fine, &Deepagents.capabilities()), Ok(()));
}

#[test]
fn harness_and_permission_names_round_trip() {
    for harness in Harness::ALL {
        assert_eq!(harness.as_str().parse::<Harness>(), Ok(*harness));
    }
    for permission in [
        Permission::ReadOnly,
        Permission::Ask,
        Permission::Edit,
        Permission::Full,
    ] {
        assert_eq!(permission.as_str().parse::<Permission>(), Ok(permission));
    }
    assert!("Claude_Code".parse::<Harness>().is_err());
    assert!("readonly".parse::<Permission>().is_err());
}

#[test]
fn session_state_has_no_resurrection_from_terminated_or_lost() {
    use HarnessSessionState as S;
    use SessionEvent as E;
    let events = [
        E::Created,
        E::CreateFailed,
        E::TurnStarted,
        E::TurnEnded,
        E::Interrupted,
        E::Closed,
        E::HeartbeatTimeout,
        E::DeadlineReached,
    ];
    for state in HarnessSessionState::ALL
        .iter()
        .filter(|state| state.is_final())
    {
        for event in events {
            assert!(transition(*state, event).is_err(), "{state:?} {event:?}");
        }
    }
    assert_eq!(transition(S::Creating, E::Created), Ok(S::Ready));
    assert_eq!(transition(S::Creating, E::CreateFailed), Ok(S::Terminated));
    assert_eq!(transition(S::Ready, E::TurnStarted), Ok(S::Running));
    assert_eq!(transition(S::Running, E::TurnEnded), Ok(S::Idle));
    assert_eq!(transition(S::Running, E::Interrupted), Ok(S::Idle));
    assert_eq!(transition(S::Idle, E::TurnStarted), Ok(S::Running));
    assert_eq!(transition(S::Idle, E::Closed), Ok(S::Terminated));
    assert_eq!(transition(S::Running, E::HeartbeatTimeout), Ok(S::Lost));
    assert_eq!(transition(S::Idle, E::DeadlineReached), Ok(S::Expired));
    assert!(transition(S::Creating, E::TurnStarted).is_err());
    assert!(transition(S::Ready, E::TurnEnded).is_err());
    assert!(transition(S::Running, E::TurnStarted).is_err());
    assert!(transition(S::Creating, E::DeadlineReached).is_err());
    for state in HarnessSessionState::ALL {
        assert_eq!(state.name().parse::<HarnessSessionState>(), Ok(*state));
    }
}

const SECOND_FIELD: &str = "sandbox_cost_per_second";
const SESSION_FIELD: &str = "sandbox_cost_per_session";

fn session_usage(seconds: u64) -> Usage {
    Usage {
        service: BTreeMap::from([
            (ServiceUnit::SandboxSeconds, Quantity::from_u64(seconds)),
            (ServiceUnit::SandboxSessions, Quantity::from_u64(1)),
        ]),
        ..Usage::default()
    }
}

fn override_content(profile: SandboxProfileId, price: &SandboxPrice) -> serde_json::Value {
    let entry = price.override_entry().unwrap();
    json!({"model_price_overrides": {price_entry_name(profile): entry}})
}

#[test]
fn an_override_prices_sandbox_seconds_and_sessions() {
    let id = SandboxProfileId::new(Ulid::new());
    let price = SandboxPrice {
        per_second: dec("0.002"),
        per_session: dec("0.25"),
    };
    let parsed = parse_model_prices(&override_content(id, &price)).unwrap();
    assert!(parsed.rejected.is_empty(), "{:?}", parsed.rejected);
    let lowered = parsed
        .prices
        .lookup("sandbox_profile", &id.to_string())
        .unwrap();
    let breakdown = apply(
        &lowered.prices,
        &lowered.adjustments,
        &session_usage(100),
        &ctx(AT_PEAK),
    )
    .unwrap();
    assert!(breakdown.is_complete(), "{:?}", breakdown.price_missing);
    assert_eq!(breakdown.total.amount(), dec("0.45"));
}

#[test]
fn an_explicit_zero_price_prices_to_zero_and_is_metered() {
    let id = SandboxProfileId::new(Ulid::new());
    let free = SandboxPrice {
        per_second: Decimal::ZERO,
        per_session: Decimal::ZERO,
    };
    let parsed = parse_model_prices(&override_content(id, &free)).unwrap();
    let lowered = parsed
        .prices
        .lookup("sandbox_profile", &id.to_string())
        .unwrap();
    let breakdown = apply(
        &lowered.prices,
        &lowered.adjustments,
        &session_usage(90),
        &ctx(AT_PEAK),
    )
    .unwrap();
    assert!(breakdown.is_complete(), "{:?}", breakdown.price_missing);
    assert_eq!(breakdown.total.amount(), Decimal::ZERO);
    let metered: BTreeMap<Meter, Decimal> = breakdown
        .lines
        .iter()
        .map(|line| (line.meter.clone(), line.quantity.value()))
        .collect();
    assert_eq!(
        metered.get(&Meter::Feature(Feature::SandboxSecond)),
        Some(&dec("90"))
    );
    assert_eq!(
        metered.get(&Meter::Feature(Feature::SandboxSession)),
        Some(&dec("1"))
    );
}

#[test]
fn only_an_override_can_name_a_sandbox_price() {
    let mut row = Map::new();
    row.insert(SECOND_FIELD.to_owned(), json!(0.002));
    row.insert(SESSION_FIELD.to_owned(), json!(0.25));
    let from_catalog = lower_entry(&row).unwrap();
    assert!(
        from_catalog
            .report
            .unrecognized_pricing
            .contains(SECOND_FIELD)
    );
    assert!(
        from_catalog
            .report
            .unrecognized_pricing
            .contains(SESSION_FIELD)
    );
    let breakdown = apply(
        &from_catalog.prices,
        &from_catalog.adjustments,
        &session_usage(10),
        &ctx(AT_PEAK),
    )
    .unwrap();
    assert!(!breakdown.is_complete());
    assert!(breakdown.lines.is_empty());
    let from_override = lower_override_entry(&row).unwrap();
    assert!(from_override.report.unrecognized_pricing.is_empty());
}

#[test]
fn a_price_survives_its_override_entry() {
    let price = SandboxPrice {
        per_second: dec("0.0000125"),
        per_session: Decimal::ZERO,
    };
    let mut entry = price.override_entry().unwrap();
    assert_eq!(SandboxPrice::from_override_entry(&entry), Some(price));
    entry.remove(SESSION_FIELD);
    assert_eq!(
        SandboxPrice::from_override_entry(&entry),
        None,
        "an entry that does not state both prices prices nothing"
    );
}

#[test]
fn tool_config_is_an_allowlist_that_never_carries_credentials() {
    let ok =
        json!({"template": "code-interpreter-v1", "region": "us-east-1", "timeout_seconds": 900});
    assert_eq!(validate_tool_config(ok.as_object().unwrap()), Ok(()));
    for key in ["api_key", "token", "secret", "E2B_API_KEY", "headers"] {
        let config = json!({ key: "sk-live-0123456789" });
        assert_eq!(
            validate_tool_config(config.as_object().unwrap()),
            Err(ToolConfigInvalid::UnknownKey(key.to_owned()))
        );
    }
    for bad in [
        json!({"template": ""}),
        json!({"template": "has space"}),
        json!({"template": 7}),
        json!({"timeout_seconds": 0}),
        json!({"timeout_seconds": 86401}),
        json!({"timeout_seconds": "30"}),
    ] {
        assert!(
            validate_tool_config(bad.as_object().unwrap()).is_err(),
            "{bad}"
        );
    }
}

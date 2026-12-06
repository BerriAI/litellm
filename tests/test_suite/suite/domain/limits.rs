use jiff::Timestamp;
use litellm_domain::ids::{McpServerId, McpToolId, ModelGroupId};
use litellm_domain::limits::*;
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use ulid::Ulid;

const MAX_DEC: &str = "79228162514264337593543950335";

fn m(s: &str) -> Money {
    Money::new(rust_decimal::Decimal::from_str_exact(s).unwrap())
}
fn ts(s: &str) -> Timestamp {
    s.parse().unwrap()
}
fn bal(
    hard: Option<&str>,
    soft: Option<&str>,
    settled: &str,
    reserved: &str,
    adj: &str,
) -> AccountBalance {
    AccountBalance {
        hard_limit: hard.map(m),
        soft_limit: soft.map(m),
        settled: m(settled),
        reserved: m(reserved),
        adjustments: m(adj),
    }
}
fn budget(h: Option<&str>, s: Option<&str>) -> Budget {
    Budget {
        hard_limit: h.map(m),
        soft_limit: s.map(m),
        period: BudgetPeriod::Month,
    }
}
fn mg(n: u128) -> ResourceRef {
    ResourceRef::ModelGroup(ModelGroupId::new(Ulid::from_parts(1_793_491_200_000, n)))
}

/// Deserializes a policy, validating it; `Err` carries the validation message.
fn load(value: serde_json::Value) -> Result<LimitPolicy, String> {
    serde_json::from_value::<LimitPolicy>(value).map_err(|e| e.to_string())
}

fn budget_json(h: Option<&str>, s: Option<&str>) -> serde_json::Value {
    serde_json::json!({"hard_limit": h, "soft_limit": s, "period": "month"})
}

#[test]
fn validate_rules_from_section_6_1() {
    let ok =
        |h: Option<&str>, s: Option<&str>| load(serde_json::json!({ "budget": budget_json(h, s) }));
    let err = |text: &str| Err(text.to_owned());
    assert_eq!(ok(None, None).unwrap().budget, Some(budget(None, None)));
    assert_eq!(
        ok(Some("0"), None).unwrap().budget,
        Some(budget(Some("0"), None))
    );
    assert_eq!(
        ok(Some("-1"), None).map(|_| ()),
        err("hard_limit must not be negative")
    );
    assert_eq!(
        ok(None, Some("-1")).map(|_| ()),
        err("soft_limit must not be negative")
    );
    assert_eq!(
        ok(Some("10"), Some("20")).map(|_| ()),
        err("soft_limit must not exceed hard_limit")
    );
    assert_eq!(
        ok(Some("10"), Some("10")).unwrap().budget,
        Some(budget(Some("10"), Some("10")))
    );
    assert_eq!(load(serde_json::json!({})), Ok(LimitPolicy::default()));
}

#[test]
fn validate_covers_resource_budgets() {
    let with = |b: serde_json::Value| load(serde_json::json!({ "resource_budgets": [[mg(1), b]] }));
    assert_eq!(
        with(budget_json(Some("5"), None)).unwrap().resource_budgets[&mg(1)],
        budget(Some("5"), None)
    );
    assert_eq!(
        with(budget_json(Some("5"), Some("6"))).map(|_| ()),
        Err("soft_limit must not exceed hard_limit".to_owned())
    );
    assert_eq!(
        with(budget_json(Some("-5"), None)).map(|_| ()),
        Err("hard_limit must not be negative".to_owned())
    );
}

#[test]
fn error_display_names_field() {
    assert_eq!(
        LimitPolicyError::NegativeLimit {
            field: "hard_limit"
        }
        .to_string(),
        "hard_limit must not be negative"
    );
    assert_eq!(
        LimitPolicyError::SoftAboveHard.to_string(),
        "soft_limit must not exceed hard_limit"
    );
}

#[test]
fn policy_json_round_trip_with_resource_budget_pairs() {
    let mut p = LimitPolicy {
        budget: Some(budget(Some("100"), Some("50"))),
        rate: Some(RateLimits {
            rpm: Some(60),
            tpm: Some(1000),
            tpm_basis: TpmBasis::Output,
            max_concurrency: Some(4),
            tpd: None,
            ..Default::default()
        }),
        ..Default::default()
    };
    p.resource_budgets.insert(mg(1), budget(Some("0"), None));
    p.resource_budgets.insert(
        ResourceRef::McpServer(McpServerId::new(Ulid::from_parts(1_793_491_200_000, 9))),
        budget(Some("3"), None),
    );
    let json = serde_json::to_string(&p).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["resource_budgets"].as_array().unwrap().len(), 2);
    assert_eq!(serde_json::from_str::<LimitPolicy>(&json).unwrap(), p);
}

#[test]
fn policy_defaults_and_duplicate_rejection() {
    let p: LimitPolicy = serde_json::from_str("{}").unwrap();
    assert_eq!(p, LimitPolicy::default());
    assert_eq!(TpmBasis::default(), TpmBasis::Total);
    let r: RateLimits = serde_json::from_str(r#"{"rpm":1}"#).unwrap();
    assert_eq!(r.tpm_basis, TpmBasis::Total);
    let b = serde_json::to_value(budget(Some("1"), None)).unwrap();
    let r = serde_json::to_value(mg(1)).unwrap();
    let dup = serde_json::json!({ "resource_budgets": [[r.clone(), b.clone()], [r, b]] });
    assert!(serde_json::from_value::<LimitPolicy>(dup).is_err());
    // resource_budgets must be a list of [resource, budget] pairs
    let malformed = serde_json::json!({ "resource_budgets": {"not": "a list"} });
    assert!(serde_json::from_value::<LimitPolicy>(malformed).is_err());
    // the same inputs through the streaming deserializer, a separate monomorphization of the pairs codec
    let dup_text = serde_json::json!({ "resource_budgets": [[mg(1), budget(Some("1"), None)], [mg(1), budget(Some("1"), None)]] }).to_string();
    assert!(serde_json::from_str::<LimitPolicy>(&dup_text).is_err());
    assert!(
        serde_json::from_str::<LimitPolicy>(r#"{"resource_budgets":{"not":"a list"}}"#).is_err()
    );
}

fn policy_err(value: serde_json::Value) -> String {
    serde_json::from_value::<LimitPolicy>(value.clone())
        .expect_err("must be rejected")
        .to_string()
        + " | "
        + &serde_json::from_str::<LimitPolicy>(&value.to_string())
            .expect_err("must be rejected")
            .to_string()
}

#[test]
fn misspelled_policy_fields_are_rejected() {
    let typo_budget = serde_json::json!({
        "budget": {"hard_limt": "10", "soft_limit": null, "period": "month"}
    });
    assert!(policy_err(typo_budget).contains("hard_limt"));
    let typo_rate = serde_json::json!({ "rate": {"rpms": 60} });
    assert!(policy_err(typo_rate).contains("rpms"));
    let typo_policy = serde_json::json!({ "budgets": null });
    assert!(policy_err(typo_policy).contains("budgets"));
    let b = serde_json::to_value(budget(Some("1"), None)).unwrap();
    let mut typo_resource = b.clone();
    typo_resource["hardlimit"] = serde_json::json!("1");
    let resource = serde_json::json!({ "resource_budgets": [[mg(1), typo_resource]] });
    assert!(policy_err(resource).contains("hardlimit"));
}

#[test]
fn invalid_policies_cannot_be_deserialized() {
    let negative = serde_json::json!({
        "budget": {"hard_limit": "-1", "soft_limit": null, "period": "day"}
    });
    assert!(policy_err(negative).contains("hard_limit must not be negative"));
    let soft_above_hard = serde_json::json!({
        "budget": {"hard_limit": "10", "soft_limit": "20", "period": "day"}
    });
    assert!(policy_err(soft_above_hard).contains("soft_limit must not exceed hard_limit"));
    let bad_resource = serde_json::json!({
        "resource_budgets": [[mg(1), {"hard_limit": "5", "soft_limit": "-1", "period": "week"}]]
    });
    assert!(policy_err(bad_resource).contains("soft_limit must not be negative"));
    // a standalone budget validates too
    assert!(
        serde_json::from_str::<Budget>(r#"{"hard_limit":"1","soft_limit":"2","period":"total"}"#)
            .is_err()
    );
}

#[test]
fn valid_policy_round_trips_through_validating_deserialization() {
    let text = r#"{"budget":{"hard_limit":"10","soft_limit":"10","period":"month"},"rate":{"rpm":1,"tpm":null,"tpm_basis":"input","max_concurrency":null,"tpd":7},"resource_budgets":[]}"#;
    let p: LimitPolicy = serde_json::from_str(text).unwrap();
    assert_eq!(p.budget, Some(budget(Some("10"), Some("10"))));
    // A P1-shaped policy reads; writing it back adds the P2 fields with their defaults.
    let written = r#"{"budget":{"hard_limit":"10","soft_limit":"10","period":"month"},"rate":{"rpm":1,"tpm":null,"tpm_basis":"input","max_concurrency":null,"tpd":7,"enforce":"always","count_cache_read":false},"resource_budgets":[],"resource_rates":[]}"#;
    assert_eq!(serde_json::to_string(&p).unwrap(), written);
    assert_eq!(serde_json::from_str::<LimitPolicy>(written).unwrap(), p);
}

#[rstest::rstest]
#[case(BudgetPeriod::Month, "2026-10-31T23:59:59Z", "2026-10-01", "2026-10")]
#[case(BudgetPeriod::Month, "2026-11-01T00:00:00Z", "2026-11-01", "2026-11")]
#[case(BudgetPeriod::Week, "2027-01-01T12:00:00Z", "2026-12-28", "2026-W53")]
#[case(BudgetPeriod::Week, "2024-12-30T00:00:00Z", "2024-12-30", "2025-W01")]
#[case(BudgetPeriod::Week, "2026-11-01T08:00:00Z", "2026-10-26", "2026-W44")]
#[case(BudgetPeriod::Day, "2026-02-28T23:59:59Z", "2026-02-28", "2026-02-28")]
#[case(BudgetPeriod::Total, "2026-11-01T00:00:00Z", "1970-01-01", "total")]
fn periods_are_utc_calendar_aligned(
    #[case] p: BudgetPeriod,
    #[case] at: &str,
    #[case] start: &str,
    #[case] id: &str,
) {
    assert_eq!(period_start(p, ts(at)).to_string(), start);
    assert_eq!(period_id(p, ts(at)), id);
}

#[test]
fn period_uses_utc_even_for_offset_input() {
    let at: Timestamp = "2026-11-01T07:30:00+08:00".parse().unwrap();
    assert_eq!(period_id(BudgetPeriod::Month, at), "2026-10");
    assert_eq!(period_id(BudgetPeriod::Day, at), "2026-10-31");
}

#[test]
fn hard_budget_reservation_rules() {
    let exceeded = |available: &str| BudgetDecision::Exceeded {
        available: m(available),
    };
    assert_eq!(
        check_reservation(&bal(Some("10"), None, "9.99", "0", "0"), m("0.05")),
        exceeded("0.01")
    );
    assert_eq!(
        check_reservation(&bal(Some("10"), None, "9.95", "0", "0"), m("0.05")),
        BudgetDecision::Admit
    );
    assert_eq!(
        check_reservation(&bal(Some("10"), None, "9.95", "0.01", "0"), m("0.05")),
        exceeded("0.04")
    );
    assert_eq!(
        check_reservation(&bal(Some("10"), None, "9.99", "0", "1"), m("0.05")),
        BudgetDecision::Admit
    );
    assert_eq!(
        check_reservation(&bal(None, None, "1000", "0", "0"), m("5")),
        BudgetDecision::Admit
    );
    assert_eq!(
        check_reservation(&bal(Some("0"), None, "0", "0", "0"), m("0")),
        exceeded("0")
    );
}

#[test]
fn zero_hard_limit_is_never_reopened_by_adjustments() {
    assert_eq!(
        check_reservation(&bal(Some("0"), None, "0", "0", "100"), m("1")),
        BudgetDecision::Exceeded { available: m("0") }
    );
}

#[test]
fn reservation_overflow_fails_closed() {
    let zero = BudgetDecision::Exceeded { available: m("0") };
    assert_eq!(
        check_reservation(&bal(Some("10"), None, MAX_DEC, MAX_DEC, "0"), m("1")),
        zero
    );
    assert_eq!(
        check_reservation(&bal(Some("10"), None, "1", "0", "0"), m(MAX_DEC)),
        BudgetDecision::Exceeded { available: m("9") }
    );
    assert_eq!(
        check_reservation(&bal(Some(MAX_DEC), None, "0", "0", MAX_DEC), m("1")),
        zero
    );
}

#[test]
fn soft_alert_thresholds_fire_once_per_crossing() {
    let b = bal(Some("100"), Some("50"), "0", "0", "0");
    assert_eq!(
        crossed_thresholds(&b, m("40"), m("90")),
        vec![AlertThreshold::SoftLimit, AlertThreshold::Pct85]
    );
    assert_eq!(
        crossed_thresholds(&b, m("90"), m("100")),
        vec![AlertThreshold::Pct95, AlertThreshold::Pct100]
    );
    assert_eq!(crossed_thresholds(&b, m("50"), m("60")), vec![]);
    let soft_only = bal(None, Some("50"), "0", "0", "0");
    assert_eq!(
        crossed_thresholds(&soft_only, m("49"), m("51")),
        vec![AlertThreshold::SoftLimit]
    );
}

#[test]
fn thresholds_scale_with_adjustments_and_skip_disabled_budgets() {
    let b = bal(Some("100"), None, "0", "0", "100");
    assert_eq!(
        crossed_thresholds(&b, m("160"), m("171")),
        vec![AlertThreshold::Pct85]
    );
    let zero = bal(Some("0"), None, "0", "0", "100");
    assert_eq!(crossed_thresholds(&zero, m("0"), m("500")), vec![]);
    let neg = bal(Some("10"), None, "0", "0", "-10");
    assert_eq!(crossed_thresholds(&neg, m("0"), m("500")), vec![]);
    let big = bal(Some(MAX_DEC), None, "0", "0", "0");
    assert_eq!(crossed_thresholds(&big, m("0"), m("1")), vec![]);
}

#[test]
fn scope_serde_is_snake_case() {
    let s = LimitScope::owner(ScopeKind::EndUser, "u1");
    assert_eq!(
        serde_json::to_string(&s).unwrap(),
        r#"{"kind":"end_user","id":"u1"}"#
    );
    let back: LimitScope = serde_json::from_str(r#"{"kind":"shadow_eval_job","id":"j"}"#).unwrap();
    assert_eq!(back.kind, ScopeKind::ShadowEvalJob);
    assert_eq!(back.resource, None);
}

#[test]
fn resource_scope_names_the_owner_and_the_resource() {
    let s = LimitScope::owner(ScopeKind::Team, "t1").with_resource(mg(1));
    assert_eq!(s.kind, ScopeKind::Team);
    assert_eq!(s.id, "t1");
    assert_eq!(s.resource, Some(mg(1)));
    let json = serde_json::to_value(&s).unwrap();
    assert_eq!(json["resource"], serde_json::to_value(mg(1)).unwrap());
    assert_eq!(serde_json::from_value::<LimitScope>(json).unwrap(), s);
    assert!(
        serde_json::from_str::<LimitScope>(r#"{"kind":"team","id":"t","resuorce":null}"#).is_err()
    );
}

#[rstest::rstest]
#[case(ScopeKind::Key, "key")]
#[case(ScopeKind::Project, "project")]
#[case(ScopeKind::Team, "team")]
#[case(ScopeKind::Membership, "membership")]
#[case(ScopeKind::Org, "org")]
#[case(ScopeKind::EndUser, "end_user")]
#[case(ScopeKind::Tag, "tag")]
#[case(ScopeKind::ModelGroup, "model_group")]
#[case(ScopeKind::AgentSession, "agent_session")]
#[case(ScopeKind::McpServer, "mcp_server")]
#[case(ScopeKind::ShadowEvalJob, "shadow_eval_job")]
#[case(ScopeKind::EnqueuedTokens, "enqueued_tokens")]
fn scope_kind_display_matches_its_serde_name(#[case] kind: ScopeKind, #[case] name: &str) {
    assert_eq!(kind.to_string(), name);
    assert_eq!(serde_json::to_value(kind).unwrap(), name);
}

#[test]
fn scope_display_never_uses_debug_formatting() {
    let owner = LimitScope::owner(ScopeKind::Team, "t1");
    assert_eq!(owner.to_string(), "team t1");
    let resource = owner.with_resource(mg(1));
    assert_eq!(
        resource.to_string(),
        format!(
            "team t1 on model_group {}",
            ModelGroupId::new(Ulid::from_parts(1_793_491_200_000, 1))
        )
    );
}

#[test]
fn overspent_account_reports_zero_available() {
    assert_eq!(
        check_reservation(&bal(Some("10"), None, "12", "0", "0"), m("1")),
        BudgetDecision::Exceeded { available: m("0") }
    );
    assert_eq!(
        check_reservation(&bal(Some("10"), None, "5", "0", "-6"), m("0")),
        BudgetDecision::Exceeded { available: m("0") }
    );
}

#[test]
fn negative_upper_bound_is_never_admitted() {
    assert_eq!(
        check_reservation(&bal(Some("10"), None, "9", "0", "0"), m("-5")),
        BudgetDecision::Exceeded { available: m("1") }
    );
}

#[test]
fn week_start_at_minimum_timestamp_is_exact() {
    assert_eq!(
        period_start(BudgetPeriod::Week, Timestamp::MIN).to_string(),
        "-009999-01-01"
    );
}

#[test]
fn validate_checks_a_policy_built_in_memory() {
    assert_eq!(LimitPolicy::default().validate(), Ok(()));
    let soft_above = LimitPolicy {
        budget: Some(budget(Some("1"), Some("2"))),
        ..Default::default()
    };
    assert_eq!(soft_above.validate(), Err(LimitPolicyError::SoftAboveHard));

    let mut negative_resource = LimitPolicy::default();
    negative_resource
        .resource_budgets
        .insert(mg(1), budget(Some("-1"), None));
    assert_eq!(
        negative_resource.validate(),
        Err(LimitPolicyError::NegativeLimit {
            field: "hard_limit"
        })
    );

    let rate = LimitPolicy {
        rate: Some(RateLimits {
            tpd: Some(RATE_LIMIT_MAX + 1),
            ..Default::default()
        }),
        ..Default::default()
    };
    assert_eq!(
        rate.validate(),
        Err(LimitPolicyError::RateTooLarge { field: "tpd" })
    );
    let mut resource_rate = LimitPolicy::default();
    resource_rate.resource_rates.insert(
        mg(1),
        RateLimits {
            max_concurrency: Some(1_000_001),
            ..Default::default()
        },
    );
    assert_eq!(
        resource_rate.validate(),
        Err(LimitPolicyError::RateTooLarge {
            field: "max_concurrency"
        })
    );
    let fine = LimitPolicy {
        budget: Some(budget(Some("2"), Some("1"))),
        rate: Some(RateLimits {
            rpm: Some(RATE_LIMIT_MAX),
            ..Default::default()
        }),
        ..Default::default()
    };
    assert_eq!(fine.validate(), Ok(()));
}

#[test]
fn enforce_applies_always_or_under_upstream_pressure() {
    assert!(Enforce::Always.applies(false));
    assert!(Enforce::Always.applies(true));
    assert!(!Enforce::OnUpstreamPressure.applies(false));
    assert!(Enforce::OnUpstreamPressure.applies(true));
}

fn hard_policy(limit: &str, period: BudgetPeriod) -> LimitPolicy {
    LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(m(limit)),
            soft_limit: None,
            period,
        }),
        ..LimitPolicy::default()
    }
}

#[test]
fn a_policy_is_within_its_parent_only_when_it_binds_at_least_as_tightly() {
    let parent = hard_policy("100", BudgetPeriod::Month);
    assert!(hard_policy("100", BudgetPeriod::Month).within(&parent));
    assert!(hard_policy("99", BudgetPeriod::Month).within(&parent));
    assert!(!hard_policy("101", BudgetPeriod::Month).within(&parent));
    // Another period, no budget at all and a budget without a hard limit are all wider.
    assert!(!hard_policy("1", BudgetPeriod::Day).within(&parent));
    assert!(!LimitPolicy::default().within(&parent));
    let soft_only = LimitPolicy {
        budget: Some(budget(None, Some("1"))),
        ..LimitPolicy::default()
    };
    assert!(!soft_only.within(&parent));
    // What the parent leaves unlimited is free.
    assert!(hard_policy("5", BudgetPeriod::Day).within(&LimitPolicy::default()));
}

#[test]
fn every_rate_limit_the_parent_sets_must_be_set_and_no_larger() {
    let rates = |rpm: Option<u64>, tpm: Option<u64>, concurrency: Option<u32>| LimitPolicy {
        rate: Some(RateLimits {
            rpm,
            tpm,
            max_concurrency: concurrency,
            ..RateLimits::default()
        }),
        ..LimitPolicy::default()
    };
    let parent = rates(Some(100), Some(1000), None);
    assert!(rates(Some(100), Some(1000), Some(5)).within(&parent));
    assert!(rates(Some(10), Some(10), None).within(&parent));
    assert!(!rates(Some(101), Some(1000), None).within(&parent));
    assert!(!rates(Some(100), Some(1001), None).within(&parent));
    assert!(
        !rates(Some(100), None, None).within(&parent),
        "an unset limit is wider"
    );
    assert!(!LimitPolicy::default().within(&parent));
    let capped = rates(None, None, Some(4));
    assert!(!rates(None, None, Some(5)).within(&capped));
    assert!(rates(None, None, Some(4)).within(&capped));
}

#[test]
fn a_resource_budget_of_the_parent_needs_a_matching_entry_that_is_no_larger() {
    let with_resource = |limit: &str| LimitPolicy {
        resource_budgets: [(mg(1), budget(Some(limit), None))].into(),
        ..LimitPolicy::default()
    };
    let parent = with_resource("10");
    assert!(with_resource("10").within(&parent));
    assert!(with_resource("9").within(&parent));
    assert!(!with_resource("11").within(&parent));
    assert!(!LimitPolicy::default().within(&parent));
    let other_resource = LimitPolicy {
        resource_budgets: [(mg(2), budget(Some("1"), None))].into(),
        ..LimitPolicy::default()
    };
    assert!(!other_resource.within(&parent));
}

#[test]
fn owner_scope_covers_every_operation_and_resource_scope_covers_its_own_and_child_operations() {
    let server = ResourceRef::McpServer(McpServerId::new(Ulid::from_parts(1_793_491_200_000, 7)));
    let tool = ResourceRef::McpTool(McpToolId::new(Ulid::from_parts(1_793_491_200_000, 8)));
    let owner = LimitScope::owner(ScopeKind::Team, "t");
    assert!(owner.covers(mg(1), None));
    assert!(owner.covers(tool, Some(server)));

    let on_server = owner.clone().with_resource(server);
    assert!(on_server.covers(server, None));
    assert!(on_server.covers(tool, Some(server)));
    assert!(!on_server.covers(tool, None));
    assert!(!on_server.covers(mg(1), Some(mg(2))));

    let on_tool = owner.with_resource(tool);
    assert!(on_tool.covers(tool, Some(server)));
    assert!(!on_tool.covers(server, None));
}

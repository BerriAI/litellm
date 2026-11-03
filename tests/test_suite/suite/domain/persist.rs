use std::collections::BTreeMap;

use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::ids::{
    ContainerId, DeploymentId, InstanceId, McpServerId, McpToolId, ModelGroupId,
};
use litellm_domain::money::Quantity;
use litellm_domain::resource::TargetRef;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{
    ImageQuality, ImageSize, SearchTier, ServerToolKind, ServiceTier, ServiceUnit, Usage,
};
use litellm_domain::{
    UnknownVariant,
    billing::{BillingOpState, SettlementBasis, SettlementContract},
    cost::meter::{CacheReadMode, InputUnit, Meter, TokenKind},
    state::api_key::{ApiKeyPartsError, ApiKeyState, ApiKeyStatus, BlockReason, BlockReasons},
};
use litellm_test_suite::pg::TestDb;
use serde_json::json;
use ulid::Ulid;

fn usage() -> Usage {
    Usage {
        input_uncached: 1200,
        cache_read: 300,
        output_text: 50,
        output_reasoning: 10,
        server_tool_calls: BTreeMap::from([(
            ServerToolKind::WebSearch {
                tier: SearchTier::Low,
            },
            2,
        )]),
        service: BTreeMap::from([(
            ServiceUnit::ImageCount {
                size: ImageSize::new("1024x1024"),
                quality: ImageQuality::new("hd"),
            },
            Quantity::new("1".parse().unwrap()).unwrap(),
        )]),
        ..Default::default()
    }
}

#[test]
fn usage_serializes_to_pinned_shape() {
    assert_eq!(
        serde_json::to_value(usage()).unwrap(),
        json!({
            "input_uncached": 1200, "cache_read": 300, "cache_write_5m": 0, "cache_write_1h": 0, "cache_write_12h": 0,
            "output_text": 50, "output_reasoning": 10, "audio_in": 0, "audio_out": 0, "image_in": 0, "image_out": 0,
            "video_in": 0, "cache_read_audio": 0, "cache_read_image": 0, "citation": 0,
            "server_tool_calls": [[{"web_search": {"tier": "low"}}, 2]], "requests": 0,
            "service": [[{"image_count": {"size": "1024x1024", "quality": "hd"}}, "1"]],
            "service_tier": "standard", "region_class": null, "usage_source": "upstream"
        })
    );
}

#[test]
fn usage_missing_fields_default_and_unknown_fields_are_rejected() {
    let u: Usage = serde_json::from_value(json!({"output_text": 7})).unwrap();
    assert_eq!(
        u,
        Usage {
            output_text: 7,
            ..Default::default()
        }
    );
    assert!(serde_json::from_value::<Usage>(json!({"output_txt": 7})).is_err());
    assert!(
        serde_json::from_value::<Usage>(
            json!({"server_tool_calls": [["google_maps", 1], ["google_maps", 2]]})
        )
        .is_err()
    );
}

#[test]
fn meter_shapes_are_externally_tagged_snake_case() {
    assert_eq!(
        serde_json::to_value(Meter::Input(InputUnit::Token(TokenKind::Text))).unwrap(),
        json!({"input": {"token": "text"}})
    );
    assert_eq!(
        serde_json::to_value(Meter::WallClockSecond).unwrap(),
        json!("wall_clock_second")
    );
    assert_eq!(
        serde_json::to_value(Meter::CacheRead {
            kind: TokenKind::Audio,
            mode: CacheReadMode::Explicit
        })
        .unwrap(),
        json!({"cache_read": {"kind": "audio", "mode": "explicit"}})
    );
}

#[test]
fn usage_detail_round_trips_under_arbitrary_precision() {
    let id = || Ulid::from_parts(1_793_491_200_000, 42);
    let details = [
        UsageDetail::Llm {
            requested_group: ModelGroupId::new(id()),
            served_group: ModelGroupId::new(id()),
            deployment: DeploymentId::new(id()),
            provider: "anthropic".into(),
            captured_model: None,
            usage: usage(),
            cache_hit: true,
        },
        UsageDetail::Service {
            family: EndpointFamily::Chat,
            target: TargetRef::ModelGroup(ModelGroupId::new(id())),
            deployment: None,
            provider: "openai".into(),
            usage: usage(),
        },
        UsageDetail::Tool {
            mcp_server: McpServerId::new(id()),
            tool: McpToolId::new(id()),
            calls: u32::MAX,
        },
        UsageDetail::Storage {
            resource: ContainerId::new(id()),
            day: jiff::civil::date(2026, 11, 1),
            usage: usage(),
        },
    ];
    for d in details {
        let text = serde_json::to_string(&d).unwrap();
        // Text parsing path: with arbitrary_precision numbers pass through a Number buffer.
        let back: UsageDetail = serde_json::from_str(&text).unwrap();
        assert_eq!(back, d, "{text}");
        let via_value: UsageDetail =
            serde_json::from_value(serde_json::from_str::<serde_json::Value>(&text).unwrap())
                .unwrap();
        assert_eq!(via_value, d);
    }
    // Large integers survive verbatim.
    let big = Usage {
        input_uncached: u64::MAX,
        ..Default::default()
    };
    assert_eq!(
        serde_json::from_str::<Usage>(&serde_json::to_string(&big).unwrap()).unwrap(),
        big
    );
}

#[test]
fn usage_detail_defaults_usage_and_rejects_unknown_fields() {
    let id = Ulid::from_parts(1_793_491_200_000, 5);
    let llm = |extra: serde_json::Value| {
        let mut v = json!({"llm": {
            "requested_group": id.to_string(), "served_group": id.to_string(),
            "deployment": id.to_string(), "provider": "p"}});
        if let Some(obj) = extra.as_object() {
            for (k, val) in obj {
                v["llm"][k] = val.clone();
            }
        }
        v
    };
    match serde_json::from_value::<UsageDetail>(llm(json!({}))).unwrap() {
        UsageDetail::Llm {
            usage, cache_hit, ..
        } => {
            assert_eq!(usage, Usage::default());
            assert!(!cache_hit);
        }
        other => panic!("{other:?}"),
    }
    assert!(serde_json::from_value::<UsageDetail>(llm(json!({"surprise": 1}))).is_err());
    assert_eq!(
        serde_json::to_value(ServiceTier::Standard).unwrap(),
        json!("standard")
    );
}

#[test]
fn cost_breakdown_round_trips_with_decimal_strings() {
    use crate::domain::cost_apply::{AT_PEAK, cost, ctx};
    let u = Usage {
        input_uncached: 1200,
        cache_read: 300,
        output_text: 50,
        service_tier: ServiceTier::Standard,
        ..Default::default()
    };
    let b = cost("claude-haiku-4-5", &u, &ctx(AT_PEAK));
    assert!(!b.lines.is_empty());
    let v = serde_json::to_value(&b).unwrap();
    assert!(v["total"].is_string());
    for line in v["lines"].as_array().unwrap() {
        assert!(
            line["unit_price"].is_string()
                && line["amount"].is_string()
                && line["quantity"].is_string(),
            "{line}"
        );
    }
    assert!(v["price_missing"].is_array() && v["price_tier_fallback"].is_array());
    assert_eq!(
        serde_json::from_value::<CostBreakdown>(v.clone()).unwrap(),
        b
    );
    let mut no_version = v.clone();
    no_version.as_object_mut().unwrap().remove("price_version");
    assert!(serde_json::from_value::<CostBreakdown>(no_version).is_err());
    let mut extra = v;
    extra
        .as_object_mut()
        .unwrap()
        .insert("surprise".into(), json!(1));
    assert!(serde_json::from_value::<CostBreakdown>(extra).is_err());
}

#[test]
fn db_strings_match_serde_names() {
    for c in [
        SettlementContract::Metered,
        SettlementContract::PriceContract,
    ] {
        assert_eq!(json!(c.name()), serde_json::to_value(c).unwrap());
        assert_eq!(c.name().parse::<SettlementContract>().unwrap(), c);
    }
    assert_eq!(SettlementContract::PriceContract.name(), "price_contract");
    let bases = [
        SettlementBasis::Authoritative,
        SettlementBasis::ProvenZero,
        SettlementBasis::ContractEstimated,
        SettlementBasis::PartialEvidence,
        SettlementBasis::Unknown,
    ];
    let names: Vec<_> = bases.iter().map(|b| b.name()).collect();
    assert_eq!(
        names,
        [
            "authoritative",
            "proven_zero",
            "contract_estimated",
            "partial_evidence",
            "unknown"
        ]
    ); // matches the P2 handoff DDL CHECK
    for b in bases {
        assert_eq!(json!(b.name()), serde_json::to_value(b).unwrap());
        assert_eq!(b.name().parse::<SettlementBasis>().unwrap(), b);
    }
    for s in [
        BillingOpState::Reserved,
        BillingOpState::Dispatched,
        BillingOpState::AsyncPending,
        BillingOpState::Uncertain,
        BillingOpState::Settled,
        BillingOpState::Cancelled,
    ] {
        assert_eq!(s.name().parse::<BillingOpState>().unwrap(), s);
    }
    assert_eq!(
        "settled_ish".parse::<BillingOpState>(),
        Err(UnknownVariant("settled_ish".into()))
    );
    assert_eq!(
        "x".parse::<SettlementBasis>(),
        Err(UnknownVariant("x".into()))
    );
    assert!("x".parse::<SettlementContract>().is_err());
    assert_eq!(
        UnknownVariant("x".into()).to_string(),
        "unknown variant `x`"
    );
}

#[test]
fn api_key_state_parts_round_trip_and_reject_inconsistent() {
    let blocked = ApiKeyState::Blocked(
        BlockReasons::single(BlockReason::OwnerDisabled).with(BlockReason::Admin),
    );
    assert_eq!(
        blocked.to_parts(),
        (
            ApiKeyStatus::Blocked,
            vec![BlockReason::Admin, BlockReason::OwnerDisabled]
        )
    );
    assert_eq!(
        ApiKeyState::from_parts(
            ApiKeyStatus::Blocked,
            vec![BlockReason::Admin, BlockReason::OwnerDisabled]
        )
        .unwrap(),
        blocked
    );
    assert_eq!(
        ApiKeyState::from_parts(ApiKeyStatus::Blocked, vec![]),
        Err(ApiKeyPartsError::BlockedWithoutReasons)
    );
    assert_eq!(
        ApiKeyState::from_parts(ApiKeyStatus::Active, vec![BlockReason::Admin]),
        Err(ApiKeyPartsError::ReasonsOnNonBlocked)
    );
    assert_eq!(ApiKeyStatus::PendingClaim.name(), "pending_claim");
    assert_eq!(BlockReason::OwnerDisabled.name(), "owner_disabled");
    assert_eq!(blocked.to_parts().0.name(), blocked.name()); // ApiKeyStatus::name agrees with ApiKeyState::name
    assert_eq!(
        "blocked".parse::<ApiKeyStatus>().unwrap(),
        ApiKeyStatus::Blocked
    );
    assert!("nope".parse::<BlockReason>().is_err());
    assert_eq!("admin".parse::<BlockReason>().unwrap(), BlockReason::Admin);
    assert_eq!(
        "nope".parse::<ApiKeyStatus>(),
        Err(UnknownVariant("nope".into()))
    );
}

#[test]
fn every_api_key_state_round_trips_through_parts() {
    for state in [
        ApiKeyState::PendingClaim,
        ApiKeyState::Active,
        ApiKeyState::Rotating,
        ApiKeyState::Blocked(BlockReasons::single(BlockReason::Admin)),
        ApiKeyState::Expired,
        ApiKeyState::Revoked,
    ] {
        let (status, reasons) = state.to_parts();
        assert_eq!(status.name(), state.name());
        assert_eq!(status.name().parse::<ApiKeyStatus>().unwrap(), status);
        assert_eq!(ApiKeyState::from_parts(status, reasons).unwrap(), state);
    }
    assert_eq!(
        ApiKeyPartsError::BlockedWithoutReasons.to_string(),
        "blocked key has no block reasons"
    );
    assert_eq!(
        ApiKeyPartsError::ReasonsOnNonBlocked.to_string(),
        "block reasons on a key that is not blocked"
    );
}

#[test]
fn instance_id_is_a_transparent_ulid() {
    let u = Ulid::from_parts(1_793_491_200_000, 3);
    let id = InstanceId::new(u);
    assert_eq!(serde_json::to_value(id).unwrap(), json!(u.to_string()));
    assert_eq!(u.to_string().parse::<InstanceId>().unwrap(), id);
}

#[test]
fn limit_policy_resource_budgets_still_use_pairs_after_generalization() {
    // The P0 limits cases also cover this; this pins the duplicate-key text after generalizing.
    let err =
        serde_json::from_value::<litellm_domain::limits::LimitPolicy>(json!({"resource_budgets": [
        [{"model_group": "01J00000000000000000000000"}, {"hard_limit": "1", "period": "month"}],
        [{"model_group": "01J00000000000000000000000"}, {"hard_limit": "2", "period": "month"}]]}))
        .unwrap_err();
    assert!(err.to_string().contains("duplicate key"), "{err}");
}

#[test]
fn catalog_price_literal_text_survives_arbitrary_precision() {
    let v: serde_json::Value =
        serde_json::from_str(r#"{"p": 1.0000000000000000000000001, "q": 6E-9}"#).unwrap();
    let n = v["p"].as_number().unwrap();
    assert_eq!(n.to_string(), "1.0000000000000000000000001");
    assert_eq!(
        litellm_domain::cost::lower::parse_price("p", n)
            .unwrap()
            .per_unit()
            .to_string(),
        "1.0000000000000000000000001"
    );
    assert_eq!(
        litellm_domain::cost::lower::parse_price("q", v["q"].as_number().unwrap())
            .unwrap()
            .per_unit(),
        "0.000000006".parse().unwrap()
    );
}

#[test]
fn limit_policy_numeric_budget_still_parses() {
    let p: litellm_domain::limits::LimitPolicy = serde_json::from_value(
        json!({"budget": {"hard_limit": 10.5, "soft_limit": "5", "period": "month"}}),
    )
    .unwrap();
    assert_eq!(
        p.budget.unwrap().hard_limit.unwrap().amount(),
        "10.5".parse().unwrap()
    );
}

#[tokio::test]
async fn persisted_types_round_trip_through_pg_jsonb() {
    use crate::domain::cost_apply::{AT_PEAK, cost, ctx};
    let db = TestDb::empty("persist_jsonb").unwrap();
    let pool = db.pool().await.unwrap();
    let usage = usage();
    let breakdown = cost(
        "claude-haiku-4-5",
        &Usage {
            input_uncached: 1200,
            cache_read: 300,
            output_text: 50,
            ..Default::default()
        },
        &ctx(AT_PEAK),
    );
    assert!(!breakdown.lines.is_empty());
    let usage_back = sqlx::query_scalar!(
        r#"SELECT $1::jsonb AS "v!: serde_json::Value""#,
        serde_json::to_value(&usage).unwrap()
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(serde_json::from_value::<Usage>(usage_back).unwrap(), usage);
    let breakdown_back = sqlx::query_scalar!(
        r#"SELECT $1::jsonb AS "v!: serde_json::Value""#,
        serde_json::to_value(&breakdown).unwrap()
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        serde_json::from_value::<CostBreakdown>(breakdown_back).unwrap(),
        breakdown
    );
}

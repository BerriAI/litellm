use std::str::FromStr;

use jiff::civil::Date;
use litellm_domain::UnknownVariant;
use litellm_domain::billing::{
    AttachedRole, ChargePolicy, CredentialSource, OperationRole, PartialReason, UsageOrigin,
};
use litellm_domain::ids::{EndUserId, McpToolId, MembershipId, ModelGroupId};
use litellm_domain::limits::account::{AccountKey, account_id, derived_id};
use litellm_domain::limits::policy::{Enforce, LimitPolicyError, RATE_LIMIT_MAX};
use litellm_domain::limits::{BudgetPeriod, LimitPolicy, LimitScope, RateLimits, ScopeKind};
use litellm_domain::resource::{ResourceKind, ResourceRef};
use litellm_domain::usage::{Usage, UsageSource};
use serde::Serialize;
use serde::de::DeserializeOwned;
use ulid::Ulid;

fn u(n: u128) -> Ulid {
    Ulid::from_parts(1_793_491_200_000, n)
}

fn json_str<T: Serialize>(v: &T) -> String {
    serde_json::to_value(v)
        .unwrap()
        .as_str()
        .unwrap()
        .to_owned()
}

fn bogus<T: FromStr<Err = UnknownVariant> + std::fmt::Debug>() {
    assert_eq!(
        T::from_str("bogus").unwrap_err(),
        UnknownVariant("bogus".to_owned())
    );
}

#[test]
fn role_names_match_serde() {
    let attached = [
        AttachedRole::GuardrailPre,
        AttachedRole::GuardrailDuring,
        AttachedRole::GuardrailPost,
        AttachedRole::GuardrailLogging,
        AttachedRole::RouterClassifier,
        AttachedRole::RouterEmbedding,
        AttachedRole::CacheEmbedding,
        AttachedRole::ToolFilterEmbedding,
        AttachedRole::Compaction,
        AttachedRole::RagEmbedding,
        AttachedRole::RagRerank,
        AttachedRole::RagVectorSearch,
    ];
    assert_eq!(attached.len(), 12);
    for a in attached {
        assert_eq!(a.name(), json_str(&a));
        assert_eq!(AttachedRole::from_str(a.name()), Ok(a));
        let role = OperationRole::Attached(a);
        let v = serde_json::to_value(role).unwrap();
        assert_eq!(v["attached"], a.name());
        assert_eq!(role.name(), "attached");
        assert_eq!(role.attached(), Some(a));
        assert_eq!(
            OperationRole::from_parts("attached", Some(a.name())),
            Ok(role)
        );
    }
    for (role, name) in [
        (OperationRole::Primary, "primary"),
        (OperationRole::StorageAccrual, "storage_accrual"),
    ] {
        assert_eq!(role.name(), name);
        assert_eq!(json_str(&role), name);
        assert_eq!(role.attached(), None);
        assert_eq!(OperationRole::from_parts(name, None), Ok(role));
    }
    bogus::<AttachedRole>();
    assert_eq!(
        OperationRole::from_parts("bogus", None),
        Err(UnknownVariant("bogus".to_owned()))
    );
    assert_eq!(
        OperationRole::from_parts("attached", None),
        Err(UnknownVariant("attached".to_owned()))
    );
    assert_eq!(
        OperationRole::from_parts("primary", Some("compaction")),
        Err(UnknownVariant("primary".to_owned()))
    );
    assert_eq!(
        OperationRole::from_parts("attached", Some("bogus")),
        Err(UnknownVariant("bogus".to_owned()))
    );

    for p in [ChargePolicy::Billable, ChargePolicy::MeteredOnly] {
        assert_eq!(p.name(), json_str(&p));
        assert_eq!(ChargePolicy::from_str(p.name()), Ok(p));
    }
    bogus::<ChargePolicy>();

    let origins = [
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
        UsageOrigin::System,
    ];
    assert_eq!(origins.len(), 11);
    for o in origins {
        assert_eq!(o.name(), json_str(&o));
        assert_eq!(UsageOrigin::from_str(o.name()), Ok(o));
    }
    bogus::<UsageOrigin>();

    for c in [CredentialSource::Deployment, CredentialSource::Request] {
        assert_eq!(c.name(), json_str(&c));
        assert_eq!(CredentialSource::from_str(c.name()), Ok(c));
    }
    bogus::<CredentialSource>();

    for r in [
        PartialReason::ClientCancelled,
        PartialReason::StreamInterrupted,
        PartialReason::PluginAborted,
    ] {
        assert_eq!(r.name(), json_str(&r));
        assert_eq!(PartialReason::from_str(r.name()), Ok(r));
    }
    bogus::<PartialReason>();
}

#[test]
fn scope_and_resource_kinds_parse() {
    let scopes = [
        ScopeKind::Key,
        ScopeKind::Project,
        ScopeKind::Team,
        ScopeKind::Membership,
        ScopeKind::Org,
        ScopeKind::EndUser,
        ScopeKind::Tag,
        ScopeKind::ModelGroup,
        ScopeKind::AgentSession,
        ScopeKind::McpServer,
        ScopeKind::ShadowEvalJob,
    ];
    assert_eq!(scopes.len(), 11);
    for k in scopes {
        assert_eq!(k.as_str(), json_str(&k));
        assert_eq!(ScopeKind::from_str(k.as_str()), Ok(k));
    }
    bogus::<ScopeKind>();

    let resources = [
        ResourceKind::ModelGroup,
        ResourceKind::McpServer,
        ResourceKind::McpTool,
        ResourceKind::SearchTool,
        ResourceKind::VectorStore,
        ResourceKind::Guardrail,
        ResourceKind::Agent,
        ResourceKind::Passthrough,
        ResourceKind::Container,
        ResourceKind::SandboxProfile,
    ];
    assert_eq!(resources.len(), 10);
    for k in resources {
        assert_eq!(k.as_str(), json_str(&k));
        assert_eq!(ResourceKind::from_str(k.as_str()), Ok(k));
        let r = ResourceRef::from_parts(k, u(7));
        assert_eq!(r.kind(), k);
        assert_eq!(r.id(), u(7));
    }
    bogus::<ResourceKind>();
}

#[test]
fn budget_period_names_round_trip() {
    for (p, n) in [
        (BudgetPeriod::Day, "day"),
        (BudgetPeriod::Week, "week"),
        (BudgetPeriod::Month, "month"),
        (BudgetPeriod::Total, "total"),
    ] {
        assert_eq!(p.name(), n);
        assert_eq!(json_str(&p), n);
        assert_eq!(BudgetPeriod::from_str(n), Ok(p));
    }
    bogus::<BudgetPeriod>();
}

#[test]
fn end_user_and_membership_ids_are_ulid_newtypes() {
    let e = EndUserId::new(u(1));
    let m = MembershipId::new(u(2));
    assert_eq!(e.ulid(), u(1));
    assert_eq!(m.to_string(), u(2).to_string());
    assert_eq!(EndUserId::from_str(&e.to_string()), Ok(e));
    assert_eq!(serde_json::to_string(&m).unwrap(), format!("\"{}\"", u(2)));
}

fn read<T: DeserializeOwned>(json: &str) -> Result<T, serde_json::Error> {
    serde_json::from_str(json)
}

#[test]
fn rate_limits_extension_is_additive() {
    let p1: RateLimits = read(r#"{"rpm":10,"tpm":null,"max_concurrency":2,"tpd":null}"#).unwrap();
    assert_eq!(p1.rpm, Some(10));
    assert_eq!(p1.enforce, Enforce::Always);
    assert!(!p1.count_cache_read);

    let ext: RateLimits = read(
        r#"{"rpm":null,"tpm":null,"max_concurrency":null,"tpd":null,
            "enforce":"on_upstream_pressure","count_cache_read":true}"#,
    )
    .unwrap();
    assert_eq!(ext.enforce, Enforce::OnUpstreamPressure);
    assert!(ext.count_cache_read);
    let back: RateLimits = read(&serde_json::to_string(&ext).unwrap()).unwrap();
    assert_eq!(back, ext);

    let max = RATE_LIMIT_MAX;
    assert_eq!(max, 10_000_000_000);
    let ok: RateLimits = read(&format!(
        r#"{{"rpm":{max},"tpm":{max},"tpd":{max},"max_concurrency":1000000}}"#
    ))
    .unwrap();
    assert_eq!(ok.tpd, Some(max));

    for (field, json) in [
        (
            "rpm",
            r#"{"rpm":10000000001,"tpm":null,"max_concurrency":2,"tpd":null}"#,
        ),
        (
            "tpm",
            r#"{"rpm":null,"tpm":10000000001,"max_concurrency":2,"tpd":null}"#,
        ),
        (
            "tpd",
            r#"{"rpm":null,"tpm":null,"max_concurrency":2,"tpd":10000000001}"#,
        ),
        (
            "max_concurrency",
            r#"{"rpm":null,"tpm":null,"max_concurrency":1000001,"tpd":null}"#,
        ),
    ] {
        let err = read::<RateLimits>(json).unwrap_err().to_string();
        assert!(
            err.contains(&LimitPolicyError::RateTooLarge { field }.to_string()),
            "{field}: {err}"
        );
    }
    assert_eq!(
        LimitPolicyError::RateTooLarge { field: "rpm" }.to_string(),
        "rpm exceeds the supported maximum"
    );

    let mut policy = LimitPolicy::default();
    let model = ResourceRef::ModelGroup(ModelGroupId::new(u(3)));
    policy.resource_rates.insert(model, p1);
    let v = serde_json::to_value(&policy).unwrap();
    assert_eq!(
        v["resource_rates"],
        serde_json::json!([[{"model_group": u(3).to_string()}, serde_json::to_value(p1).unwrap()]])
    );
    let back: LimitPolicy = serde_json::from_value(v).unwrap();
    assert_eq!(back, policy);
    let legacy: LimitPolicy = read("{}").unwrap();
    assert!(legacy.resource_rates.is_empty());
}

fn key(period_start: Date) -> AccountKey {
    AccountKey {
        scope: LimitScope::owner(ScopeKind::Team, u(5).to_string()),
        period: BudgetPeriod::Month,
        period_start,
    }
}

#[test]
fn account_id_is_deterministic_and_version8() {
    let d = Date::constant(2026, 11, 1);
    let k = key(d);
    assert_eq!(k.canonical(), format!("team|{}|-|-|month|2026-11-01", u(5)));
    assert_eq!(account_id(&k), account_id(&k));
    assert_ne!(
        account_id(&k),
        account_id(&key(Date::constant(2026, 11, 2)))
    );
    let id = account_id(&k);
    assert_eq!(id[6] >> 4, 8);
    assert_eq!(id[8] >> 6, 0b10);

    let with_resource = AccountKey {
        scope: k
            .scope
            .clone()
            .with_resource(ResourceRef::McpTool(McpToolId::new(u(9)))),
        ..k.clone()
    };
    assert_eq!(
        with_resource.canonical(),
        format!("team|{}|mcp_tool|{}|month|2026-11-01", u(5), u(9))
    );
    assert_ne!(account_id(&with_resource), id);

    // `account_id` and `derived_id` are one algorithm: same text, same id.
    let team = u(5).to_string();
    assert_eq!(
        derived_id("team", &[&team, "-", "-", "month", "2026-11-01"]),
        id
    );
    assert_ne!(derived_id("ptu", &["a"]), derived_id("ptu", &["b"]));
    assert_eq!(derived_id("ptu", &[]), derived_id("ptu", &[]));
}

#[test]
fn usage_estimated_sets_source() {
    let e = Usage::estimated();
    assert_eq!(e.usage_source, UsageSource::Estimated);
    assert_eq!(
        e,
        Usage {
            usage_source: UsageSource::Estimated,
            ..Usage::default()
        }
    );
    assert_eq!(Usage::default().usage_source, UsageSource::Upstream);
}

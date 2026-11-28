use std::collections::{BTreeMap, BTreeSet};

use jiff::Timestamp;
use litellm_domain::UnknownVariant;
use litellm_domain::admission::end_user::{
    DEFAULT_SOURCES, EndUserSource, RequestIdentities, effective_policy, pick_end_user,
    policy_version,
};
use litellm_domain::admission::headers::{
    LimitKind, ScopeUsage, rate_limit_message, render, v3_scope_name,
};
use litellm_domain::admission::models::{
    ModelCandidate, Resolution, ResolvedModel, resolve_model_group,
};
use litellm_domain::admission::priority::{
    CapacityDim, DEFAULT_CLASS, DeploymentCapacity, GroupAdmission, PtuShareExceeded, class_limit,
    effective_class, group_capacity, normalize_shares, ptu_capacity, ptu_share_check, saturation,
    saturation_reached_at,
};
use litellm_domain::admission::scopes::{
    AllowedModels, EntityFacts, PrincipalFacts, ScopeRejection, admission_scopes, allowed_models,
    principal_scopes,
};
use litellm_domain::admission::tags::{
    TagCheck, TagNameError, check_key_tags, check_request_tags, validate_tag_name,
};
use litellm_domain::ids::{EndUserRef, ModelGroupId, OrgId};
use litellm_domain::limits::{
    Budget, BudgetPeriod, LimitPolicy, LimitScope, RateLimits, ScopeKind,
};
use litellm_domain::money::Money;
use litellm_domain::ratelimit::WindowSpec;
use litellm_domain::resource::ResourceRef;
use rust_decimal::Decimal;
use ulid::Ulid;

#[test]
fn end_user_source_names_round_trip() {
    for (source, name) in [
        (EndUserSource::Header, "header"),
        (EndUserSource::BodyUser, "body_user"),
        (
            EndUserSource::AnthropicMetadataUserId,
            "anthropic_metadata_user_id",
        ),
        (EndUserSource::SafetyIdentifier, "safety_identifier"),
    ] {
        assert_eq!(source.name(), name);
        assert_eq!(name.parse::<EndUserSource>(), Ok(source));
    }
    assert_eq!(
        "metadata".parse::<EndUserSource>(),
        Err(UnknownVariant("metadata".to_owned()))
    );
}

#[test]
fn group_admission_defaults_and_rejects_unknown_fields() {
    let empty: GroupAdmission = serde_json::from_str("{}").unwrap();
    assert_eq!(empty, GroupAdmission::default());
    assert_eq!(empty.priority_reservation, BTreeMap::new());
    assert_eq!(empty.default_priority, Decimal::new(25, 2));
    assert_eq!(empty.saturation_threshold, Decimal::new(50, 2));
    assert_eq!(empty.default_max_output_tokens, None);

    let set: GroupAdmission = serde_json::from_str(
        r#"{"priority_reservation":{"high":0.9},"default_priority":0.1,"saturation_threshold":0.8,"default_max_output_tokens":256}"#,
    )
    .unwrap();
    assert_eq!(
        set.priority_reservation,
        BTreeMap::from([("high".to_owned(), Decimal::new(9, 1))])
    );
    assert_eq!(set.default_priority, Decimal::new(1, 1));
    assert_eq!(set.saturation_threshold, Decimal::new(8, 1));
    assert_eq!(set.default_max_output_tokens, Some(256));
    let back: GroupAdmission = serde_json::from_value(serde_json::to_value(&set).unwrap()).unwrap();
    assert_eq!(back, set);

    assert!(serde_json::from_str::<GroupAdmission>(r#"{"default_prio":0.1}"#).is_err());
}

#[test]
fn group_admission_with_an_out_of_range_share_cannot_be_serialized() {
    let reserved = GroupAdmission {
        priority_reservation: BTreeMap::from([("high".to_owned(), Decimal::new(11, 1))]),
        ..GroupAdmission::default()
    };
    let err = serde_json::to_value(&reserved).unwrap_err().to_string();
    assert!(err.contains("share 1.1 is outside [0, 1]"), "{err}");
    let default = GroupAdmission {
        default_priority: Decimal::new(-1, 2),
        ..GroupAdmission::default()
    };
    let err = serde_json::to_value(&default).unwrap_err().to_string();
    assert!(err.contains("share -0.01 is outside [0, 1]"), "{err}");
}

fn mg(n: u128) -> ModelGroupId {
    ModelGroupId::new(Ulid::from(n))
}

fn org(n: u128) -> OrgId {
    OrgId::new(Ulid::from(n))
}

fn facts(kind: ScopeKind, id: &str, policy: Option<LimitPolicy>) -> EntityFacts {
    EntityFacts {
        scope: LimitScope::owner(kind, id),
        policy,
        policy_version: 7,
        blocked: false,
        expired: false,
        allowed_models: AllowedModels::Inherit,
    }
}

fn rpm_policy(rpm: u64) -> LimitPolicy {
    LimitPolicy {
        rate: Some(RateLimits {
            rpm: Some(rpm),
            ..RateLimits::default()
        }),
        ..LimitPolicy::default()
    }
}

fn models(ids: &[ModelGroupId]) -> AllowedModels {
    AllowedModels::Only(ids.iter().copied().collect())
}

fn set(ids: &[ModelGroupId]) -> Option<BTreeSet<ModelGroupId>> {
    Some(ids.iter().copied().collect())
}

fn principal() -> PrincipalFacts {
    PrincipalFacts {
        key: Some(facts(ScopeKind::Key, "k1", Some(rpm_policy(10)))),
        project: None,
        team: facts(ScopeKind::Team, "t1", Some(rpm_policy(100))),
        membership: None,
        org: facts(ScopeKind::Org, "o1", Some(rpm_policy(1000))),
        end_user: None,
        tags: Vec::new(),
    }
}

fn scope_names(p: &PrincipalFacts, served: ModelGroupId) -> Vec<String> {
    admission_scopes(p, served)
        .unwrap()
        .iter()
        .map(|s| s.scope.to_string())
        .collect()
}

#[test]
fn scopes_are_ordered_and_model_scopes_added() {
    let g = mg(1);
    let model_budget = Budget {
        hard_limit: Some(Money::new(Decimal::new(5, 0))),
        soft_limit: None,
        period: BudgetPeriod::Day,
    };
    let mut p = principal();
    p.team.policy = Some(LimitPolicy {
        resource_budgets: BTreeMap::from([(ResourceRef::ModelGroup(g), model_budget)]),
        resource_rates: BTreeMap::from([(
            ResourceRef::ModelGroup(g),
            RateLimits {
                tpm: Some(500),
                ..RateLimits::default()
            },
        )]),
        ..rpm_policy(100)
    });
    let scopes = admission_scopes(&p, g).unwrap();
    assert_eq!(
        scopes.iter().map(|s| s.scope.clone()).collect::<Vec<_>>(),
        vec![
            LimitScope::owner(ScopeKind::Key, "k1"),
            LimitScope::owner(ScopeKind::Team, "t1"),
            LimitScope::owner(ScopeKind::Team, "t1").with_resource(ResourceRef::ModelGroup(g)),
            LimitScope::owner(ScopeKind::Org, "o1"),
        ]
    );
    assert_eq!(scopes[0].rate.and_then(|r| r.rpm), Some(10));
    assert_eq!(scopes[0].budget, None);
    assert_eq!(scopes[2].budget, Some(model_budget));
    assert_eq!(scopes[2].rate.and_then(|r| r.tpm), Some(500));
    assert!(scopes.iter().all(|s| s.policy_version == 7));

    // A model of another group adds no model scope.
    assert_eq!(scope_names(&p, mg(2)).len(), 3);
}

#[test]
fn model_scope_is_added_for_a_rate_only_entry() {
    let g = mg(1);
    let mut p = principal();
    p.key.as_mut().unwrap().policy = Some(LimitPolicy {
        resource_rates: BTreeMap::from([(ResourceRef::ModelGroup(g), RateLimits::default())]),
        ..LimitPolicy::default()
    });
    let scopes = admission_scopes(&p, g).unwrap();
    assert_eq!(scopes.len(), 3);
    assert_eq!(scopes[0].scope.resource, Some(ResourceRef::ModelGroup(g)));
    assert_eq!(scopes[0].budget, None);
}

#[test]
fn scope_order_covers_every_layer() {
    let mut p = principal();
    p.project = Some(facts(ScopeKind::Project, "p1", Some(rpm_policy(1))));
    p.membership = Some(facts(ScopeKind::Membership, "m1", Some(rpm_policy(1))));
    p.end_user = Some(facts(ScopeKind::EndUser, "e1", Some(rpm_policy(1))));
    p.tags = vec![
        facts(ScopeKind::Tag, "a", Some(rpm_policy(1))),
        facts(ScopeKind::Tag, "b", None),
        facts(ScopeKind::Tag, "c", Some(rpm_policy(1))),
    ];
    assert_eq!(
        scope_names(&p, mg(1)),
        [
            "key k1",
            "project p1",
            "team t1",
            "membership m1",
            "org o1",
            "end_user e1",
            "tag a",
            "tag c"
        ]
    );
}

#[test]
fn principal_scopes_are_the_model_free_part_of_admission_scopes() {
    let g = mg(1);
    let mut p = principal();
    p.end_user = Some(facts(ScopeKind::EndUser, "e1", Some(rpm_policy(1))));
    p.tags = vec![facts(ScopeKind::Tag, "a", Some(rpm_policy(1)))];
    p.team.policy = Some(LimitPolicy {
        resource_budgets: BTreeMap::from([(
            ResourceRef::ModelGroup(g),
            Budget {
                hard_limit: Some(Money::new(Decimal::new(5, 0))),
                soft_limit: None,
                period: BudgetPeriod::Day,
            },
        )]),
        ..rpm_policy(100)
    });
    let with_model = admission_scopes(&p, g).unwrap();
    assert!(with_model.iter().any(|s| s.scope.resource.is_some()));
    let without_model: Vec<_> = with_model
        .into_iter()
        .filter(|s| s.scope.resource.is_none())
        .collect();
    assert_eq!(principal_scopes(&p).unwrap(), without_model);

    p.tags[0].blocked = true;
    assert_eq!(
        principal_scopes(&p),
        Err(ScopeRejection::Blocked(LimitScope::owner(
            ScopeKind::Tag,
            "a"
        )))
    );
    p.tags[0].blocked = false;
    p.key.as_mut().unwrap().expired = true;
    assert_eq!(
        principal_scopes(&p),
        Err(ScopeRejection::Expired(LimitScope::owner(
            ScopeKind::Key,
            "k1"
        )))
    );
}

#[test]
fn blocked_team_rejects() {
    let mut p = principal();
    p.team.blocked = true;
    assert_eq!(
        admission_scopes(&p, mg(1)),
        Err(ScopeRejection::Blocked(LimitScope::owner(
            ScopeKind::Team,
            "t1"
        )))
    );
}

#[test]
fn expired_key_rejects() {
    let mut p = principal();
    p.key.as_mut().unwrap().expired = true;
    p.team.blocked = true;
    assert_eq!(
        admission_scopes(&p, mg(1)),
        Err(ScopeRejection::Expired(LimitScope::owner(
            ScopeKind::Key,
            "k1"
        )))
    );
}

#[test]
fn blocked_tag_and_end_user_reject() {
    let mut p = principal();
    p.tags = vec![facts(ScopeKind::Tag, "a", None)];
    p.tags[0].blocked = true;
    assert_eq!(
        admission_scopes(&p, mg(1)),
        Err(ScopeRejection::Blocked(LimitScope::owner(
            ScopeKind::Tag,
            "a"
        )))
    );
    let mut p = principal();
    p.end_user = Some(facts(ScopeKind::EndUser, "e1", None));
    if let Some(e) = p.end_user.as_mut() {
        e.expired = true;
    }
    assert_eq!(
        admission_scopes(&p, mg(1)),
        Err(ScopeRejection::Expired(LimitScope::owner(
            ScopeKind::EndUser,
            "e1"
        )))
    );
}

#[test]
fn allowed_models_intersect_and_inherit() {
    let (a, b, c) = (mg(1), mg(2), mg(3));
    let mut p = principal();
    assert_eq!(allowed_models(&p), None);

    p.team.allowed_models = models(&[a, b]);
    p.org.allowed_models = models(&[b, c]);
    assert_eq!(allowed_models(&p), set(&[b]));

    // `Inherit` adds no restriction; `Only` of an empty set allows nothing.
    p.key.as_mut().unwrap().allowed_models = AllowedModels::Inherit;
    assert_eq!(allowed_models(&p), set(&[b]));
    p.key.as_mut().unwrap().allowed_models = models(&[]);
    assert_eq!(allowed_models(&p), set(&[]));
    p.key.as_mut().unwrap().allowed_models = AllowedModels::Inherit;

    p.tags = vec![facts(ScopeKind::Tag, "a", None)];
    p.tags[0].allowed_models = models(&[a, b]);
    let mut project = facts(ScopeKind::Project, "p", None);
    project.allowed_models = models(&[b, c]);
    p.project = Some(project);
    assert_eq!(allowed_models(&p), set(&[b]));
    let mut membership = facts(ScopeKind::Membership, "m", None);
    membership.allowed_models = models(&[c]);
    p.membership = Some(membership);
    assert_eq!(allowed_models(&p), set(&[]));
    let mut end_user = facts(ScopeKind::EndUser, "e", None);
    end_user.allowed_models = models(&[a]);
    p.end_user = Some(end_user);
    assert_eq!(allowed_models(&p), set(&[]));
}

#[test]
fn served_group_outside_allowed_is_rejected() {
    let mut p = principal();
    p.team.allowed_models = models(&[mg(1), mg(2)]);
    p.org.allowed_models = models(&[mg(2)]);
    assert_eq!(
        admission_scopes(&p, mg(1)),
        Err(ScopeRejection::ModelNotAllowed)
    );
    assert!(admission_scopes(&p, mg(2)).is_ok());
}

fn candidate(
    id: u128,
    owner: Option<OrgId>,
    name: &str,
    aliases: &[&str],
    granted: bool,
) -> ModelCandidate {
    ModelCandidate {
        id: mg(id),
        owner_org: owner,
        name: name.to_owned(),
        aliases: aliases.iter().map(|a| (*a).to_owned()).collect(),
        granted,
        available: true,
    }
}

fn resolved(id: u128) -> Resolution {
    Resolution::Resolved(ResolvedModel {
        group: mg(id),
        captured: None,
    })
}

#[test]
fn resolution_order() {
    let caller = org(1);
    let other = org(2);
    let team_aliases = BTreeMap::from([("gpt-4o".to_owned(), mg(10))]);
    let none = BTreeMap::new();

    // team alias beats every candidate with the same name
    let c = [
        candidate(20, Some(caller), "gpt-4o", &[], true),
        candidate(10, Some(caller), "azure-gpt", &[], false),
    ];
    assert_eq!(
        resolve_model_group("gpt-4o", &team_aliases, caller, &c, &[]),
        resolved(10)
    );
    // the alias target must be visible to the caller: another org's private group, an
    // ungranted global group and an unknown group all resolve to nothing (no fall-through)
    for target in [
        candidate(10, Some(other), "azure-gpt", &[], true),
        candidate(10, None, "azure-gpt", &[], false),
        candidate(11, None, "azure-gpt", &[], true),
    ] {
        let c = [candidate(20, Some(caller), "gpt-4o", &[], true), target];
        assert_eq!(
            resolve_model_group("gpt-4o", &team_aliases, caller, &c, &[]),
            Resolution::NotFound
        );
    }
    let c = [candidate(10, None, "azure-gpt", &[], true)];
    assert_eq!(
        resolve_model_group("gpt-4o", &team_aliases, caller, &c, &[]),
        resolved(10)
    );
    // private beats global of the same name
    let c = [
        candidate(30, None, "gpt-4o", &[], true),
        candidate(31, Some(caller), "gpt-4o", &[], false),
    ];
    assert_eq!(
        resolve_model_group("gpt-4o", &none, caller, &c, &[]),
        resolved(31)
    );
    // another org's private group is never visible
    let c = [candidate(32, Some(other), "gpt-4o", &[], true)];
    assert_eq!(
        resolve_model_group("gpt-4o", &none, caller, &c, &[]),
        Resolution::NotFound
    );
    // ungranted global is invisible, granted global resolves
    let c = [candidate(33, None, "gpt-4o", &[], false)];
    assert_eq!(
        resolve_model_group("gpt-4o", &none, caller, &c, &[]),
        Resolution::NotFound
    );
    let c = [candidate(34, None, "gpt-4o", &[], true)];
    assert_eq!(
        resolve_model_group("gpt-4o", &none, caller, &c, &[]),
        resolved(34)
    );
    // alias of a granted global, alias of a private group
    let c = [candidate(35, None, "gpt-4o-2024", &["gpt-4o"], true)];
    assert_eq!(
        resolve_model_group("gpt-4o", &none, caller, &c, &[]),
        resolved(35)
    );
    let c = [candidate(36, Some(caller), "internal", &["gpt-4o"], false)];
    assert_eq!(
        resolve_model_group("gpt-4o", &none, caller, &c, &[]),
        resolved(36)
    );
    // within a tier an exact name beats an alias
    let c = [
        candidate(37, None, "x", &["gpt-4o"], true),
        candidate(38, None, "gpt-4o", &[], true),
    ];
    assert_eq!(
        resolve_model_group("gpt-4o", &none, caller, &c, &[]),
        resolved(38)
    );
    // nothing matches
    assert_eq!(
        resolve_model_group("other", &team_aliases, caller, &c, &[]),
        Resolution::NotFound
    );
}

fn tags(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

fn allowed(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

#[test]
fn tags_require_allowed_except_exclusions() {
    assert_eq!(
        check_request_tags(
            &tags(&["prod", "!beta", "&eu"]),
            &allowed(&["prod", "eu"]),
            &tags(&["team-x"])
        ),
        TagCheck::Accept(tags(&["eu", "prod", "team-x"]))
    );
    assert_eq!(
        check_request_tags(&tags(&["secret"]), &allowed(&["prod"]), &[]),
        TagCheck::Reject {
            tag: "secret".to_owned()
        }
    );
    // duplicates between request and defaults collapse
    assert_eq!(
        check_request_tags(
            &tags(&["prod", "prod"]),
            &allowed(&["prod"]),
            &tags(&["prod"])
        ),
        TagCheck::Accept(tags(&["prod"]))
    );
}

#[test]
fn tag_names_must_not_contain_the_account_id_joiner() {
    assert_eq!(validate_tag_name("a|b"), Err(TagNameError::ContainsPipe));
    assert_eq!(validate_tag_name(""), Err(TagNameError::Empty));
    assert_eq!(validate_tag_name("prod"), Ok(()));
    assert_eq!(
        check_request_tags(&tags(&["a|b"]), &allowed(&["a|b"]), &[]),
        TagCheck::Reject {
            tag: "a|b".to_owned()
        }
    );
    assert_eq!(
        check_request_tags(&tags(&["&"]), &allowed(&[""]), &[]),
        TagCheck::Reject {
            tag: "&".to_owned()
        }
    );
    assert_eq!(
        check_request_tags(&[], &allowed(&[]), &tags(&["x|y"])),
        TagCheck::Reject {
            tag: "x|y".to_owned()
        }
    );
}

fn ids() -> RequestIdentities {
    RequestIdentities {
        header: None,
        body_user: None,
        anthropic_user_id: None,
        safety_identifier: None,
    }
}

#[test]
fn end_user_defaults_ignore_metadata_user_id() {
    let mut r = ids();
    r.anthropic_user_id = Some("meta".to_owned());
    assert_eq!(pick_end_user(&DEFAULT_SOURCES, &r), None);

    r.header = Some("h".to_owned());
    r.body_user = Some("b".to_owned());
    assert_eq!(
        pick_end_user(&DEFAULT_SOURCES, &r),
        EndUserRef::new("h").ok()
    );
    // an empty value falls through to the next source
    r.header = Some(String::new());
    assert_eq!(
        pick_end_user(&DEFAULT_SOURCES, &r),
        EndUserRef::new("b").ok()
    );
    // configured sources decide the order and the fields
    r.safety_identifier = Some("s".to_owned());
    assert_eq!(
        pick_end_user(
            &[
                EndUserSource::SafetyIdentifier,
                EndUserSource::AnthropicMetadataUserId
            ],
            &r
        ),
        EndUserRef::new("s").ok()
    );
    assert_eq!(
        pick_end_user(&[EndUserSource::AnthropicMetadataUserId], &r),
        EndUserRef::new("meta").ok()
    );
    assert_eq!(pick_end_user(&[], &r), None);
}

fn dec(s: &str) -> Decimal {
    Decimal::from_str_exact(s).unwrap()
}

#[test]
fn priority_shares_normalize_like_v3() {
    let raw = BTreeMap::from([("high".to_owned(), dec("0.9"))]);
    let n = normalize_shares(&raw, dec("0.25"));
    assert_eq!(n["high"].round_dp(4), dec("0.7826"));
    assert_eq!(n[DEFAULT_CLASS].round_dp(4), dec("0.2174"));
    // within 1: unchanged
    let raw = BTreeMap::from([("high".to_owned(), dec("0.5"))]);
    let n = normalize_shares(&raw, dec("0.25"));
    assert_eq!(n["high"], dec("0.5"));
    assert_eq!(n[DEFAULT_CLASS], dec("0.25"));
    // an explicit default class is not counted twice
    let raw = BTreeMap::from([(DEFAULT_CLASS.to_owned(), dec("0.4"))]);
    assert_eq!(
        normalize_shares(&raw, dec("0.25"))[DEFAULT_CLASS],
        dec("0.4")
    );
}

#[test]
fn saturation_and_class_limit() {
    // 600 of 1000 in a minute window: used_scaled = 600 x 60_000
    assert_eq!(
        saturation(600 * 60_000, 1000, WindowSpec::MINUTE),
        dec("0.6")
    );
    assert_eq!(saturation(0, 1000, WindowSpec::MINUTE), Decimal::ZERO);
    // degenerate inputs read as saturated
    assert_eq!(saturation(1, 0, WindowSpec::MINUTE), Decimal::ONE);
    assert_eq!(saturation(1, 10, WindowSpec { length_ms: 0 }), Decimal::ONE);
    assert_eq!(saturation(u128::MAX, 10, WindowSpec::MINUTE), Decimal::ONE);

    assert_eq!(class_limit(1000, dec("0.2174")), 217);
    assert_eq!(class_limit(1000, dec("1")), 1000);
    assert_eq!(class_limit(1000, dec("-0.5")), 0);
    assert_eq!(class_limit(1000, Decimal::MAX), 0);
    assert_eq!(class_limit(u64::MAX, Decimal::MAX), 0);
}

#[test]
fn header_can_only_downgrade() {
    let shares = BTreeMap::from([
        ("high".to_owned(), dec("0.6")),
        ("mid".to_owned(), dec("0.2")),
        ("low".to_owned(), dec("0.2")),
        (DEFAULT_CLASS.to_owned(), dec("0.1")),
    ]);
    let all = allowed(&["high", "mid", "low", "ghost", DEFAULT_CLASS]);
    let class = |team, key, header, allowed: &BTreeSet<String>| {
        effective_class(team, key, header, allowed, &shares)
    };
    let some = |s: &str| Some(s.to_owned());
    // downgrade applies, team beats key as the base
    assert_eq!(
        class(Some("high"), Some("low"), Some("low"), &all),
        some("low")
    );
    // upgrade attempt ignored
    assert_eq!(class(None, Some("low"), Some("high"), &all), some("low"));
    assert_eq!(class(Some("low"), None, Some("high"), &all), some("low"));
    // equal share applies
    assert_eq!(class(Some("mid"), None, Some("low"), &all), some("low"));
    // unknown class, class outside key_allowed, unknown base: header ignored
    assert_eq!(class(Some("high"), None, Some("nope"), &all), some("high"));
    assert_eq!(class(Some("high"), None, Some("ghost"), &all), some("high"));
    assert_eq!(
        class(Some("high"), None, Some("low"), &allowed(&["mid"])),
        some("high")
    );
    assert_eq!(
        class(Some("unlisted"), None, Some("low"), &all),
        some("unlisted")
    );
    // no team or key class: base is the default class
    assert_eq!(class(None, None, Some("low"), &all), None);
    assert_eq!(
        class(None, None, Some(DEFAULT_CLASS), &all),
        some(DEFAULT_CLASS)
    );
    assert_eq!(class(None, None, None, &all), None);
    assert_eq!(
        effective_class(None, None, Some("low"), &all, &BTreeMap::new()),
        None
    );
}

#[test]
fn ptu_share_exceeded() {
    assert_eq!(ptu_share_check(250, 1000, dec("0.25")), Ok(()));
    let exceeded = PtuShareExceeded {
        estimate: 251,
        allowed: 250,
    };
    assert_eq!(ptu_share_check(251, 1000, dec("0.25")), Err(exceeded));
    assert!(exceeded.to_string().contains("251"));
}

fn usage(kind: ScopeKind, id: &str, lr: u64, rr: u64) -> ScopeUsage {
    ScopeUsage {
        scope: LimitScope::owner(kind, id),
        limit_requests: Some(lr),
        remaining_requests: Some(rr),
        limit_tokens: None,
        remaining_tokens: None,
        reset_ms: Some(1500),
    }
}

fn header<'a>(h: &'a [(String, String)], name: &str) -> Option<&'a str> {
    h.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
}

#[test]
fn headers_render_tightest_and_v3_names() {
    let usages = [
        usage(ScopeKind::Key, "k", 10, 5),
        usage(ScopeKind::Team, "t", 100, 2),
    ];
    let h = render(&usages, true);
    assert_eq!(
        header(&h.generic, "x-ratelimit-remaining-requests"),
        Some("2")
    );
    assert_eq!(
        header(&h.generic, "x-ratelimit-limit-requests"),
        Some("100")
    );
    assert_eq!(
        header(&h.generic, "x-ratelimit-reset-requests"),
        Some("1500ms")
    );
    assert_eq!(header(&h.generic, "x-ratelimit-remaining-tokens"), None);
    assert_eq!(
        header(&h.per_scope, "x-ratelimit-api_key-remaining-requests"),
        Some("5")
    );
    assert_eq!(
        header(&h.per_scope, "x-ratelimit-api_key-limit-requests"),
        Some("10")
    );
    assert_eq!(
        header(&h.per_scope, "x-ratelimit-team-remaining-requests"),
        Some("2")
    );

    let h = render(&usages, false);
    assert!(h.per_scope.is_empty());
    assert_eq!(h.generic.len(), 3);
    assert!(render(&[], true).generic.is_empty());
}

#[test]
fn headers_cover_tokens_and_model_scopes() {
    let g = mg(1);
    let tokens = ScopeUsage {
        scope: LimitScope::owner(ScopeKind::Team, "t").with_resource(ResourceRef::ModelGroup(g)),
        limit_requests: None,
        remaining_requests: None,
        limit_tokens: Some(1000),
        remaining_tokens: Some(40),
        reset_ms: None,
    };
    let other = ScopeUsage {
        limit_tokens: Some(500),
        remaining_tokens: Some(400),
        scope: LimitScope::owner(ScopeKind::Org, "o"),
        ..tokens.clone()
    };
    let h = render(&[tokens, other], true);
    assert_eq!(
        header(&h.generic, "x-ratelimit-remaining-tokens"),
        Some("40")
    );
    assert_eq!(header(&h.generic, "x-ratelimit-limit-tokens"), Some("1000"));
    assert_eq!(header(&h.generic, "x-ratelimit-reset-tokens"), None);
    assert_eq!(
        header(&h.per_scope, "x-ratelimit-model_per_team-remaining-tokens"),
        Some("40")
    );
    assert_eq!(
        header(&h.per_scope, "x-ratelimit-organization-remaining-tokens"),
        Some("400")
    );
}

#[test]
fn v3_scope_names_are_fixed() {
    for (kind, name) in [
        (ScopeKind::Key, "api_key"),
        (ScopeKind::Project, "project"),
        (ScopeKind::Team, "team"),
        (ScopeKind::Membership, "team_member"),
        (ScopeKind::Org, "organization"),
        (ScopeKind::EndUser, "end_user"),
        (ScopeKind::Tag, "tag"),
        (ScopeKind::ModelGroup, "model_group"),
        (ScopeKind::AgentSession, "agent_session"),
        (ScopeKind::McpServer, "mcp_server"),
        (ScopeKind::ShadowEvalJob, "shadow_eval_job"),
        (ScopeKind::EnqueuedTokens, "enqueued_tokens"),
    ] {
        assert_eq!(v3_scope_name(kind), name);
    }
}

#[test]
fn rate_limit_message_matches_v3_text() {
    let reset: Timestamp = "2026-11-01T00:01:00Z".parse().unwrap();
    let scope = LimitScope::owner(ScopeKind::Key, "key_id_1");
    assert_eq!(
        rate_limit_message(&scope, LimitKind::Requests, 10, 0, reset),
        "Rate limit exceeded for api_key: key_id_1. Limit type: requests. Current limit: 10, Remaining: 0. Limit resets at: 2026-11-01 00:01:00 UTC"
    );
    assert!(
        rate_limit_message(&scope, LimitKind::Tokens, 1, 0, reset).contains("Limit type: tokens.")
    );
    assert!(
        rate_limit_message(&scope, LimitKind::Concurrency, 1, 0, reset)
            .contains("Limit type: concurrency.")
    );
}

#[test]
fn owner_without_budget_or_rate_adds_no_scope() {
    let mut p = principal();
    p.key.as_mut().unwrap().policy = Some(LimitPolicy::default());
    assert_eq!(scope_names(&p, mg(1)), ["team t1", "org o1"]);
    p.key.as_mut().unwrap().policy = None;
    assert_eq!(scope_names(&p, mg(1)), ["team t1", "org o1"]);
}

#[test]
fn per_scope_headers_keep_only_the_tightest_of_equal_names() {
    let usages = [
        usage(ScopeKind::Tag, "a", 10, 5),
        usage(ScopeKind::Tag, "b", 20, 2),
        usage(ScopeKind::Tag, "c", 30, 9),
        usage(ScopeKind::Key, "k", 1, 1),
    ];
    let h = render(&usages, true);
    let names: Vec<&str> = h.per_scope.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "x-ratelimit-tag-limit-requests",
            "x-ratelimit-tag-remaining-requests",
            "x-ratelimit-api_key-limit-requests",
            "x-ratelimit-api_key-remaining-requests",
        ]
    );
    assert_eq!(
        header(&h.per_scope, "x-ratelimit-tag-limit-requests"),
        Some("20")
    );
    assert_eq!(
        header(&h.per_scope, "x-ratelimit-tag-remaining-requests"),
        Some("2")
    );
}

#[test]
fn rate_limit_message_uses_v3_names_and_names_the_resource() {
    let reset: Timestamp = "2026-11-01T00:01:00Z".parse().unwrap();
    let g = mg(1);
    let org_scope = LimitScope::owner(ScopeKind::Org, "o1");
    assert!(
        rate_limit_message(&org_scope, LimitKind::Requests, 1, 0, reset)
            .starts_with("Rate limit exceeded for organization: o1. Limit type")
    );
    let model_scope =
        LimitScope::owner(ScopeKind::Team, "t1").with_resource(ResourceRef::ModelGroup(g));
    assert_eq!(
        rate_limit_message(&model_scope, LimitKind::Tokens, 5, 1, reset),
        format!(
            "Rate limit exceeded for model_per_team: t1 on model_group {g}. Limit type: tokens. Current limit: 5, Remaining: 1. Limit resets at: 2026-11-01 00:01:00 UTC"
        )
    );
}

#[test]
fn group_admission_rejects_shares_outside_zero_to_one() {
    for bad in [
        r#"{"priority_reservation":{"high":1.5}}"#,
        r#"{"priority_reservation":{"high":-0.1}}"#,
        r#"{"default_priority":1.01}"#,
        r#"{"default_priority":-0.5}"#,
    ] {
        assert!(
            serde_json::from_str::<GroupAdmission>(bad).is_err(),
            "{bad}"
        );
    }
    let edge: GroupAdmission =
        serde_json::from_str(r#"{"priority_reservation":{"a":0,"b":1},"default_priority":1}"#)
            .unwrap();
    assert_eq!(edge.default_priority, Decimal::ONE);
}

#[test]
fn saturation_reached_at_is_the_first_saturated_scaled_usage() {
    let minute = WindowSpec::MINUTE;
    assert_eq!(
        saturation_reached_at(1_000, dec("0.5"), minute),
        Some(30_000_000)
    );
    for threshold in ["-0.1", "0", "0.2174", "0.3333", "0.5", "1", "1.5"] {
        let threshold = dec(threshold);
        for capacity in [1, 3, 7, 1_000, 10_000_000_000] {
            let at = saturation_reached_at(capacity, threshold, minute).unwrap();
            for used in [at.saturating_sub(1), at, at + 1] {
                assert_eq!(
                    saturation(used, capacity, minute) >= threshold,
                    used >= at,
                    "capacity {capacity}, threshold {threshold}, used {used}"
                );
            }
        }
        // no capacity reads as fully saturated
        let zero = saturation_reached_at(0, threshold, minute);
        assert_eq!(
            zero,
            (threshold <= Decimal::ONE).then_some(0),
            "{threshold}"
        );
    }
}

#[test]
fn saturation_reached_at_beyond_decimal_range_is_never() {
    let huge = WindowSpec {
        length_ms: u64::MAX,
    };
    assert_eq!(saturation_reached_at(u64::MAX, dec("0.5"), huge), None);
    let wide = WindowSpec {
        length_ms: 4_000_000_000,
    };
    assert_eq!(saturation_reached_at(u64::MAX, dec("1.5"), wide), None);
}

#[test]
fn end_user_policy_is_own_else_org_default() {
    let own = LimitPolicy {
        rate: Some(RateLimits {
            rpm: Some(1),
            ..RateLimits::default()
        }),
        ..LimitPolicy::default()
    };
    let default = LimitPolicy::default();
    assert_eq!(effective_policy(Some(&own), Some(&default)), Some(&own));
    assert_eq!(effective_policy(None, Some(&default)), Some(&default));
    assert_eq!(effective_policy(Some(&own), None), Some(&own));
    assert_eq!(effective_policy(None, None), None);
}

#[test]
fn end_user_policy_version_grows_with_either_row() {
    assert_eq!(policy_version(1, 3), 4);
    assert!(policy_version(2, 3) > policy_version(1, 3));
    assert!(policy_version(1, 4) > policy_version(1, 3));
    assert_eq!(policy_version(u64::MAX, 1), u64::MAX);
}

fn deployment(
    enabled: bool,
    rpm: Option<u64>,
    tpm: Option<u64>,
    ptu: Option<u32>,
) -> DeploymentCapacity {
    DeploymentCapacity {
        enabled,
        rpm,
        tpm,
        ptu_count: ptu,
    }
}

#[test]
fn group_capacity_sums_enabled_deployments_and_is_unknown_when_any_is_undeclared() {
    let d = deployment;
    let group = [
        d(true, Some(100), Some(400), None),
        d(true, Some(50), Some(600), Some(1)),
        // A disabled deployment counts for nothing, declared or not.
        d(false, None, Some(9_000), None),
    ];
    assert_eq!(group_capacity(&group, CapacityDim::Rpm), Some(150));
    assert_eq!(group_capacity(&group, CapacityDim::Tpm), Some(1_000));

    // One enabled deployment without rpm makes rpm unknown; tpm stays known.
    let partial = [
        d(true, Some(100), Some(400), None),
        d(true, None, Some(600), None),
    ];
    assert_eq!(group_capacity(&partial, CapacityDim::Rpm), None);
    assert_eq!(group_capacity(&partial, CapacityDim::Tpm), Some(1_000));

    // No enabled deployment, no deployment at all, or an overflowing sum: unknown.
    assert_eq!(
        group_capacity(&[d(false, Some(1), Some(1), None)], CapacityDim::Tpm),
        None
    );
    assert_eq!(group_capacity(&[], CapacityDim::Rpm), None);
    let huge = [
        d(true, None, Some(u64::MAX), None),
        d(true, None, Some(1), None),
    ];
    assert_eq!(group_capacity(&huge, CapacityDim::Tpm), None);
}

#[test]
fn ptu_capacity_sums_enabled_ptu_deployments_only() {
    let d = deployment;
    let group = [
        d(true, None, Some(600), Some(1)),
        d(true, None, Some(400), Some(2)),
        d(true, None, Some(5_000), None),
        d(false, None, Some(700), Some(1)),
    ];
    assert_eq!(ptu_capacity(&group), Some(1_000));
    // A PTU deployment without tpm: unknown; a group without PTU: no PTU capacity.
    assert_eq!(ptu_capacity(&[d(true, None, None, Some(1))]), None);
    assert_eq!(ptu_capacity(&[d(true, None, Some(5_000), None)]), None);
    assert_eq!(ptu_capacity(&[]), None);
}

/// E-FR-1 ③: a key's allowed and default tags must be allowed by its team and registered.
#[test]
fn key_tags_must_be_team_allowed_and_registered() {
    let team = allowed(&["core", "unregistered"]);
    let registered = allowed(&["core", "finance"]);
    assert_eq!(check_key_tags(&[], &[], &team, &registered), Ok(()));
    assert_eq!(
        check_key_tags(&tags(&["core"]), &tags(&["core"]), &team, &registered),
        Ok(())
    );
    let finance = tags(&["finance"]);
    assert_eq!(
        check_key_tags(&finance, &[], &team, &registered),
        Err("finance")
    );
    assert_eq!(
        check_key_tags(&tags(&["core"]), &finance, &team, &registered),
        Err("finance")
    );
    let unregistered = tags(&["unregistered"]);
    assert_eq!(
        check_key_tags(&unregistered, &[], &team, &registered),
        Err("unregistered")
    );
}

#[test]
fn keyless_facts_expand_scopes_from_team() {
    let mut p = principal();
    p.key = None;
    p.project = Some(facts(ScopeKind::Project, "p1", Some(rpm_policy(1))));
    p.membership = Some(facts(ScopeKind::Membership, "m1", Some(rpm_policy(1))));
    p.end_user = Some(facts(ScopeKind::EndUser, "e1", Some(rpm_policy(1))));
    p.tags = vec![facts(ScopeKind::Tag, "a", Some(rpm_policy(1)))];
    assert_eq!(
        scope_names(&p, mg(1)),
        [
            "project p1",
            "team t1",
            "membership m1",
            "org o1",
            "end_user e1",
            "tag a"
        ]
    );
    p.project = None;
    p.membership = None;
    p.end_user = None;
    p.tags = Vec::new();
    assert_eq!(scope_names(&p, mg(1)), ["team t1", "org o1"]);
    p.team.allowed_models = models(&[mg(2)]);
    assert_eq!(
        admission_scopes(&p, mg(1)),
        Err(ScopeRejection::ModelNotAllowed)
    );
}

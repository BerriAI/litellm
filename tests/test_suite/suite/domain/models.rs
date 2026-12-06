use std::collections::BTreeMap;

use litellm_domain::admission::models::{
    Discover, ModelCandidate, ModelGroupKind, PatternError, Resolution, ResolvedModel,
    WildcardCandidate, WildcardPolicy, WildcardPolicyError, conflicting_patterns,
    names_wildcard_group, resolve_model_group, validate_group_name, validate_pattern,
};
use litellm_domain::ids::{ModelGroupId, OrgId};
use ulid::Ulid;

fn mg(n: u128) -> ModelGroupId {
    ModelGroupId::new(Ulid::from(n))
}

fn org(n: u128) -> OrgId {
    OrgId::new(Ulid::from(n))
}

const CALLER: u128 = 1;

fn exact(id: u128, owner: Option<OrgId>, name: &str, granted: bool) -> ModelCandidate {
    ModelCandidate {
        id: mg(id),
        owner_org: owner,
        name: name.to_owned(),
        aliases: Vec::new(),
        granted,
        available: true,
    }
}

fn wild(id: u128, owner: Option<OrgId>, pattern: &str, granted: bool) -> WildcardCandidate {
    WildcardCandidate {
        id: mg(id),
        owner_org: owner,
        pattern: pattern.to_owned(),
        granted,
        available: true,
        policy: WildcardPolicy::default(),
    }
}

fn limited(c: WildcardCandidate, allow: &[&str], deny: &[&str]) -> WildcardCandidate {
    let owned = |l: &[&str]| l.iter().map(|p| (*p).to_owned()).collect();
    WildcardCandidate {
        policy: WildcardPolicy {
            allow: owned(allow),
            deny: owned(deny),
            ..WildcardPolicy::default()
        },
        ..c
    }
}

fn resolve(
    requested: &str,
    exacts: &[ModelCandidate],
    wildcards: &[WildcardCandidate],
) -> Resolution {
    resolve_model_group(requested, &BTreeMap::new(), org(CALLER), exacts, wildcards)
}

fn hit(id: u128, captured: Option<&str>) -> Resolution {
    Resolution::Resolved(ResolvedModel {
        group: mg(id),
        captured: captured.map(str::to_owned),
    })
}

#[test]
fn wildcard_order_private_before_global() {
    let me = Some(org(CALLER));
    let other = Some(org(2));
    let req = "openai/gpt-4o";
    let private_wild = wild(40, me, "openai/*", false);
    let global_wild = wild(50, None, "openai/gpt-*", true);
    // ② and ③ (exact) beat ④ and ⑤ (wildcard)
    let both = [private_wild.clone(), global_wild.clone()];
    assert_eq!(
        resolve(req, &[exact(20, me, req, false)], &both),
        hit(20, None)
    );
    assert_eq!(
        resolve(req, &[exact(30, None, req, true)], &both),
        hit(30, None)
    );
    // ④ beats ⑤ even when the global pattern has the longer prefix
    assert_eq!(resolve(req, &[], &both), hit(40, Some("gpt-4o")));
    // ⑤ only when granted; another organization's private pattern is never visible
    assert_eq!(
        resolve(req, &[], std::slice::from_ref(&global_wild)),
        hit(50, Some("4o"))
    );
    assert_eq!(
        resolve(req, &[], &[wild(51, None, "openai/*", false)]),
        Resolution::NotFound
    );
    assert_eq!(
        resolve(req, &[], &[wild(52, other, "openai/*", true)]),
        Resolution::NotFound
    );
    // invisible exact groups do not shadow a visible wildcard
    let hidden = [exact(31, None, req, false), exact(32, other, req, true)];
    assert_eq!(
        resolve(req, &hidden, std::slice::from_ref(&global_wild)),
        hit(50, Some("4o"))
    );
    // ① the team alias beats every tier
    let aliases = BTreeMap::from([(req.to_owned(), mg(30))]);
    assert_eq!(
        resolve_model_group(
            req,
            &aliases,
            org(CALLER),
            &[exact(30, None, "x", true)],
            &both
        ),
        hit(30, None)
    );
    // a pattern needs a non-empty capture; a pattern without its star never matches
    assert_eq!(resolve("openai/", &[], &both), Resolution::NotFound);
    assert_eq!(
        resolve(req, &[], &[wild(53, me, req, false)]),
        Resolution::NotFound
    );
    assert_eq!(
        resolve("anything", &[], &[wild(54, me, "*", false)]),
        hit(54, Some("anything"))
    );
}

#[test]
fn wildcard_longest_prefix_wins() {
    let me = Some(org(CALLER));
    let tier = [
        wild(1, me, "*", false),
        wild(2, me, "openai/*", false),
        wild(3, me, "openai/gpt-*", false),
    ];
    assert_eq!(resolve("openai/gpt-4o", &[], &tier), hit(3, Some("4o")));
    assert_eq!(resolve("openai/o3", &[], &tier), hit(2, Some("o3")));
    assert_eq!(
        resolve("mistral-large", &[], &tier),
        hit(1, Some("mistral-large"))
    );
    let reversed: Vec<_> = tier.iter().rev().cloned().collect();
    assert_eq!(resolve("openai/gpt-4o", &[], &reversed), hit(3, Some("4o")));
    // equal prefixes are rejected at write time; if both reach resolution the earlier one wins
    let tied = [
        wild(7, None, "openai/*", true),
        wild(8, None, "openai/*", true),
    ];
    assert_eq!(resolve("openai/o3", &[], &tied), hit(7, Some("o3")));
}

#[test]
fn wildcard_deny_excludes() {
    let me = Some(org(CALLER));
    let global = wild(50, None, "openai/*", true);
    let tier = [
        limited(wild(40, me, "openai/*", false), &[], &["gpt-3*"]),
        global.clone(),
    ];
    assert_eq!(
        resolve("openai/gpt-4o", &[], &tier),
        hit(40, Some("gpt-4o"))
    );
    // the first hit stops resolution: a denied model does not fall through to ⑤
    assert_eq!(
        resolve("openai/gpt-3.5-turbo", &[], &tier),
        Resolution::NotFound
    );
    // nor to a shorter prefix in the same tier
    let same_tier = [
        wild(41, me, "openai/*", false),
        limited(wild(42, me, "openai/gpt-*", false), &[], &["3*"]),
    ];
    assert_eq!(
        resolve("openai/gpt-3.5", &[], &same_tier),
        Resolution::NotFound
    );
    assert_eq!(
        resolve("openai/gpt-4o", &[], &same_tier),
        hit(42, Some("4o"))
    );
    // allow narrows to its patterns (a star-less entry is one exact model); deny beats allow
    let allow = [limited(global, &["gpt-*", "o3"], &["gpt-3*"])];
    assert_eq!(
        resolve("openai/gpt-4o", &[], &allow),
        hit(50, Some("gpt-4o"))
    );
    assert_eq!(resolve("openai/o3", &[], &allow), hit(50, Some("o3")));
    assert_eq!(resolve("openai/o3-mini", &[], &allow), Resolution::NotFound);
    assert_eq!(resolve("openai/davinci", &[], &allow), Resolution::NotFound);
    assert_eq!(resolve("openai/gpt-3.5", &[], &allow), Resolution::NotFound);
}

/// Design A.3.13.1 row "`model` 逗号分隔（批量多模型）": refused. A comma-separated name is
/// never one group, not through the exact tiers and not through a wildcard whose `*` would
/// otherwise capture the comma and send "gpt-4o,openai/o3" upstream as one model.
#[test]
fn a_comma_separated_model_resolves_to_no_group_even_under_a_matching_wildcard() {
    let me = Some(org(CALLER));
    let exacts = [exact(10, me, "a", false), exact(11, None, "b", true)];
    let wildcards = [
        wild(20, me, "openai/*", false),
        wild(21, None, "*", true),
    ];
    for requested in [
        "a,b",
        "a, b",
        "openai/gpt-4o,openai/o3",
        "openai/gpt-4o,",
        ",openai/gpt-4o",
    ] {
        assert_eq!(
            resolve(requested, &exacts, &wildcards),
            Resolution::NotFound,
            "{requested}"
        );
    }
    // each name alone still resolves, so the refusal is the comma's
    assert_eq!(resolve("a", &exacts, &wildcards), hit(10, None));
    assert_eq!(
        resolve("openai/gpt-4o", &exacts, &wildcards),
        hit(20, Some("gpt-4o"))
    );
}

#[test]
fn pattern_validation_single_trailing_star() {
    for ok in ["openai/*", "claude-*", "*", "accounts/fireworks/models/*"] {
        assert_eq!(validate_pattern(ok), Ok(()), "{ok}");
    }
    for (bad, err) in [
        ("openai", PatternError::MissingTrailingStar),
        ("", PatternError::MissingTrailingStar),
        ("*a", PatternError::InteriorStar),
        ("a**", PatternError::InteriorStar),
        ("a*b*", PatternError::InteriorStar),
        ("**", PatternError::InteriorStar),
    ] {
        assert_eq!(validate_pattern(bad), Err(err), "{bad}");
    }
    assert!(conflicting_patterns("openai/*", "openai/*"));
    assert!(conflicting_patterns("*", "*"));
    assert!(!conflicting_patterns("openai/*", "openai/gpt-*"));
    assert!(!conflicting_patterns("a*", "b*"));
}

#[test]
fn alias_to_deleted_group_does_not_fall_through() {
    let me = Some(org(CALLER));
    let aliases = BTreeMap::from([("gpt-4o".to_owned(), mg(99))]);
    let exacts = [exact(20, me, "gpt-4o", false)];
    let wildcards = [wild(40, me, "*", false)];
    assert_eq!(
        resolve_model_group("gpt-4o", &aliases, org(CALLER), &exacts, &wildcards),
        Resolution::NotFound
    );
    // an alias names an exact group; pointing it at a wildcard group yields no capture
    let to_wildcard = BTreeMap::from([("gpt-4o".to_owned(), mg(40))]);
    assert_eq!(
        resolve_model_group("gpt-4o", &to_wildcard, org(CALLER), &exacts, &wildcards),
        Resolution::NotFound
    );
}

#[test]
fn wildcard_policy_json_defaults_and_names() {
    let d: WildcardPolicy = serde_json::from_str("{}").unwrap();
    assert_eq!(d, WildcardPolicy::default());
    assert_eq!(d.discover, Discover::Catalog);
    assert!(d.allow.is_empty() && d.deny.is_empty());
    let p: WildcardPolicy = serde_json::from_str(
        r#"{"allow":["gpt-*"],"deny":["gpt-3*"],"unknown_model_policy":"catalog_only","discover":"provider_api"}"#,
    )
    .unwrap();
    assert_eq!(p.allow, vec!["gpt-*".to_owned()]);
    assert_eq!(p.deny, vec!["gpt-3*".to_owned()]);
    assert_eq!(p.discover, Discover::ProviderApi);
    assert_eq!(
        serde_json::from_str::<Discover>(r#""both""#).unwrap(),
        Discover::Both
    );
    assert_eq!(
        serde_json::from_value::<WildcardPolicy>(serde_json::to_value(&p).unwrap()).unwrap(),
        p
    );
    assert!(serde_json::from_str::<WildcardPolicy>(r#"{"allowed":[]}"#).is_err());
}

/// User ruling 2026-12-06 removed `allow_unpriced`: a stored or configured policy that still names
/// it is refused with an error that names the replacement, and the written form of a policy never
/// carries the key.
#[test]
fn a_wildcard_policy_naming_allow_unpriced_is_refused_with_the_replacement_named() {
    let refused = serde_json::from_str::<WildcardPolicy>(
        r#"{"allow":["gpt-*"],"unknown_model_policy":"allow_unpriced"}"#,
    )
    .unwrap_err()
    .to_string();
    assert!(
        refused.contains(&WildcardPolicyError::AllowUnpricedRemoved.to_string()),
        "{refused}"
    );
    assert!(refused.contains("custom price"), "{refused}");
    assert!(refused.contains("explicit 0.0"), "{refused}");
    let unknown = serde_json::from_str::<WildcardPolicy>(r#"{"unknown_model_policy":"anything"}"#)
        .unwrap_err()
        .to_string();
    assert!(unknown.contains("catalog_only"), "{unknown}");
    let written = serde_json::to_value(WildcardPolicy::default()).unwrap();
    assert!(written.get("unknown_model_policy").is_none(), "{written}");
}

#[test]
fn wildcard_policy_entries_reject_interior_star() {
    let policy = |allow: &[&str], deny: &[&str]| WildcardPolicy {
        allow: allow.iter().map(|s| (*s).to_owned()).collect(),
        deny: deny.iter().map(|s| (*s).to_owned()).collect(),
        ..WildcardPolicy::default()
    };
    assert_eq!(
        policy(&["gpt-4o", "gpt-4o-*", "*"], &["o1"]).validate(),
        Ok(())
    );
    assert_eq!(
        policy(&["gpt-*-mini"], &[]).validate(),
        Err(PatternError::InteriorStar)
    );
    assert_eq!(
        policy(&[], &["*-preview*"]).validate(),
        Err(PatternError::InteriorStar)
    );
    assert_eq!(
        policy(&["gpt-4o", ""], &[]).validate(),
        Err(PatternError::EmptyEntry)
    );
}

#[test]
fn group_name_matches_its_kind() {
    assert_eq!(
        validate_group_name(ModelGroupKind::Wildcard, "openai/*"),
        Ok(())
    );
    assert_eq!(
        validate_group_name(ModelGroupKind::Wildcard, "openai/gpt-*-mini"),
        Err(PatternError::InteriorStar)
    );
    assert_eq!(
        validate_group_name(ModelGroupKind::Wildcard, "gpt-4o"),
        Err(PatternError::MissingTrailingStar)
    );
    assert_eq!(validate_group_name(ModelGroupKind::Exact, "gpt-4o"), Ok(()));
    assert_eq!(
        validate_group_name(ModelGroupKind::Exact, "gpt-4o*"),
        Err(PatternError::StarInExactName)
    );
    assert!(names_wildcard_group("openai/*"));
    assert!(!names_wildcard_group("gpt-4o"));
    for kind in [ModelGroupKind::Exact, ModelGroupKind::Wildcard] {
        assert_eq!(kind.name().parse::<ModelGroupKind>(), Ok(kind));
    }
    assert_eq!(ModelGroupKind::Wildcard.name(), "wildcard");
}

fn down(c: ModelCandidate) -> ModelCandidate {
    ModelCandidate {
        available: false,
        ..c
    }
}

#[test]
fn unavailable_group_stops_resolution_without_fall_through() {
    let me = Some(org(CALLER));
    let wildcards = [wild(40, None, "*", true)];
    // an isolated private group keeps its name: no fallback to the global group or a wildcard
    let exacts = [
        down(exact(10, me, "gpt-4o", false)),
        exact(20, None, "gpt-4o", true),
    ];
    assert_eq!(
        resolve("gpt-4o", &exacts, &wildcards),
        Resolution::Unavailable(mg(10))
    );
    // an isolated global group shadows the wildcard tiers below it
    let exacts = [down(exact(20, None, "gpt-4o", true))];
    assert_eq!(
        resolve("gpt-4o", &exacts, &wildcards),
        Resolution::Unavailable(mg(20))
    );
    // a team alias to an isolated group stops there too
    let aliases = BTreeMap::from([("fast".to_owned(), mg(10))]);
    let exacts = [
        down(exact(10, me, "gpt-4o", false)),
        exact(20, None, "fast", true),
    ];
    assert_eq!(
        resolve_model_group("fast", &aliases, org(CALLER), &exacts, &wildcards),
        Resolution::Unavailable(mg(10))
    );
    // an isolated wildcard group answers for its pattern
    let down_wild = [
        WildcardCandidate {
            available: false,
            ..wild(41, me, "openai/*", false)
        },
        wild(42, None, "openai/*", true),
    ];
    assert_eq!(
        resolve("openai/gpt-4o", &[], &down_wild),
        Resolution::Unavailable(mg(41))
    );
    // an invisible isolated group is not a hit
    let exacts = [
        down(exact(10, None, "gpt-4o", false)),
        exact(20, me, "other", false),
    ];
    assert_eq!(resolve("gpt-4o", &exacts, &[]), Resolution::NotFound);
}

#[test]
fn resolution_names_its_group() {
    assert_eq!(hit(7, None).group(), Some(mg(7)));
    assert_eq!(Resolution::Unavailable(mg(8)).group(), Some(mg(8)));
    assert_eq!(Resolution::NotFound.group(), None);
}

#[test]
fn agent_model_prefix_is_removed_once_and_only_at_the_start() {
    use litellm_domain::admission::models::strip_agent_model_prefix;
    assert_eq!(strip_agent_model_prefix("litellm_agent/gpt-4o"), "gpt-4o");
    assert_eq!(strip_agent_model_prefix("gpt-4o"), "gpt-4o");
    assert_eq!(
        strip_agent_model_prefix("litellm_agent/litellm_agent/gpt-4o"),
        "litellm_agent/gpt-4o",
        "one prefix goes, never two"
    );
    for untouched in [
        "x/litellm_agent/gpt-4o",
        "litellm_agent",
        "LITELLM_AGENT/gpt-4o",
    ] {
        assert_eq!(strip_agent_model_prefix(untouched), untouched);
    }
    assert_eq!(strip_agent_model_prefix("litellm_agent/"), "");
}

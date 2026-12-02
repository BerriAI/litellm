//! Tag routing (design §8.24.8): the pure filter and the tag trust that decides what may be named.

use std::collections::BTreeSet;

use litellm_domain::admission::tags::{TagCheck, check_request_tags};
use litellm_domain::router::tag_filter::{TagCfg, TagError, TagFacts, TagRequest, select};

fn deployment(tags: &[&str]) -> TagFacts {
    TagFacts {
        tags: tags.iter().map(|t| (*t).to_owned()).collect(),
        ..TagFacts::default()
    }
}

fn request(tags: &[&str]) -> TagRequest {
    TagRequest {
        requested: tags.iter().map(|t| (*t).to_owned()).collect(),
        enable_tag_filtering: Some(true),
        ..TagRequest::default()
    }
}

fn group() -> Vec<TagFacts> {
    vec![
        deployment(&["gold", "eu"]),
        deployment(&["silver"]),
        deployment(&["gold", "us"]),
        deployment(&["default"]),
    ]
}

#[test]
fn table_for_exclude_require_positive_match_any_and_subset_modes() {
    let any = TagCfg::default();
    let strict = TagCfg {
        match_any: false,
        ..TagCfg::default()
    };
    let cases: [(&[&str], &TagCfg, &[usize]); 7] = [
        (&["gold"], &any, &[0, 2]),
        (&["gold", "silver"], &any, &[0, 1, 2]),
        (&["gold", "eu"], &strict, &[0]),
        (&["gold", "silver"], &strict, &[3]),
        (&["!eu", "gold"], &any, &[2]),
        (&["&us", "gold"], &any, &[2]),
        (&["&eu", "&us"], &any, &[3]),
    ];
    for (tags, cfg, expected) in cases {
        assert_eq!(
            select(&group(), &request(tags), cfg).unwrap(),
            expected,
            "{tags:?}"
        );
    }
}

#[test]
fn enable_flag_in_request_cannot_be_turned_off_by_a_false_request_value() {
    let off = TagRequest {
        enable_tag_filtering: Some(false),
        requested: vec!["gold".to_owned()],
        ..TagRequest::default()
    };
    // Nothing enables filtering: every deployment stays.
    assert_eq!(
        select(&group(), &off, &TagCfg::default()).unwrap(),
        vec![0, 1, 2, 3]
    );
    // A deployment that enables it for its group wins over the request's false.
    let mut enabled = group();
    enabled[1].enable_tag_filtering = true;
    assert_eq!(
        select(&enabled, &off, &TagCfg::default()).unwrap(),
        vec![0, 2]
    );
    // So does the router switch.
    let router = TagCfg {
        router_enabled: true,
        ..TagCfg::default()
    };
    assert_eq!(select(&group(), &off, &router).unwrap(), vec![0, 2]);
}

#[test]
fn regex_fallback_matches_user_agent_and_strict_mode_skips_tagged_deployments() {
    let mut cands = vec![deployment(&["silver"]), deployment(&[])];
    for cand in &mut cands {
        cand.tag_regex = vec!["curl/.*".to_owned()];
    }
    let mut req = request(&["gold"]);
    req.user_agent = Some("curl/8.1".to_owned());
    // Any mode: both deployments match through the pattern.
    assert_eq!(
        select(&cands, &req, &TagCfg::default()).unwrap(),
        vec![0, 1]
    );
    // Strict mode: the deployment with an ordinary tag does not take the regex path.
    let strict = TagCfg {
        match_any: false,
        ..TagCfg::default()
    };
    assert_eq!(select(&cands, &req, &strict).unwrap(), vec![1]);
    // Another user agent matches nothing.
    req.user_agent = Some("firefox".to_owned());
    assert_eq!(
        select(&cands, &req, &TagCfg::default()),
        Err(TagError::NoDeploymentsWithTagRouting)
    );
}

#[test]
fn no_match_uses_default_then_allow_fail_open_else_error() {
    let req = request(&["platinum"]);
    assert_eq!(select(&group(), &req, &TagCfg::default()).unwrap(), vec![3]);
    let no_default = vec![deployment(&["gold"]), deployment(&["silver"])];
    assert_eq!(
        select(&no_default, &req, &TagCfg::default()),
        Err(TagError::NoDeploymentsWithTagRouting)
    );
    let mut open = no_default;
    open[1].allow_fail_open = true;
    assert_eq!(select(&open, &req, &TagCfg::default()).unwrap(), vec![0, 1]);
}

#[test]
fn fail_open_pool_obeys_only_inherited_constraints() {
    let mut cands = vec![
        deployment(&["gold", "team-a"]),
        deployment(&["silver", "team-b"]),
    ];
    cands[0].allow_fail_open = true;
    let req = TagRequest {
        requested: vec!["platinum".to_owned(), "!team-a".to_owned()],
        inherited: vec!["team-a".to_owned()],
        enable_tag_filtering: Some(true),
        ..TagRequest::default()
    };
    // The request's own constraints (`platinum`, `!team-a`) are dropped; the inherited tag stays.
    // `team-a` is positive too, so the first deployment already matches... except it is excluded:
    // the exclusion belongs to the request, so only the fail-open pool is looked at.
    let pool = select(&cands, &req, &TagCfg::default());
    assert_eq!(pool.unwrap(), vec![0]);
}

#[test]
fn prefix_mode_ignores_unprefixed_request_tags_but_keeps_inherited_tags() {
    let cfg = TagCfg {
        prefix: Some("route:".to_owned()),
        ..TagCfg::default()
    };
    let cands = vec![
        deployment(&["route:a"]),
        deployment(&["route:b"]),
        deployment(&["gold", "default"]),
    ];
    // `gold` does not carry the prefix and is ignored; the prefixed tag routes.
    let req = request(&["gold", "route:a"]);
    assert_eq!(select(&cands, &req, &cfg).unwrap(), vec![0]);
    // Only unprefixed request tags: nothing takes part, the default deployment serves.
    assert_eq!(select(&cands, &request(&["gold"]), &cfg).unwrap(), vec![2]);
    // An inherited tag always takes part.
    let mut inherited = request(&["gold"]);
    inherited.inherited = vec!["route:b".to_owned()];
    assert_eq!(select(&cands, &inherited, &cfg).unwrap(), vec![1]);
}

#[test]
fn a_request_without_tags_takes_default_deployments_else_everything() {
    let req = request(&[]);
    assert_eq!(select(&group(), &req, &TagCfg::default()).unwrap(), vec![3]);
    let plain = vec![deployment(&["gold"]), deployment(&["silver"])];
    assert_eq!(
        select(
            &plain,
            &req,
            &TagCfg {
                router_enabled: true,
                ..TagCfg::default()
            }
        )
        .unwrap(),
        vec![0, 1]
    );
}

fn allowed(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

#[test]
fn tag_outside_allowed_tags_is_400_but_negated_tag_is_exempt() {
    let requested = |tags: &[&str]| tags.iter().map(|t| (*t).to_owned()).collect::<Vec<_>>();
    assert_eq!(
        check_request_tags(&requested(&["secret"]), &allowed(&["gold"]), &[]),
        TagCheck::Reject {
            tag: "secret".to_owned()
        }
    );
    assert_eq!(
        check_request_tags(&requested(&["&secret"]), &allowed(&["gold"]), &[]),
        TagCheck::Reject {
            tag: "&secret".to_owned()
        }
    );
    assert_eq!(
        check_request_tags(&requested(&["!secret", "gold"]), &allowed(&["gold"]), &[]),
        TagCheck::Accept(vec!["gold".to_owned()])
    );
}

#[test]
fn negated_tags_do_not_count_toward_tag_budget_billing() {
    let requested = vec!["!gold".to_owned(), "&silver".to_owned(), "eu".to_owned()];
    assert_eq!(
        check_request_tags(&requested, &allowed(&["silver", "eu"]), &[]),
        TagCheck::Accept(vec!["eu".to_owned(), "silver".to_owned()])
    );
}

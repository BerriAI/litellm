use std::collections::BTreeMap;
use std::time::Duration;

use litellm_domain::UnknownVariant;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::fallback::{
    FallbackKind, budget_chain, fallback_chain, opens_budget_chain,
};
use litellm_domain::router::retry::{RetryPolicy, next_delay};
use litellm_domain::router::timeouts::{RequestBudget, budget_allows, request_budget};
use litellm_domain::router::unavailable::{Unavailable, all_unavailable};
use litellm_domain::router::{FallbackPolicy, UpstreamErrorClass};
use ulid::Ulid;

const NO_JITTER: u16 = 1000;

fn ms(n: u64) -> Option<Duration> {
    Some(Duration::from_millis(n))
}

fn policy() -> RetryPolicy {
    RetryPolicy {
        per_class: BTreeMap::from([
            (UpstreamErrorClass::Server, 10),
            (UpstreamErrorClass::RateLimited, 2),
        ]),
        base_ms: 500,
        max_ms: 8_000,
    }
}

#[test]
fn backoff_exponential_with_cap_and_jitter() {
    let p = policy();
    let s = UpstreamErrorClass::Server;
    let plain: Vec<_> = (0..7)
        .map(|a| next_delay(&p, s, a, None, NO_JITTER))
        .collect();
    assert_eq!(
        plain,
        [
            ms(500),
            ms(1_000),
            ms(2_000),
            ms(4_000),
            ms(8_000),
            ms(8_000),
            ms(8_000)
        ]
    );
    // factor = jitter_permille / 1000, the draw is clamped to 2000 (at most double)
    assert_eq!(next_delay(&p, s, 1, None, 0), ms(0));
    assert_eq!(next_delay(&p, s, 1, None, 750), ms(750));
    assert_eq!(next_delay(&p, s, 1, None, 1_250), ms(1_250));
    assert_eq!(next_delay(&p, s, 1, None, 2_000), ms(2_000));
    assert_eq!(next_delay(&p, s, 1, None, u16::MAX), ms(2_000));
    // jitter scales the capped delay
    assert_eq!(next_delay(&p, s, 9, None, 1_500), ms(12_000));
    assert_eq!(next_delay(&p, s, 9, None, 500), ms(4_000));
    // the class budget: `attempt` retries already made
    let r = UpstreamErrorClass::RateLimited;
    assert_eq!(next_delay(&p, r, 1, None, NO_JITTER), ms(1_000));
    assert_eq!(next_delay(&p, r, 2, None, NO_JITTER), None);
    assert_eq!(next_delay(&p, s, 10, None, NO_JITTER), None);
    assert_eq!(
        next_delay(&p, UpstreamErrorClass::Auth, 0, None, NO_JITTER),
        None
    );
    // exponent and products saturate instead of wrapping
    let unlimited = |base_ms, max_ms| RetryPolicy {
        per_class: BTreeMap::from([(s, u32::MAX)]),
        base_ms,
        max_ms,
    };
    assert_eq!(
        next_delay(&unlimited(500, 8_000), s, 64, None, NO_JITTER),
        ms(8_000)
    );
    assert_eq!(
        next_delay(&unlimited(500, 8_000), s, 200, None, NO_JITTER),
        ms(8_000)
    );
    assert_eq!(
        next_delay(&unlimited(u64::MAX, u64::MAX), s, 3, None, 2_000),
        ms(u64::MAX)
    );
    // a cap below the base still caps
    assert_eq!(
        next_delay(&unlimited(500, 100), s, 0, None, NO_JITTER),
        ms(100)
    );
}

#[test]
fn retry_after_wins_over_backoff() {
    let p = policy();
    let s = UpstreamErrorClass::Server;
    let ten_s = Some(Duration::from_secs(10));
    // a longer Retry-After replaces the backoff, whatever the jitter
    assert_eq!(next_delay(&p, s, 0, ten_s, NO_JITTER), ten_s);
    assert_eq!(next_delay(&p, s, 0, ten_s, 2_000), ten_s);
    // and is a floor: a shorter one never shortens the backoff
    assert_eq!(next_delay(&p, s, 3, ms(100), NO_JITTER), ms(4_000));
    assert_eq!(next_delay(&p, s, 2, ms(3_000), 2_000), ms(4_000));
    assert_eq!(next_delay(&p, s, 2, ms(3_000), 500), ms(3_000));
    assert_eq!(next_delay(&p, s, 1, ms(0), NO_JITTER), ms(1_000));
    // never past the class retry budget
    assert_eq!(
        next_delay(&p, UpstreamErrorClass::RateLimited, 2, ten_s, NO_JITTER),
        None
    );
    assert_eq!(
        next_delay(&p, UpstreamErrorClass::Auth, 0, ten_s, NO_JITTER),
        None
    );
}

#[test]
fn retry_policy_reads_class_names() {
    let p: RetryPolicy = serde_json::from_str(
        r#"{"per_class":{"server":10,"rate_limited":2},"base_ms":500,"max_ms":8000}"#,
    )
    .unwrap();
    assert_eq!(p, policy());
    assert_eq!(
        serde_json::from_value::<RetryPolicy>(serde_json::to_value(&p).unwrap()).unwrap(),
        p
    );
    assert!(
        serde_json::from_str::<RetryPolicy>(
            r#"{"per_class":{},"base_ms":1,"max_ms":1,"jitter":3}"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<RetryPolicy>(r#"{"per_class":{"teapot":1},"base_ms":1,"max_ms":1}"#)
            .is_err()
    );
}

#[test]
fn budget_stops_retries() {
    assert_eq!(request_budget(10_000, 2), 30_000);
    assert_eq!(request_budget(10_000, 0), 10_000);
    assert_eq!(request_budget(u64::MAX / 2, u32::MAX), u64::MAX);
    let start = 1_000;
    let budget = RequestBudget {
        deadline_ms: start + request_budget(10_000, 2),
    };
    let d = Duration::from_millis;
    assert!(budget_allows(start, budget, d(0)));
    assert!(budget_allows(start, budget, d(29_999)));
    // the next attempt must start before the deadline, not at it
    assert!(!budget_allows(start, budget, d(30_000)));
    assert!(budget_allows(25_000, budget, d(5_999)));
    assert!(!budget_allows(25_000, budget, d(6_000)));
    // a partial millisecond counts as a whole one
    assert!(!budget_allows(
        25_000,
        budget,
        Duration::from_nanos(5_999_000_001)
    ));
    assert!(!budget_allows(31_000, budget, d(0)));
    assert!(!budget_allows(40_000, budget, d(0)));
    assert!(!budget_allows(u64::MAX, budget, Duration::MAX));
    let open = RequestBudget {
        deadline_ms: u64::MAX,
    };
    assert!(!budget_allows(u64::MAX - 1, open, d(1)));
    assert!(budget_allows(u64::MAX - 2, open, d(1)));
}

fn mg(n: u128) -> ModelGroupId {
    ModelGroupId::new(Ulid::from(n))
}

#[test]
fn fallback_classified_before_generic() {
    let p = FallbackPolicy {
        generic: vec![mg(1), mg(2), mg(1)],
        context_window: vec![mg(10), mg(2), mg(10)],
        content_policy: vec![mg(20)],
        budget: vec![mg(30), mg(1)],
    };
    use FallbackKind::*;
    // a non-empty classified chain replaces the generic one: no fall-through to generic
    assert_eq!(
        fallback_chain(UpstreamErrorClass::ContextWindow, &p),
        [(ContextWindow, mg(10)), (ContextWindow, mg(2))]
    );
    assert_eq!(
        fallback_chain(UpstreamErrorClass::ContentPolicy, &p),
        [(ContentPolicy, mg(20))]
    );
    // an empty classified chain leaves the generic one
    let empty_classified = FallbackPolicy {
        context_window: Vec::new(),
        ..p.clone()
    };
    assert_eq!(
        fallback_chain(UpstreamErrorClass::ContextWindow, &empty_classified),
        [(Generic, mg(1)), (Generic, mg(2))]
    );
    assert_eq!(
        fallback_chain(UpstreamErrorClass::ContentPolicy, &empty_classified),
        [(ContentPolicy, mg(20))]
    );
    for class in [
        UpstreamErrorClass::RateLimited,
        UpstreamErrorClass::Auth,
        UpstreamErrorClass::PaymentRequired,
        UpstreamErrorClass::NotFound,
        UpstreamErrorClass::Timeout,
        UpstreamErrorClass::Server,
        UpstreamErrorClass::Overloaded,
        UpstreamErrorClass::Connection,
    ] {
        assert_eq!(
            fallback_chain(class, &p),
            [(Generic, mg(1)), (Generic, mg(2))],
            "{class:?}"
        );
    }
    // a provider-rejected request fails the same way on any target
    assert_eq!(fallback_chain(UpstreamErrorClass::BadRequest, &p), []);
    // no classified chain: the generic one alone
    let generic_only = FallbackPolicy {
        generic: vec![mg(1)],
        ..FallbackPolicy::default()
    };
    assert_eq!(
        fallback_chain(UpstreamErrorClass::ContextWindow, &generic_only),
        [(Generic, mg(1))]
    );
    assert_eq!(
        fallback_chain(UpstreamErrorClass::Server, &FallbackPolicy::default()),
        []
    );
}

/// Design §8.3, ruling 126: the budget chain opens on an admission refusal only, so no upstream
/// error ever selects it, and it keeps each group once in its order.
#[test]
fn the_budget_chain_is_never_chosen_by_an_upstream_error_and_keeps_each_group_once() {
    let p = FallbackPolicy {
        budget: vec![mg(30), mg(31), mg(30)],
        ..FallbackPolicy::default()
    };
    assert_eq!(budget_chain(&p), [mg(30), mg(31)]);
    assert_eq!(budget_chain(&FallbackPolicy::default()), []);
    for class in [
        UpstreamErrorClass::BadRequest,
        UpstreamErrorClass::ContextWindow,
        UpstreamErrorClass::ContentPolicy,
        UpstreamErrorClass::RateLimited,
        UpstreamErrorClass::Auth,
        UpstreamErrorClass::PaymentRequired,
        UpstreamErrorClass::NotFound,
        UpstreamErrorClass::Timeout,
        UpstreamErrorClass::Server,
        UpstreamErrorClass::Overloaded,
        UpstreamErrorClass::Connection,
    ] {
        assert_eq!(fallback_chain(class, &p), [], "{class:?}");
    }
}

/// Design §8.3, ruling 126: a refusal of a per-model budget on the requested group, whoever owns
/// it, opens the group's budget chain; an owner's whole budget or another group's does not.
#[test]
fn only_a_budget_on_the_requested_group_itself_opens_its_budget_chain() {
    let group = mg(1);
    let on = |kind: ScopeKind, resource: ModelGroupId| {
        LimitScope::owner(kind, "owner").with_resource(ResourceRef::ModelGroup(resource))
    };
    assert!(opens_budget_chain(&on(ScopeKind::Key, group), group));
    assert!(opens_budget_chain(&on(ScopeKind::Team, group), group));
    assert!(opens_budget_chain(&on(ScopeKind::EndUser, group), group));
    assert!(
        !opens_budget_chain(&LimitScope::owner(ScopeKind::Key, "owner"), group),
        "the key's whole budget"
    );
    assert!(
        !opens_budget_chain(&LimitScope::owner(ScopeKind::Team, "owner"), group),
        "the team's whole budget"
    );
    assert!(
        !opens_budget_chain(&on(ScopeKind::Key, mg(2)), group),
        "another group's budget"
    );
}

#[test]
fn all_unavailable_429_when_all_rate_limited_else_503() {
    let now = 9_000;
    let u = |status, retry_after_s| Unavailable {
        status,
        retry_after_s,
    };
    assert_eq!(all_unavailable(Some(10_001), true, now), u(429, 2));
    assert_eq!(all_unavailable(Some(10_001), false, now), u(503, 2));
    // whole seconds are not rounded up again
    assert_eq!(all_unavailable(Some(11_000), true, now), u(429, 2));
    assert_eq!(all_unavailable(Some(9_001), false, now), u(503, 1));
    assert_eq!(all_unavailable(Some(now), true, now), u(429, 0));
    assert_eq!(all_unavailable(Some(1_000), false, now), u(503, 0));
    assert_eq!(all_unavailable(None, true, now), u(429, 0));
    assert_eq!(all_unavailable(None, false, now), u(503, 0));
    assert_eq!(
        all_unavailable(Some(u64::MAX), true, 0),
        u(429, u64::MAX.div_ceil(1_000))
    );
}

#[test]
fn error_class_names_roundtrip() {
    use UpstreamErrorClass::*;
    let all = [
        RateLimited,
        Auth,
        PaymentRequired,
        NotFound,
        Timeout,
        ContextWindow,
        ContentPolicy,
        BadRequest,
        Server,
        Overloaded,
        Connection,
    ];
    for class in all {
        let want = match class {
            RateLimited => "rate_limited",
            Auth => "auth",
            PaymentRequired => "payment_required",
            NotFound => "not_found",
            Timeout => "timeout",
            ContextWindow => "context_window",
            ContentPolicy => "content_policy",
            BadRequest => "bad_request",
            Server => "server",
            Overloaded => "overloaded",
            Connection => "connection",
        };
        assert_eq!(class.name(), want);
        assert_eq!(want.parse::<UpstreamErrorClass>(), Ok(class));
        assert_eq!(
            serde_json::to_string(&class).unwrap(),
            format!("\"{want}\"")
        );
        assert_eq!(
            serde_json::from_str::<UpstreamErrorClass>(&format!("\"{want}\"")).unwrap(),
            class
        );
    }
    assert_eq!(
        "RateLimited".parse::<UpstreamErrorClass>(),
        Err(UnknownVariant("RateLimited".to_owned()))
    );
}

use std::collections::BTreeSet;
use std::str::FromStr;
use std::time::Duration;

use litellm_domain::billing::{
    ChargePolicy, CredentialSource, OperationRole, SettlementBasis, Slot, UsageOrigin,
};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, EventId, ModelGroupId, OperationId, OrgId, RequestId,
    TeamId,
};
use litellm_domain::integrations::{
    BACKOFF_CAP, EventBody, EventContent, EventKind, IntegrationEvent, IntegrationScope,
    RETRY_AFTER_CAP, backoff, delivers_to,
};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{UsageEvent, UsageEventStatus};
use rust_decimal::Decimal;
use serde_json::json;
use ulid::Ulid;

fn u(n: u64) -> Ulid {
    Ulid::from_parts(n, u128::from(n))
}

fn org(n: u64) -> OrgId {
    OrgId::new(u(n))
}

fn team(n: u64) -> TeamId {
    TeamId::new(u(n))
}

fn key(n: u64) -> ApiKeyId {
    ApiKeyId::new(u(n))
}

fn event(org: Option<OrgId>, team: Option<TeamId>, key: Option<ApiKeyId>) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq: 1,
        event_id: EventId::new(u(900)),
        kind: EventKind::Ops,
        org,
        team,
        key,
        body: EventBody::Other(json!({"k": "v"})),
        content: None,
    }
}

fn everyone(_: OrgId) -> bool {
    true
}

fn nobody(_: OrgId) -> bool {
    false
}

#[test]
fn org_scope_never_receives_other_org_events() {
    let scope = IntegrationScope::Org(org(1));
    assert!(delivers_to(
        &scope,
        &event(Some(org(1)), None, None),
        &nobody
    ));
    assert!(delivers_to(
        &scope,
        &event(Some(org(1)), Some(team(5)), Some(key(6))),
        &nobody
    ));
    assert!(!delivers_to(
        &scope,
        &event(Some(org(2)), None, None),
        &everyone
    ));
    assert!(!delivers_to(&scope, &event(None, None, None), &everyone));
}

#[test]
fn global_scope_requires_consent_per_org() {
    let consented: BTreeSet<OrgId> = [org(1)].into();
    let allow = |o: OrgId| consented.contains(&o);
    let scope = IntegrationScope::Global;
    assert!(delivers_to(
        &scope,
        &event(Some(org(1)), None, None),
        &allow
    ));
    assert!(!delivers_to(
        &scope,
        &event(Some(org(2)), None, None),
        &allow
    ));
}

#[test]
fn team_and_key_scopes_filter_inside_the_org_stream() {
    let team_scope = IntegrationScope::Team {
        org: org(1),
        team: team(10),
    };
    assert!(delivers_to(
        &team_scope,
        &event(Some(org(1)), Some(team(10)), None),
        &nobody
    ));
    assert!(!delivers_to(
        &team_scope,
        &event(Some(org(1)), Some(team(11)), None),
        &everyone
    ));
    assert!(!delivers_to(
        &team_scope,
        &event(Some(org(1)), None, None),
        &everyone
    ));
    assert!(!delivers_to(
        &team_scope,
        &event(Some(org(2)), Some(team(10)), None),
        &everyone
    ));

    let key_scope = IntegrationScope::Key {
        org: org(1),
        team: team(10),
        key: key(20),
    };
    assert!(delivers_to(
        &key_scope,
        &event(Some(org(1)), Some(team(10)), Some(key(20))),
        &nobody
    ));
    assert!(!delivers_to(
        &key_scope,
        &event(Some(org(1)), Some(team(10)), Some(key(21))),
        &everyone
    ));
    assert!(!delivers_to(
        &key_scope,
        &event(Some(org(1)), Some(team(10)), None),
        &everyone
    ));
    assert!(!delivers_to(
        &key_scope,
        &event(Some(org(2)), Some(team(10)), Some(key(20))),
        &everyone
    ));
}

#[test]
fn platform_events_without_org_go_to_global_only() {
    let platform = event(None, None, None);
    assert!(delivers_to(&IntegrationScope::Global, &platform, &nobody));
    assert!(!delivers_to(
        &IntegrationScope::Org(org(1)),
        &platform,
        &everyone
    ));
    assert!(!delivers_to(
        &IntegrationScope::Team {
            org: org(1),
            team: team(10)
        },
        &platform,
        &everyone
    ));
    assert!(!delivers_to(
        &IntegrationScope::Key {
            org: org(1),
            team: team(10),
            key: key(20)
        },
        &platform,
        &everyone
    ));
}

fn outbox_kind_check() -> BTreeSet<String> {
    let ddl =
        std::fs::read_to_string(litellm_test_suite::workspace_root().join("scripts/schema.sql"))
            .unwrap();
    let table = &ddl[ddl.find("CREATE TABLE event_outbox").unwrap()..];
    let table = &table[..table.find(");").unwrap()];
    let list = &table[table.find("kind IN (").unwrap() + "kind IN (".len()..];
    list[..list.find(')').unwrap()]
        .split(',')
        .map(|name| name.trim().trim_matches('\'').to_owned())
        .collect()
}

#[test]
fn event_kind_names_match_the_outbox_check() {
    let enum_names: BTreeSet<String> = EventKind::ALL
        .iter()
        .map(|k| k.as_str().to_owned())
        .collect();
    assert_eq!(enum_names.len(), EventKind::ALL.len());
    assert_eq!(enum_names, outbox_kind_check());
    for kind in EventKind::ALL {
        assert_eq!(EventKind::from_str(kind.as_str()).unwrap(), kind);
        assert_eq!(
            serde_json::to_value(kind).unwrap(),
            json!(kind.as_str()),
            "serde name and persisted name must agree"
        );
    }
}

#[test]
fn backoff_doubles_then_caps_and_honors_retry_after() {
    let secs = |attempt| backoff(attempt, None, 0).as_secs();
    assert_eq!(
        (0..9).map(secs).collect::<Vec<_>>(),
        [1, 2, 4, 8, 16, 32, 64, 128, 256]
    );
    assert_eq!(backoff(9, None, 0), BACKOFF_CAP);
    assert_eq!(backoff(u32::MAX, None, 0), BACKOFF_CAP);

    assert_eq!(backoff(0, None, 200), Duration::from_millis(1200));
    assert_eq!(backoff(0, None, 5000), Duration::from_millis(1200));
    assert_eq!(backoff(9, None, 200), Duration::from_secs(360));

    let hour_and_more = Duration::from_secs(7200);
    assert_eq!(backoff(0, Some(hour_and_more), 0), RETRY_AFTER_CAP);
    assert_eq!(backoff(0, Some(hour_and_more), 200), RETRY_AFTER_CAP);
    assert_eq!(
        backoff(0, Some(Duration::from_secs(10)), 0),
        Duration::from_secs(10)
    );
    assert_eq!(
        backoff(5, Some(Duration::from_secs(1)), 0),
        Duration::from_secs(32)
    );
}

fn usage_event() -> UsageEvent {
    UsageEvent {
        event_id: EventId::new(u(1)),
        operation_id: OperationId::new(u(2)),
        request_id: RequestId::from_ulid(u(3)),
        attempt_index: 0,
        part_index: 0,
        slot: Slot::PRIMARY,
        role: OperationRole::Primary,
        origin: UsageOrigin::User,
        parent_operation_id: None,
        parent_request_id: None,
        org: org(4),
        team: team(5),
        project: None,
        key: Some(key(9)),
        user: None,
        end_user: None,
        tags: vec!["batch".to_owned()],
        resource: ResourceRef::ModelGroup(ModelGroupId::new(u(6))),
        charge: ChargePolicy::Billable,
        settlement_basis: Some(SettlementBasis::Authoritative),
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(u(7)),
            overrides: OverridesRevision(3),
        },
        cost: Money::new(Decimal::new(12, 2)),
        price_missing: false,
        status: UsageEventStatus::Settled,
        detail: UsageDetail::Llm {
            requested_group: ModelGroupId::new(u(6)),
            served_group: ModelGroupId::new(u(6)),
            deployment: DeploymentId::new(u(8)),
            provider: "openai".to_owned(),
            captured_model: None,
            usage: Usage::default(),
            cache_hit: false,
        },
        session_id: None,
        credential_source: Some(CredentialSource::Deployment),
        event_at: "2026-11-01T00:00:00Z".parse().unwrap(),
        trace: None,
        timeline: None,
        error: None,
        adjusts_event_id: None,
        controls: None,
        imported: false,
        agent_actor_id: None,
        agent_target_id: None,
        agent_billing_id: None,
    }
}

#[test]
fn usage_event_roundtrips_from_outbox_metadata() {
    let usage = usage_event();
    let metadata = serde_json::to_value(&usage).unwrap();

    let body = EventBody::from_metadata(EventKind::Usage, metadata.clone()).unwrap();
    assert_eq!(body, EventBody::Usage(Box::new(usage.clone())));

    let wire = serde_json::to_value(IntegrationEvent {
        schema_version: 1,
        seq: 42,
        event_id: usage.event_id,
        kind: EventKind::Usage,
        org: Some(usage.org),
        team: Some(usage.team),
        key: usage.key,
        body,
        content: Some(EventContent {
            messages: json!([]),
            response: json!({}),
            redaction_version: 2,
        }),
    })
    .unwrap();
    assert_eq!(wire["body"], metadata);
    assert_eq!(wire["kind"], json!("usage"));
    assert_eq!(wire["seq"], json!(42));
    assert_eq!(wire["content"]["redaction_version"], json!(2));
}

#[test]
fn non_usage_metadata_stays_opaque_and_malformed_usage_is_refused() {
    let admin = json!({"action": "key.update", "target_kind": "key"});
    assert_eq!(
        EventBody::from_metadata(EventKind::AdminAudit, admin.clone()).unwrap(),
        EventBody::Other(admin)
    );

    let mut broken = serde_json::to_value(usage_event()).unwrap();
    broken["bogus"] = json!(1);
    assert!(EventBody::from_metadata(EventKind::Usage, broken).is_err());
    assert!(EventBody::from_metadata(EventKind::Usage, json!({"cost": "1"})).is_err());
}

mod binding {
    use litellm_domain::ids::{OrgId, TeamId, UserId};
    use litellm_domain::integrations::IntegrationScope;
    use litellm_domain::integrations::binding::{
        BindingError, CredentialFacts, check_binding, origin_matches,
    };
    use ulid::Ulid;
    use url::Url;

    fn url(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    #[test]
    fn origin_entries_match_exactly_and_suffixes_only_below_the_domain() {
        let base = url("https://api.example.com:8443/v1");
        assert!(origin_matches("https://api.example.com:8443", &base));
        assert!(
            !origin_matches("https://api.example.com", &base),
            "port must match"
        );
        assert!(
            !origin_matches("http://api.example.com:8443", &base),
            "scheme must match"
        );
        assert!(
            !origin_matches("https://api.example.com:8443/v1", &base),
            "entries are origins"
        );

        assert!(origin_matches(".example.com", &base));
        assert!(
            !origin_matches(".example.com", &url("https://example.com/")),
            "bare domain"
        );
        assert!(!origin_matches(
            ".example.com",
            &url("https://evil-example.com/")
        ));
        assert!(!origin_matches(
            ".example.com",
            &url("https://example.com.evil.test/")
        ));
        assert!(!origin_matches(
            ".example.com",
            &url("https://a.example.com.evil.test/")
        ));
    }

    #[test]
    fn credential_binds_to_scope_owner_and_origin() {
        let (a, b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
        let origins = vec!["https://hooks.example.test".to_owned()];
        let facts = |owner_org, owner_user| CredentialFacts {
            owner_org,
            owner_user,
            allowed_origins: &origins,
        };
        let endpoint = url("https://hooks.example.test/ingest");
        let team = IntegrationScope::Team {
            org: a,
            team: TeamId::new(Ulid::new()),
        };
        for scope in [IntegrationScope::Org(a), team] {
            assert_eq!(
                check_binding(&scope, Some(&endpoint), facts(Some(a), None)),
                Ok(())
            );
            assert_eq!(
                check_binding(&scope, Some(&endpoint), facts(Some(b), None)),
                Err(BindingError::NotFound)
            );
            assert_eq!(
                check_binding(&scope, Some(&endpoint), facts(None, None)),
                Err(BindingError::NotFound)
            );
        }
        assert_eq!(
            check_binding(
                &IntegrationScope::Global,
                Some(&endpoint),
                facts(None, None)
            ),
            Ok(())
        );
        assert_eq!(
            check_binding(
                &IntegrationScope::Global,
                Some(&endpoint),
                facts(Some(a), None)
            ),
            Err(BindingError::NotFound)
        );
        assert_eq!(
            check_binding(
                &IntegrationScope::Org(a),
                Some(&endpoint),
                facts(Some(a), Some(UserId::new(Ulid::new())))
            ),
            Err(BindingError::NotFound)
        );
        let foreign = url("https://elsewhere.test/");
        assert_eq!(
            check_binding(
                &IntegrationScope::Org(a),
                Some(&foreign),
                facts(Some(a), None)
            ),
            Err(BindingError::OriginNotAllowed)
        );
        assert_eq!(
            check_binding(&IntegrationScope::Org(a), None, facts(Some(a), None)),
            Err(BindingError::OriginNotAllowed)
        );
    }

    #[test]
    fn credential_travels_only_over_https_and_suffix_entries_only_on_the_default_port() {
        let org = OrgId::new(Ulid::new());
        let scope = IntegrationScope::Org(org);
        let check = |entries: &[&str], endpoint: &str| {
            let origins: Vec<String> = entries.iter().map(|e| (*e).to_owned()).collect();
            check_binding(
                &scope,
                Some(&url(endpoint)),
                CredentialFacts {
                    owner_org: Some(org),
                    owner_user: None,
                    allowed_origins: &origins,
                },
            )
        };
        let suffix = [".example.com"];
        assert_eq!(check(&suffix, "https://x.example.com/in"), Ok(()));
        assert_eq!(check(&suffix, "https://x.example.com:443/in"), Ok(()));
        assert_eq!(
            check(&suffix, "http://x.example.com/in"),
            Err(BindingError::OriginNotAllowed)
        );
        assert_eq!(
            check(&suffix, "https://x.example.com:8443/in"),
            Err(BindingError::OriginNotAllowed)
        );
        assert_eq!(
            check(&["http://x.example.com"], "http://x.example.com/in"),
            Err(BindingError::OriginNotAllowed),
            "an exact http entry still does not carry a secret"
        );
        assert_eq!(
            check(
                &["https://x.example.com:8443"],
                "https://x.example.com:8443/in"
            ),
            Ok(()),
            "an exact entry that names the port allows it"
        );
        assert!(
            origin_matches(".example.com", &url("http://x.example.com:8080/")),
            "without a credential the shared matcher keeps its upstream meaning"
        );
    }
}

#[test]
fn declared_categories_are_the_baseline_plus_what_the_instance_names() {
    use litellm_domain::integrations::consent::{
        DataCategory, InvalidDataCategories, declared_categories,
    };
    use serde_json::json;

    let baseline = [DataCategory::Content];
    let only_baseline = declared_categories(&baseline, &json!({})).unwrap();
    assert_eq!(only_baseline, BTreeSet::from([DataCategory::Content]));
    assert_eq!(
        declared_categories(&baseline, &json!({"data_categories": null})).unwrap(),
        only_baseline
    );
    assert_eq!(
        declared_categories(
            &baseline,
            &json!({"data_categories": ["tools", "headers", "tools"]})
        )
        .unwrap(),
        BTreeSet::from([
            DataCategory::Content,
            DataCategory::Tools,
            DataCategory::Headers
        ])
    );
    assert_eq!(
        declared_categories(&[], &json!({"data_categories": []})).unwrap(),
        BTreeSet::new()
    );
    for bad in [
        json!({"data_categories": ["dna"]}),
        json!({"data_categories": "content"}),
        json!({"data_categories": [1]}),
        json!({"data_categories": {"content": true}}),
    ] {
        assert_eq!(
            declared_categories(&baseline, &bad),
            Err(InvalidDataCategories),
            "{bad}"
        );
    }
}

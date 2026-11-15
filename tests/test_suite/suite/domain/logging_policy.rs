use litellm_domain::integrations::policy::{
    AUTH_HEADERS, ContentMode, LoggingPolicy, MAX_CONTENT_BYTES, MAX_RETENTION_DAYS, PolicyError,
    REQUEST_OVERRIDE_CEILING, RedactionRule, RequestOverride, effective_content, header_permitted,
    merge, validate,
};
use serde_json::json;

const MODES: [ContentMode; 3] = [ContentMode::None, ContentMode::Redacted, ContentMode::Full];

fn permissive() -> LoggingPolicy {
    LoggingPolicy {
        content: ContentMode::Full,
        redaction: vec![RedactionRule::Secrets],
        max_content_bytes: 1_000_000,
        retention_days: 90,
        exclude_fields: vec!["a".to_owned()],
        redact_identity: false,
        header_allowlist: vec!["user-agent".to_owned(), "x-litellm-*".to_owned()],
        allow_request_override: true,
        allow_request_disable: true,
    }
}

fn strict() -> LoggingPolicy {
    LoggingPolicy {
        content: ContentMode::Redacted,
        redaction: vec![
            RedactionRule::Secrets,
            RedactionRule::Pii {
                entities: vec!["email".to_owned()],
            },
        ],
        max_content_bytes: 2_000,
        retention_days: 3,
        exclude_fields: vec!["b".to_owned()],
        redact_identity: true,
        header_allowlist: vec!["user-agent".to_owned(), "x-custom".to_owned()],
        allow_request_override: false,
        allow_request_disable: false,
    }
}

#[test]
fn default_is_content_none_with_secret_detection() {
    let d = LoggingPolicy::default();
    assert_eq!(d.content, ContentMode::None);
    assert_eq!(d.redaction, vec![RedactionRule::Secrets]);
    assert_eq!(d.max_content_bytes, 64 * 1024);
    assert_eq!(d.retention_days, 7);
    assert!(d.exclude_fields.is_empty());
    assert!(!d.redact_identity);
    assert!(!d.allow_request_override);
    assert!(header_permitted(&d.header_allowlist, "User-Agent"));
    assert!(header_permitted(&d.header_allowlist, "x-litellm-call-id"));
    assert!(!header_permitted(&d.header_allowlist, "accept"));
    assert_eq!(validate(&d), Ok(()));
}

#[test]
fn a_partial_json_policy_fills_the_rest_from_the_defaults() {
    let p: LoggingPolicy = serde_json::from_value(json!({
        "content": "redacted",
        "redaction": [{"type": "pii", "entities": ["email"]}, {"type": "cel", "expr": "true"}],
    }))
    .unwrap();
    assert_eq!(p.content, ContentMode::Redacted);
    assert_eq!(p.retention_days, 7);
    assert_eq!(p.redaction.len(), 2);
    assert!(
        serde_json::from_value::<LoggingPolicy>(json!({"content": "redacted", "bogus": 1}))
            .is_err()
    );
}

#[test]
fn merge_picks_the_stricter_of_every_field() {
    let merged = merge(&permissive(), &strict());
    assert_eq!(merged.content, ContentMode::Redacted);
    assert_eq!(merged.max_content_bytes, 2_000);
    assert_eq!(merged.retention_days, 3);
    assert!(merged.redact_identity);
    assert!(!merged.allow_request_override);
    assert_eq!(merged.exclude_fields, vec!["a".to_owned(), "b".to_owned()]);
    assert_eq!(
        merged.header_allowlist,
        vec!["user-agent".to_owned()],
        "only what both sides admit survives"
    );
    assert_eq!(merged.redaction, strict().redaction);
}

#[test]
fn merge_content_mode_is_the_minimum_for_every_pair() {
    for parent in MODES {
        for child in MODES {
            let merged = merge(
                &LoggingPolicy {
                    content: parent,
                    ..permissive()
                },
                &LoggingPolicy {
                    content: child,
                    ..permissive()
                },
            );
            assert_eq!(merged.content, parent.min(child), "{parent:?} x {child:?}");
        }
    }
}

#[test]
fn merge_flags_follow_or_and_semantics() {
    for (parent, child) in [(false, false), (false, true), (true, false), (true, true)] {
        let merged = merge(
            &LoggingPolicy {
                redact_identity: parent,
                allow_request_override: parent,
                ..permissive()
            },
            &LoggingPolicy {
                redact_identity: child,
                allow_request_override: child,
                ..permissive()
            },
        );
        assert_eq!(merged.redact_identity, parent || child);
        assert_eq!(merged.allow_request_override, parent && child);
    }
}

#[test]
fn merge_narrows_wildcard_headers_to_the_covered_entries() {
    let wide = LoggingPolicy {
        header_allowlist: vec!["x-litellm-*".to_owned(), "user-agent".to_owned()],
        ..permissive()
    };
    let narrow = LoggingPolicy {
        header_allowlist: vec!["x-litellm-call-id".to_owned()],
        ..permissive()
    };
    assert_eq!(
        merge(&wide, &narrow).header_allowlist,
        vec!["x-litellm-call-id".to_owned()]
    );
    assert_eq!(
        merge(&narrow, &wide).header_allowlist,
        vec!["x-litellm-call-id".to_owned()]
    );

    let none = LoggingPolicy {
        header_allowlist: Vec::new(),
        ..permissive()
    };
    assert!(merge(&wide, &none).header_allowlist.is_empty());
}

#[test]
fn destination_can_only_tighten() {
    for policy_mode in MODES {
        for destination in MODES {
            let policy = LoggingPolicy {
                content: policy_mode,
                ..LoggingPolicy::default()
            };
            assert_eq!(
                effective_content(&policy, Some(destination), None),
                policy_mode.min(destination),
                "{policy_mode:?} with destination {destination:?}"
            );
        }
        let policy = LoggingPolicy {
            content: policy_mode,
            ..LoggingPolicy::default()
        };
        assert_eq!(effective_content(&policy, None, None), policy_mode);
    }
}

#[test]
fn request_override_ignored_unless_allowed() {
    let ask = Some(RequestOverride {
        content: ContentMode::Redacted,
    });
    let closed = LoggingPolicy {
        content: ContentMode::None,
        allow_request_override: false,
        ..LoggingPolicy::default()
    };
    assert_eq!(effective_content(&closed, None, ask), ContentMode::None);

    let open = LoggingPolicy {
        allow_request_override: true,
        ..closed
    };
    assert_eq!(effective_content(&open, None, ask), ContentMode::Redacted);
    assert_eq!(effective_content(&open, None, None), ContentMode::None);
}

#[test]
fn request_override_cannot_exceed_policy_ceiling() {
    let open = LoggingPolicy {
        content: ContentMode::None,
        allow_request_override: true,
        ..LoggingPolicy::default()
    };
    let greedy = Some(RequestOverride {
        content: ContentMode::Full,
    });
    assert_eq!(REQUEST_OVERRIDE_CEILING, ContentMode::Redacted);
    assert_eq!(
        effective_content(&open, None, greedy),
        REQUEST_OVERRIDE_CEILING
    );

    let already_full = LoggingPolicy {
        content: ContentMode::Full,
        ..open.clone()
    };
    assert_eq!(
        effective_content(&already_full, None, greedy),
        ContentMode::Full
    );

    let strictening = Some(RequestOverride {
        content: ContentMode::None,
    });
    assert_eq!(
        effective_content(&already_full, None, strictening),
        ContentMode::Full,
        "a request cannot lower what the policy stores"
    );
}

#[test]
fn a_destination_still_wins_over_a_relaxing_request() {
    let open = LoggingPolicy {
        content: ContentMode::None,
        allow_request_override: true,
        ..LoggingPolicy::default()
    };
    let ask = Some(RequestOverride {
        content: ContentMode::Redacted,
    });
    assert_eq!(
        effective_content(&open, Some(ContentMode::None), ask),
        ContentMode::None
    );
}

#[test]
fn validation_rejects_out_of_range_retention_and_bytes() {
    let at_limit = LoggingPolicy {
        retention_days: MAX_RETENTION_DAYS,
        max_content_bytes: MAX_CONTENT_BYTES,
        ..LoggingPolicy::default()
    };
    assert_eq!(validate(&at_limit), Ok(()));
    let zero = LoggingPolicy {
        retention_days: 0,
        max_content_bytes: 0,
        ..LoggingPolicy::default()
    };
    assert_eq!(validate(&zero), Ok(()));

    assert_eq!(
        validate(&LoggingPolicy {
            retention_days: MAX_RETENTION_DAYS + 1,
            ..LoggingPolicy::default()
        }),
        Err(PolicyError::RetentionOutOfRange(MAX_RETENTION_DAYS + 1))
    );
    assert_eq!(
        validate(&LoggingPolicy {
            max_content_bytes: MAX_CONTENT_BYTES + 1,
            ..LoggingPolicy::default()
        }),
        Err(PolicyError::ContentBytesOutOfRange(MAX_CONTENT_BYTES + 1))
    );
}

#[test]
fn header_allowlist_never_contains_authorization_class_headers() {
    for name in [
        "authorization",
        "cookie",
        "x-api-key",
        "proxy-authorization",
    ] {
        assert!(AUTH_HEADERS.contains(&name));
        for spelled in [name.to_owned(), name.to_ascii_uppercase()] {
            let policy = LoggingPolicy {
                header_allowlist: vec!["user-agent".to_owned(), spelled.clone()],
                ..LoggingPolicy::default()
            };
            assert_eq!(
                validate(&policy),
                Err(PolicyError::CredentialHeader(spelled))
            );
        }
    }
}

#[test]
fn a_wildcard_never_admits_a_credential_header() {
    let list = vec!["x-litellm-*".to_owned(), "*".to_owned()];
    for name in AUTH_HEADERS {
        assert!(!header_permitted(&list, name), "{name}");
        assert!(
            !header_permitted(&list, &name.to_ascii_uppercase()),
            "{name}"
        );
    }
    assert!(header_permitted(&list, "x-litellm-call-id"));
}

//! Client IP resolution through trusted proxies (design §8.21.9, plan D4) and identity providers, role mapping and login decisions (§8.21.2–§8.21.6).

use std::net::IpAddr;

use ipnet::IpNet;
use litellm_domain::net::{client_ip, is_trusted_proxy};

fn ip(s: &str) -> IpAddr {
    s.parse().unwrap()
}

fn nets(list: &[&str]) -> Vec<IpNet> {
    list.iter().map(|n| n.parse().unwrap()).collect()
}

#[test]
fn client_ip_ignores_client_supplied_left_entries() {
    let trusted = nets(&["10.0.0.0/8"]);
    let peer = ip("10.0.0.2");
    assert_eq!(
        client_ip(peer, &["1.2.3.4, 203.0.113.9"], &trusted, 1),
        ip("203.0.113.9")
    );
    assert_eq!(
        client_ip(peer, &["1.2.3.4", "203.0.113.9, 10.0.0.3"], &trusted, 2),
        ip("203.0.113.9")
    );
    assert_eq!(
        client_ip(peer, &["[2001:db8::1]:443"], &trusted, 1),
        ip("2001:db8::1")
    );
    assert_eq!(
        client_ip(peer, &["garbage, 10.0.0.3"], &trusted, 8),
        ip("10.0.0.3")
    );
    assert_eq!(
        client_ip(peer, &["203.0.113.9, 10.0.0.3"], &trusted, 1),
        ip("10.0.0.3")
    );
    let outside = ip("198.51.100.7");
    assert_eq!(client_ip(outside, &["203.0.113.9"], &trusted, 8), outside);
}

#[test]
fn client_ip_accepts_every_entry_form() {
    let trusted = nets(&["10.0.0.0/8"]);
    let peer = ip("10.0.0.2");
    for (entry, want) in [
        ("1.2.3.4", "1.2.3.4"),
        (" 1.2.3.4:443 ", "1.2.3.4"),
        ("2001:db8::1", "2001:db8::1"),
        ("[2001:db8::1]:443", "2001:db8::1"),
    ] {
        assert_eq!(client_ip(peer, &[entry], &trusted, 1), ip(want), "{entry}");
    }
}

#[test]
fn client_ip_stops_at_the_hop_limit_and_at_unparsable_entries() {
    let trusted = nets(&["10.0.0.0/8"]);
    let peer = ip("10.0.0.2");
    let chain = ["203.0.113.9, 10.0.0.5, 10.0.0.4, 10.0.0.3"];
    assert_eq!(client_ip(peer, &chain, &trusted, 3), ip("10.0.0.5"));
    assert_eq!(client_ip(peer, &chain, &trusted, 4), ip("203.0.113.9"));
    assert_eq!(client_ip(peer, &chain, &trusted, 8), ip("203.0.113.9"));
    // An empty entry is unparsable: nothing left of it is believed.
    assert_eq!(
        client_ip(peer, &["203.0.113.9,, 10.0.0.3"], &trusted, 8),
        ip("10.0.0.3")
    );
    assert_eq!(client_ip(peer, &[""], &trusted, 8), peer);
    assert_eq!(client_ip(peer, &[], &trusted, 8), peer);
    // A chain of trusted proxies only: the leftmost one is the closest to the client.
    assert_eq!(
        client_ip(peer, &["10.0.0.4, 10.0.0.3"], &trusted, 8),
        ip("10.0.0.4")
    );
    assert_eq!(client_ip(peer, &["203.0.113.9"], &[], 8), peer);
}

#[test]
fn ipv4_mapped_addresses_match_ipv4_proxies() {
    let trusted = nets(&["10.0.0.0/8"]);
    let mapped = ip("::ffff:10.0.0.2");
    assert!(is_trusted_proxy(mapped, &trusted));
    assert!(!is_trusted_proxy(ip("::ffff:11.0.0.2"), &trusted));
    assert_eq!(
        client_ip(mapped, &["::ffff:203.0.113.9"], &trusted, 1),
        ip("203.0.113.9")
    );
    assert_eq!(
        client_ip(mapped, &["::ffff:10.0.0.3"], &trusted, 1),
        ip("10.0.0.3")
    );
}
mod network_session_tokens {
    use std::time::Duration;

    use jiff::{SignedDuration, Timestamp};
    use litellm_domain::identity::PolicyError;
    use litellm_domain::identity::jwt::{
        ALLOWED_ALGS, CLOCK_SKEW_S, JwtRejection, claims_acceptable, header_acceptable,
    };
    use litellm_domain::identity::network::{
        CidrLayers, DeniedLayer, HARNESS_INFERENCE_ROUTES, admin_route_permitted, allowed,
        allowlist_entry_valid, cidrs_within, harness_route_permitted, route_allowed,
        route_pattern_valid, route_pattern_within,
    };
    use litellm_domain::identity::password::{
        PasswordPolicy, PasswordRejection, check_password, validate_policy,
    };
    use litellm_domain::identity::session::{
        SessionPolicy, return_to, session_alive, ttl_for, validate_session_policy,
    };
    use litellm_domain::identity::throttle::{
        ThrottleParams, slow_delay, throttle_source, validate_throttle,
    };
    use litellm_domain::identity::webhook::{
        AuthWebhookRequest, AuthWebhookResponse, SsoWebhookResponse, WebhookDecision, WebhookError,
        WebhookPrincipal, WebhookSigError, parse_auth_webhook_response, parse_sso_webhook_response,
        signature_header, verify_signature,
    };
    use litellm_domain::ids::{ApiKeyId, ServiceAccountId, TeamId, UserId};
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use ulid::Ulid;

    use super::{ip, nets};

    fn routes(list: &[&str]) -> Vec<String> {
        list.iter().map(|r| (*r).to_owned()).collect()
    }

    #[test]
    fn cidr_layers_intersect() {
        let layers = CidrLayers {
            platform: Some(nets(&["10.0.0.0/8"])),
            org: None,
            key: Some(nets(&["10.1.0.0/16"])),
            scim_token: None,
        };
        for (addr, expected) in [
            ("10.1.2.3", Ok(())),
            ("10.1.255.255", Ok(())),
            ("10.2.0.1", Err(DeniedLayer::Key)),
            ("192.0.2.1", Err(DeniedLayer::Platform)),
            ("::ffff:10.1.2.3", Ok(())),
            ("::ffff:10.2.0.1", Err(DeniedLayer::Key)),
            ("2001:db8::1", Err(DeniedLayer::Platform)),
        ] {
            assert_eq!(allowed(ip(addr), &layers), expected, "{addr}");
        }

        let wide_key = CidrLayers {
            platform: Some(nets(&["10.0.0.0/8"])),
            key: Some(nets(&["0.0.0.0/0"])),
            ..CidrLayers::default()
        };
        assert_eq!(
            allowed(ip("192.168.1.1"), &wide_key),
            Err(DeniedLayer::Platform)
        );
        let narrow_org = CidrLayers {
            org: Some(nets(&["10.1.0.0/16"])),
            key: Some(nets(&["10.0.0.0/8"])),
            ..CidrLayers::default()
        };
        assert_eq!(allowed(ip("10.2.0.1"), &narrow_org), Err(DeniedLayer::Org));
        assert_eq!(
            allowed(ip("::ffff:10.2.0.1"), &narrow_org),
            Err(DeniedLayer::Org)
        );

        let empty_org = CidrLayers {
            org: Some(Vec::new()),
            ..layers.clone()
        };
        assert_eq!(allowed(ip("10.1.2.3"), &empty_org), Err(DeniedLayer::Org));

        assert_eq!(allowed(ip("203.0.113.9"), &CidrLayers::default()), Ok(()));
        assert_eq!(allowed(ip("2001:db8::9"), &CidrLayers::default()), Ok(()));

        let scim = CidrLayers {
            scim_token: Some(nets(&["198.51.100.0/24"])),
            ..CidrLayers::default()
        };
        assert_eq!(allowed(ip("198.51.100.7"), &scim), Ok(()));
        assert_eq!(
            allowed(ip("198.51.101.7"), &scim),
            Err(DeniedLayer::ScimToken)
        );

        let v6 = CidrLayers {
            key: Some(nets(&["2001:db8:1::/48"])),
            ..CidrLayers::default()
        };
        assert_eq!(allowed(ip("2001:db8:1:ffff::1"), &v6), Ok(()));
        assert_eq!(allowed(ip("2001:db8:2::1"), &v6), Err(DeniedLayer::Key));
        assert_eq!(allowed(ip("10.0.0.1"), &v6), Err(DeniedLayer::Key));
    }

    #[test]
    fn cidrs_within_an_issuers_allowlist() {
        let issuer = nets(&["10.1.0.0/16", "2001:db8::/32"]);
        for (requested, within) in [
            (vec!["10.1.0.0/16"], true),
            (vec!["10.1.2.0/24", "10.1.9.9/32"], true),
            (vec!["2001:db8:1::/48"], true),
            (vec!["10.1.0.0/16", "2001:db8::/32"], true),
            (vec!["10.0.0.0/8"], false),
            (vec!["0.0.0.0/0"], false),
            (vec!["10.2.0.0/16"], false),
            (vec!["10.1.2.0/24", "10.2.0.0/24"], false),
            (vec!["::/0"], false),
            (vec!["2001:db8::/16"], false),
            (vec!["::ffff:10.1.2.0/120"], false),
        ] {
            assert_eq!(
                cidrs_within(&nets(&requested), &issuer),
                within,
                "{requested:?}"
            );
        }
        assert!(cidrs_within(&[], &issuer));
        assert!(!cidrs_within(&nets(&["10.1.2.0/24"]), &[]));
        assert!(!cidrs_within(
            &nets(&["2001:db8::1/128"]),
            &nets(&["10.0.0.0/8"])
        ));
    }

    #[test]
    fn route_patterns_within_a_callers_acl() {
        let caller = routes(&["/v1/embeddings", "/v1/chat/*"]);
        for (pattern, within) in [
            ("/v1/embeddings", true),
            ("/v1/chat", true),
            ("/v1/chat/completions", true),
            ("/v1/chat/*", true),
            ("/v1/chat/x/*", true),
            ("/v1/embeddings/*", false),
            ("/v1/*", false),
            ("/*", false),
            ("/v1/models", false),
            ("/v1/chatty", false),
        ] {
            assert_eq!(route_pattern_within(pattern, &caller), within, "{pattern}");
        }
        assert!(!route_pattern_within("/v1/embeddings", &[]));
        assert!(route_pattern_within("/v1/x", &routes(&["/*"])));
    }

    #[test]
    fn route_acl_is_exact_or_slash_star_prefix() {
        let acl = routes(&["/v1/embeddings", "/v1/chat/*"]);
        for (route, expected) in [
            ("/v1/embeddings", true),
            ("/v1/chat/completions", true),
            ("/v1/chat", true),
            ("/v1/chat/completions/stream", true),
            ("/v1/embeddings/", false),
            ("/v1/embeddings/x", false),
            ("/v1/embeddingsx", false),
            ("/V1/embeddings", false),
            ("/v1/chatx", false),
            ("/v1/chat/../admin", false),
            ("/v1/chat/./completions", false),
            ("/v1/chat/%2e%2e/admin", false),
            ("/v1/%63hat/completions", false),
            ("/v1/chat/completions%2F..%2Fadmin", false),
            ("/v1/chat//completions", false),
            ("/v1/chat/completions/", false),
            ("/v1/chat/completions?x=1", false),
            ("/v1\\chat/completions", false),
            ("/v1/chat/\\..\\admin", false),
            ("/v1/chat/compl\u{0}etions", false),
            ("v1/embeddings", false),
            ("", false),
        ] {
            assert_eq!(route_allowed(route, Some(&acl)), expected, "{route:?}");
        }

        let star_without_slash = routes(&["/v1/chat*"]);
        for route in [
            "/v1/chat/completions",
            "/v1/chatty",
            "/v1/chat",
            "/v1/chat*",
        ] {
            assert!(!route_allowed(route, Some(&star_without_slash)), "{route}");
        }

        assert!(route_allowed("/v1/anything", None));
        assert!(!route_allowed("/v1/embeddings", Some(&[])));
    }

    #[test]
    fn admin_only_routes_need_admin_scope_and_fail_closed() {
        let admin = routes(&["/v1/fine_tuning/*", "/key/generate"]);
        for (route, permitted_without_admin) in [
            ("/v1/chat/completions", true),
            ("/key/generated", true),
            ("/v1/fine_tuning/jobs", false),
            ("/v1/fine_tuning", false),
            ("/key/generate", false),
            ("/key/generate/", false),
            ("/key//generate", false),
            ("/v1/fine_tuning/%6Aobs", false),
            ("/v1/chat/../fine_tuning/jobs", false),
        ] {
            assert_eq!(
                admin_route_permitted(route, &admin, false),
                permitted_without_admin,
                "{route}"
            );
            assert!(admin_route_permitted(route, &admin, true), "{route}");
        }
        assert!(admin_route_permitted("/v1/x/../y", &[], false));
    }

    #[test]
    fn harness_routes_belong_to_session_keys_and_session_keys_to_them_alone() {
        for route in HARNESS_INFERENCE_ROUTES {
            assert!(harness_route_permitted(route, true), "{route}");
            assert!(!harness_route_permitted(route, false), "{route}");
        }
        for route in [
            "/harness/v1",
            "/harness/v1/",
            "/harness/v1/anything",
            "/harness/v1/models/{id}/..",
            "/v1/chat/completions",
            "/v1/harness/sessions",
            "/admin/v1/keys",
            "/harness/v2/chat/completions",
            "",
        ] {
            assert!(!harness_route_permitted(route, true), "{route}");
        }
        for route in [
            "/v1/chat/completions",
            "/v1/harness/sessions",
            "/harness/v2/chat/completions",
            "/harnessed/v1",
            "",
        ] {
            assert!(harness_route_permitted(route, false), "{route}");
        }
        for route in ["/harness/v1", "/harness/v1/", "/harness/v1/anything"] {
            assert!(!harness_route_permitted(route, false), "{route}");
        }
    }

    #[test]
    fn allowlist_entries_and_route_patterns_are_validated_on_write() {
        for (net, valid) in [
            ("10.0.0.0/8", true),
            ("203.0.113.9/32", true),
            ("2001:db8::/32", true),
            ("::/0", true),
            ("::/95", true),
            ("::fffe:0:0/96", true),
            ("::ffff:0:0/96", false),
            ("::ffff:10.0.0.0/104", false),
            ("::ffff:203.0.113.9/128", false),
        ] {
            assert_eq!(allowlist_entry_valid(&nets(&[net])[0]), valid, "{net}");
        }
        for (pattern, valid) in [
            ("/v1/embeddings", true),
            ("/v1/chat/*", true),
            ("/*", true),
            ("/", true),
            ("/v1/chat*", false),
            ("", false),
            ("/a/../b", false),
            ("/v1/chat/", false),
            ("v1/chat", false),
            ("/v1/%63hat", false),
            ("/v1/*/x", false),
            ("/v1/chat/**", false),
            ("/*/*", false),
            ("//*", false),
            ("*", false),
        ] {
            assert_eq!(route_pattern_valid(pattern), valid, "{pattern:?}");
        }
    }

    #[test]
    fn password_policy_bounds() {
        assert_eq!(
            PasswordPolicy::default(),
            PasswordPolicy {
                min_len: 12,
                hibp: false
            }
        );
        for (min_len, ok) in [
            (0, false),
            (7, false),
            (8, true),
            (12, true),
            (128, true),
            (129, false),
            (255, false),
        ] {
            let p = PasswordPolicy {
                min_len,
                hibp: false,
            };
            let expected = if ok {
                Ok(())
            } else {
                Err(PolicyError::OutOfRange { field: "min_len" })
            };
            assert_eq!(validate_policy(&p), expected, "{min_len}");
        }

        let default = PasswordPolicy::default();
        let ascii = |n: usize| "a".repeat(n);
        let wide = |n: usize| "é".repeat(n);
        for (candidate, expected) in [
            (String::new(), Err(PasswordRejection::TooShort { min: 12 })),
            (ascii(11), Err(PasswordRejection::TooShort { min: 12 })),
            (ascii(12), Ok(())),
            (ascii(128), Ok(())),
            (ascii(129), Err(PasswordRejection::TooLong)),
            (wide(11), Err(PasswordRejection::TooShort { min: 12 })),
            (wide(12), Ok(())),
            (wide(128), Ok(())),
            (wide(129), Err(PasswordRejection::TooLong)),
        ] {
            assert_eq!(
                check_password(&default, &candidate),
                expected,
                "{} chars",
                candidate.chars().count()
            );
        }
        let eight = PasswordPolicy {
            min_len: 8,
            hibp: true,
        };
        assert_eq!(
            check_password(&eight, &ascii(7)),
            Err(PasswordRejection::TooShort { min: 8 })
        );
        assert_eq!(check_password(&eight, &ascii(8)), Ok(()));

        assert_eq!(
            serde_json::from_value::<PasswordPolicy>(json!({})).ok(),
            Some(PasswordPolicy::default())
        );
        assert_eq!(
            serde_json::from_value::<PasswordPolicy>(json!({"min_len": 9})).ok(),
            Some(PasswordPolicy {
                min_len: 9,
                hibp: false
            })
        );
        assert!(serde_json::from_value::<PasswordPolicy>(json!({"max_len": 9})).is_err());

        let rendered = format!(
            "{:?} {}",
            PasswordRejection::TooLong,
            PasswordRejection::TooShort { min: 12 }
        );
        assert!(!rendered.contains("aaaa"));
    }

    #[test]
    fn login_names_are_trimmed_lowercased_and_capped() {
        use litellm_domain::identity::login::{MAX_LOGIN_NAME_CHARS, normalize_login_name};
        assert_eq!(
            normalize_login_name("  Alice@Example.COM\t"),
            "alice@example.com"
        );
        assert_eq!(normalize_login_name(""), "");
        let long = "A".repeat(MAX_LOGIN_NAME_CHARS + 50);
        assert_eq!(
            normalize_login_name(&long).chars().count(),
            MAX_LOGIN_NAME_CHARS
        );
        assert_eq!(
            normalize_login_name(&long),
            normalize_login_name(&format!("{long}x"))
        );
    }

    #[test]
    fn invited_addresses_are_normalized_and_never_placeholders() {
        use litellm_domain::identity::login::{
            InviteEmailRejection, MAX_LOGIN_NAME_CHARS, invite_email,
        };
        assert_eq!(
            invite_email("  Alice@Example.COM "),
            Ok("alice@example.com".to_owned())
        );
        for malformed in [
            "",
            "alice",
            "@example.com",
            "alice@",
            "a b@example.com",
            "a@b@example.com",
            "alice@localhost",
            "alice@1.2.3.4",
            "alice@example.com.",
            "j\u{fc}rgen@example.com",
        ] {
            assert_eq!(
                invite_email(malformed),
                Err(InviteEmailRejection::Malformed),
                "{malformed:?}"
            );
        }
        assert_eq!(
            invite_email(&format!("{}@example.com", "a".repeat(MAX_LOGIN_NAME_CHARS))),
            Err(InviteEmailRejection::Malformed)
        );
        for placeholder in ["01j9zk@jit.invalid", "x@JIT.INVALID", " x@Jit.Invalid "] {
            assert_eq!(
                invite_email(placeholder),
                Err(InviteEmailRejection::Placeholder),
                "{placeholder:?}"
            );
        }
        assert!(invite_email("x@sub.jit.invalid").is_ok());
    }

    #[test]
    fn invitations_grant_only_organization_and_team_roles() {
        use litellm_domain::authz::Role;
        use litellm_domain::identity::login::invitable_role;
        for role in [Role::OrgAdmin, Role::TeamAdmin, Role::Member, Role::Viewer] {
            assert!(invitable_role(role), "{role:?}");
        }
        for role in [
            Role::PlatformAdmin,
            Role::PlatformViewer,
            Role::BillingAdmin,
            Role::ProjectAdmin,
        ] {
            assert!(!invitable_role(role), "{role:?}");
        }
    }

    #[test]
    fn throttle_source_is_built_from_an_address() {
        use litellm_domain::identity::throttle::ThrottleSource;
        assert_eq!(
            ThrottleSource::of(ip("2001:db8:1:2:aaaa::1")).as_str(),
            "2001:db8:1:2::/64"
        );
    }

    #[test]
    fn throttle_aggregates_ipv6_per_64_and_delays() {
        let a = throttle_source(ip("2001:db8:1:2:aaaa::1"));
        assert_eq!(a, throttle_source(ip("2001:db8:1:2:bbbb::9")));
        assert_eq!(a, "2001:db8:1:2::/64");
        assert_ne!(a, throttle_source(ip("2001:db8:1:3::1")));
        assert_eq!(throttle_source(ip("203.0.113.9")), "203.0.113.9");
        assert_eq!(throttle_source(ip("::ffff:203.0.113.9")), "203.0.113.9");
        assert_ne!(
            throttle_source(ip("203.0.113.9")),
            throttle_source(ip("203.0.113.10"))
        );

        for (failures, ms) in [
            (0, 0),
            (1, 250),
            (2, 500),
            (3, 1_000),
            (4, 2_000),
            (5, 4_000),
            (6, 5_000),
            (7, 5_000),
            (64, 5_000),
            (65, 5_000),
            (u32::MAX, 5_000),
        ] {
            assert_eq!(
                slow_delay(failures),
                Duration::from_millis(ms),
                "{failures}"
            );
        }

        let default = ThrottleParams::default();
        assert_eq!(
            default,
            ThrottleParams {
                max_failures: 10,
                window_s: 60,
                ban_s: 300
            }
        );
        assert_eq!(validate_throttle(&default), Ok(()));
        for (p, field) in [
            (
                ThrottleParams {
                    max_failures: 100,
                    ..default
                },
                None,
            ),
            (
                ThrottleParams {
                    max_failures: 101,
                    ..default
                },
                Some("max_failures"),
            ),
            (
                ThrottleParams {
                    window_s: 86_400,
                    ..default
                },
                None,
            ),
            (
                ThrottleParams {
                    window_s: 86_401,
                    ..default
                },
                Some("window_s"),
            ),
            (
                ThrottleParams {
                    ban_s: 86_400,
                    ..default
                },
                None,
            ),
            (
                ThrottleParams {
                    ban_s: 86_401,
                    ..default
                },
                Some("ban_s"),
            ),
            (
                ThrottleParams {
                    window_s: 9,
                    ..default
                },
                Some("window_s"),
            ),
            (
                ThrottleParams {
                    window_s: 10,
                    ..default
                },
                None,
            ),
            (
                ThrottleParams {
                    max_failures: 0,
                    ..default
                },
                Some("max_failures"),
            ),
            (
                ThrottleParams {
                    max_failures: 1,
                    ..default
                },
                None,
            ),
            (
                ThrottleParams {
                    ban_s: 0,
                    ..default
                },
                Some("ban_s"),
            ),
            (
                ThrottleParams {
                    ban_s: 1,
                    ..default
                },
                None,
            ),
        ] {
            let expected = field.map_or(Ok(()), |field| Err(PolicyError::OutOfRange { field }));
            assert_eq!(validate_throttle(&p), expected, "{p:?}");
        }
        assert_eq!(
            serde_json::from_value::<ThrottleParams>(json!({"ban_s": 600})).ok(),
            Some(ThrottleParams {
                ban_s: 600,
                ..default
            })
        );
    }

    #[test]
    fn session_idle_and_absolute() {
        let t0 = Timestamp::from_second(1_800_000_000).unwrap();
        let at = |s: i64| t0.checked_add(SignedDuration::from_secs(s)).unwrap();
        const H: i64 = 3_600;
        let p = SessionPolicy::default();
        assert_eq!(
            p,
            SessionPolicy {
                idle_s: 28_800,
                absolute_s: 86_400
            }
        );

        assert!(session_alive(t0, t0, at(8 * H - 1), &p));
        assert_eq!(ttl_for(t0, t0, at(8 * H - 1), &p), Duration::from_secs(1));
        assert!(!session_alive(t0, t0, at(8 * H), &p));
        assert_eq!(ttl_for(t0, t0, at(8 * H), &p), Duration::ZERO);

        assert!(session_alive(t0, at(24 * H - 2), at(24 * H - 1), &p));
        assert!(!session_alive(t0, at(24 * H - 1), at(24 * H), &p));
        assert_eq!(ttl_for(t0, at(24 * H - 1), at(24 * H), &p), Duration::ZERO);
        assert!(!session_alive(t0, at(30 * H), at(30 * H), &p));

        assert_eq!(
            ttl_for(t0, at(20 * H), at(20 * H), &p),
            Duration::from_secs(4 * 3_600)
        );
        assert_eq!(
            ttl_for(t0, at(H), at(2 * H), &p),
            Duration::from_secs(7 * 3_600)
        );
        assert_eq!(ttl_for(t0, at(H), t0, &p), Duration::from_secs(8 * 3_600));
        assert_eq!(
            ttl_for(at(30 * H), at(30 * H), t0, &p),
            Duration::from_secs(8 * 3_600)
        );

        assert_eq!(validate_session_policy(&p), Ok(()));
        for (idle_s, absolute_s, field) in [
            (300, 300, None),
            (299, 86_400, Some("idle_s")),
            (28_800, 28_799, Some("absolute_s")),
            (28_800, 2_592_000, None),
            (28_800, 2_592_001, Some("absolute_s")),
        ] {
            let expected = field.map_or(Ok(()), |field| Err(PolicyError::OutOfRange { field }));
            assert_eq!(
                validate_session_policy(&SessionPolicy { idle_s, absolute_s }),
                expected,
                "{idle_s} {absolute_s}"
            );
        }
        assert_eq!(
            serde_json::from_value::<SessionPolicy>(json!({})).ok(),
            Some(SessionPolicy::default())
        );
    }

    #[test]
    fn return_to_accepts_only_same_origin_relative_paths() {
        for kept in [
            "/ui/keys?x=1",
            "/",
            "/ui",
            "/ui/keys#usage",
            "/ui?next=%2Fui",
            "/ui?next=//evil.example",
            "/ui/a%20b",
        ] {
            assert_eq!(return_to(Some(kept)), kept, "{kept}");
        }
        for rejected in [
            "",
            "//evil.example",
            "///evil.example",
            "/\\evil.example",
            "/\\/evil.example",
            "https://evil.example",
            "http:/evil.example",
            "/%2F%2Fevil.example",
            "/%2f%2fevil.example",
            "/%252F%252Fevil.example",
            "/%25252F%25252Fevil.example",
            "%2F%2Fevil.example",
            "/%5Cevil.example",
            "/%2F%5Cevil.example",
            "javascript:alert(1)",
            "/a\r\nLocation: x",
            "/a%0d%0aLocation:%20x",
            "/\t/evil.example",
            "ui/keys",
            " /ui",
            "/ui keys",
            "/ui/../..//evil.example",
            "/%2e%2e//evil.example",
            "/ü",
            "/%ff",
            "/%zz",
            "/%",
        ] {
            assert_eq!(return_to(Some(rejected)), "/", "{rejected:?}");
        }
        assert_eq!(return_to(None), "/");
        let longest = format!("/{}", "a".repeat(2_047));
        assert_eq!(return_to(Some(&longest)), longest);
        assert_eq!(return_to(Some(&format!("{longest}a"))), "/");
    }

    #[test]
    fn jwt_rules() {
        let expected_algs = [
            "RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "EdDSA",
        ];
        assert_eq!(ALLOWED_ALGS.len(), expected_algs.len());
        for alg in expected_algs {
            assert_eq!(header_acceptable(alg, Some("k1")), Ok(()), "{alg}");
        }
        for alg in [
            "none", "None", "NONE", "HS256", "HS384", "HS512", "rs256", "RS256 ", "ES512", "",
        ] {
            assert_eq!(
                header_acceptable(alg, Some("k1")),
                Err(JwtRejection::AlgNotAllowed),
                "{alg:?}"
            );
        }
        assert_eq!(
            header_acceptable("RS256", None),
            Err(JwtRejection::MissingKid)
        );
        assert_eq!(
            header_acceptable("RS256", Some("")),
            Err(JwtRejection::MissingKid)
        );
        assert_eq!(
            header_acceptable("none", None),
            Err(JwtRejection::AlgNotAllowed)
        );

        let now: i64 = 1_800_000_000;
        let day: u32 = 86_400;
        let check = |iat: i64, exp: i64, nbf: Option<i64>, max: u32| {
            claims_acceptable(Some(iat), Some(exp), nbf, now, max, CLOCK_SKEW_S)
        };
        for (iat, exp) in [(None, Some(now + 60)), (Some(now), None), (None, None)] {
            assert_eq!(
                claims_acceptable(iat, exp, None, now, day, CLOCK_SKEW_S),
                Err(JwtRejection::MissingClaim),
                "{iat:?} {exp:?}"
            );
        }
        for (iat, exp, nbf, max, expected) in [
            (now - 10, now + 3_600, None, day, Ok(())),
            (
                now + 30,
                now + 10,
                None,
                day,
                Err(JwtRejection::NonPositiveLifetime),
            ),
            (now, now, None, day, Err(JwtRejection::NonPositiveLifetime)),
            (now - 1_000, now - 59, None, day, Ok(())),
            (now - 1_000, now - 60, None, day, Err(JwtRejection::Expired)),
            (now - 10, now + 3_600, Some(now + 60), day, Ok(())),
            (
                now - 10,
                now + 3_600,
                Some(now + 61),
                day,
                Err(JwtRejection::NotYetValid),
            ),
            (now + 60, now + 600, None, day, Ok(())),
            (
                now + 61,
                now + 600,
                None,
                day,
                Err(JwtRejection::NotYetValid),
            ),
            (now, now + 86_400, None, day, Ok(())),
            (
                now,
                now + 86_401,
                None,
                day,
                Err(JwtRejection::LifetimeTooLong),
            ),
            (
                now,
                now + 3_601,
                None,
                3_600,
                Err(JwtRejection::LifetimeTooLong),
            ),
            (now, i64::MAX, None, day, Err(JwtRejection::LifetimeTooLong)),
            (
                i64::MIN,
                now + 10,
                None,
                day,
                Err(JwtRejection::LifetimeTooLong),
            ),
            (now - 10, i64::MIN, None, day, Err(JwtRejection::Expired)),
            (
                now - 10,
                now + 10,
                Some(i64::MAX),
                day,
                Err(JwtRejection::NotYetValid),
            ),
            (
                i64::MAX,
                i64::MAX,
                None,
                day,
                Err(JwtRejection::NotYetValid),
            ),
        ] {
            assert_eq!(
                check(iat, exp, nbf, max),
                expected,
                "iat={iat} exp={exp} nbf={nbf:?}"
            );
        }
    }

    fn reference_hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
        let mut block = [0u8; 64];
        if key.len() > 64 {
            block[..32].copy_from_slice(&Sha256::digest(key));
        } else {
            block[..key.len()].copy_from_slice(key);
        }
        let pad = |byte: u8| block.map(|b| b ^ byte);
        let inner = Sha256::new()
            .chain_update(pad(0x36))
            .chain_update(message)
            .finalize();
        Sha256::new()
            .chain_update(pad(0x5c))
            .chain_update(inner)
            .finalize()
            .into()
    }

    #[test]
    fn webhook_signatures_and_privilege_fields() {
        // RFC 4231 test case 2 pins the reference implementation used below.
        assert_eq!(
            hex::encode(reference_hmac_sha256(
                b"Jefe",
                b"what do ya want for nothing?"
            )),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        let secret = b"whsec-test-0123456789abcdef";
        let t: i64 = 1_800_000_000;
        let body = br#"{"decision":"allow"}"#;
        let header = signature_header(secret, t, body).unwrap();
        let mut signed = t.to_string().into_bytes();
        signed.push(b'.');
        signed.extend_from_slice(body);
        assert_eq!(
            header,
            format!(
                "t={t},v1={}",
                hex::encode(reference_hmac_sha256(secret, &signed))
            )
        );

        for (now, expected) in [
            (t, Ok(())),
            (t + 300, Ok(())),
            (t - 300, Ok(())),
            (t + 301, Err(WebhookSigError::Stale)),
            (t - 301, Err(WebhookSigError::Stale)),
            (t + 86_400, Err(WebhookSigError::Stale)),
        ] {
            assert_eq!(
                verify_signature(secret, &header, body, now, 300),
                expected,
                "{now}"
            );
        }
        let compact = header.replace(", ", ",");
        assert_eq!(verify_signature(secret, &compact, body, t, 300), Ok(()));

        assert_eq!(
            verify_signature(secret, &header, br#"{"decision":"deny"}"#, t, 300),
            Err(WebhookSigError::Mismatch)
        );
        assert_eq!(
            verify_signature(b"another-secret", &header, body, t, 300),
            Err(WebhookSigError::Mismatch)
        );
        let v1 = header.rsplit("v1=").next().unwrap().to_owned();
        let flipped = format!(
            "t={t}, v1={}{}",
            if v1.starts_with('0') { '1' } else { '0' },
            &v1[1..]
        );
        assert_eq!(
            verify_signature(secret, &flipped, body, t, 300),
            Err(WebhookSigError::Mismatch)
        );
        let resigned_later = format!("t={}, v1={v1}", t + 1);
        assert_eq!(
            verify_signature(secret, &resigned_later, body, t, 300),
            Err(WebhookSigError::Mismatch)
        );

        for malformed in [
            String::new(),
            format!("t={t}"),
            format!("v1={v1}"),
            format!("t=abc, v1={v1}"),
            format!("t=+{t}, v1={v1}"),
            format!("t=0{t}, v1={v1}"),
            format!("t={t}, t={t}, v1={v1}"),
            format!("t={t}, v1={v1}, v1={v1}"),
            format!("t={t}, v1=zz"),
            format!("t={t}, v1={}", &v1[..62]),
            format!("t={t}, v0={v1}"),
            format!("t={t}; v1={v1}"),
        ] {
            assert_eq!(
                verify_signature(secret, &malformed, body, t, 300),
                Err(WebhookSigError::Malformed),
                "{malformed:?}"
            );
        }
        assert_eq!(
            signature_header(b"", t, body),
            Err(WebhookSigError::EmptySecret)
        );
        assert_eq!(
            verify_signature(b"", &header, body, t, 300),
            Err(WebhookSigError::EmptySecret)
        );
        for err in [
            WebhookSigError::Mismatch,
            WebhookSigError::Malformed,
            WebhookSigError::Stale,
        ] {
            let rendered = format!("{err:?} {err}");
            assert!(
                !rendered.contains("whsec") && !rendered.contains(&v1),
                "{rendered}"
            );
        }

        let key = ApiKeyId::new(Ulid::from_parts(1_793_491_200_000, 1));
        let user = UserId::new(Ulid::from_parts(1_793_491_200_000, 2));
        let team = TeamId::new(Ulid::from_parts(1_793_491_200_000, 3));
        let sa = ServiceAccountId::new(Ulid::from_parts(1_793_491_200_000, 4));
        let parse = |v: serde_json::Value| parse_auth_webhook_response(v.to_string().as_bytes());
        assert_eq!(
            parse(json!({"decision": "allow", "principal": {"key_id": key}, "ttl_seconds": 30})),
            Ok(AuthWebhookResponse {
                decision: WebhookDecision::Allow,
                principal: Some(WebhookPrincipal::Key(key)),
                ttl_seconds: 30
            })
        );
        assert_eq!(
            parse(
                json!({"decision": "allow", "principal": {"user_id": user, "team_id": team}, "ttl_seconds": 0})
            ),
            Ok(AuthWebhookResponse {
                decision: WebhookDecision::Allow,
                principal: Some(WebhookPrincipal::UserTeam(user, team)),
                ttl_seconds: 0
            })
        );
        assert_eq!(
            parse(
                json!({"decision": "allow", "principal": {"service_account_id": sa}, "ttl_seconds": 4_294_967_295_u32})
            ),
            Ok(AuthWebhookResponse {
                decision: WebhookDecision::Allow,
                principal: Some(WebhookPrincipal::ServiceAccount(sa)),
                ttl_seconds: u32::MAX
            })
        );
        assert_eq!(
            parse(json!({"decision": "deny", "ttl_seconds": 10})),
            Ok(AuthWebhookResponse {
                decision: WebhookDecision::Deny,
                principal: None,
                ttl_seconds: 10
            })
        );

        assert_eq!(
            parse(
                json!({"decision": "allow", "principal": {"key_id": key}, "ttl_seconds": 30, "role": "platform_admin"})
            ),
            Err(WebhookError::ForbiddenField("role".to_owned()))
        );
        for field in [
            "roles",
            "scopes",
            "limits",
            "models",
            "max_budget",
            "grants",
        ] {
            assert_eq!(
                parse(
                    json!({"decision": "allow", "principal": {"key_id": key}, "ttl_seconds": 30, field: ["x"]})
                ),
                Err(WebhookError::ForbiddenField(field.to_owned())),
                "{field}"
            );
        }
        assert_eq!(
            parse(
                json!({"decision": "allow", "principal": {"key_id": key, "role": "platform_admin"}, "ttl_seconds": 30})
            ),
            Err(WebhookError::ForbiddenField("role".to_owned()))
        );

        for (field, shown) in [
            ("ro\nle".to_owned(), "ro\\nle".to_owned()),
            ("r\u{f4}le".to_owned(), "r\\u{f4}le".to_owned()),
            ("x".repeat(200), "x".repeat(64)),
        ] {
            assert_eq!(
                parse(json!({"decision": "deny", "ttl_seconds": 1, field.as_str(): 1})),
                Err(WebhookError::ForbiddenField(shown)),
                "{field:?}"
            );
        }
        for shape in [
            json!({"decision": "allow", "ttl_seconds": 30}),
            json!({"decision": "allow", "principal": null, "ttl_seconds": 30}),
            json!({"decision": "allow", "principal": {}, "ttl_seconds": 30}),
            json!({"decision": "allow", "principal": {"key_id": key, "user_id": user}, "ttl_seconds": 30}),
            json!({"decision": "allow", "principal": {"user_id": user}, "ttl_seconds": 30}),
            json!({"decision": "allow", "principal": {"team_id": team}, "ttl_seconds": 30}),
            json!({"decision": "deny", "principal": {"key_id": key}, "ttl_seconds": 30}),
        ] {
            assert_eq!(
                parse(shape.clone()),
                Err(WebhookError::InvalidPrincipal),
                "{shape}"
            );
        }
        for malformed in [
            json!({"decision": "maybe", "ttl_seconds": 30}),
            json!({"decision": "allow", "principal": {"key_id": "not-a-ulid"}, "ttl_seconds": 30}),
            json!({"decision": "deny", "ttl_seconds": -1}),
            json!({"decision": "deny", "ttl_seconds": 4_294_967_296_u64}),
            json!({"decision": "deny"}),
            json!(["deny"]),
            json!({"decision": "allow", "principal": "key", "ttl_seconds": 30}),
        ] {
            assert_eq!(
                parse(malformed.clone()),
                Err(WebhookError::Malformed),
                "{malformed}"
            );
        }
        assert_eq!(
            parse_auth_webhook_response(b"not json"),
            Err(WebhookError::Malformed)
        );
        assert_eq!(
            parse_auth_webhook_response(
                br#"{"decision":"deny","decision":"allow","ttl_seconds":1}"#
            ),
            Err(WebhookError::Malformed)
        );

        assert_eq!(
            parse_sso_webhook_response(br#"{"display_name":"Ada","groups":["eng","ops"]}"#),
            Ok(SsoWebhookResponse {
                display_name: Some("Ada".to_owned()),
                groups: vec!["eng".to_owned(), "ops".to_owned()]
            })
        );
        assert_eq!(
            parse_sso_webhook_response(b"{}"),
            Ok(SsoWebhookResponse {
                display_name: None,
                groups: Vec::new()
            })
        );
        assert_eq!(
            parse_sso_webhook_response(br#"{"groups":["eng"],"roles":["platform_admin"]}"#),
            Err(WebhookError::ForbiddenField("roles".to_owned()))
        );
        assert_eq!(
            parse_sso_webhook_response(br#"{"display_name":5}"#),
            Err(WebhookError::Malformed)
        );

        let request = AuthWebhookRequest {
            method: "POST".to_owned(),
            path: "/v1/chat/completions".to_owned(),
            client_ip: ip("203.0.113.9"),
            headers: [("x-tenant".to_owned(), "acme".to_owned())]
                .into_iter()
                .collect(),
            credential_sha256: "ab".repeat(32),
        };
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            json!({
                "method": "POST",
                "path": "/v1/chat/completions",
                "client_ip": "203.0.113.9",
                "headers": {"x-tenant": "acme"},
                "credential_sha256": "ab".repeat(32),
            })
        );
    }
}

mod providers_mapping_login {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::LazyLock;

    use litellm_domain::authz::{Role, RoleGrant, RoleScope};
    use litellm_domain::identity::login::{
        IdentityChannel, InvitationMatch, LinkedUser, LoginDenied, LoginFacts, LoginMethod,
        LoginPlan, OrgAuthPolicy, UserStatus, VerifiedAssertion, decide_login, email_trusted,
    };
    use litellm_domain::identity::mapping::{
        GrantTarget, MappingError, MappingMatch, MappingTarget, RoleDiff, RoleMapping, RoleSync,
        effective_grants, mapping_write_allowed, max_role_allowed, sync_diff,
    };
    use litellm_domain::identity::provider::{
        ConfigError, EmailTrust, OidcTemplate, ProviderConfig, ProviderKind, ProviderScope,
        Unregistered, WebhookMode, allowed_scope, check_team_refs, required_features,
        validate_config,
    };
    use litellm_domain::ids::{
        IdentityProviderId, InvitationId, OrgId, RoleMappingId, TeamId, UserId,
    };
    use litellm_domain::license::feature::FeatureId;
    use rust_decimal::Decimal;
    use serde_json::{Value, json};
    use ulid::Ulid;

    fn u(n: u128) -> Ulid {
        Ulid::from_parts(1_793_491_200_000, n)
    }
    fn org(n: u128) -> OrgId {
        OrgId::new(u(n))
    }
    fn team(n: u128) -> TeamId {
        TeamId::new(u(n))
    }
    fn user(n: u128) -> UserId {
        UserId::new(u(n))
    }
    fn provider(n: u128) -> IdentityProviderId {
        IdentityProviderId::new(u(n))
    }

    const TID: &str = "6f1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d";
    const OTHER_TID: &str = "0a0b0c0d-1e1f-4a4b-8c8d-9e9f0a1b2c3d";

    fn oidc() -> Value {
        json!({
            "template": "generic",
            "issuer": "https://idp.example/realms/acme",
            "client_id": "gateway",
            "scopes": ["openid", "email"],
            "email_trust": "verified_claim"
        })
    }
    fn microsoft(issuer_tenant: &str, tenant_id: &str) -> Value {
        json!({
            "template": {"microsoft": {"tenant_id": tenant_id}},
            "issuer": format!("https://login.microsoftonline.com/{issuer_tenant}/v2.0"),
            "client_id": "gateway",
            "scopes": ["openid"],
            "email_trust": "tenant_pinned"
        })
    }
    fn saml() -> Value {
        json!({
            "idp_metadata_xml": "<EntityDescriptor entityID=\"https://idp.example/saml\"/>",
            "idp_entity_id": "https://idp.example/saml",
            "sp_entity_id": "https://gw.example/saml"
        })
    }
    fn jwt() -> Value {
        json!({
            "issuer": "https://idp.example",
            "audience": "gateway",
            "jwks_uri": "https://idp.example/jwks"
        })
    }
    fn introspection() -> Value {
        json!({
            "endpoint": "https://idp.example/introspect",
            "client_id": "gateway",
            "user_field": "sub",
            "team_field": "team"
        })
    }
    fn trusted_header() -> Value {
        json!({"user_id_header": "X-Forwarded-User"})
    }
    fn auth_webhook() -> Value {
        json!({"url": "https://hook.example/auth", "mode": "exclusive"})
    }
    fn sso_webhook() -> Value {
        json!({"url": "https://hook.example/sso"})
    }
    fn with(mut base: Value, key: &str, value: Value) -> Value {
        base.as_object_mut().unwrap().insert(key.to_owned(), value);
        base
    }
    fn invalid(field: &'static str, reason: &'static str) -> ConfigError {
        ConfigError::Invalid { field, reason }
    }

    type ScopeRow = (
        ProviderKind,
        &'static str,
        bool,
        &'static [FeatureId],
        &'static [FeatureId],
    );
    type CeilingCase<'a> = (
        MappingTarget,
        ProviderScope,
        Role,
        &'a [RoleGrant],
        bool,
        Result<(), MappingError>,
    );

    const PLATFORM: ProviderScope = ProviderScope::Platform;
    fn org_scope() -> ProviderScope {
        ProviderScope::Org(org(1))
    }

    #[test]
    fn scope_table_8_21_2() {
        use FeatureId as F;
        use ProviderKind as K;
        let table: [ScopeRow; 8] = [
            (K::Oidc, "oidc", true, &[], &[F::OrgIdp]),
            (
                K::Saml,
                "saml",
                true,
                &[F::SamlSso],
                &[F::SamlSso, F::OrgIdp],
            ),
            (K::Scim, "scim", true, &[F::Scim], &[F::Scim, F::OrgIdp]),
            (K::Jwt, "jwt", true, &[F::JwtAuth], &[F::JwtAuth, F::OrgIdp]),
            (
                K::Oauth2Introspection,
                "oauth2_introspection",
                false,
                &[F::Oauth2Introspection],
                &[F::Oauth2Introspection, F::OrgIdp],
            ),
            (K::Oauth2Proxy, "oauth2_proxy", false, &[], &[F::OrgIdp]),
            (
                K::CustomAuthWebhook,
                "custom_auth_webhook",
                false,
                &[],
                &[F::OrgIdp],
            ),
            (
                K::CustomSsoWebhook,
                "custom_sso_webhook",
                false,
                &[F::CustomSsoWebhook],
                &[F::CustomSsoWebhook, F::OrgIdp],
            ),
        ];
        for (kind, name, org_allowed, platform_features, org_features) in table {
            assert_eq!(kind.name(), name);
            assert_eq!(name.parse::<K>(), Ok(kind));
            assert!(allowed_scope(kind, PLATFORM), "{name} platform");
            assert_eq!(allowed_scope(kind, org_scope()), org_allowed, "{name} org");
            assert_eq!(
                required_features(kind, PLATFORM),
                platform_features,
                "{name}"
            );
            assert_eq!(required_features(kind, org_scope()), org_features, "{name}");
        }
        assert!("ldap".parse::<K>().is_err());
    }

    #[test]
    fn config_validation_accepts_baselines_with_design_defaults() {
        let Ok(ProviderConfig::Saml(s)) = validate_config(ProviderKind::Saml, PLATFORM, &saml())
        else {
            panic!("saml baseline")
        };
        assert!(s.want_assertions_signed);
        assert!(!s.allow_idp_initiated);
        assert_eq!(s.max_issue_delay_s, 90);
        assert!(!s.allowed_signature_algorithms.is_empty());
        assert!(
            s.allowed_signature_algorithms
                .iter()
                .all(|a| !a.contains("sha1"))
        );
        let Ok(ProviderConfig::Scim(c)) = validate_config(ProviderKind::Scim, PLATFORM, &json!({}))
        else {
            panic!("scim baseline")
        };
        assert_eq!(c.guard.threshold_min, 50);
        assert_eq!(c.guard.threshold_pct, Decimal::new(10, 2));
        assert_eq!(c.guard.window_s, 900);
        let Ok(ProviderConfig::Jwt(j)) = validate_config(ProviderKind::Jwt, PLATFORM, &jwt())
        else {
            panic!("jwt baseline")
        };
        assert_eq!(j.max_token_lifetime_s, 86_400);
        assert_eq!(j.unregistered_behavior, Unregistered::Reject);
        assert_eq!(j.claim_map.user_id, "sub");
        let Ok(ProviderConfig::AuthWebhook(w)) =
            validate_config(ProviderKind::CustomAuthWebhook, PLATFORM, &auth_webhook())
        else {
            panic!("auth webhook baseline")
        };
        assert_eq!(w.timeout_ms, 2000);
        assert!(!w.forward_credential);
        assert_eq!(w.mode, WebhookMode::Exclusive);
        let Ok(ProviderConfig::Oidc(o)) = validate_config(ProviderKind::Oidc, org_scope(), &oidc())
        else {
            panic!("oidc baseline")
        };
        assert_eq!(o.template, OidcTemplate::Generic);
        assert_eq!(o.claim_map.subject, "sub");
        for (kind, json) in [
            (ProviderKind::Oauth2Introspection, introspection()),
            (ProviderKind::Oauth2Proxy, trusted_header()),
            (ProviderKind::CustomSsoWebhook, sso_webhook()),
        ] {
            assert!(
                validate_config(kind, PLATFORM, &json).is_ok(),
                "{}",
                kind.name()
            );
        }
    }

    #[test]
    fn config_validation_rejects_inline_secrets_and_bad_values() {
        for key in ["client_secret", "private_key", "hmac_secret"] {
            let top = with(oidc(), key, json!("s"));
            assert_eq!(
                validate_config(ProviderKind::Oidc, PLATFORM, &top),
                Err(ConfigError::InlineSecret { key })
            );
            let nested = with(
                auth_webhook(),
                "extra",
                json!([{"inner": {(key.to_uppercase()): "s"}}]),
            );
            assert_eq!(
                validate_config(ProviderKind::CustomAuthWebhook, PLATFORM, &nested),
                Err(ConfigError::InlineSecret { key })
            );
        }

        assert_eq!(
            validate_config(ProviderKind::Oauth2Proxy, org_scope(), &trusted_header()),
            Err(ConfigError::ScopeNotAllowed {
                kind: ProviderKind::Oauth2Proxy
            })
        );

        let http_hook = with(auth_webhook(), "url", json!("http://hook.example/auth"));
        assert_eq!(
            validate_config(ProviderKind::CustomAuthWebhook, PLATFORM, &http_hook),
            Err(invalid("url", "https_required"))
        );
        let http_sso = with(sso_webhook(), "url", json!("http://hook.example/sso"));
        assert_eq!(
            validate_config(ProviderKind::CustomSsoWebhook, PLATFORM, &http_sso),
            Err(invalid("url", "https_required"))
        );
        for (ms, ok) in [(0, false), (1, true), (5000, true), (5001, false)] {
            let hook = with(auth_webhook(), "timeout_ms", json!(ms));
            let sso = with(sso_webhook(), "timeout_ms", json!(ms));
            let want = if ok {
                Ok(())
            } else {
                Err(invalid("timeout_ms", "out_of_range"))
            };
            assert_eq!(
                validate_config(ProviderKind::CustomAuthWebhook, PLATFORM, &hook).map(|_| ()),
                want,
                "{ms}"
            );
            assert_eq!(
                validate_config(ProviderKind::CustomSsoWebhook, PLATFORM, &sso).map(|_| ()),
                want,
                "{ms}"
            );
        }
        for header in [
            "Authorization",
            "proxy-authorization",
            "Cookie",
            "x-litellm-api-key",
            "x-api-key",
            "api-key",
            "x-goog-api-key",
            "anthropic-api-key",
            "X-Forwarded-For",
        ] {
            let leaky = with(
                auth_webhook(),
                "header_allowlist",
                json!(["X-Tenant", header]),
            );
            assert_eq!(
                validate_config(ProviderKind::CustomAuthWebhook, PLATFORM, &leaky),
                Err(invalid("header_allowlist", "never_forwarded")),
                "{header}"
            );
        }
        let safe = with(
            auth_webhook(),
            "header_allowlist",
            json!(["X-Tenant", "User-Agent"]),
        );
        assert!(validate_config(ProviderKind::CustomAuthWebhook, PLATFORM, &safe).is_ok());

        let sha1 = "http://www.w3.org/2000/09/xmldsig#rsa-sha1";
        let sha256 = "http://www.w3.org/2001/04/xmldsig-more#rsa-sha256";
        for algs in [json!([sha256, sha1]), json!([])] {
            let s = with(saml(), "allowed_signature_algorithms", algs);
            assert_eq!(
                validate_config(ProviderKind::Saml, PLATFORM, &s).map(|_| ()),
                Err(invalid("allowed_signature_algorithms", "not_allowed"))
            );
        }
        let narrowed = with(saml(), "allowed_signature_algorithms", json!([sha256]));
        assert!(validate_config(ProviderKind::Saml, PLATFORM, &narrowed).is_ok());
        for (delay, ok) in [(0, false), (1, true), (300, true), (301, false)] {
            let s = with(saml(), "max_issue_delay_s", json!(delay));
            assert_eq!(
                validate_config(ProviderKind::Saml, PLATFORM, &s).is_ok(),
                ok,
                "{delay}"
            );
        }

        for (field, name) in [
            ("user_id_header", "X-Role"),
            ("email_header", "x-user-roles"),
            ("team_header", "X-SCOPE"),
        ] {
            let h = with(trusted_header(), field, json!(name));
            let want_field = match field {
                "user_id_header" => "user_id_header",
                "email_header" => "email_header",
                _ => "team_header",
            };
            assert_eq!(
                validate_config(ProviderKind::Oauth2Proxy, PLATFORM, &h).map(|_| ()),
                Err(invalid(want_field, "privilege_header")),
                "{name}"
            );
        }

        let common = with(
            jwt(),
            "issuer",
            json!("https://login.microsoftonline.com/common/v2.0"),
        );
        assert_eq!(
            validate_config(ProviderKind::Jwt, org_scope(), &common).map(|_| ()),
            Err(invalid("tenant_claim", "required_for_multi_tenant_issuer"))
        );
        assert!(validate_config(ProviderKind::Jwt, PLATFORM, &common).is_ok());
        let pinned = with(common, "tenant_claim", json!(["tid", TID]));
        assert!(validate_config(ProviderKind::Jwt, org_scope(), &pinned).is_ok());
        let google = with(jwt(), "issuer", json!("accounts.google.com"));
        assert_eq!(
            validate_config(ProviderKind::Jwt, org_scope(), &google).map(|_| ()),
            Err(invalid("tenant_claim", "required_for_multi_tenant_issuer"))
        );

        let no_openid = with(oidc(), "scopes", json!(["email"]));
        assert_eq!(
            validate_config(ProviderKind::Oidc, PLATFORM, &no_openid).map(|_| ()),
            Err(invalid("scopes", "missing_openid"))
        );
        for stable in ["sub", "oid"] {
            let ok = with(oidc(), "claim_map", json!({"subject": stable}));
            assert!(
                validate_config(ProviderKind::Oidc, PLATFORM, &ok).is_ok(),
                "{stable}"
            );
        }
        for mutable in ["email", "preferred_username", "name", "upn"] {
            let bad = with(oidc(), "claim_map", json!({"subject": mutable}));
            assert_eq!(
                validate_config(ProviderKind::Oidc, PLATFORM, &bad).map(|_| ()),
                Err(invalid("claim_map.subject", "not_a_stable_identifier")),
                "{mutable}"
            );
        }
        let loopback = with(oidc(), "issuer", json!("http://127.0.0.1:8080/realms/acme"));
        assert!(validate_config(ProviderKind::Oidc, PLATFORM, &loopback).is_ok());
        assert_eq!(
            validate_config(ProviderKind::Oidc, org_scope(), &loopback).map(|_| ()),
            Err(invalid("issuer", "https_required"))
        );
        let other_org = json!({"auto_create_team_org_id": org(2).to_string()});
        assert_eq!(
            validate_config(ProviderKind::Scim, org_scope(), &other_org).map(|_| ()),
            Err(invalid("auto_create_team_org_id", "other_org"))
        );
        let own_org = json!({"auto_create_team_org_id": org(1).to_string()});
        assert!(validate_config(ProviderKind::Scim, org_scope(), &own_org).is_ok());
        let bad_pct = json!({"guard": {"threshold_pct": 0}});
        assert_eq!(
            validate_config(ProviderKind::Scim, PLATFORM, &bad_pct).map(|_| ()),
            Err(invalid("guard.threshold_pct", "out_of_range"))
        );
        let unknown = with(oidc(), "admin_role", json!("platform_admin"));
        assert!(matches!(
            validate_config(ProviderKind::Oidc, PLATFORM, &unknown),
            Err(ConfigError::Malformed { .. })
        ));
    }

    #[test]
    fn config_errors_never_echo_secret_values() {
        let secret = "s3cr3t-Zq9-never-print";
        let cases = [
            (
                ProviderKind::Oidc,
                with(oidc(), "client_secret", json!(secret)),
            ),
            (ProviderKind::Oidc, with(oidc(), "scopes", json!(secret))),
            (ProviderKind::Oidc, with(oidc(), "token", json!(secret))),
            (
                ProviderKind::Jwt,
                with(jwt(), "max_token_lifetime_s", json!(secret)),
            ),
            (
                ProviderKind::CustomAuthWebhook,
                with(
                    auth_webhook(),
                    "header_allowlist",
                    json!([secret, "authorization"]),
                ),
            ),
            (
                ProviderKind::Oauth2Proxy,
                with(
                    trusted_header(),
                    "user_id_header",
                    json!(format!("{secret}-role")),
                ),
            ),
        ];
        for (kind, json) in cases {
            let err = validate_config(kind, PLATFORM, &json).unwrap_err();
            assert!(!format!("{err:?}").contains(secret), "{err:?}");
            assert!(!err.to_string().contains(secret), "{err}");
        }
    }

    fn grant(role: Role, scope: RoleScope) -> RoleGrant {
        RoleGrant { role, scope }
    }

    #[test]
    fn mapping_ceiling_chain() {
        use MappingError as E;
        use MappingTarget as T;
        use Role::*;
        let (o1, o2, t1, t2) = (org(1), org(2), team(11), team(12));
        let pa = [grant(PlatformAdmin, RoleScope::Platform)];
        let oa = [grant(OrgAdmin, RoleScope::Org(o1))];
        let ta = [grant(TeamAdmin, RoleScope::Team(t1))];
        let os = ProviderScope::Org(o1);
        let ps = ProviderScope::Platform;
        let cases: [CeilingCase<'_>; 22] = [
            (T::Org(o1, OrgAdmin), os, OrgAdmin, &oa, false, Ok(())),
            (T::Team(o1, t1, TeamAdmin), os, OrgAdmin, &oa, false, Ok(())),
            (T::Team(o1, t1, Viewer), os, Member, &oa, false, Ok(())),
            (
                T::Team(o2, t2, TeamAdmin),
                os,
                OrgAdmin,
                &oa,
                false,
                Err(E::OrgProviderOtherOrg),
            ),
            (
                T::Org(o2, OrgAdmin),
                os,
                OrgAdmin,
                &pa,
                false,
                Err(E::OrgProviderOtherOrg),
            ),
            (
                T::Platform(PlatformAdmin),
                os,
                OrgAdmin,
                &pa,
                true,
                Err(E::OrgProviderPlatformRole),
            ),
            (
                T::Org(o1, OrgAdmin),
                os,
                PlatformAdmin,
                &pa,
                false,
                Err(E::OrgMaxAboveOrgAdmin),
            ),
            (
                T::Org(o1, OrgAdmin),
                os,
                PlatformViewer,
                &pa,
                false,
                Err(E::OrgMaxAboveOrgAdmin),
            ),
            (
                T::Platform(PlatformAdmin),
                ps,
                PlatformAdmin,
                &pa,
                false,
                Err(E::PlatformRoleNeedsConfirmation),
            ),
            (
                T::Platform(PlatformAdmin),
                ps,
                PlatformAdmin,
                &pa,
                true,
                Ok(()),
            ),
            (
                T::Platform(PlatformViewer),
                ps,
                PlatformViewer,
                &pa,
                true,
                Ok(()),
            ),
            (
                T::Platform(PlatformAdmin),
                ps,
                PlatformViewer,
                &pa,
                true,
                Err(E::AboveProviderMax),
            ),
            (
                T::Platform(BillingAdmin),
                ps,
                PlatformAdmin,
                &pa,
                true,
                Err(E::BillingAdminNotMappable),
            ),
            (
                T::Org(o1, OrgAdmin),
                ps,
                BillingAdmin,
                &pa,
                false,
                Err(E::BillingAdminNotMappable),
            ),
            (
                T::Team(o1, t1, TeamAdmin),
                os,
                Member,
                &oa,
                false,
                Err(E::AboveProviderMax),
            ),
            (
                T::Org(o1, OrgAdmin),
                ps,
                TeamAdmin,
                &pa,
                false,
                Err(E::AboveProviderMax),
            ),
            (T::Team(o1, t1, Viewer), ps, Member, &pa, false, Ok(())),
            (
                T::Team(o1, t1, Member),
                ps,
                ProjectAdmin,
                &pa,
                false,
                Err(E::AboveProviderMax),
            ),
            (
                T::Org(o1, OrgAdmin),
                os,
                OrgAdmin,
                &ta,
                false,
                Err(E::AboveCreator),
            ),
            (
                T::Team(o1, t1, Member),
                os,
                OrgAdmin,
                &ta,
                false,
                Err(E::AboveCreator),
            ),
            (
                T::Org(o1, OrgAdmin),
                ps,
                OrgAdmin,
                &oa,
                false,
                Err(E::AboveCreator),
            ),
            (
                T::Org(o1, Member),
                os,
                OrgAdmin,
                &oa,
                false,
                Err(E::RoleDoesNotFitTarget),
            ),
        ];
        for (target, scope, max, creator, confirm, want) in cases {
            assert_eq!(
                mapping_write_allowed(&target, scope, max, creator, confirm),
                want,
                "{target:?} {scope:?} max={max:?} creator={creator:?} confirm={confirm}"
            );
        }
        assert_eq!(
            mapping_write_allowed(&T::Team(o1, t1, ProjectAdmin), os, OrgAdmin, &oa, false),
            Err(E::RoleDoesNotFitTarget)
        );
        assert_eq!(max_role_allowed(os, OrgAdmin, &ta), Err(E::AboveCreator));
        assert_eq!(max_role_allowed(os, OrgAdmin, &oa), Ok(()));
        assert_eq!(max_role_allowed(os, Member, &oa), Ok(()));
        assert_eq!(
            max_role_allowed(ProviderScope::Org(o2), Member, &oa),
            Err(E::AboveCreator)
        );
        assert_eq!(max_role_allowed(ps, Member, &oa), Err(E::AboveCreator));
        assert_eq!(max_role_allowed(ps, PlatformAdmin, &pa), Ok(()));
    }

    fn assertion(groups: &[&str], claims: &[(&str, &[&str])]) -> VerifiedAssertion {
        VerifiedAssertion {
            provider: provider(1),
            subject: "subject-1".to_owned(),
            email: Some("dev@acme.example".to_owned()),
            email_verified: Some(true),
            tenant: None,
            display_name: None,
            groups: groups.iter().map(|g| (*g).to_owned()).collect(),
            claims: claims
                .iter()
                .map(|(k, vs)| {
                    (
                        (*k).to_owned(),
                        vs.iter().map(|v| (*v).to_owned()).collect(),
                    )
                })
                .collect::<BTreeMap<_, _>>(),
        }
    }

    fn mapping(n: u128, m: MappingMatch, target: MappingTarget, confirm: bool) -> RoleMapping {
        RoleMapping {
            id: RoleMappingId::new(u(n)),
            match_: m,
            target,
            confirm_platform_role: confirm,
        }
    }

    #[test]
    fn evaluation_rechecks_lowered_max_role() {
        let (o1, t1) = (org(1), team(11));
        let oa = [grant(Role::OrgAdmin, RoleScope::Org(o1))];
        let scope = ProviderScope::Org(o1);
        let admins = MappingTarget::Org(o1, Role::OrgAdmin);
        let devs = MappingTarget::Team(o1, t1, Role::Member);
        let ops = MappingTarget::Team(o1, t1, Role::Viewer);
        let mappings = [
            mapping(1, MappingMatch::Group("admins".into()), admins, false),
            mapping(2, MappingMatch::Group("devs".into()), devs, false),
            mapping(
                3,
                MappingMatch::ClaimValue {
                    claim: "dept".into(),
                    value: "ops".into(),
                },
                ops,
                false,
            ),
            mapping(4, MappingMatch::Group("nobody".into()), ops, false),
        ];
        for m in &mappings {
            assert_eq!(
                mapping_write_allowed(&m.target, scope, Role::OrgAdmin, &oa, false),
                Ok(())
            );
        }
        let a = assertion(&["admins", "devs", "dept"], &[("dept", &["ops"])]);

        let at_write = effective_grants(&mappings, &a, scope, Role::OrgAdmin);
        assert_eq!(at_write.grants, BTreeSet::from([admins, devs, ops]));
        assert!(at_write.dropped.is_empty());

        let lowered = effective_grants(&mappings, &a, scope, Role::Member);
        assert_eq!(lowered.grants, BTreeSet::from([devs, ops]));
        assert_eq!(
            lowered.dropped,
            vec![(RoleMappingId::new(u(1)), MappingError::AboveProviderMax)]
        );

        let platform_rows = [
            mapping(
                5,
                MappingMatch::Group("admins".into()),
                MappingTarget::Platform(Role::PlatformAdmin),
                false,
            ),
            mapping(
                6,
                MappingMatch::ScimGroup("admins".into()),
                MappingTarget::Platform(Role::PlatformViewer),
                true,
            ),
        ];
        let on_org = effective_grants(&platform_rows, &a, scope, Role::OrgAdmin);
        assert!(on_org.grants.is_empty());
        assert_eq!(
            on_org.dropped,
            vec![
                (
                    RoleMappingId::new(u(5)),
                    MappingError::OrgProviderPlatformRole
                ),
                (
                    RoleMappingId::new(u(6)),
                    MappingError::OrgProviderPlatformRole
                ),
            ]
        );
        let on_platform = effective_grants(
            &platform_rows,
            &a,
            ProviderScope::Platform,
            Role::PlatformAdmin,
        );
        assert_eq!(
            on_platform.grants,
            BTreeSet::from([MappingTarget::Platform(Role::PlatformViewer)])
        );
        assert_eq!(
            on_platform.dropped,
            vec![(
                RoleMappingId::new(u(5)),
                MappingError::PlatformRoleNeedsConfirmation
            )]
        );
        let unmapped = effective_grants(&mappings, &assertion(&[], &[]), scope, Role::OrgAdmin);
        assert!(unmapped.grants.is_empty() && unmapped.dropped.is_empty());
        let moved = [mapping(
            7,
            MappingMatch::Group("devs".into()),
            MappingTarget::Team(org(2), team(12), Role::Member),
            false,
        )];
        let reloaded = effective_grants(&moved, &a, scope, Role::OrgAdmin);
        assert!(reloaded.grants.is_empty());
        assert_eq!(
            reloaded.dropped,
            vec![(RoleMappingId::new(u(7)), MappingError::OrgProviderOtherOrg)]
        );
    }

    #[test]
    fn sync_diff_modes() {
        let a: GrantTarget = MappingTarget::Org(org(1), Role::OrgAdmin);
        let b: GrantTarget = MappingTarget::Team(org(1), team(11), Role::Member);
        let c: GrantTarget = MappingTarget::Team(org(1), team(12), Role::Viewer);
        let current = BTreeSet::from([a, b]);
        let desired = BTreeSet::from([b, c]);

        let diff = sync_diff(&current, &desired, RoleSync::Sync, false);
        assert_eq!(
            diff,
            RoleDiff {
                add: vec![c],
                remove: vec![a]
            }
        );
        let applied: BTreeSet<GrantTarget> = current
            .iter()
            .filter(|g| !diff.remove.contains(g))
            .chain(diff.add.iter())
            .copied()
            .collect();
        assert_eq!(applied, desired);
        assert_eq!(
            sync_diff(&applied, &desired, RoleSync::Sync, false),
            RoleDiff::default()
        );
        assert_eq!(sync_diff(&current, &desired, RoleSync::Sync, true), diff);

        assert_eq!(
            sync_diff(&current, &desired, RoleSync::JitOnly, false),
            RoleDiff::default()
        );
        assert_eq!(
            sync_diff(&BTreeSet::new(), &desired, RoleSync::JitOnly, true),
            RoleDiff {
                add: vec![b, c],
                remove: vec![]
            }
        );
        assert_eq!(
            sync_diff(&current, &desired, RoleSync::JitOnly, true),
            RoleDiff {
                add: vec![c],
                remove: vec![]
            }
        );
        assert_eq!(RoleSync::JitOnly.name(), "jit_only");
        assert_eq!("sync".parse::<RoleSync>(), Ok(RoleSync::Sync));
    }

    const NONE: &[String] = &[];
    const NO_INVITATIONS: &[InvitationMatch] = &[];
    static NO_POLICIES: BTreeMap<OrgId, OrgAuthPolicy> = BTreeMap::new();
    static OPEN_POLICIES: LazyLock<BTreeMap<OrgId, OrgAuthPolicy>> = LazyLock::new(|| {
        let open = OrgAuthPolicy {
            sso_enforced: false,
            allowed_providers: vec![],
        };
        BTreeMap::from([(org(1), open.clone()), (org(2), open)])
    });

    fn facts(method: LoginMethod) -> LoginFacts<'static> {
        LoginFacts {
            method,
            linked_user: None,
            jit_enabled: false,
            email: Some("dev@acme.example"),
            email_trusted: true,
            verified_domain_org: None,
            invitations: NO_INVITATIONS,
            invitable_email: false,
            allowed_email_domains: NONE,
            required_groups: NONE,
            groups: NONE,
            org_policies: &OPEN_POLICIES,
            user_is_platform_admin: false,
        }
    }

    #[test]
    fn a_password_login_never_provisions_a_user() {
        assert_eq!(
            decide_login(&facts(LoginMethod::LocalPassword)),
            Err(LoginDenied::NotProvisioned)
        );
    }

    #[test]
    fn decide_login_steps() {
        use LoginDenied as D;
        use LoginPlan as P;
        let (o1, o2) = (org(1), org(2));
        let platform = LoginMethod::Sso {
            provider: provider(1),
            scope: ProviderScope::Platform,
        };
        let org_sso = LoginMethod::Sso {
            provider: provider(2),
            scope: ProviderScope::Org(o1),
        };
        let linked = |status, home_org| {
            Some(LinkedUser {
                id: user(7),
                status,
                home_org,
            })
        };
        let active = linked(UserStatus::Active, Some(o1));
        let untrusted = email_trusted(
            EmailTrust::VerifiedClaim,
            &VerifiedAssertion {
                email_verified: Some(false),
                ..assertion(&[], &[])
            },
            None,
        );
        assert!(!untrusted);
        let acme = ["acme.example".to_owned()];
        let staff = ["staff".to_owned(), "eng".to_owned()];
        let only_eng = ["eng".to_owned()];
        let enforced_p3 = OrgAuthPolicy {
            sso_enforced: true,
            allowed_providers: vec![provider(3)],
        };
        let listed_p3 = OrgAuthPolicy {
            sso_enforced: false,
            allowed_providers: vec![provider(3)],
        };
        let enforced_any = OrgAuthPolicy {
            sso_enforced: true,
            allowed_providers: vec![],
        };
        let o1_enforced_p3 = BTreeMap::from([(o1, enforced_p3.clone())]);
        let o1_listed_p3 = BTreeMap::from([(o1, listed_p3)]);
        let o1_enforced_any = BTreeMap::from([(o1, enforced_any)]);
        let o1_open_o2_enforced_p3 =
            BTreeMap::from([(o1, OPEN_POLICIES[&o1].clone()), (o2, enforced_p3.clone())]);

        let cases: Vec<(&str, LoginFacts<'_>, Result<LoginPlan, LoginDenied>)> = vec![
            (
                "existing",
                LoginFacts {
                    linked_user: active,
                    ..facts(platform)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "existing ignores jit and email",
                LoginFacts {
                    linked_user: active,
                    email_trusted: false,
                    email: None,
                    ..facts(org_sso)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "disabled",
                LoginFacts {
                    linked_user: linked(UserStatus::Disabled, Some(o1)),
                    ..facts(platform)
                },
                Err(D::Disabled),
            ),
            (
                "scim deactivated",
                LoginFacts {
                    linked_user: linked(UserStatus::ScimDeactivated, Some(o1)),
                    ..facts(org_sso)
                },
                Err(D::Disabled),
            ),
            (
                "platform jit without trusted email",
                LoginFacts {
                    jit_enabled: true,
                    email_trusted: untrusted,
                    ..facts(platform)
                },
                Ok(P::JitPlatform),
            ),
            (
                "platform without jit",
                facts(platform),
                Err(D::NotProvisioned),
            ),
            (
                "org jit",
                LoginFacts {
                    jit_enabled: true,
                    verified_domain_org: Some(o1),
                    ..facts(org_sso)
                },
                Ok(P::JitOrg(o1)),
            ),
            (
                "org jit untrusted email",
                LoginFacts {
                    jit_enabled: true,
                    email_trusted: untrusted,
                    verified_domain_org: Some(o1),
                    ..facts(org_sso)
                },
                Err(D::EmailUntrusted),
            ),
            (
                "org jit pending domain",
                LoginFacts {
                    jit_enabled: true,
                    ..facts(org_sso)
                },
                Err(D::NotProvisioned),
            ),
            (
                "org jit with domain verified for another org",
                LoginFacts {
                    jit_enabled: true,
                    verified_domain_org: Some(o2),
                    ..facts(org_sso)
                },
                Err(D::NotProvisioned),
            ),
            (
                "org without jit",
                LoginFacts {
                    verified_domain_org: Some(o1),
                    ..facts(org_sso)
                },
                Err(D::NotProvisioned),
            ),
            (
                "domain not allowed",
                LoginFacts {
                    jit_enabled: true,
                    allowed_email_domains: &acme,
                    email: Some("dev@evil.example"),
                    ..facts(platform)
                },
                Err(D::DomainNotAllowed),
            ),
            (
                "domain lookalike suffix",
                LoginFacts {
                    jit_enabled: true,
                    allowed_email_domains: &acme,
                    email: Some("dev@evilacme.example"),
                    ..facts(platform)
                },
                Err(D::DomainNotAllowed),
            ),
            (
                "domain allowed case-insensitively",
                LoginFacts {
                    jit_enabled: true,
                    allowed_email_domains: &acme,
                    email: Some("dev@ACME.example"),
                    ..facts(platform)
                },
                Ok(P::JitPlatform),
            ),
            (
                "domain gate needs trusted email",
                LoginFacts {
                    jit_enabled: true,
                    allowed_email_domains: &acme,
                    email_trusted: false,
                    ..facts(platform)
                },
                Err(D::EmailUntrusted),
            ),
            (
                "domain gate needs an email",
                LoginFacts {
                    linked_user: active,
                    allowed_email_domains: &acme,
                    email: None,
                    ..facts(platform)
                },
                Err(D::DomainNotAllowed),
            ),
            (
                "missing required group",
                LoginFacts {
                    linked_user: active,
                    required_groups: &staff,
                    groups: &only_eng,
                    ..facts(platform)
                },
                Err(D::MissingRequiredGroup),
            ),
            (
                "required groups present",
                LoginFacts {
                    linked_user: active,
                    required_groups: &only_eng,
                    groups: &staff,
                    ..facts(platform)
                },
                Ok(P::Existing(user(7))),
            ),
            // The platform_admin exemption covers the organization policy only, not provider gates.
            (
                "platform admin still needs required groups",
                LoginFacts {
                    linked_user: active,
                    required_groups: &staff,
                    groups: &only_eng,
                    user_is_platform_admin: true,
                    ..facts(platform)
                },
                Err(D::MissingRequiredGroup),
            ),
            (
                "platform admin still needs an allowed domain",
                LoginFacts {
                    linked_user: active,
                    allowed_email_domains: &acme,
                    email: Some("root@evil.example"),
                    user_is_platform_admin: true,
                    ..facts(platform)
                },
                Err(D::DomainNotAllowed),
            ),
            (
                "home org policy requires other provider",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_enforced_p3,
                    ..facts(org_sso)
                },
                Err(D::PolicyRequiresOtherProvider),
            ),
            (
                "home org policy applies on a platform provider too",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_enforced_p3,
                    ..facts(platform)
                },
                Err(D::PolicyRequiresOtherProvider),
            ),
            (
                "another org's policy does not apply",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_open_o2_enforced_p3,
                    ..facts(platform)
                },
                Ok(P::Existing(user(7))),
            ),
            // A policy the caller did not load fails closed (E-T5-2 ①).
            (
                "existing user with no loaded policy",
                LoginFacts {
                    linked_user: active,
                    org_policies: &NO_POLICIES,
                    ..facts(org_sso)
                },
                Err(D::PolicyUnavailable),
            ),
            (
                "existing user on a platform provider with no loaded policy",
                LoginFacts {
                    linked_user: active,
                    org_policies: &NO_POLICIES,
                    ..facts(platform)
                },
                Err(D::PolicyUnavailable),
            ),
            (
                "local password with no loaded policy",
                LoginFacts {
                    linked_user: active,
                    org_policies: &NO_POLICIES,
                    ..facts(LoginMethod::LocalPassword)
                },
                Err(D::PolicyUnavailable),
            ),
            (
                "org jit with no loaded policy",
                LoginFacts {
                    jit_enabled: true,
                    verified_domain_org: Some(o1),
                    org_policies: &NO_POLICIES,
                    ..facts(org_sso)
                },
                Err(D::PolicyUnavailable),
            ),
            (
                "platform jit needs no org policy",
                LoginFacts {
                    jit_enabled: true,
                    org_policies: &NO_POLICIES,
                    ..facts(platform)
                },
                Ok(P::JitPlatform),
            ),
            (
                "user without home org needs no org policy",
                LoginFacts {
                    linked_user: linked(UserStatus::Active, None),
                    org_policies: &NO_POLICIES,
                    ..facts(platform)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "user without home org has no org policy",
                LoginFacts {
                    linked_user: linked(UserStatus::Active, None),
                    org_policies: &o1_enforced_p3,
                    ..facts(platform)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "policy provider listed",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_enforced_p3,
                    method: LoginMethod::Sso {
                        provider: provider(3),
                        scope: ProviderScope::Org(o1),
                    },
                    ..facts(org_sso)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "enforced policy with empty provider list allows any sso",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_enforced_any,
                    ..facts(org_sso)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "enforced policy with empty provider list still blocks local password",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_enforced_any,
                    ..facts(LoginMethod::LocalPassword)
                },
                Err(D::LocalLoginDisabledByPolicy),
            ),
            (
                "org jit takes the provider org's policy",
                LoginFacts {
                    jit_enabled: true,
                    verified_domain_org: Some(o1),
                    org_policies: &o1_enforced_p3,
                    ..facts(org_sso)
                },
                Err(D::PolicyRequiresOtherProvider),
            ),
            (
                "platform jit has no org policy",
                LoginFacts {
                    jit_enabled: true,
                    org_policies: &o1_enforced_p3,
                    ..facts(platform)
                },
                Ok(P::JitPlatform),
            ),
            (
                "platform admin ignores org policy on sso",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_enforced_p3,
                    user_is_platform_admin: true,
                    ..facts(org_sso)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "local password disabled by policy",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_enforced_p3,
                    ..facts(LoginMethod::LocalPassword)
                },
                Err(D::LocalLoginDisabledByPolicy),
            ),
            (
                "local password for platform admin",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_enforced_p3,
                    user_is_platform_admin: true,
                    ..facts(LoginMethod::LocalPassword)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "local password without enforcement",
                LoginFacts {
                    linked_user: active,
                    org_policies: &o1_listed_p3,
                    ..facts(LoginMethod::LocalPassword)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "disabled local user",
                LoginFacts {
                    linked_user: linked(UserStatus::Disabled, Some(o1)),
                    ..facts(LoginMethod::LocalPassword)
                },
                Err(D::Disabled),
            ),
        ];
        for (name, f, want) in cases {
            assert_eq!(decide_login(&f), want, "{name}");
        }
    }

    #[test]
    fn decide_login_consumes_an_invitation_only_on_a_vouched_verified_email() {
        use LoginDenied as D;
        use LoginPlan as P;
        let (o1, o2) = (org(1), org(2));
        static ENFORCED_P3: LazyLock<BTreeMap<OrgId, OrgAuthPolicy>> = LazyLock::new(|| {
            let policy = OrgAuthPolicy {
                sso_enforced: true,
                allowed_providers: vec![provider(3)],
            };
            BTreeMap::from([(org(1), policy)])
        });
        static STAFF: LazyLock<[String; 1]> = LazyLock::new(|| ["staff".to_owned()]);
        static INV1: LazyLock<[InvitationMatch; 1]> = LazyLock::new(|| [pending(11, org(1))]);
        static INV2: LazyLock<[InvitationMatch; 2]> =
            LazyLock::new(|| [pending(12, org(2)), pending(11, org(1))]);
        fn pending(n: u128, o: OrgId) -> InvitationMatch {
            InvitationMatch {
                id: InvitationId::new(u(n)),
                org: o,
            }
        }
        let platform = LoginMethod::Sso {
            provider: provider(1),
            scope: ProviderScope::Platform,
        };
        let org_sso = |o| LoginMethod::Sso {
            provider: provider(2),
            scope: ProviderScope::Org(o),
        };
        let invited = |f: LoginFacts<'static>| LoginFacts {
            invitations: &*INV1,
            invitable_email: true,
            verified_domain_org: f.verified_domain_org.or(Some(o1)),
            ..f
        };
        let consumed = Ok(P::InvitedJit {
            invitation: InvitationId::new(u(11)),
            org: o1,
        });

        let cases: Vec<(&str, LoginFacts<'_>, Result<LoginPlan, LoginDenied>)> = vec![
            (
                "platform idp, domain verified by the inviting org",
                invited(LoginFacts {
                    verified_domain_org: Some(o1),
                    ..facts(platform)
                }),
                consumed,
            ),
            (
                "platform idp consumes without jit enabled",
                invited(LoginFacts {
                    verified_domain_org: Some(o1),
                    jit_enabled: false,
                    ..facts(platform)
                }),
                consumed,
            ),
            (
                "platform idp, domain not verified: the invitation is not consumed",
                LoginFacts {
                    invitations: &*INV1,
                    invitable_email: true,
                    jit_enabled: true,
                    ..facts(platform)
                },
                Ok(P::JitPlatform),
            ),
            (
                "platform idp, domain verified by another org",
                invited(LoginFacts {
                    verified_domain_org: Some(o2),
                    ..facts(platform)
                }),
                Err(D::NotProvisioned),
            ),
            (
                "the inviting org's own idp, domain verified, jit off",
                invited(facts(org_sso(o1))),
                consumed,
            ),
            (
                "the inviting org's own idp, domain not verified: a tenant cannot claim a third party address",
                LoginFacts {
                    invitations: &*INV1,
                    invitable_email: true,
                    ..facts(org_sso(o1))
                },
                Err(D::NotProvisioned),
            ),
            (
                "the inviting org's own idp, domain verified by another org",
                invited(LoginFacts {
                    verified_domain_org: Some(o2),
                    ..facts(org_sso(o1))
                }),
                Err(D::NotProvisioned),
            ),
            (
                "another org's idp never consumes the invitation",
                invited(LoginFacts {
                    verified_domain_org: Some(o1),
                    ..facts(org_sso(o2))
                }),
                Err(D::NotProvisioned),
            ),
            (
                "the invitation of the idp's own org is chosen among several",
                LoginFacts {
                    invitations: &*INV2,
                    invitable_email: true,
                    verified_domain_org: Some(o1),
                    ..facts(org_sso(o1))
                },
                consumed,
            ),
            (
                "email not trusted",
                invited(LoginFacts {
                    email_trusted: false,
                    verified_domain_org: Some(o1),
                    ..facts(org_sso(o1))
                }),
                Err(D::NotProvisioned),
            ),
            (
                "email not asserted verified or not ascii",
                LoginFacts {
                    invitations: &*INV1,
                    invitable_email: false,
                    verified_domain_org: Some(o1),
                    ..facts(org_sso(o1))
                },
                Err(D::NotProvisioned),
            ),
            (
                "placeholder address",
                invited(LoginFacts {
                    email: Some("01hxyz@jit.invalid"),
                    ..facts(org_sso(o1))
                }),
                Err(D::NotProvisioned),
            ),
            (
                "any .invalid address",
                invited(LoginFacts {
                    email: Some("dev@corp.invalid"),
                    ..facts(org_sso(o1))
                }),
                Err(D::NotProvisioned),
            ),
            (
                "no email",
                invited(LoginFacts {
                    email: None,
                    ..facts(org_sso(o1))
                }),
                Err(D::NotProvisioned),
            ),
            (
                "a linked user is never replaced by an invitation",
                invited(LoginFacts {
                    linked_user: Some(LinkedUser {
                        id: user(7),
                        status: UserStatus::Active,
                        home_org: Some(o1),
                    }),
                    ..facts(org_sso(o1))
                }),
                Ok(P::Existing(user(7))),
            ),
            (
                "the inviting org's policy gates the invited user",
                invited(LoginFacts {
                    org_policies: &ENFORCED_P3,
                    ..facts(org_sso(o1))
                }),
                Err(D::PolicyRequiresOtherProvider),
            ),
            (
                "provider gates still apply",
                invited(LoginFacts {
                    required_groups: &*STAFF,
                    ..facts(org_sso(o1))
                }),
                Err(D::MissingRequiredGroup),
            ),
        ];
        let wrong: Vec<String> = cases
            .into_iter()
            .filter_map(|(name, f, want)| {
                let got = decide_login(&f);
                (got != want).then(|| format!("{name}: {got:?}, expected {want:?}"))
            })
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn org_auth_policy_reads_the_database_default() {
        let parse = |v: Value| serde_json::from_value::<OrgAuthPolicy>(v);
        let open = OrgAuthPolicy {
            sso_enforced: false,
            allowed_providers: vec![],
        };
        assert_eq!(parse(json!({})).unwrap(), open);
        assert_eq!(
            parse(json!({"sso_enforced": true})).unwrap(),
            OrgAuthPolicy {
                sso_enforced: true,
                ..open.clone()
            }
        );
        let p = provider(3);
        assert_eq!(
            parse(json!({"allowed_providers": [p.to_string()]})).unwrap(),
            OrgAuthPolicy {
                allowed_providers: vec![p],
                ..open
            }
        );
        assert!(parse(json!({"sso_enforced": true, "local_login": false})).is_err());
    }

    #[test]
    fn jwt_default_team_must_be_in_provider_org() {
        let (t_own, t_other, t_missing) = (team(11), team(12), team(13));
        let loaded = BTreeMap::from([(t_own, org(1)), (t_other, org(2))]);
        let config = |scope, t: TeamId| {
            let json = with(
                jwt(),
                "unregistered_behavior",
                json!({"default_team": t.to_string()}),
            );
            validate_config(ProviderKind::Jwt, scope, &json).unwrap()
        };
        assert_eq!(config(org_scope(), t_other).team_refs(), vec![t_other]);
        let reject = validate_config(ProviderKind::Jwt, org_scope(), &jwt()).unwrap();
        assert!(reject.team_refs().is_empty());
        assert_eq!(
            check_team_refs(&reject, org_scope(), &BTreeMap::new()),
            Ok(())
        );
        for (scope, t, want) in [
            (org_scope(), t_own, Ok(())),
            (
                org_scope(),
                t_other,
                Err(invalid("unregistered_behavior", "other_org")),
            ),
            (
                org_scope(),
                t_missing,
                Err(invalid("unregistered_behavior", "not_found")),
            ),
            (PLATFORM, t_own, Ok(())),
            (PLATFORM, t_other, Ok(())),
            (
                PLATFORM,
                t_missing,
                Err(invalid("unregistered_behavior", "not_found")),
            ),
        ] {
            assert_eq!(
                check_team_refs(&config(scope, t), scope, &loaded),
                want,
                "{scope:?} {t}"
            );
        }
        for (kind, json) in [
            (ProviderKind::Oidc, oidc()),
            (
                ProviderKind::Scim,
                json!({"auto_create_team_org_id": org(2).to_string()}),
            ),
        ] {
            assert!(
                validate_config(kind, PLATFORM, &json)
                    .unwrap()
                    .team_refs()
                    .is_empty()
            );
        }
    }

    #[test]
    fn plain_http_only_to_loopback_on_platform() {
        let oidc_at = |issuer: &str| with(oidc(), "issuer", json!(issuer));
        for (url, ok) in [
            ("http://127.0.0.1:8080/realms/acme", true),
            ("http://127.5.6.7/realms/acme", true),
            ("http://[::1]:8080/realms/acme", true),
            ("http://localhost:8080/realms/acme", true),
            ("http://LOCALHOST/realms/acme", true),
            ("http://idp.example/realms/acme", false),
            ("http://localhost.evil.example/realms/acme", false),
            ("http://10.0.0.5/realms/acme", false),
            ("http://[::ffff:8.8.8.8]/realms/acme", false),
        ] {
            let want = if ok {
                Ok(())
            } else {
                Err(invalid("issuer", "https_required"))
            };
            assert_eq!(
                validate_config(ProviderKind::Oidc, PLATFORM, &oidc_at(url)).map(|_| ()),
                want,
                "{url}"
            );
            assert_eq!(
                validate_config(ProviderKind::Oidc, org_scope(), &oidc_at(url)).map(|_| ()),
                Err(invalid("issuer", "https_required")),
                "{url}"
            );
        }
        let ftp = oidc_at("ftp://idp.example/realms/acme");
        assert_eq!(
            validate_config(ProviderKind::Oidc, PLATFORM, &ftp).map(|_| ()),
            Err(invalid("issuer", "https_required"))
        );
        for (kind, json, field) in [
            (
                ProviderKind::Oauth2Introspection,
                with(
                    introspection(),
                    "endpoint",
                    json!("http://idp.example/introspect"),
                ),
                "endpoint",
            ),
            (
                ProviderKind::Jwt,
                with(jwt(), "jwks_uri", json!("http://idp.example/jwks")),
                "jwks_uri",
            ),
            (
                ProviderKind::Jwt,
                with(jwt(), "userinfo", json!("http://idp.example/userinfo")),
                "userinfo",
            ),
            (
                ProviderKind::Oidc,
                with(
                    oidc(),
                    "end_session_endpoint",
                    json!("http://idp.example/logout"),
                ),
                "end_session_endpoint",
            ),
        ] {
            assert_eq!(
                validate_config(kind, PLATFORM, &json).map(|_| ()),
                Err(invalid(field, "https_required")),
                "{field}"
            );
        }
        let local_introspection = with(
            introspection(),
            "endpoint",
            json!("http://127.0.0.1:8080/introspect"),
        );
        assert!(
            validate_config(
                ProviderKind::Oauth2Introspection,
                PLATFORM,
                &local_introspection
            )
            .is_ok()
        );
    }

    #[test]
    fn config_value_boundaries() {
        let scim = |guard: Value| json!({ "guard": guard });
        for (guard, ok) in [
            (json!({"threshold_min": 0}), false),
            (json!({"threshold_min": 1}), true),
            (json!({"threshold_min": 100}), true),
            (json!({"threshold_min": 101}), false),
            (json!({"threshold_min": u32::MAX}), false),
        ] {
            let want = if ok {
                Ok(())
            } else {
                Err(invalid("guard.threshold_min", "out_of_range"))
            };
            assert_eq!(
                validate_config(ProviderKind::Scim, PLATFORM, &scim(guard.clone())).map(|_| ()),
                want,
                "{guard}"
            );
        }
        for (window, ok) in [
            (0, false),
            (59, false),
            (60, true),
            (61, false),
            (120, true),
            (900, true),
            (901, false),
            (960, false),
        ] {
            let want = if ok {
                Ok(())
            } else {
                Err(invalid("guard.window_s", "out_of_range"))
            };
            assert_eq!(
                validate_config(
                    ProviderKind::Scim,
                    PLATFORM,
                    &scim(json!({"window_s": window}))
                )
                .map(|_| ()),
                want,
                "{window}"
            );
        }
        for (pct, ok) in [
            (json!(0), false),
            (json!(0.01), true),
            (json!(1), true),
            (json!(1.01), false),
        ] {
            assert_eq!(
                validate_config(
                    ProviderKind::Scim,
                    PLATFORM,
                    &scim(json!({"threshold_pct": pct.clone()}))
                )
                .is_ok(),
                ok,
                "{pct}"
            );
        }
        for (lifetime, ok) in [(0, false), (1, true), (86_400, true), (86_401, false)] {
            let want = if ok {
                Ok(())
            } else {
                Err(invalid("max_token_lifetime_s", "out_of_range"))
            };
            assert_eq!(
                validate_config(
                    ProviderKind::Jwt,
                    PLATFORM,
                    &with(jwt(), "max_token_lifetime_s", json!(lifetime))
                )
                .map(|_| ()),
                want,
                "{lifetime}"
            );
        }
        for (domain, ok) in [
            ("acme.example", true),
            ("", false),
            ("dev@acme.example", false),
            ("acme .example", false),
            ("acme.example\t", false),
        ] {
            let want = if ok {
                Ok(())
            } else {
                Err(invalid("allowed_email_domains", "invalid_domain"))
            };
            assert_eq!(
                validate_config(
                    ProviderKind::Oidc,
                    PLATFORM,
                    &with(oidc(), "allowed_email_domains", json!([domain]))
                )
                .map(|_| ()),
                want,
                "{domain:?}"
            );
            assert_eq!(
                validate_config(
                    ProviderKind::Saml,
                    PLATFORM,
                    &with(saml(), "allowed_email_domains", json!([domain]))
                )
                .map(|_| ()),
                want,
                "saml {domain:?}"
            );
        }
        for (issuer, multi) in [
            ("https://sts.windows.net/common/", true),
            ("https://sts.windows.net/{tenantid}/", true),
            ("https://login.microsoftonline.com/{tenantid}/v2.0", true),
            ("https://login.microsoftonline.com/organizations/v2.0", true),
            ("https://login.microsoftonline.com/consumers/v2.0", true),
            ("https://accounts.google.com", true),
            (
                "https://sts.windows.net/6f1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d/",
                false,
            ),
            (
                "https://login.microsoftonline.com/6f1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d/v2.0",
                false,
            ),
            ("https://idp.example/common/", false),
        ] {
            let want = if multi {
                Err(invalid("tenant_claim", "required_for_multi_tenant_issuer"))
            } else {
                Ok(())
            };
            assert_eq!(
                validate_config(
                    ProviderKind::Jwt,
                    org_scope(),
                    &with(jwt(), "issuer", json!(issuer))
                )
                .map(|_| ()),
                want,
                "{issuer}"
            );
        }
    }

    #[test]
    fn tid_pinning_rules() {
        let Ok(ProviderConfig::Oidc(cfg)) =
            validate_config(ProviderKind::Oidc, org_scope(), &microsoft(TID, TID))
        else {
            panic!("tenant-pinned microsoft provider")
        };
        assert_eq!(cfg.email_trust, EmailTrust::TenantPinned);
        assert_eq!(cfg.pinned_tenant(), Some(TID));
        let from = |tenant: Option<&str>, verified: Option<bool>| VerifiedAssertion {
            tenant: tenant.map(str::to_owned),
            email_verified: verified,
            ..assertion(&[], &[])
        };
        let trust = |a: &VerifiedAssertion| email_trusted(cfg.email_trust, a, cfg.pinned_tenant());
        assert!(trust(&from(Some(TID), None)));
        assert!(trust(&from(Some(&TID.to_uppercase()), Some(true))));
        assert!(!trust(&from(Some(OTHER_TID), None)));
        assert!(!trust(&from(None, None)));
        assert!(!trust(&from(Some(TID), Some(false))));
        assert!(!trust(&VerifiedAssertion {
            email: None,
            ..from(Some(TID), None)
        }));

        for multi in ["common", "organizations", "consumers", "Common"] {
            assert_eq!(
                validate_config(ProviderKind::Oidc, PLATFORM, &microsoft(multi, multi)).map(|_| ()),
                Err(invalid("template.tenant_id", "multi_tenant")),
                "{multi}"
            );
            assert_eq!(
                validate_config(ProviderKind::Oidc, PLATFORM, &microsoft(multi, TID)).map(|_| ()),
                Err(invalid("issuer", "tenant_mismatch")),
                "{multi}"
            );
        }
        assert_eq!(
            validate_config(ProviderKind::Oidc, PLATFORM, &microsoft(OTHER_TID, TID)).map(|_| ()),
            Err(invalid("issuer", "tenant_mismatch"))
        );

        let google_hd = with(
            oidc(),
            "template",
            json!({"google": {"hd": "acme.example"}}),
        );
        let google_hd = with(google_hd, "email_trust", json!("tenant_pinned"));
        let Ok(ProviderConfig::Oidc(g)) = validate_config(ProviderKind::Oidc, PLATFORM, &google_hd)
        else {
            panic!("google hd")
        };
        assert_eq!(g.pinned_tenant(), Some("acme.example"));
        let google_any = with(google_hd.clone(), "template", json!({"google": {}}));
        assert_eq!(
            validate_config(ProviderKind::Oidc, PLATFORM, &google_any).map(|_| ()),
            Err(invalid("template.hd", "required_for_tenant_pinned"))
        );
        let generic_pinned = with(oidc(), "email_trust", json!("tenant_pinned"));
        assert_eq!(
            validate_config(ProviderKind::Oidc, PLATFORM, &generic_pinned).map(|_| ()),
            Err(invalid("email_trust", "requires_pinned_template"))
        );
        let generic: VerifiedAssertion = from(Some(TID), Some(true));
        assert!(email_trusted(EmailTrust::VerifiedClaim, &generic, None));
        assert!(!email_trusted(
            EmailTrust::VerifiedClaim,
            &from(None, None),
            None
        ));
        assert!(!email_trusted(EmailTrust::TenantPinned, &generic, None));
    }

    #[test]
    fn identity_channel_names_and_controlled_set() {
        use IdentityChannel as C;
        for (channel, name, controlled) in [
            (C::PlatformOidc, "platform_oidc", false),
            (C::OrgIdp, "org_idp", true),
            (C::Saml, "saml", true),
            (C::Scim, "scim", true),
            (C::Jwt, "jwt", true),
            (C::CustomSso, "custom_sso", true),
            (C::AgentEnrollment, "agent_enrollment", false),
        ] {
            assert_eq!(channel.name(), name);
            assert_eq!(name.parse::<C>(), Ok(channel));
            assert_eq!(channel.controlled(), controlled, "{name}");
        }
        for (status, name) in [
            (UserStatus::Active, "active"),
            (UserStatus::Disabled, "disabled"),
            (UserStatus::ScimDeactivated, "scim_deactivated"),
        ] {
            assert_eq!(status.name(), name);
            assert_eq!(name.parse::<UserStatus>(), Ok(status));
        }
    }
}

#[test]
fn display_names_are_sanitized() {
    use litellm_domain::identity::login::{MAX_DISPLAY_NAME_CHARS, sanitize_display_name};

    assert_eq!(
        sanitize_display_name("  Omar\u{7} O\n"),
        Some("Omar O".to_owned())
    );
    assert_eq!(sanitize_display_name("\u{0}\u{1b}  \t"), None);
    assert_eq!(sanitize_display_name(""), None);
    let long = "é".repeat(MAX_DISPLAY_NAME_CHARS + 40);
    let cut = sanitize_display_name(&long).unwrap();
    assert_eq!(cut.chars().count(), MAX_DISPLAY_NAME_CHARS);
}

mod scim {
    use std::collections::BTreeSet;

    use jiff::{SignedDuration, Timestamp};
    use litellm_domain::authz::Role;
    use litellm_domain::identity::mapping::{MappingMatch, MappingTarget, RoleMapping};
    use litellm_domain::identity::provider::{GuardConfig, ProviderScope};
    use litellm_domain::identity::scim::{
        DEFAULT_TOKEN_TTL, GroupChange, GroupFacts, GuardDecision, GuardWindow, MAX_TOKEN_TTL,
        PatchKind, ScimChange, ScimError, ScimFilter, ScimUser, ScimUserChange, apply_group_patch,
        apply_user_patch, destructive_count, diff_group, diff_user, guard_admit, guard_threshold,
        parse_filter, parse_group, parse_patch, parse_token, parse_user, parse_user_with,
        render_token, scim_desired_grants, token_expires_at, validate_user_name,
    };
    use litellm_domain::ids::{IdentityProviderId, OrgId, RoleMappingId, TeamId, UserId};
    use litellm_domain::keys::{parse_key, render_key};
    use litellm_test_suite::{fixture_path, read_json};
    use rust_decimal::Decimal;
    use serde_json::{Value, json};
    use ulid::Ulid;

    fn fixtures(dir: &str) -> Vec<(String, Value)> {
        let mut files: Vec<_> = std::fs::read_dir(fixture_path(dir))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .collect();
        files.sort();
        files
            .into_iter()
            .map(|p| (p.display().to_string(), read_json(&p).unwrap()))
            .collect()
    }

    fn user_of(v: &Value) -> ScimUser {
        ScimUser {
            user_name: v["userName"].as_str().unwrap().to_owned(),
            external_id: v["externalId"].as_str().map(str::to_owned),
            display_name: v["displayName"].as_str().map(str::to_owned),
            active: v["active"].as_bool().unwrap(),
        }
    }

    fn change_json(c: &ScimUserChange) -> Value {
        let mut out = serde_json::Map::new();
        if let Some(v) = &c.user_name {
            out.insert("userName".into(), json!(v));
        }
        if let Some(v) = &c.external_id {
            out.insert("externalId".into(), json!(v));
        }
        if let Some(v) = &c.display_name {
            out.insert("displayName".into(), json!(v));
        }
        if let Some(v) = c.active {
            out.insert("active".into(), json!(v));
        }
        Value::Object(out)
    }

    fn ids(list: &Value) -> BTreeSet<UserId> {
        list.as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().parse().unwrap())
            .collect()
    }

    fn id_strings(set: &BTreeSet<UserId>) -> Value {
        json!(set.iter().map(ToString::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn scim_filter_and_patch() {
        for dir in ["scim/rfc7644", "scim/okta_docs", "scim/entra_docs"] {
            for (name, fx) in fixtures(dir) {
                let Some(resource) = fx.get("resource").and_then(Value::as_str) else {
                    continue;
                };
                let ops = parse_patch(&fx["patch"]).unwrap();
                match resource {
                    "user" => {
                        let change = apply_user_patch(&user_of(&fx["current"]), &ops).unwrap();
                        assert_eq!(change_json(&change), fx["expect"], "{name}");
                    }
                    _ => {
                        let current = ids(&fx["current_members"]);
                        let change = apply_group_patch(&current, &ops).unwrap();
                        assert_eq!(id_strings(&change.add), fx["expect"]["add"], "{name}");
                        assert_eq!(id_strings(&change.remove), fx["expect"]["remove"], "{name}");
                    }
                }
            }
        }

        assert_eq!(
            parse_filter(r#"userName eq "bjensen@example.com""#),
            Ok(ScimFilter::UserNameEq("bjensen@example.com".to_owned()))
        );
        assert_eq!(
            parse_filter(r#"  EXTERNALID   EQ   "a\"b" "#),
            Ok(ScimFilter::ExternalIdEq("a\"b".to_owned()))
        );
        assert_eq!(
            parse_filter(r#"displayName eq "Eng""#),
            Ok(ScimFilter::DisplayNameEq("Eng".to_owned()))
        );
        for unsupported in [
            r#"emails co "x""#,
            r#"userName ne "x""#,
            r#"userName eq x"#,
            r#"userName eq "x" and active eq true"#,
            r#"active eq true"#,
            r#"userName eq"#,
            "",
        ] {
            assert_eq!(
                parse_filter(unsupported),
                Err(ScimError::InvalidFilter),
                "{unsupported}"
            );
        }
        assert_eq!(ScimError::InvalidFilter.scim_type(), "invalidFilter");
        assert_eq!(ScimError::Uniqueness.scim_type(), "uniqueness");
        assert_eq!(ScimError::Mutability.scim_type(), "mutability");
        assert_eq!(ScimError::NoTarget.scim_type(), "noTarget");
        assert_eq!(ScimError::InvalidPath.scim_type(), "invalidPath");
        assert_eq!(ScimError::InvalidValue.scim_type(), "invalidValue");
        assert_eq!(ScimError::TooMany.scim_type(), "tooMany");
    }

    #[test]
    fn scim_patch_rejects_malformed_operations() {
        let patch = |ops: Value| {
            parse_patch(&json!({
                "schemas": ["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
                "Operations": ops
            }))
        };
        assert_eq!(
            parse_patch(&json!({"Operations": [{"op": "add"}]})),
            Err(ScimError::InvalidValue)
        );
        assert_eq!(patch(json!([])), Err(ScimError::InvalidValue));
        assert_eq!(
            patch(json!([{"op": "move", "path": "a"}])),
            Err(ScimError::InvalidValue)
        );
        assert_eq!(
            patch(json!([{"op": "add", "path": "a;b"}])),
            Err(ScimError::InvalidPath)
        );
        assert_eq!(
            patch(json!(vec![
                json!({"op": "remove", "path": "displayName"});
                1001
            ])),
            Err(ScimError::TooMany)
        );
        let ok = patch(json!([{"op": "ADD", "path": "displayName", "value": "x"}])).unwrap();
        assert_eq!(ok[0].op, PatchKind::Add);

        let user = ScimUser {
            user_name: "a@example.com".to_owned(),
            external_id: None,
            display_name: None,
            active: true,
        };
        let apply = |ops: Value| apply_user_patch(&user, &patch(ops).unwrap());
        assert_eq!(apply(json!([{"op": "remove"}])), Err(ScimError::NoTarget));
        assert_eq!(
            apply(json!([{"op": "remove", "path": "userName"}])),
            Err(ScimError::Mutability)
        );
        assert_eq!(
            apply(json!([{"op": "replace", "path": "id", "value": "x"}])),
            Err(ScimError::Mutability)
        );
        assert_eq!(
            apply(json!([{"op": "replace", "path": "groups", "value": []}])),
            Err(ScimError::Mutability)
        );
        assert_eq!(
            apply(json!([{"op": "replace", "path": "active", "value": "maybe"}])),
            Err(ScimError::InvalidValue)
        );
        assert_eq!(
            apply(json!([{"op": "replace", "path": "active"}])),
            Err(ScimError::InvalidValue)
        );
        assert_eq!(
            apply(json!([{"op": "replace", "path": "userName", "value": "not-an-email"}])),
            Err(ScimError::InvalidValue)
        );
        assert_eq!(
            apply(json!([{"op": "replace", "value": "x"}])),
            Err(ScimError::InvalidValue)
        );
        assert_eq!(
            apply(json!([{"op": "replace", "path": "active", "value": "TRUE"}])),
            Ok(ScimUserChange::default())
        );
        assert_eq!(
            apply(json!([{"op": "replace", "path": "active", "value": "false"}]))
                .unwrap()
                .active,
            Some(false)
        );
        assert_eq!(
            apply(json!([{"op": "add", "path": "externalId", "value": "e-1"}]))
                .unwrap()
                .external_id,
            Some(Some("e-1".to_owned()))
        );
        assert_eq!(
            apply(json!([{"op": "add", "path": "externalId", "value": ""}])),
            Err(ScimError::InvalidValue)
        );
    }

    #[test]
    fn scim_group_patch_forms_and_member_replacement() {
        let a: UserId = "01HZX3K9M2N4P5Q6R7S8T9V0W1".parse().unwrap();
        let b: UserId = "01HZX3K9M2N4P5Q6R7S8T9V0W2".parse().unwrap();
        let current = BTreeSet::from([a, b]);
        let patch = |ops: Value| {
            parse_patch(&json!({
                "schemas": ["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
                "Operations": ops
            }))
            .unwrap()
        };
        let none = apply_group_patch(
            &current,
            &patch(json!([{"op": "replace", "path": "members", "value": []}])),
        )
        .unwrap();
        assert_eq!(none.remove, current);
        assert_eq!(destructive_count(ScimChange::Group(&none)), 2);

        let rename = apply_group_patch(
            &current,
            &patch(json!([{"op": "replace", "path": "displayName", "value": " Platform "}])),
        )
        .unwrap();
        assert_eq!(rename.display_name.as_deref(), Some("Platform"));
        assert_eq!(destructive_count(ScimChange::Group(&rename)), 0);

        let object_form = apply_group_patch(
            &current,
            &patch(json!([{"op": "replace", "value": {"displayName": "Ops", "members": [{"value": a.to_string()}]}}])),
        )
        .unwrap();
        assert_eq!(object_form.display_name.as_deref(), Some("Ops"));
        assert_eq!(object_form.remove, BTreeSet::from([b]));

        let bad_id = apply_group_patch(
            &current,
            &patch(json!([{"op": "add", "path": "members", "value": [{"value": "not-an-id"}]}])),
        );
        assert_eq!(bad_id, Err(ScimError::InvalidValue));
        let bad_selector = apply_group_patch(
            &current,
            &patch(json!([{"op": "remove", "path": "members[display eq \"x\"]"}])),
        );
        assert_eq!(bad_selector, Err(ScimError::InvalidPath));
        let add_selector = apply_group_patch(
            &current,
            &patch(
                json!([{"op": "add", "path": format!("members[value eq \"{a}\"]"), "value": []}]),
            ),
        );
        assert_eq!(add_selector, Err(ScimError::InvalidPath));

        assert_eq!(
            diff_group(&current, &BTreeSet::from([b]), None),
            GroupChange {
                add: BTreeSet::new(),
                remove: BTreeSet::from([a]),
                display_name: None
            }
        );
        let group = parse_group(&json!({
            "schemas": ["urn:ietf:params:scim:schemas:core:2.0:Group"],
            "displayName": "Eng", "externalId": "g-1", "members": [{"value": a.to_string()}]
        }))
        .unwrap();
        assert_eq!(
            (group.display_name.as_str(), group.members),
            ("Eng", BTreeSet::from([a]))
        );
        assert_eq!(
            parse_group(&json!({"displayName": "Eng"})),
            Err(ScimError::InvalidValue)
        );
        assert_eq!(
            parse_group(
                &json!({"schemas": ["urn:ietf:params:scim:schemas:core:2.0:Group"], "displayName": ""})
            ),
            Err(ScimError::InvalidValue)
        );
    }

    #[test]
    fn scim_user_resources_and_destructive_counts() {
        let body = json!({
            "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
            "userName": "  Isaac.Brock@Example.com ",
            "name": {"givenName": "Isaac", "familyName": "Brock"},
            "externalId": "ext-1"
        });
        let user = parse_user(&body).unwrap();
        assert!(
            !parse_user_with(&body, false).unwrap().active,
            "an absent active keeps the default"
        );
        let explicit = json!({"schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"], "userName": "a@example.com", "active": true});
        assert!(parse_user_with(&explicit, false).unwrap().active);
        assert_eq!(user.user_name, "isaac.brock@example.com");
        assert_eq!(user.display_name.as_deref(), Some("Isaac Brock"));
        assert!(user.active, "active defaults to true");
        assert_eq!(
            parse_user(&json!({"userName": "a@example.com"})),
            Err(ScimError::InvalidValue)
        );

        for bad in [
            "plain",
            "a@b",
            "a b@example.com",
            "@example.com",
            "x@jit.invalid",
            "x@a.b.INVALID",
            "01J8Z6Y2T4N5Q7R9S1V3W5X7Z9@jit.invalid",
        ] {
            assert_eq!(
                validate_user_name(bad),
                Err(ScimError::InvalidValue),
                "{bad}"
            );
        }
        assert_eq!(
            validate_user_name("Ok@Example.Com").as_deref(),
            Ok("ok@example.com")
        );

        let deactivate = ScimUserChange {
            active: Some(false),
            ..ScimUserChange::default()
        };
        let reactivate = ScimUserChange {
            active: Some(true),
            ..ScimUserChange::default()
        };
        let rename = ScimUserChange {
            display_name: Some(None),
            ..ScimUserChange::default()
        };
        assert_eq!(destructive_count(ScimChange::User(&deactivate)), 1);
        assert_eq!(destructive_count(ScimChange::User(&reactivate)), 0);
        assert_eq!(destructive_count(ScimChange::User(&rename)), 0);

        let new = ScimUser {
            active: false,
            ..user.clone()
        };
        assert_eq!(diff_user(&user, &new), deactivate);
        assert!(diff_user(&user, &user).is_empty());
    }

    fn cfg() -> GuardConfig {
        GuardConfig::default()
    }

    #[test]
    fn guard_threshold_and_window() {
        assert_eq!(guard_threshold(&cfg(), 300), 50);
        assert_eq!(guard_threshold(&cfg(), 1000), 100);
        assert_eq!(
            guard_threshold(&cfg(), 1001),
            101,
            "the proportional part rounds up"
        );
        assert_eq!(guard_threshold(&cfg(), 0), 50);
        let custom = GuardConfig {
            threshold_min: 5,
            threshold_pct: Decimal::new(50, 2),
            window_s: 300,
        };
        assert_eq!(guard_threshold(&custom, 20), 10);

        let now = Timestamp::from_second(1_800_000_000).unwrap();
        let minute = now.as_second() / 60;
        let mut window = GuardWindow::default();
        assert_eq!(
            guard_admit(&mut window, minute, 50, 300, &cfg(), None, now),
            GuardDecision::Proceed
        );
        let tripped = guard_admit(&mut window, minute, 1, 300, &cfg(), None, now);
        assert!(
            matches!(tripped, GuardDecision::Trip { retry_after_s } if (1..=900).contains(&retry_after_s)),
            "{tripped:?}"
        );
        assert_eq!(
            window.buckets.values().sum::<u64>(),
            50,
            "a tripped request is not counted"
        );

        let GuardDecision::Trip { retry_after_s } = tripped else {
            return;
        };
        assert_eq!(
            retry_after_s, 900,
            "the oldest bucket leaves the window 15 minutes after its minute"
        );

        let mut later = window.clone();
        assert_eq!(
            guard_admit(
                &mut later,
                minute + 14,
                1,
                300,
                &cfg(),
                None,
                now.checked_add(SignedDuration::from_mins(14)).unwrap()
            ),
            GuardDecision::Trip { retry_after_s: 60 },
            "still inside the window"
        );
        let mut slid = window.clone();
        let after = now.checked_add(SignedDuration::from_mins(15)).unwrap();
        assert_eq!(
            guard_admit(&mut slid, minute + 15, 1, 300, &cfg(), None, after),
            GuardDecision::Proceed
        );
        assert_eq!(slid.buckets.len(), 1, "the old bucket slid out");

        let approved = now.checked_add(SignedDuration::from_mins(5)).unwrap();
        let mut under_approval = window.clone();
        assert_eq!(
            guard_admit(
                &mut under_approval,
                minute,
                500,
                300,
                &cfg(),
                Some(approved),
                now
            ),
            GuardDecision::Proceed
        );
        assert_eq!(
            under_approval.buckets.values().sum::<u64>(),
            550,
            "an approved change still counts"
        );
        let mut expired = window.clone();
        assert!(
            matches!(
                guard_admit(&mut expired, minute, 1, 300, &cfg(), Some(now), now),
                GuardDecision::Trip { .. }
            ),
            "approved_until is exclusive"
        );

        let mut big = GuardWindow::default();
        assert_eq!(
            guard_admit(&mut big, minute, 51, 300, &cfg(), None, now),
            GuardDecision::Trip { retry_after_s: 900 },
            "a request larger than the threshold waits a whole window"
        );
        let mut idle = GuardWindow::default();
        assert_eq!(
            guard_admit(&mut idle, minute, 0, 300, &cfg(), None, now),
            GuardDecision::Proceed
        );
        assert!(idle.buckets.is_empty());

        let stored: GuardWindow =
            serde_json::from_value(serde_json::to_value(&window).unwrap()).unwrap();
        assert_eq!(stored, window, "the jsonb form round-trips");
    }

    #[test]
    fn scim_token_format_and_lifetime() {
        let (token, prefix) = render_token(&[7u8; 64], &[9u8; 96]).unwrap();
        let text = token.expose();
        assert!(text.starts_with("scim-"));
        assert_eq!(text.len(), "scim-".len() + 8 + 1 + 32);
        assert_eq!(prefix.to_string(), &text[5..13]);
        let parsed = parse_token(text).unwrap();
        assert_eq!(parsed.prefix, prefix);
        assert!(
            parse_key(text).is_err(),
            "a SCIM token is never a virtual key"
        );
        let (key, _) = render_key(&[7u8; 64], &[9u8; 96]).unwrap();
        assert!(
            parse_token(key.expose()).is_err(),
            "a virtual key is never a SCIM token"
        );
        for bad in [
            "scim-short",
            "scim-12345678-tooshort",
            &format!("{text}x"),
            &text.replace("scim-", "sk-"),
        ] {
            assert!(parse_token(bad).is_err(), "{bad}");
        }

        let now = Timestamp::from_second(1_800_000_000).unwrap();
        assert_eq!(
            token_expires_at(now, None),
            now.checked_add(DEFAULT_TOKEN_TTL).ok()
        );
        assert_eq!(
            token_expires_at(now, Some(MAX_TOKEN_TTL)),
            now.checked_add(MAX_TOKEN_TTL).ok()
        );
        assert_eq!(
            token_expires_at(now, Some(MAX_TOKEN_TTL + SignedDuration::from_secs(1))),
            None
        );
        assert_eq!(token_expires_at(now, Some(SignedDuration::ZERO)), None);
        assert_eq!(
            token_expires_at(now, Some(SignedDuration::from_secs(-5))),
            None
        );
    }

    fn mapping(group: &str, target: MappingTarget, confirm: bool) -> RoleMapping {
        RoleMapping {
            id: RoleMappingId::new(Ulid::new()),
            match_: MappingMatch::ScimGroup(group.to_owned()),
            target,
            confirm_platform_role: confirm,
        }
    }

    #[test]
    fn scim_desired_grants_follow_the_provider_ceiling() {
        let (org, other) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
        let team = TeamId::new(Ulid::new());
        let provider = IdentityProviderId::new(Ulid::new());
        let groups = [
            GroupFacts {
                name: "eng".to_owned(),
                team: Some((org, team)),
            },
            GroupFacts {
                name: "admins".to_owned(),
                team: None,
            },
        ];
        let maps = [
            mapping("admins", MappingTarget::Org(org, Role::OrgAdmin), false),
            mapping(
                "eng",
                MappingTarget::Team(org, team, Role::TeamAdmin),
                false,
            ),
            mapping("admins", MappingTarget::Platform(Role::PlatformAdmin), true),
            mapping("admins", MappingTarget::Org(other, Role::OrgAdmin), false),
        ];
        let granted = |scope, max| scim_desired_grants(provider, scope, max, &maps, &groups);

        assert_eq!(
            granted(ProviderScope::Org(org), Role::OrgAdmin),
            BTreeSet::from([
                MappingTarget::Org(org, Role::OrgAdmin),
                MappingTarget::Team(org, team, Role::TeamAdmin),
            ]),
            "an org provider drops platform and foreign-org targets; the higher team role wins over member"
        );
        assert_eq!(
            granted(ProviderScope::Org(org), Role::Member),
            BTreeSet::from([MappingTarget::Team(org, team, Role::Member)]),
            "max_role member lets only the default member grant through"
        );
        assert_eq!(
            granted(ProviderScope::Org(org), Role::Viewer),
            BTreeSet::new(),
            "a viewer provider cannot grant member"
        );
        let platform = granted(ProviderScope::Platform, Role::PlatformAdmin);
        assert!(platform.contains(&MappingTarget::Platform(Role::PlatformAdmin)));
        assert!(platform.contains(&MappingTarget::Org(org, Role::OrgAdmin)));
        assert_eq!(
            scim_desired_grants(
                provider,
                ProviderScope::Platform,
                Role::PlatformAdmin,
                &[],
                &[groups[1].clone()]
            ),
            BTreeSet::new(),
            "a group without team or mapping grants nothing"
        );
    }

    const PATCH_OP_SCHEMA: &str = "urn:ietf:params:scim:api:messages:2.0:PatchOp";

    fn patch_ops(ops: Value) -> Vec<litellm_domain::identity::scim::PatchOp> {
        parse_patch(&json!({"schemas": [PATCH_OP_SCHEMA], "Operations": ops})).unwrap()
    }

    fn scim_user() -> ScimUser {
        ScimUser {
            user_name: "dev@acme.example".to_owned(),
            external_id: Some("ext-1".to_owned()),
            display_name: Some("Dev".to_owned()),
            active: true,
        }
    }

    #[test]
    fn scim_filters_refuse_unknown_attributes_and_oversized_values() {
        assert_eq!(
            parse_filter(r#"emails eq "x""#),
            Err(ScimError::InvalidFilter)
        );
        let huge = "a".repeat(10_000);
        assert_eq!(
            parse_filter(&format!(r#"userName eq "{huge}""#)),
            Err(ScimError::InvalidFilter)
        );
    }

    #[test]
    fn scim_patch_refuses_a_path_that_is_not_a_string() {
        assert_eq!(
            parse_patch(&json!({
                "schemas": [PATCH_OP_SCHEMA],
                "Operations": [{"op": "add", "path": 5, "value": "x"}]
            })),
            Err(ScimError::InvalidPath)
        );
    }

    #[test]
    fn a_user_patch_without_a_path_applies_every_field_of_its_value() {
        let change = apply_user_patch(
            &scim_user(),
            &patch_ops(json!([{
                "op": "replace",
                "value": {"active": false, "externalId": "ext-2", "displayName": "Dev Two"}
            }])),
        )
        .unwrap();
        assert_eq!(change.active, Some(false));
        assert_eq!(change.external_id, Some(Some("ext-2".to_owned())));
        assert_eq!(change.display_name, Some(Some("Dev Two".to_owned())));
        assert_eq!(change.user_name, None);
    }

    #[test]
    fn a_user_patch_can_replace_and_remove_the_external_id() {
        let replaced = apply_user_patch(
            &scim_user(),
            &patch_ops(json!([{"op": "replace", "path": "externalId", "value": "ext-9"}])),
        )
        .unwrap();
        assert_eq!(replaced.external_id, Some(Some("ext-9".to_owned())));
        let removed = apply_user_patch(
            &scim_user(),
            &patch_ops(json!([{"op": "remove", "path": "externalId"}])),
        )
        .unwrap();
        assert_eq!(removed.external_id, Some(None));
        assert_eq!(
            apply_user_patch(
                &scim_user(),
                &patch_ops(json!([{"op": "replace", "path": "externalId", "value": ""}])),
            ),
            Err(ScimError::InvalidValue)
        );
    }

    #[test]
    fn a_display_name_made_of_control_characters_is_refused() {
        assert_eq!(
            apply_user_patch(
                &scim_user(),
                &patch_ops(
                    json!([{"op": "replace", "path": "displayName", "value": "\u{7}\u{1b}"}])
                ),
            ),
            Err(ScimError::InvalidValue)
        );
    }

    #[test]
    fn a_group_with_too_many_members_is_refused() {
        let members: Vec<Value> = (0..10_001_u128)
            .map(|n| {
                json!({"value": UserId::new(Ulid::from_parts(1_793_491_200_000, n)).to_string()})
            })
            .collect();
        assert_eq!(
            parse_group(&json!({
                "schemas": ["urn:ietf:params:scim:schemas:core:2.0:Group"],
                "displayName": "Eng",
                "members": members
            })),
            Err(ScimError::TooMany)
        );
    }

    #[test]
    fn a_group_patch_without_a_path_needs_an_object_and_ignores_unknown_attributes() {
        let current = BTreeSet::new();
        assert_eq!(
            apply_group_patch(
                &current,
                &patch_ops(json!([{"op": "add", "value": "just text"}]))
            ),
            Err(ScimError::InvalidValue)
        );
        let ignored = apply_group_patch(
            &current,
            &patch_ops(json!([{"op": "replace", "path": "description", "value": "x"}])),
        )
        .unwrap();
        assert!(ignored.is_empty());
        let added = BTreeSet::from([UserId::new(Ulid::from_parts(1, 1))]);
        assert!(
            !GroupChange {
                add: added,
                ..GroupChange::default()
            }
            .is_empty()
        );
    }

    #[test]
    fn a_trip_always_asks_for_at_least_one_second() {
        let now = Timestamp::from_second(1_800_000_000).unwrap();
        let minute = now.as_second() / 60;
        let mut window = GuardWindow::default();
        assert_eq!(
            guard_admit(&mut window, minute, 50, 300, &cfg(), None, now),
            GuardDecision::Proceed
        );
        let later = Timestamp::from_second(now.as_second() + 3_600).unwrap();
        assert_eq!(
            guard_admit(&mut window, minute, 1, 300, &cfg(), None, later),
            GuardDecision::Trip { retry_after_s: 1 }
        );
    }
}

#[test]
fn signature_headers_sign_with_every_secret_and_never_with_an_empty_one() {
    use litellm_domain::identity::webhook::{
        SIGNATURE_TOLERANCE_S, WebhookSigError, signature_headers, verify_signature,
    };
    use litellm_util::secret::SecretValue;

    let body = br#"{"a":1}"#;
    let current = SecretValue::new("current-secret");
    let next = SecretValue::new("next-secret");
    let one = signature_headers(&current, None, 1_000, body).unwrap();
    let two = signature_headers(&current, Some(&next), 1_000, body).unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(two.len(), 2);
    assert_eq!(one[0], two[0]);
    assert_eq!(
        verify_signature(b"next-secret", &two[1], body, 1_000, SIGNATURE_TOLERANCE_S),
        Ok(())
    );
    assert_ne!(two[0], two[1]);
    assert_eq!(
        signature_headers(&current, Some(&SecretValue::new("")), 1_000, body),
        Err(WebhookSigError::EmptySecret)
    );
    assert_eq!(
        signature_headers(&SecretValue::new(""), None, 1_000, body),
        Err(WebhookSigError::EmptySecret)
    );
}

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
    use litellm_domain::ids::{IdentityProviderId, OrgId, RoleMappingId, TeamId, UserId};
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
        let cases: [CeilingCase<'_>; 21] = [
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
            invitation: None,
            allowed_email_domains: NONE,
            required_groups: NONE,
            groups: NONE,
            org_policies: &OPEN_POLICIES,
            user_is_platform_admin: false,
        }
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
        let invite = |org, user_home_org| {
            Some(InvitationMatch {
                user: user(8),
                org,
                user_home_org,
            })
        };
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
        let o2_enforced_p3 = BTreeMap::from([(o2, enforced_p3)]);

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
            // Invitation linking on an organization IdP (§8.21.2 ③, E-T5-1 ③).
            (
                "org invite all bound to the provider org",
                LoginFacts {
                    invitation: invite(o1, Some(o1)),
                    verified_domain_org: Some(o1),
                    ..facts(org_sso)
                },
                Ok(P::LinkInvited(user(8))),
            ),
            (
                "org invite issued by another org",
                LoginFacts {
                    invitation: invite(o2, Some(o1)),
                    verified_domain_org: Some(o1),
                    ..facts(org_sso)
                },
                Err(D::NotProvisioned),
            ),
            (
                "org invite with unverified domain",
                LoginFacts {
                    invitation: invite(o1, Some(o1)),
                    ..facts(org_sso)
                },
                Err(D::NotProvisioned),
            ),
            (
                "org invite with domain verified for another org",
                LoginFacts {
                    invitation: invite(o1, Some(o1)),
                    verified_domain_org: Some(o2),
                    ..facts(org_sso)
                },
                Err(D::NotProvisioned),
            ),
            (
                "org invite of a user homed in another org",
                LoginFacts {
                    invitation: invite(o1, Some(o2)),
                    verified_domain_org: Some(o1),
                    ..facts(org_sso)
                },
                Err(D::NotProvisioned),
            ),
            (
                "org invite of a user without home org",
                LoginFacts {
                    invitation: invite(o1, None),
                    verified_domain_org: Some(o1),
                    ..facts(org_sso)
                },
                Err(D::NotProvisioned),
            ),
            (
                "org invite needs trusted email",
                LoginFacts {
                    invitation: invite(o1, Some(o1)),
                    verified_domain_org: Some(o1),
                    email_trusted: false,
                    ..facts(org_sso)
                },
                Err(D::NotProvisioned),
            ),
            (
                "platform invite of any org with trusted email",
                LoginFacts {
                    invitation: invite(o2, Some(o2)),
                    ..facts(platform)
                },
                Ok(P::LinkInvited(user(8))),
            ),
            (
                "platform invite needs trusted email",
                LoginFacts {
                    invitation: invite(o2, Some(o2)),
                    email_trusted: false,
                    ..facts(platform)
                },
                Err(D::NotProvisioned),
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
                "invitation link with no loaded policy",
                LoginFacts {
                    invitation: invite(o2, Some(o2)),
                    org_policies: &NO_POLICIES,
                    ..facts(platform)
                },
                Err(D::PolicyUnavailable),
            ),
            (
                "org invitation link with no loaded policy",
                LoginFacts {
                    invitation: invite(o1, Some(o1)),
                    verified_domain_org: Some(o1),
                    org_policies: &NO_POLICIES,
                    ..facts(org_sso)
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
                "invited user without home org takes the invitation org's policy",
                LoginFacts {
                    invitation: invite(o1, None),
                    org_policies: &o1_enforced_p3,
                    ..facts(platform)
                },
                Err(D::PolicyRequiresOtherProvider),
            ),
            (
                "invited user takes the home org's policy",
                LoginFacts {
                    invitation: invite(o1, Some(o2)),
                    org_policies: &o2_enforced_p3,
                    ..facts(platform)
                },
                Err(D::PolicyRequiresOtherProvider),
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
                "local password never provisions",
                LoginFacts {
                    jit_enabled: true,
                    invitation: invite(o1, Some(o1)),
                    ..facts(LoginMethod::LocalPassword)
                },
                Err(D::NotProvisioned),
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

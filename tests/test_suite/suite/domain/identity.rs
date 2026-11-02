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
        Unregistered, WebhookMode, allowed_scope, required_features, validate_config,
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
        let leaky = with(
            auth_webhook(),
            "header_allowlist",
            json!(["X-Tenant", "Authorization"]),
        );
        assert_eq!(
            validate_config(ProviderKind::CustomAuthWebhook, PLATFORM, &leaky),
            Err(invalid("header_allowlist", "credential_header"))
        );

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

    fn facts(method: LoginMethod) -> LoginFacts<'static> {
        LoginFacts {
            method,
            linked_user: None,
            jit_enabled: false,
            email: Some("dev@acme.example"),
            email_trusted: true,
            email_domain_verified_for_org: false,
            invitation: None,
            allowed_email_domains: NONE,
            required_groups: NONE,
            groups: NONE,
            org_policy: None,
            user_is_platform_admin: false,
        }
    }

    #[test]
    fn decide_login_steps() {
        use LoginDenied as D;
        use LoginPlan as P;
        let o1 = org(1);
        let platform = LoginMethod::Sso {
            provider: provider(1),
            scope: ProviderScope::Platform,
        };
        let org_sso = LoginMethod::Sso {
            provider: provider(2),
            scope: ProviderScope::Org(o1),
        };
        let linked = |status| {
            Some(LinkedUser {
                id: user(7),
                status,
                home_org: Some(o1),
            })
        };
        let invited = Some(InvitationMatch { user: user(8) });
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

        let cases: Vec<(&str, LoginFacts<'_>, Result<LoginPlan, LoginDenied>)> = vec![
            (
                "existing",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    ..facts(platform)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "existing ignores jit and email",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    email_trusted: false,
                    email: None,
                    ..facts(org_sso)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "disabled",
                LoginFacts {
                    linked_user: linked(UserStatus::Disabled),
                    ..facts(platform)
                },
                Err(D::Disabled),
            ),
            (
                "scim deactivated",
                LoginFacts {
                    linked_user: linked(UserStatus::ScimDeactivated),
                    ..facts(org_sso)
                },
                Err(D::Disabled),
            ),
            (
                "invited",
                LoginFacts {
                    invitation: invited,
                    ..facts(org_sso)
                },
                Ok(P::LinkInvited(user(8))),
            ),
            (
                "invited needs trusted email",
                LoginFacts {
                    invitation: invited,
                    email_trusted: false,
                    ..facts(org_sso)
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
                    email_domain_verified_for_org: true,
                    ..facts(org_sso)
                },
                Ok(P::JitOrg(o1)),
            ),
            (
                "org jit untrusted email",
                LoginFacts {
                    jit_enabled: true,
                    email_trusted: untrusted,
                    email_domain_verified_for_org: true,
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
                "org without jit",
                LoginFacts {
                    email_domain_verified_for_org: true,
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
                    linked_user: linked(UserStatus::Active),
                    allowed_email_domains: &acme,
                    email: None,
                    ..facts(platform)
                },
                Err(D::DomainNotAllowed),
            ),
            (
                "missing required group",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    required_groups: &staff,
                    groups: &only_eng,
                    ..facts(platform)
                },
                Err(D::MissingRequiredGroup),
            ),
            (
                "required groups present",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    required_groups: &only_eng,
                    groups: &staff,
                    ..facts(platform)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "policy requires other provider",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    org_policy: Some(&enforced_p3),
                    ..facts(org_sso)
                },
                Err(D::PolicyRequiresOtherProvider),
            ),
            (
                "policy provider listed",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    org_policy: Some(&enforced_p3),
                    method: LoginMethod::Sso {
                        provider: provider(3),
                        scope: ProviderScope::Org(o1),
                    },
                    ..facts(org_sso)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "platform admin ignores org policy on sso",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    org_policy: Some(&enforced_p3),
                    user_is_platform_admin: true,
                    ..facts(org_sso)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "local password disabled by policy",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    org_policy: Some(&enforced_p3),
                    ..facts(LoginMethod::LocalPassword)
                },
                Err(D::LocalLoginDisabledByPolicy),
            ),
            (
                "local password for platform admin",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    org_policy: Some(&enforced_p3),
                    user_is_platform_admin: true,
                    ..facts(LoginMethod::LocalPassword)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "local password without enforcement",
                LoginFacts {
                    linked_user: linked(UserStatus::Active),
                    org_policy: Some(&listed_p3),
                    ..facts(LoginMethod::LocalPassword)
                },
                Ok(P::Existing(user(7))),
            ),
            (
                "local password never provisions",
                LoginFacts {
                    jit_enabled: true,
                    invitation: invited,
                    ..facts(LoginMethod::LocalPassword)
                },
                Err(D::NotProvisioned),
            ),
            (
                "disabled local user",
                LoginFacts {
                    linked_user: linked(UserStatus::Disabled),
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

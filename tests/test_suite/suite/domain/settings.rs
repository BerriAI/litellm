//! Typed settings namespaces and branding image checks (plan P10 Task 33; design §8.11.9).

use litellm_domain::admin::settings::{
    AssetRefusal, HubSettings, ImageKind, MAX_ASSET_BYTES, ObservabilitySettings, PricingSettings,
    ReleaseCheckSettings, UiSettings, check_asset,
};
use serde_json::json;

#[test]
fn each_namespace_rejects_unknown_fields_and_validates_bounds() {
    assert!(
        serde_json::from_value::<PricingSettings>(json!({"block_requests_without_pricing": true}))
            .is_ok()
    );
    assert!(
        serde_json::from_value::<PricingSettings>(
            json!({"block_requests_without_pricing": true, "x": 1})
        )
        .is_err()
    );
    assert!(
        serde_json::from_value::<ObservabilitySettings>(
            json!({"trace_url_template": null, "extra": 1})
        )
        .is_err()
    );
    assert!(
        serde_json::from_value::<ReleaseCheckSettings>(
            json!({"enabled": false, "url": "https://releases.example.test/latest"})
        )
        .is_err()
    );
    assert!(serde_json::from_value::<UiSettings>(json!({"theme": null, "nav_visibility": [], "page_access": [], "banner": null, "default_language": "en", "q": 1})).is_err());
    assert!(
        serde_json::from_value::<HubSettings>(
            json!({"public_catalog": false, "introduction": null, "useful_links": [], "q": 1})
        )
        .is_err()
    );

    let obs = |t: Option<&str>| ObservabilitySettings {
        trace_url_template: t.map(str::to_owned),
    };
    assert!(obs(None).validate().is_ok());
    assert!(
        obs(Some("https://trace.example.test/t/{trace_id}"))
            .validate()
            .is_ok()
    );
    for bad in [
        "http://trace.example.test/{trace_id}",
        "https://trace.example.test/t",
        "javascript:{trace_id}",
        "https://",
    ] {
        assert!(obs(Some(bad)).validate().is_err(), "{bad}");
    }
    assert_eq!(
        serde_json::from_value::<ReleaseCheckSettings>(json!({"enabled": true})).unwrap(),
        ReleaseCheckSettings { enabled: true }
    );
    let ui = |lang: &str, banner: Option<String>| UiSettings {
        theme: None,
        nav_visibility: Vec::new(),
        page_access: Vec::new(),
        banner,
        default_language: lang.to_owned(),
    };
    assert!(ui("en", None).validate().is_ok());
    assert!(ui("xx", None).validate().is_err());
    assert!(ui("en", Some("b".repeat(501))).validate().is_err());
    for (theme, allowed) in [
        ("light", true),
        ("dark", true),
        ("ocean", false),
        ("Dark", false),
        ("", false),
    ] {
        let settings = UiSettings {
            theme: Some(theme.to_owned()),
            ..ui("en", None)
        };
        assert_eq!(settings.validate().is_ok(), allowed, "theme {theme:?}");
    }
    let hub = |links: Vec<&str>| HubSettings {
        public_catalog: true,
        introduction: None,
        useful_links: links.into_iter().map(str::to_owned).collect(),
    };
    assert!(hub(vec!["https://docs.example.test"]).validate().is_ok());
    assert!(hub(vec!["http://docs.example.test"]).validate().is_err());
}

#[test]
fn branding_images_are_bitmaps_by_magic_number_within_512_kib() {
    let png = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0];
    assert_eq!(check_asset(&png), Ok(ImageKind::Png));
    assert_eq!(check_asset(&[0xFF, 0xD8, 0xFF, 0xE0]), Ok(ImageKind::Jpeg));
    assert_eq!(check_asset(b"RIFF\0\0\0\0WEBPVP8 "), Ok(ImageKind::Webp));
    assert_eq!(check_asset(&[0, 0, 1, 0, 1, 0]), Ok(ImageKind::Ico));
    assert_eq!(ImageKind::Png.content_type(), "image/png");
    // SVG, HTML and a PNG name on other bytes are not bitmaps.
    for bytes in [
        &b"<svg xmlns='http://www.w3.org/2000/svg'/>"[..],
        b"<html>",
        b"",
        b"GIF89a",
    ] {
        assert_eq!(check_asset(bytes), Err(AssetRefusal::UnsupportedType));
    }
    let mut big = png.to_vec();
    big.resize(MAX_ASSET_BYTES + 1, 0);
    assert_eq!(check_asset(&big), Err(AssetRefusal::TooLarge));
    big.truncate(MAX_ASSET_BYTES);
    assert_eq!(check_asset(&big), Ok(ImageKind::Png));
}

#[test]
fn routing_request_logging_and_websearch_shapes_refuse_unknown_keys_and_bad_bounds() {
    use litellm_domain::admin::settings::{
        BodyMode, RequestLoggingSettings, RoutingDefaults, WebsearchInterceptionSettings,
    };
    // Routing defaults: every field optional, nothing unknown.
    assert!(serde_json::from_value::<RoutingDefaults>(json!({})).is_ok());
    assert!(
        serde_json::from_value::<RoutingDefaults>(json!({"cooldown": {"cooldown_ms": 5000}}))
            .is_ok()
    );
    assert!(serde_json::from_value::<RoutingDefaults>(json!({"nonsense": 1})).is_err());
    assert!(
        serde_json::from_value::<RoutingDefaults>(
            json!({"cooldown": {"cooldown_ms": 5000, "x": 1}})
        )
        .is_err()
    );
    // Request logging: privacy-first defaults and the bounds of §8.26.4.
    let defaults = RequestLoggingSettings::default();
    assert_eq!(defaults.body_mode, BodyMode::None);
    assert_eq!(
        (defaults.body_retention_days, defaults.max_body_bytes),
        (7, 65_536)
    );
    assert!(defaults.validate(30, &Default::default()).is_ok());
    assert!(
        serde_json::from_value::<RequestLoggingSettings>(json!({"body_mode": "everything"}))
            .is_err()
    );
    assert!(serde_json::from_value::<RequestLoggingSettings>(json!({"surprise": true})).is_err());
    let with = |f: fn(&mut RequestLoggingSettings)| {
        let mut s = RequestLoggingSettings::default();
        f(&mut s);
        s.validate(30, &Default::default())
    };
    assert!(with(|s| s.body_retention_days = 0).is_err());
    assert!(with(|s| s.body_retention_days = 31).is_err());
    assert!(with(|s| s.max_body_bytes = 0).is_err());
    assert!(with(|s| s.success_sample_rate = 1.5).is_err());
    assert!(with(|s| s.success_sample_rate = f64::NAN).is_err());
    assert!(with(|s| s.redaction.extra_patterns = vec![String::new()]).is_err());
    assert!(with(|s| s.redaction.extra_patterns = vec!["a".repeat(501)]).is_err());
    assert!(with(|s| s.body_mode = BodyMode::All).is_ok());
    // Web search interception.
    assert!(
        serde_json::from_value::<WebsearchInterceptionSettings>(json!({"enabled": false, "x": 1}))
            .is_err()
    );
    let on = WebsearchInterceptionSettings {
        enabled: true,
        ..Default::default()
    };
    assert!(on.validate().is_err(), "enabled needs a search tool");
    let ok = WebsearchInterceptionSettings {
        enabled: true,
        enabled_providers: vec!["openai".into()],
        search_tool_name: Some("web".into()),
    };
    assert!(ok.validate().is_ok());
}

#[test]
fn team_defaults_stay_inside_the_organization_and_user_defaults_are_never_administrators() {
    use litellm_domain::admin::settings::{
        OrgBounds, TenantDefaultsTeam, TenantDefaultsUser, check_within_org,
    };
    use litellm_domain::authz::Role;
    use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy};
    use litellm_domain::money::Money;
    use rust_decimal::Decimal;

    let hard = |limit: &str| LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(Money::new(Decimal::from_str_exact(limit).unwrap())),
            soft_limit: None,
            period: BudgetPeriod::Month,
        }),
        ..LimitPolicy::default()
    };
    let bounds = OrgBounds {
        limit_policy: Some(hard("100")),
        allowed_models: vec!["m1".to_owned()],
    };
    let models = |names: &[&str]| names.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
    assert!(check_within_org(Some(&hard("100")), &models(&["m1"]), &bounds).is_ok());
    assert!(
        check_within_org(None, &[], &bounds).is_ok(),
        "nothing stated inherits"
    );
    assert_eq!(
        check_within_org(Some(&hard("101")), &[], &bounds)
            .unwrap_err()
            .path,
        "limit_policy"
    );
    assert_eq!(
        check_within_org(None, &models(&["m1", "m2"]), &bounds)
            .unwrap_err()
            .path,
        "allowed_models"
    );
    // An organization without ceilings bounds nothing.
    assert!(check_within_org(Some(&hard("1000")), &models(&["x"]), &OrgBounds::default()).is_ok());

    assert!(
        serde_json::from_value::<TenantDefaultsTeam>(json!({"allowed_models": [], "x": 1}))
            .is_err()
    );
    assert!(
        TenantDefaultsTeam {
            limit_policy: None,
            allowed_models: vec![String::new()],
        }
        .validate()
        .is_err()
    );
    let role = |name: &str| {
        TenantDefaultsUser {
            platform_role: Some(name.to_owned()),
        }
        .role()
    };
    assert_eq!(role("platform_viewer"), Ok(Some(Role::PlatformViewer)));
    for refused in [
        "platform_admin",
        "billing_admin",
        "org_admin",
        "member",
        "root",
        "",
    ] {
        assert!(role(refused).is_err(), "{refused}");
    }
    assert_eq!(TenantDefaultsUser::default().role(), Ok(None));
}

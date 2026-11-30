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
            json!({"enabled": false, "url": null, "z": 1})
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
    let release = |enabled, url: Option<&str>| ReleaseCheckSettings {
        enabled,
        url: url.map(str::to_owned),
    };
    assert!(release(false, None).validate().is_ok());
    assert!(release(true, None).validate().is_err());
    assert!(
        release(true, Some("http://x.example.test"))
            .validate()
            .is_err()
    );
    assert!(
        release(true, Some("https://x.example.test/latest"))
            .validate()
            .is_ok()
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

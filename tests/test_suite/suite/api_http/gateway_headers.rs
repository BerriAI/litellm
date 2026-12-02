//! The router-owned gateway response headers over HTTP (design §4.3): the serving group, the
//! serving deployment id (never an upstream URL) and the fallback flag.

use axum::http::StatusCode;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_test_suite::tenant::GroupPolicy;

use super::inference::{Site, header_of, post_json};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{STUB, chat, closed_base};
use crate::support::bounded;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_served_call_names_its_group_and_deployment_and_reports_no_fallback_without_leaking_the_upstream_url()
 {
    bounded(async {
        let mut site = Site::open("http_gateway_headers", Setup::default(), 100).await;
        let group = site
            .rig
            .group("alpha", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let deployment = site
            .rig
            .deployment(group, STUB, closed_base(), "gpt-4o")
            .await;
        site.rig.publish().await;
        let key = site.key();

        let (status, headers, _) = send(
            &site.app,
            post_json("/v1/chat/completions", Some(key), &chat("alpha")),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(header_of(&headers, "x-litellm-model-group"), "alpha");
        assert_eq!(
            header_of(&headers, "x-litellm-deployment"),
            deployment.to_string()
        );
        assert_eq!(header_of(&headers, "x-litellm-fallback"), "false");
        let upstream = closed_base().to_string();
        for (name, value) in &headers {
            assert!(
                !value.to_str().unwrap_or_default().contains(&upstream),
                "header {name} leaks the upstream URL"
            );
        }
        site.close().await;
    })
    .await;
}

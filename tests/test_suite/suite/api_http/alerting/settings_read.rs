//! The alerting settings read (appendix A.2 g41, legacy `GET /alerting/settings`, enterprise): its
//! served form is the channel and detector lists. Reading is never license-gated and stays
//! scoped to the caller's organization with a license and without one.

use std::sync::PoisonError;

use axum::http::StatusCode;
use litellm_app::license::RuntimeDecision;

use super::{ORG_A, ORG_B, PLATFORM, Site};
use crate::support::bounded;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn alerting_settings_read_is_scoped_and_not_gated_by_the_license() {
    bounded(async {
        let s = Site::open("alerting_settings_read").await;
        let own = s.channel(ORG_A, Some(s.a)).await;
        s.channel(PLATFORM, None).await;

        for (label, decision) in [
            ("licensed", RuntimeDecision::Allowed),
            ("unlicensed", RuntimeDecision::Block),
        ] {
            *s.licence.0.lock().unwrap_or_else(PoisonError::into_inner) = decision;
            let (status, channels) = s.get(ORG_A, "/admin/v1/alert-channels").await;
            assert_eq!(status, StatusCode::OK, "{label}: {channels}");
            let rows = channels["data"].as_array().unwrap();
            assert_eq!(
                rows.len(),
                1,
                "{label}: only the organization's own channel"
            );
            assert_eq!(rows[0]["id"], own, "{label}");
            let (status, other) = s.get(ORG_B, "/admin/v1/alert-channels").await;
            assert_eq!(status, StatusCode::OK, "{label}");
            assert!(other["data"].as_array().unwrap().is_empty(), "{label}");
            let (status, detectors) = s.get(ORG_A, "/admin/v1/alert-detectors").await;
            assert_eq!(status, StatusCode::OK, "{label}: {detectors}");
            assert!(detectors["data"].is_array(), "{label}");
        }
        let (status, _) = s.call(None, "GET", "/admin/v1/alert-detectors", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        s.close().await;
    })
    .await;
}

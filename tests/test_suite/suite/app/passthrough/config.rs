use litellm_app::passthrough::{Audience, ConfigError, Hit};
use litellm_domain::passthrough::route::HttpMethod::Get;
use litellm_ports::passthrough::EndpointAuth;

use super::{draft, world};
use crate::support::bounded;

fn is_target_error(error: &ConfigError) -> bool {
    matches!(error, ConfigError::Target(_))
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_endpoint_without_auth_is_a_config_error() {
    bounded(async {
        let w = world("pt_cfg_org_auth").await;
        let mut d = draft("/pt/org-open", &w.capture.url());
        d.org = Some(w.rig.org());
        d.auth = EndpointAuth::None;
        for admin in [true, false] {
            let error = w.config.upsert(admin, None, d.clone()).await.unwrap_err();
            assert_eq!(error, ConfigError::OrgEndpointNeedsAuth, "admin {admin}");
        }
        let mut with_credential = draft("/pt/global-open", &w.capture.url());
        with_credential.auth = EndpointAuth::None;
        with_credential.cost_per_request = rust_decimal::Decimal::ONE;
        assert_eq!(
            w.config.upsert(true, None, with_credential).await.unwrap_err(),
            ConfigError::AuthNone,
            "an endpoint nobody is billed for costs nothing"
        );
        assert!(w.config.list().await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn config_refuses_unusable_targets_paths_and_foreign_credentials() {
    bounded(async {
        let w = world("pt_cfg_validate").await;
        for target in [
            "http://metadata.google.internal/",
            "http://user:pass@example.com/",
            "ftp://example.com/",
            "https://example.com/x?token=1",
            "not a url",
        ] {
            let error = w
                .config
                .upsert(true, None, draft("/pt/cfg", target))
                .await
                .unwrap_err();
            assert!(is_target_error(&error), "{target}: {error:?}");
        }
        for path in ["/", "pt", "/a/../b", "/a b", "/a//b", "/a?x"] {
            let error = w
                .config
                .upsert(true, None, draft(path, "https://example.com/"))
                .await
                .unwrap_err();
            assert!(matches!(error, ConfigError::Route(_)), "{path}: {error:?}");
        }
        let mut headers = draft("/pt/cfg", "https://example.com/");
        headers.allowed_headers = vec!["bad header".to_owned()];
        assert_eq!(
            w.config.upsert(true, None, headers).await.unwrap_err(),
            ConfigError::HeaderName
        );
        let mut credential = draft("/pt/cfg", "https://example.com/");
        credential.credential = Some(litellm_domain::ids::CredentialId::new(ulid::Ulid::new()));
        assert_eq!(
            w.config.upsert(true, None, credential).await.unwrap_err(),
            ConfigError::CredentialNotOwned
        );
        assert!(w.config.list().await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn registry_changes_reach_the_route_table_and_deleted_routes_are_gone() {
    bounded(async {
        let w = world("pt_cfg_reload").await;
        let made = w
            .config
            .upsert(false, None, draft("/pt/a", "https://example.com/"))
            .await
            .unwrap();
        let found = |path: &str| matches!(w.table.lookup(Get, path, Audience::Anyone), Hit::Endpoint(_));
        assert!(found("/pt/a/x"));
        let taken = w
            .config
            .upsert(false, None, draft("/pt/a", "https://example.org/"))
            .await
            .unwrap_err();
        assert_eq!(taken, ConfigError::PathTaken);
        let moved = w
            .config
            .upsert(false, Some((made.id, made.version)), draft("/pt/b", "https://example.com/"))
            .await
            .unwrap();
        assert!(!found("/pt/a/x") && found("/pt/b/x"));
        let stale = w
            .config
            .upsert(false, Some((made.id, made.version)), draft("/pt/c", "https://example.com/"))
            .await
            .unwrap_err();
        assert_eq!(stale, ConfigError::Conflict);
        w.config.delete(moved.id, moved.version).await.unwrap();
        assert!(!found("/pt/b/x"));
        w.close().await;
    })
    .await;
}

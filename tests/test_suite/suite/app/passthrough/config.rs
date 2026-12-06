use litellm_app::passthrough::{Audience, ConfigError, Hit};
use litellm_domain::passthrough::route::HttpMethod::Get;

use litellm_ports::passthrough::{EndpointAuth, PassthroughRepo};

use super::{draft, world};
use crate::support::bounded;

fn is_target_error(error: &ConfigError) -> bool {
    matches!(error, ConfigError::Target(_))
}

#[tokio::test]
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
            w.config
                .upsert(true, None, with_credential)
                .await
                .unwrap_err(),
            ConfigError::AuthNone,
            "an endpoint nobody is billed for costs nothing"
        );
        assert!(w.config.list(true, None).await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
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
        assert!(w.config.list(true, None).await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn registry_changes_reach_the_route_table_and_deleted_routes_are_gone() {
    bounded(async {
        let w = world("pt_cfg_reload").await;
        let made = w
            .config
            .upsert(true, None, draft("/pt/a", "https://example.com/"))
            .await
            .unwrap();
        let found = |path: &str| {
            matches!(
                w.table.lookup(Get, path, Audience::Global),
                Hit::Endpoint(_)
            )
        };
        assert!(found("/pt/a/x"));
        let taken = w
            .config
            .upsert(true, None, draft("/pt/a", "https://example.org/"))
            .await
            .unwrap_err();
        assert_eq!(taken, ConfigError::PathTaken);
        let moved = w
            .config
            .upsert(
                true,
                Some((made.id, made.version)),
                draft("/pt/b", "https://example.com/"),
            )
            .await
            .unwrap();
        assert!(!found("/pt/a/x") && found("/pt/b/x"));
        let stale = w
            .config
            .upsert(
                true,
                Some((made.id, made.version)),
                draft("/pt/c", "https://example.com/"),
            )
            .await
            .unwrap_err();
        assert_eq!(stale, ConfigError::Conflict);
        w.config
            .delete(true, None, moved.id, moved.version)
            .await
            .unwrap();
        assert!(!found("/pt/b/x"));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn organization_routes_are_invisible_before_authentication_and_to_other_organizations() {
    bounded(async {
        let w = world("pt_visibility").await;
        let org_a = w.rig.org();
        let org_b = w.rig.other_org().await;
        let mut global_open = draft("/pt/same", "https://global.example.com/");
        global_open.auth = EndpointAuth::None;
        w.config.upsert(true, None, global_open).await.unwrap();
        let mut own = draft("/pt/same", "https://a.example.com/");
        own.org = Some(org_a);
        w.register(&own).await;
        let mut only = draft("/pt/only-a", "https://a.example.com/");
        only.org = Some(org_a);
        w.register(&only).await;
        let mut global_required = draft("/pt/keyed", "https://global.example.com/");
        global_required.org = None;
        w.register(&global_required).await;

        let who = |hit: Hit| match hit {
            Hit::Endpoint(target) => Some((target.org, target.base.host_str().unwrap().to_owned())),
            Hit::Pass => None,
        };
        let global = |path: &str| who(w.table.lookup(Get, path, Audience::Global));
        let org = |org, path: &str| who(w.table.lookup(Get, path, Audience::Org(org)));
        let g = Some((None, "global.example.com".to_owned()));
        let a = Some((Some(org_a), "a.example.com".to_owned()));

        assert_eq!(
            global("/pt/same/x"),
            g,
            "before authentication only the global route can match"
        );
        assert_eq!(
            org(org_a, "/pt/same/x"),
            a,
            "an organization's own route comes first"
        );
        assert_eq!(
            org(org_b, "/pt/same/x"),
            g,
            "another organization sees the global route"
        );
        assert_eq!(global("/pt/only-a/x"), None);
        assert_eq!(
            org(org_b, "/pt/only-a/x"),
            None,
            "organization A's route is invisible to B"
        );
        assert_eq!(org(org_a, "/pt/only-a/x"), a);
        assert_eq!(global("/pt/keyed/x"), g.clone());
        assert!(
            w.table.org_candidate(Get, "/pt/only-a/x"),
            "an organization route asks for authentication"
        );
        assert!(w.table.org_candidate(Get, "/pt/same/x"));
        assert!(!w.table.org_candidate(Get, "/pt/keyed/x"));
        assert!(!w.table.org_candidate(Get, "/nothing"));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn every_registry_entry_is_scoped_to_its_owner() {
    bounded(async {
        let w = world("pt_cfg_scope").await;
        let org_a = w.rig.org();
        let org_b = w.rig.other_org().await;
        let mut own = draft("/pt/own", "https://a.example.com/");
        own.org = Some(org_a);
        let e = w.config.upsert(false, None, own.clone()).await.unwrap();
        let g = w
            .config
            .upsert(true, None, draft("/pt/global", "https://g.example.com/"))
            .await
            .unwrap();
        let ghost = litellm_domain::ids::PassthroughEndpointId::new(ulid::Ulid::new());

        let snapshot = || async {
            let rows = w.repo.live().await.unwrap();
            let route = |org| {
                let hit = |p: &str| {
                    matches!(w.table.lookup(Get, p, Audience::Org(org)), Hit::Endpoint(_))
                };
                (hit("/pt/own/x"), hit("/pt/global/x"))
            };
            (rows, route(org_a), route(org_b))
        };
        let before = snapshot().await;

        let mut stolen = draft("/pt/own", "https://evil.example.com/");
        stolen.org = Some(org_b);
        let mut hijack_global = draft("/pt/global", "https://evil.example.com/");
        hijack_global.org = Some(org_a);
        let mut hijack_own = draft("/pt/own", "https://evil.example.com/");
        hijack_own.org = None;

        // (entry, caller, expected) with the same answer for another owner's id and a missing one.
        let updates = [
            (
                "other org updates E",
                w.config
                    .upsert(false, Some((e.id, e.version)), stolen.clone())
                    .await,
            ),
            (
                "same org updates the global G",
                w.config
                    .upsert(false, Some((g.id, g.version)), hijack_global)
                    .await,
            ),
            (
                "platform admin updates E as global",
                w.config
                    .upsert(true, Some((e.id, e.version)), hijack_own)
                    .await,
            ),
            (
                "other org updates a missing id",
                w.config.upsert(false, Some((ghost, 1)), stolen).await,
            ),
        ];
        for (case, result) in updates {
            assert_eq!(result.unwrap_err(), ConfigError::NotFound, "{case}");
        }
        let deletes = [
            (
                "other org deletes E",
                w.config.delete(false, Some(org_b), e.id, e.version).await,
            ),
            (
                "other org deletes E at a wrong version",
                w.config
                    .delete(false, Some(org_b), e.id, e.version + 7)
                    .await,
            ),
            (
                "platform admin deletes E as global",
                w.config.delete(true, None, e.id, e.version).await,
            ),
            (
                "same org deletes G",
                w.config.delete(false, Some(org_a), g.id, g.version).await,
            ),
            (
                "other org deletes a missing id",
                w.config.delete(false, Some(org_b), ghost, 1).await,
            ),
            (
                "same org deletes a missing id",
                w.config.delete(false, Some(org_a), ghost, 1).await,
            ),
        ];
        for (case, result) in deletes {
            assert_eq!(result.unwrap_err(), ConfigError::NotFound, "{case}");
        }
        assert_eq!(
            w.config
                .delete(false, None, g.id, g.version)
                .await
                .unwrap_err(),
            ConfigError::PlatformAdminOnly
        );
        assert_eq!(
            w.config.list(false, None).await.unwrap_err(),
            ConfigError::PlatformAdminOnly
        );
        assert_eq!(
            w.config
                .delete(false, Some(org_a), e.id, e.version + 7)
                .await
                .unwrap_err(),
            ConfigError::Conflict,
            "only the owner learns of a version conflict"
        );
        assert_eq!(
            snapshot().await,
            before,
            "no refusal changed a row or a route"
        );

        let ids = |rows: Vec<litellm_ports::passthrough::EndpointRow>| {
            rows.into_iter().map(|r| r.id).collect::<Vec<_>>()
        };
        assert_eq!(
            ids(w.config.list(false, Some(org_a)).await.unwrap()),
            vec![e.id]
        );
        assert!(w.config.list(false, Some(org_b)).await.unwrap().is_empty());
        assert_eq!(ids(w.config.list(true, None).await.unwrap()), vec![g.id]);

        w.config
            .delete(false, Some(org_a), e.id, e.version)
            .await
            .unwrap();
        assert!(!matches!(
            w.table.lookup(Get, "/pt/own/x", Audience::Org(org_a)),
            Hit::Endpoint(_)
        ));
        w.close().await;
    })
    .await;
}

/// Ruling 106: an endpoint with any usage parser, token-count or cost, states a positive
/// `max_cost_per_request`. Without one the write is refused, and a row stored before the rule is
/// left out of the route table at reload instead of being served at 0.
#[tokio::test]
async fn usage_parser_without_positive_max_cost_is_refused_at_write_and_dropped_at_reload() {
    bounded(async {
        let w = world("pt_cfg_uncapped").await;
        let zero = rust_decimal::Decimal::ZERO;
        for (parser, max) in [
            (serde_json::json!({"input_tokens": "$.in"}), None),
            (
                serde_json::json!({"input_tokens": "$.in", "model": "$.model"}),
                Some(zero),
            ),
            (serde_json::json!({"cost": "$.cost"}), None),
        ] {
            let mut d = draft("/pt/uncapped", &w.capture.url());
            d.usage_parser = Some(parser.clone());
            d.max_cost_per_request = max;
            assert_eq!(
                w.config.upsert(true, None, d).await.unwrap_err(),
                ConfigError::UsageParserUncapped,
                "{parser} {max:?}"
            );
        }
        assert!(w.config.list(true, None).await.unwrap().is_empty());

        let mut stored = draft("/pt/stored", &w.capture.url());
        stored.usage_parser = Some(serde_json::json!({"input_tokens": "$.in"}));
        w.register(&stored).await;
        assert!(
            matches!(
                w.table.lookup(Get, "/pt/stored/x", Audience::Global),
                Hit::Pass
            ),
            "an uncapped stored parser is not served"
        );

        let mut capped = draft("/pt/capped", &w.capture.url());
        capped.usage_parser = Some(serde_json::json!({"input_tokens": "$.in"}));
        capped.max_cost_per_request = Some(rust_decimal::Decimal::ONE);
        w.config.upsert(true, None, capped).await.unwrap();
        assert!(matches!(
            w.table.lookup(Get, "/pt/capped/x", Audience::Global),
            Hit::Endpoint(_)
        ));
        w.close().await;
    })
    .await;
}

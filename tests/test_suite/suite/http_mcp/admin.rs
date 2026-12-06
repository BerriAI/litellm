//! Management routes of the MCP gateway (plan P7 Task 32): the network introspection endpoint.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::ConnectInfo;
use http::request::Parts;
use http::{Request, StatusCode};
use http_body_util::BodyExt;
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::mcp_network::{InternalRanges, router};
use litellm_api_http::client_ip::{TrustedProxies, request_context};
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::admin::Actor;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, UserId};
use serde_json::Value;
use tower::ServiceExt;

/// An administration authority that accepts the master key and resolves the context through the
/// real trusted proxy logic.
#[derive(Clone)]
pub(super) struct MasterOnly(pub(super) TrustedProxies);

impl AdminAuthority for MasterOnly {
    async fn authenticate(&self, parts: &Parts) -> Result<AdminCaller, AdminError> {
        let peer = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|connected| connected.0)
            .unwrap();
        let user = parts
            .headers
            .get("x-user")
            .and_then(|v| v.to_str().ok())
            .and_then(|raw| raw.parse::<UserId>().ok())
            .unwrap_or_else(|| UserId::new(ulid::Ulid::new()));
        let subject = match parts.headers.get("x-actor").and_then(|v| v.to_str().ok()) {
            Some("platform") => Subject {
                caller: Caller::Session { user },
                grants: vec![RoleGrant {
                    role: Role::PlatformAdmin,
                    scope: RoleScope::Platform,
                }],
            },
            Some("platform-viewer") => Subject {
                caller: Caller::Session { user },
                grants: vec![RoleGrant {
                    role: Role::PlatformViewer,
                    scope: RoleScope::Platform,
                }],
            },
            Some(org) if org.starts_with("org:") => Subject {
                caller: Caller::Session { user },
                grants: vec![RoleGrant {
                    role: Role::OrgAdmin,
                    scope: RoleScope::Org(org[4..].parse().unwrap()),
                }],
            },
            Some(team) if team.starts_with("team-admin:") => Subject {
                caller: Caller::Session { user },
                grants: vec![RoleGrant {
                    role: Role::TeamAdmin,
                    scope: RoleScope::Team(team[11..].parse().unwrap()),
                }],
            },
            Some(team) if team.starts_with("member-team:") => Subject {
                caller: Caller::Session { user },
                grants: vec![RoleGrant {
                    role: Role::Member,
                    scope: RoleScope::Team(team[12..].parse().unwrap()),
                }],
            },
            Some(member) if member.starts_with("member:") => Subject {
                caller: Caller::Session { user },
                grants: vec![RoleGrant {
                    role: Role::Member,
                    scope: RoleScope::Org(member[7..].parse().unwrap()),
                }],
            },
            Some("member") => Subject {
                caller: Caller::Session { user },
                grants: vec![RoleGrant {
                    role: Role::Member,
                    scope: RoleScope::Platform,
                }],
            },
            _ => Subject {
                caller: Caller::MasterKey,
                grants: Vec::new(),
            },
        };
        Ok(AdminCaller {
            actor: Actor {
                subject,
                audit_id: "suite".to_owned(),
            },
            ctx: request_context(
                parts,
                peer,
                &self.0,
                "/admin/v1/network/client-ip",
                &[],
                &[],
            ),
        })
    }
}

fn app(trusted: &[&str]) -> axum::Router {
    let proxies = TrustedProxies {
        cidrs: trusted.iter().map(|c| c.parse().unwrap()).collect(),
        xff_hops: 1,
    };
    router(
        MasterOnly(proxies.clone()),
        Arc::new(InternalRanges(vec!["10.0.0.0/8".parse().unwrap()])),
        PublicEdge {
            trusted_proxies: proxies,
            cookies: CookieConfig {
                secure: false,
                domain: None,
            },
        },
    )
}

async fn ask(app: &axum::Router, peer: [u8; 4], forwarded: Option<&str>) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .uri("/admin/v1/network/client-ip")
        .header("host", "gateway.test")
        .header("authorization", "Bearer master");
    if let Some(forwarded) = forwarded {
        builder = builder.header("x-forwarded-for", forwarded);
    }
    let mut request = builder.body(Body::empty()).unwrap();
    request
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from((peer, 50_000))));
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn client_ip_endpoint_reports_internal_cidr_hit_without_trusting_xff_from_untrusted_peer() {
    let app = app(&["192.168.0.0/16"]);
    // A peer that is not a trusted proxy is the client, whatever it claims in the header.
    let (status, body) = ask(&app, [203, 0, 113, 9], Some("10.1.2.3")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["client_ip"], "203.0.113.9");
    assert_eq!(body["internal"], false);
    assert_eq!(body["trusted_peer"], false);
    // A trusted proxy's forwarded client is believed.
    let (_, body) = ask(&app, [192, 168, 0, 5], Some("10.1.2.3")).await;
    assert_eq!(body["client_ip"], "10.1.2.3");
    assert_eq!(body["internal"], true);
    assert_eq!(body["trusted_peer"], true);
    // A direct internal peer is internal.
    let (_, body) = ask(&app, [10, 9, 9, 9], None).await;
    assert_eq!(body["internal"], true);
}

mod sessions {
    use litellm_api_http::admin::mcp_sessions::router;
    use litellm_app::mcp::sessions::SessionAdminService;
    use litellm_infra_redis::{KeySpace, RedisMcpSessions};
    use litellm_ports::mcp::McpSessionStore;
    use litellm_test_suite::redis::TestRedis;

    use litellm_ports::mcp::{DirectoryError, UserRoles};

    use super::*;
    use crate::infra_redis::limiter::connect;
    use crate::infra_redis::mcp::{cfg, now_ms, record, sid};

    type Listed = std::sync::Mutex<litellm_ports::mcp::HeldRoles>;

    /// The roles of session owners: a user not listed holds a member role in `home` only.
    #[derive(Clone)]
    struct Roles {
        home: OrgId,
        listed: Arc<Listed>,
    }

    fn member(org: OrgId) -> (RoleGrant, Option<OrgId>) {
        (
            RoleGrant {
                role: Role::Member,
                scope: RoleScope::Org(org),
            },
            Some(org),
        )
    }

    impl UserRoles for Roles {
        async fn held(
            &self,
            users: &[UserId],
        ) -> Result<
            std::collections::BTreeMap<UserId, Vec<(RoleGrant, Option<OrgId>)>>,
            DirectoryError,
        > {
            let listed = self.listed.lock().unwrap();
            Ok(users
                .iter()
                .map(|user| {
                    let held = listed
                        .get(user)
                        .cloned()
                        .unwrap_or_else(|| vec![member(self.home)]);
                    (*user, held)
                })
                .collect())
        }
    }

    /// The audit port at the boundary of the service: the rows it is asked to write.
    #[derive(Clone, Default)]
    struct RecordingAudit(Arc<std::sync::Mutex<Vec<litellm_ports::audit::AuditEntry>>>);

    impl litellm_ports::audit::AuditSink for RecordingAudit {
        fn record(
            &self,
            entry: litellm_ports::audit::AuditEntry,
        ) -> futures_util::future::BoxFuture<'_, Result<(), litellm_ports::audit::AuditError>>
        {
            self.0.lock().unwrap().push(entry);
            Box::pin(async { Ok(()) })
        }
    }

    struct World {
        audited: RecordingAudit,
        app: axum::Router,
        store: Arc<RedisMcpSessions>,
        org_a: OrgId,
        org_b: OrgId,
        roles: Roles,
        _redis: TestRedis,
    }

    async fn world(case: &str) -> World {
        let redis = TestRedis::new(case).unwrap();
        let client = connect(&redis).await;
        let keys = KeySpace::new(redis.prefix());
        let store = Arc::new(RedisMcpSessions::new(client.clone(), keys.clone(), cfg()));
        let admin_store = RedisMcpSessions::new(client, keys, cfg());
        let audited = RecordingAudit::default();
        let org_a = OrgId::new(ulid::Ulid::new());
        let roles = Roles {
            home: org_a,
            listed: Arc::default(),
        };
        let proxies = TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        };
        let app = router(
            MasterOnly(proxies.clone()),
            Arc::new(SessionAdminService::new(
                admin_store,
                roles.clone(),
                audited.clone(),
            )),
            PublicEdge {
                trusted_proxies: proxies,
                cookies: CookieConfig {
                    secure: false,
                    domain: None,
                },
            },
        );
        World {
            app,
            store,
            org_a,
            org_b: OrgId::new(ulid::Ulid::new()),
            roles,
            audited,
            _redis: redis,
        }
    }

    impl World {
        async fn open_for(
            &self,
            org: OrgId,
            user: UserId,
        ) -> litellm_domain::mcp::session::SessionId {
            let id = sid();
            let mut rec = record("key_1", Some(org), now_ms());
            rec.meta.user = Some(user);
            self.store.create(&id, &rec, b"{}").await.unwrap();
            id
        }

        async fn open(&self, org: OrgId) -> litellm_domain::mcp::session::SessionId {
            let id = sid();
            self.store
                .create(&id, &record("key_1", Some(org), now_ms()), b"{}")
                .await
                .unwrap();
            id
        }

        async fn call(&self, method: &str, query: &str, actor: &str) -> (StatusCode, Value) {
            let mut request = Request::builder()
                .method(method)
                .uri(format!("/admin/v1/mcp-sessions?{query}"))
                .header("host", "gateway.test")
                .header("x-actor", actor)
                .body(Body::empty())
                .unwrap();
            request
                .extensions_mut()
                .insert(ConnectInfo(SocketAddr::from(([10, 0, 0, 1], 50_000))));
            let response = self.app.clone().oneshot(request).await.unwrap();
            let status = response.status();
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            (
                status,
                serde_json::from_slice(&bytes).unwrap_or(Value::Null),
            )
        }
    }

    #[tokio::test]
    async fn sessions_list_hides_full_session_id_and_is_org_scoped_for_org_admin() {
        let w = world("http_mcp_sessions_list").await;
        let a = w.open(w.org_a).await;
        w.open(w.org_b).await;
        let org_admin = format!("org:{}", w.org_a);
        let (status, body) = w
            .call("GET", &format!("org_id={}", w.org_a), &org_admin)
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let items = body["items"].as_array().unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["session_id_prefix"].as_str().unwrap().len(), 8);
        assert!(!body.to_string().contains(a.as_str()), "{body}");
        assert_eq!(body["by_client"]["inspector"], 1);
        // Another organization's sessions are not the org admin's to see.
        let (status, _) = w
            .call("GET", &format!("org_id={}", w.org_b), &org_admin)
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let (status, _) = w
            .call("GET", &format!("org_id={}", w.org_b), "platform")
            .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = w
            .call("GET", &format!("org_id={}", w.org_a), "member")
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn an_org_admin_lists_its_sessions_without_org_id_and_never_another_orgs() {
        let w = world("http_mcp_sessions_default_org").await;
        let a = w.open(w.org_a).await;
        let b = w.open(w.org_b).await;
        let org_admin = format!("org:{}", w.org_a);
        let (status, body) = w.call("GET", "", &org_admin).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let items = body["items"].as_array().unwrap();
        assert_eq!(items.len(), 1, "only the one organization it reads: {body}");
        assert!(a.as_str().starts_with(items[0]["session_id_prefix"].as_str().unwrap()));
        assert!(!b.as_str().starts_with(items[0]["session_id_prefix"].as_str().unwrap()));
        // A platform reader reaches every organization, so it still names one.
        let (status, _) = w.call("GET", "", "platform").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = w.call("GET", "", "member").await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn a_sessions_list_limit_of_zero_or_above_two_hundred_is_a_bad_request_not_clamped() {
        let w = world("http_mcp_sessions_limit").await;
        w.open(w.org_a).await;
        for limit in [0, 201] {
            let (status, body) = w
                .call(
                    "GET",
                    &format!("org_id={}&limit={limit}", w.org_a),
                    "platform",
                )
                .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "limit {limit}: {body}");
        }
        let (status, body) = w
            .call("GET", &format!("org_id={}&limit=200", w.org_a), "platform")
            .await;
        assert_eq!(status, StatusCode::OK, "the cap is served: {body}");
    }

    #[tokio::test]
    async fn sessions_delete_requires_a_selector_and_resolves_a_unique_prefix() {
        let w = world("http_mcp_sessions_delete").await;
        let first = w.open(w.org_a).await;
        let second = w.open(w.org_a).await;
        let org = w.org_a;
        let admin = "platform";
        let (status, _) = w.call("DELETE", &format!("org_id={org}"), admin).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "no selector");
        let (status, _) = w
            .call(
                "DELETE",
                &format!("org_id={org}&session_id_prefix=S01"),
                admin,
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "prefix too short");
        // The two ids share their time part, so a short prefix fits both: nothing is ended.
        let shared: String = first.as_str().chars().take(8).collect();
        let (status, _) = w
            .call(
                "DELETE",
                &format!("org_id={org}&session_id_prefix={shared}"),
                admin,
            )
            .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert!(w.store.load(&first).await.unwrap().is_some());
        assert!(w.store.load(&second).await.unwrap().is_some());
        // A prefix that fits one ends exactly that one; the tombstone answers 404 afterwards.
        let (status, body) = w
            .call(
                "DELETE",
                &format!("org_id={org}&session_id_prefix={}", first.as_str()),
                admin,
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["terminated"].as_array().unwrap().len(), 1);
        assert!(w.store.load(&first).await.unwrap().is_none());
        assert!(w.store.load(&second).await.unwrap().is_some());
        // Another organization's admin cannot end it.
        let (status, _) = w
            .call(
                "DELETE",
                &format!("org_id={org}&session_id_prefix={}", second.as_str()),
                &format!("org:{}", w.org_b),
            )
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(w.store.load(&second).await.unwrap().is_some());
    }

    #[tokio::test]
    async fn ending_a_session_writes_one_audit_row_naming_actor_action_and_organization() {
        let w = world("http_mcp_sessions_audit").await;
        let first = w.open(w.org_a).await;
        let org = w.org_a;
        let (status, body) = w
            .call(
                "DELETE",
                &format!("org_id={org}&session_id_prefix={}", first.as_str()),
                "platform",
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let rows = w.audited.0.lock().unwrap().clone();
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(rows[0].action, "mcp_session.terminate");
        assert_eq!(rows[0].target_kind, "mcp_session");
        assert_eq!(rows[0].target_id, org.to_string());
        assert_eq!(rows[0].org, Some(org));
        assert_eq!(
            rows[0].actor_kind,
            litellm_ports::tenancy::AuditActorKind::User
        );
        assert!(!rows[0].actor_id.is_empty());
        assert_eq!(rows[0].details["ended"].as_array().unwrap().len(), 1);
        // A refused request writes no row.
        let (status, _) = w.call("DELETE", &format!("org_id={org}"), "platform").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(w.audited.0.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn org_admin_cannot_end_sessions_of_users_whose_roles_also_lie_elsewhere() {
        let w = world("http_mcp_sessions_reach").await;
        let local = UserId::new(ulid::Ulid::new());
        let shared = UserId::new(ulid::Ulid::new());
        w.roles
            .listed
            .lock()
            .unwrap()
            .insert(shared, vec![member(w.org_a), member(w.org_b)]);
        let mine = w.open_for(w.org_a, local).await;
        let theirs = w.open_for(w.org_a, shared).await;
        let org_admin = format!("org:{}", w.org_a);
        let (status, body) = w
            .call("GET", &format!("org_id={}", w.org_a), &org_admin)
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        // Reading reaches a user who also holds roles elsewhere; ending a session does not.
        assert_eq!(body["items"].as_array().unwrap().len(), 2, "{body}");
        let (_, body) = w
            .call("GET", &format!("org_id={}", w.org_a), "platform")
            .await;
        assert_eq!(body["items"].as_array().unwrap().len(), 2);
        // Ending both by user: one of them is not the org admin's, so none is ended.
        let (status, _) = w
            .call(
                "DELETE",
                &format!("org_id={}&user_id={shared}", w.org_a),
                &org_admin,
            )
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(w.store.load(&theirs).await.unwrap().is_some());
        let (status, _) = w
            .call(
                "DELETE",
                &format!("org_id={}&user_id={local}", w.org_a),
                &org_admin,
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        assert!(w.store.load(&mine).await.unwrap().is_none());
    }
}

/// The live session routes of the management API over the Redis session records of `base`; the
/// roles of a session owner are read from the directory.
pub(crate) fn sessions_routes<Au: litellm_api_http::admin::extract::AdminAuthority>(
    base: &crate::http_identity::Base,
    auth: Au,
    edge: PublicEdge,
) -> axum::Router {
    let store = litellm_infra_redis::RedisMcpSessions::new(
        base.client.clone(),
        litellm_infra_redis::KeySpace::new(base.redis.prefix()),
        crate::infra_redis::mcp::cfg(),
    );
    litellm_api_http::admin::mcp_sessions::router(
        auth,
        Arc::new(litellm_app::mcp::sessions::SessionAdminService::new(
            store,
            litellm_infra_postgres::mcp_directory::PgMcpDirectory::new(&base.pools),
            litellm_infra_postgres::audit::PgAuditSink::new(&base.pools),
        )),
        edge,
    )
}

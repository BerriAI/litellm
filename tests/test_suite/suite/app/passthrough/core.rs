use std::str::FromStr;
use std::sync::PoisonError;
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::AuthError;
use litellm_app::error::AppError;
use litellm_app::passthrough::{Audience, Caller, Hit, PassthroughBody, UsageSpec};
use litellm_app::resources::{Activation, BindingTarget, CreateSpec, ResourceEndpoint};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::limits::{Budget, BudgetPeriod};
use litellm_domain::money::Money;
use litellm_domain::passthrough::route::HttpMethod::{Get, Post};
use litellm_domain::passthrough::usage::Handler;
use litellm_domain::state::managed_resource::MinBindings;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::SettleItem;
use litellm_ports::passthrough::EndpointAuth;
use litellm_ports::provider::{Created, DeleteOutcome, ProviderResourceRef, UpstreamError};
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{
    CLIENT_KEY, Reply, SECRET, World, draft, principal_of, read_all, request, world, world_with,
};
use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::rig::{STUB_RESPONSES, closed_base};
use crate::support::bounded;

fn settled(w: &World) -> Vec<SettleItem> {
    w.rig
        .settled
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

fn dec(text: &str) -> Decimal {
    Decimal::from_str(text).unwrap()
}

fn unsent(error: &AppError) -> bool {
    matches!(error, AppError::Upstream(e) if !e.sent)
}

#[tokio::test]
async fn target_to_private_range_is_refused() {
    bounded(async {
        let w = world("pt_private").await;
        let org = w.rig.org();
        let loopback = format!("http://{}/", w.capture.addr);
        let targets = [
            "http://10.0.0.5:9/".to_owned(),
            "http://172.16.0.1/".to_owned(),
            "http://192.168.1.1/".to_owned(),
            "http://169.254.169.254/latest/meta-data".to_owned(),
            "http://[fd00:ec2::254]/".to_owned(),
            "http://[::ffff:10.0.0.1]/".to_owned(),
            "http://[::ffff:169.254.169.254]/".to_owned(),
            "http://100.100.100.200/".to_owned(),
            loopback,
        ];
        for (i, target) in targets.iter().enumerate() {
            let mut d = draft(&format!("/pt/private/{i}"), target);
            d.org = Some(org);
            w.register(&d).await;
            let error = w
                .call(Get, &format!("/pt/private/{i}/x"), b"")
                .await
                .unwrap_err();
            assert!(unsent(&error), "{target}: {error:?}");
        }
        assert!(
            w.capture.seen().is_empty(),
            "nothing reached the local server"
        );
        let items = settled(&w);
        assert_eq!(items.len(), targets.len());
        assert!(
            items
                .iter()
                .all(|i| i.event == BillingEvent::SettleNotInvoked)
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn hostname_resolving_to_private_address_is_refused_once_resolved() {
    bounded(async {
        let w = world("pt_resolved").await;
        let mut d = draft("/pt/named", "http://internal.example:9/");
        d.org = Some(w.rig.org());
        w.register(&d).await;
        let error = w.call(Get, "/pt/named/x", b"").await.unwrap_err();
        assert!(unsent(&error), "{error:?}");
        let mut global = draft("/pt/named-global", "http://internal.example:9/");
        global.org = None;
        w.register(&global).await;
        let error = w.call(Get, "/pt/named-global/x", b"").await.unwrap_err();
        assert!(
            unsent(&error),
            "the name resolves to 10.0.0.9, outside the allowed networks: {error:?}"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn redirect_to_private_range_is_not_followed() {
    bounded(async {
        let w = world("pt_redirect").await;
        let hidden = litellm_test_suite::http_fixture::HttpFixture::start(None)
            .await
            .unwrap();
        let first = litellm_test_suite::http_fixture::HttpFixture::start(Some(format!(
            "http://127.0.0.1:{}/",
            hidden.port()
        )))
        .await
        .unwrap();
        w.register(&draft(
            "/pt/redir",
            &format!("http://127.0.0.1:{}", first.port()),
        ))
        .await;
        let response = w.call(Get, "/pt/redir/redirect", b"").await.unwrap();
        let (status, headers, _) = read_all(response).await;
        assert_eq!(status, 302, "the redirect goes back to the client");
        assert!(headers.iter().any(|(n, _)| n == "location"));
        assert_eq!(first.connections(), 1);
        assert_eq!(
            hidden.connections(),
            0,
            "the redirect target was never contacted"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn injected_credential_reaches_upstream_and_never_logs_or_debug() {
    bounded(async {
        let w = world("pt_inject").await;
        let credential = litellm_domain::ids::CredentialId::new(ulid::Ulid::new());
        sqlx::query!(
            "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
             VALUES ($1, NULL, 'pt-cred', 'api_key', '\\x00'::bytea, '\\x00'::bytea, 'kek')",
            to_uuid(credential.ulid())
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let mut d = draft("/pt/inject", &w.capture.url());
        d.credential = Some(credential);
        d.allowed_headers = vec!["x-custom".to_owned(), "authorization".to_owned()];
        w.register(&d).await;
        let mut req = request(Post, "/pt/inject/v1/x", br#"{"a":1}"#);
        req.headers.push(("x-custom".to_owned(), "kept".to_owned()));
        req.headers.push(("cookie".to_owned(), "sid=1".to_owned()));
        let target = w.target(Post, "/pt/inject/v1/x");
        let response = w
            .service
            .call(Caller::Keyed(&w.principal), &target, req)
            .await
            .unwrap();
        let (status, _, _) = read_all(response).await;
        assert_eq!(status, 200);
        let seen = w.capture.seen();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].target, "/v1/x");
        assert_eq!(seen[0].header("x-api-key"), vec![SECRET]);
        assert!(seen[0].header("authorization").is_empty(), "an allow list cannot lift the floor");
        assert!(seen[0].header("cookie").is_empty());
        assert_eq!(seen[0].header("x-custom"), vec!["kept"]);
        assert_eq!(seen[0].body, br#"{"a":1}"#);
        assert!(
            !seen.iter().any(|s| s.headers.iter().any(|(_, v)| v.contains(CLIENT_KEY))),
            "the client's own key stays at the gateway"
        );
        let origins = w.creds.origins.lock().unwrap().clone();
        assert_eq!(origins, vec![format!("http://127.0.0.1:{}", w.capture.addr.port())]);
        let printed = format!("{target:?} {:?}", settled(&w));
        assert!(!printed.contains(SECRET), "{printed}");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn oversized_body_is_413() {
    bounded(async {
        let w = world("pt_413").await;
        let mut d = draft("/pt/small", &w.capture.url());
        d.body_limit_bytes = Some(10);
        w.register(&d).await;
        let error = w.call(Post, "/pt/small/x", &[b'a'; 11]).await.unwrap_err();
        assert!(
            matches!(error, AppError::PayloadTooLarge { limit_bytes: 10 }),
            "{error:?}"
        );
        assert!(w.capture.seen().is_empty());
        let ok = w.call(Post, "/pt/small/x", &[b'a'; 10]).await.unwrap();
        assert_eq!(read_all(ok).await.0, 200);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn auth_none_is_platform_admin_only_and_ip_limited() {
    bounded(async {
        let w = world_with("pt_anon", Setup::default(), 2).await;
        let mut open = draft("/pt/open", &w.capture.url());
        open.auth = EndpointAuth::None;
        let refused = w
            .config
            .upsert(false, None, open.clone())
            .await
            .unwrap_err();
        assert_eq!(
            refused,
            litellm_app::passthrough::ConfigError::PlatformAdminOnly
        );
        w.config.upsert(true, None, open).await.unwrap();
        w.register(&draft("/pt/closed", &w.capture.url())).await;

        let ip: std::net::IpAddr = [203, 0, 113, 77].into();
        let other: std::net::IpAddr = [203, 0, 113, 78].into();
        let open_target = w.target(Get, "/pt/open/x");
        for _ in 0..2 {
            let response = w
                .service
                .call(
                    Caller::Anonymous(ip),
                    &open_target,
                    request(Get, "/pt/open/x", b""),
                )
                .await
                .unwrap();
            assert_eq!(read_all(response).await.0, 200);
        }
        let limited = w
            .service
            .call(
                Caller::Anonymous(ip),
                &open_target,
                request(Get, "/pt/open/x", b""),
            )
            .await
            .err()
            .unwrap();
        assert!(
            matches!(limited, AppError::EdgeRateLimited { .. }),
            "{limited:?}"
        );
        let elsewhere = w
            .service
            .call(
                Caller::Anonymous(other),
                &open_target,
                request(Get, "/pt/open/x", b""),
            )
            .await
            .unwrap();
        assert_eq!(read_all(elsewhere).await.0, 200);

        let closed_target = w.target(Get, "/pt/closed/x");
        let error = w
            .service
            .call(
                Caller::Anonymous(other),
                &closed_target,
                request(Get, "/pt/closed/x", b""),
            )
            .await
            .err()
            .unwrap();
        assert!(
            matches!(error, AppError::Auth(AuthError::Unauthenticated)),
            "{error:?}"
        );
        let seen = w.capture.seen();
        assert!(
            seen.iter().all(|s| s.header("x-api-key").is_empty()),
            "no credential on an open endpoint"
        );
        assert!(settled(&w).is_empty(), "an open endpoint bills nothing");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn key_with_denied_route_gets_403_and_allowed_route_passes() {
    bounded(async {
        let w = world("pt_acl").await;
        for path in ["/pt/ok", "/pt/deny", "/pt/other"] {
            w.register(&draft(path, &w.capture.url())).await;
        }
        let key = to_uuid(w.principal.key.unwrap().ulid());
        sqlx::query!(
            "UPDATE api_keys SET allowed_passthrough_routes = ARRAY['/pt/ok','/pt/deny'],
                                 denied_passthrough_routes = ARRAY['/pt/deny'] WHERE id = $1",
            key
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let ok = w.call(Get, "/pt/ok/x", b"").await.unwrap();
        assert_eq!(read_all(ok).await.0, 200);
        for path in ["/pt/deny/x", "/pt/other/x"] {
            let error = w.call(Get, path, b"").await.err().unwrap();
            assert!(
                matches!(error, AppError::Auth(AuthError::Forbidden)),
                "{path}: {error:?}"
            );
        }
        assert_eq!(w.capture.seen().len(), 1);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn unresolvable_cost_under_hard_budget_is_unboundable_402() {
    bounded(async {
        let budget = Budget {
            hard_limit: Some(Money::new(dec("5"))),
            soft_limit: None,
            period: BudgetPeriod::Month,
        };
        let setup = Setup {
            team_policy: Some(policy(Some(budget), None)),
            ..Setup::default()
        };
        let w = world_with("pt_unbound", setup, 1000).await;
        // A configured parser always has a maximum (ruling 106); a built-in provider route whose
        // request proves no bound is the one passthrough left without one.
        w.register(&draft("/pt/parsed", &w.capture.url())).await;
        let mut provider = (*w.target(Get, "/pt/parsed/x")).clone();
        provider.usage = UsageSpec::Provider(Handler::Anthropic);
        let error = w
            .service
            .call(
                Caller::Keyed(&w.principal),
                &provider,
                request(Get, "/pt/parsed/x", b""),
            )
            .await
            .err()
            .unwrap();
        assert!(
            matches!(error, AppError::Admission(AdmissionFailure::Unboundable(_))),
            "{error:?}"
        );
        assert!(w.capture.seen().is_empty());

        let mut bounded_parser = draft("/pt/bounded", &w.capture.url());
        bounded_parser.usage_parser = Some(json!({"cost": "$.cost"}));
        bounded_parser.max_cost_per_request = Some(dec("1"));
        w.register(&bounded_parser).await;
        let ok = w.call(Get, "/pt/bounded/x", b"").await.unwrap();
        assert_eq!(read_all(ok).await.0, 200);

        let mut flat = draft("/pt/flat", &w.capture.url());
        flat.cost_per_request = dec("6");
        w.register(&flat).await;
        let over = w.call(Get, "/pt/flat/x", b"").await.err().unwrap();
        assert!(
            matches!(
                over,
                AppError::Admission(AdmissionFailure::BudgetExceeded { .. })
            ),
            "a flat cost is its own bound: {over:?}"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn cost_per_request_default_zero_prefers_upstream_reported_usage() {
    bounded(async {
        let w = world("pt_cost").await;
        let mut free = draft("/pt/free", &w.capture.url());
        free.cost_per_request = Decimal::ZERO;
        w.register(&free).await;
        let mut flat = draft("/pt/flat", &w.capture.url());
        flat.cost_per_request = dec("0.5");
        flat.max_cost_per_request = Some(dec("1"));
        w.register(&flat).await;

        let cases: [(&str, Option<&str>, u16, SettlementBasis, Decimal); 6] = [
            (
                "/pt/free/x",
                None,
                200,
                SettlementBasis::ContractEstimated,
                Decimal::ZERO,
            ),
            (
                "/pt/flat/x",
                None,
                200,
                SettlementBasis::ContractEstimated,
                dec("0.5"),
            ),
            (
                "/pt/flat/x",
                Some("0.125"),
                200,
                SettlementBasis::Authoritative,
                dec("0.125"),
            ),
            (
                "/pt/flat/x",
                Some("not-a-number"),
                200,
                SettlementBasis::ContractEstimated,
                dec("1"),
            ),
            (
                "/pt/flat/x",
                Some("99"),
                200,
                SettlementBasis::Authoritative,
                dec("1"),
            ),
            (
                "/pt/flat/x",
                None,
                500,
                SettlementBasis::ProvenZero,
                Decimal::ZERO,
            ),
        ];
        for (path, reported, status, basis, total) in cases {
            let mut reply = Reply {
                status,
                ..Reply::default()
            };
            if let Some(value) = reported {
                reply
                    .headers
                    .push(("x-litellm-response-cost", value.to_owned()));
            }
            w.capture.reply_with(reply);
            let before = settled(&w).len();
            let response = w.call(Get, path, b"").await.unwrap();
            assert_eq!(read_all(response).await.0, status);
            let items = settled(&w);
            assert_eq!(items.len(), before + 1, "{path} {reported:?}");
            let item = &items[before];
            assert_eq!(
                item.event,
                BillingEvent::Settle { basis },
                "{path} {reported:?}"
            );
            assert_eq!(item.cost.total.amount(), total, "{path} {reported:?}");
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn client_disconnect_mid_stream_settles_partial_and_drops_upstream() {
    bounded(async {
        let w = world("pt_disconnect").await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (closed_tx, closed_rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let received = socket.read(&mut buf).await.unwrap();
            assert!(received > 0);
            let head = "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ntransfer-encoding: chunked\r\n\r\n5\r\nhello\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            while matches!(socket.read(&mut buf).await, Ok(n) if n > 0) {}
            closed_tx.send(()).unwrap();
        });
        let mut d = draft("/pt/stream", &format!("http://127.0.0.1:{port}"));
        d.cost_per_request = dec("0.5");
        w.register(&d).await;
        let response = w.call(Get, "/pt/stream/x", b"").await.unwrap();
        let PassthroughBody::Stream(mut stream) = response.body else {
            panic!("a passthrough answer streams");
        };
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(&first[..], b"hello");
        drop(stream);
        w.rig.svc.tasks.close();
        w.rig.svc.tasks.wait().await;
        tokio::time::timeout(Duration::from_secs(5), closed_rx)
            .await
            .expect("the upstream connection was closed")
            .unwrap();
        let items = settled(&w);
        assert_eq!(items.len(), 1);
        assert_eq!(
            items[0].event,
            BillingEvent::Settle {
                basis: SettlementBasis::PartialEvidence
            }
        );
        let evidence = items[0].evidence.clone().unwrap();
        assert_eq!(evidence["forwarded_bytes"], json!(5));
        assert_eq!(evidence["reason"], json!("client_cancelled"));
        w.close().await;
    })
    .await;
}

struct FileKind;

impl ResourceEndpoint for FileKind {
    type Create = String;
    type Update = String;
    type View = String;
    const KIND: &'static str = "file";
    const PREFIX: &'static str = "file";

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        _: &'a String,
    ) -> BoxFuture<'a, Result<Created<String>, UpstreamError>> {
        Box::pin(std::future::ready(Ok(Created {
            reference: ProviderResourceRef::new(format!(
                "prov-file-{}",
                target.deployment.id.ulid()
            )),
            view: String::new(),
        })))
    }

    fn get_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<String, UpstreamError>> {
        Box::pin(std::future::ready(Ok(String::new())))
    }

    fn update_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
        req: &'a String,
    ) -> BoxFuture<'a, Result<String, UpstreamError>> {
        Box::pin(std::future::ready(Ok(req.clone())))
    }

    fn delete_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(std::future::ready(Ok(DeleteOutcome::Deleted)))
    }
}

#[tokio::test]
async fn managed_resource_ids_in_body_are_rewritten_both_ways() {
    bounded(async {
        let mut w = world("pt_ids").await;
        let group = w
            .rig
            .group("pt-model", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let deployment = w
            .rig
            .deployment(group, STUB_RESPONSES, closed_base(), "gpt-4o")
            .await;
        w.rig.publish().await;
        w.principal = principal_of(&w.rig, w.rig.key_secret()).await;
        let made = w
            .rig
            .svc
            .resources
            .create(
                &FileKind,
                &w.principal,
                CreateSpec {
                    groups: vec![group],
                    min: MinBindings::All,
                    purpose: None,
                    metadata: json!({}),
                    bytes: None,
                    expires_at: None,
                    parent: None,
                    activation: Activation::Now,
                },
                &String::new(),
            )
            .await
            .unwrap();
        let gateway = made.record.id.to_string();
        let provider = format!("prov-file-{}", deployment.ulid());

        let mut target = (*w.target_of_new("/pt/ids", &w.capture.url()).await).clone();
        target.deployment = Some(deployment);
        w.capture.reply_with(Reply {
            body: json!({"file": provider, "stranger": "prov-file-someone-else"})
                .to_string()
                .into_bytes(),
            ..Reply::default()
        });
        let mut req = request(
            Post,
            "/pt/ids/files",
            json!({"file_id": gateway, "n": 1}).to_string().as_bytes(),
        );
        req.query = Some(format!("ref={gateway}&keep=1"));
        let response = w
            .service
            .call(Caller::Keyed(&w.principal), &target, req)
            .await
            .unwrap();
        let (_, _, body) = read_all(response).await;
        let seen = w.capture.seen();
        let sent: Value = serde_json::from_slice(&seen[0].body).unwrap();
        assert_eq!(sent, json!({"file_id": provider, "n": 1}));
        assert_eq!(seen[0].target, format!("/files?ref={provider}&keep=1"));
        let back: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            back["file"],
            json!(gateway),
            "the provider id never reaches the client"
        );

        let foreign = litellm_domain::managed::ManagedId::generate("file", ulid::Ulid::new())
            .unwrap()
            .to_string();
        let error = w
            .service
            .call(
                Caller::Keyed(&w.principal),
                &target,
                request(
                    Post,
                    "/pt/ids/files",
                    json!({"file_id": foreign}).to_string().as_bytes(),
                ),
            )
            .await
            .err()
            .unwrap();
        assert!(matches!(error, AppError::NotFound), "{error:?}");

        let other_secret = crate::app::responses::other_team_key(&mut w.rig, "pt-other").await;
        let other = principal_of(&w.rig, &other_secret).await;
        let error = w
            .service
            .call(
                Caller::Keyed(&other),
                &target,
                request(
                    Post,
                    "/pt/ids/files",
                    json!({"file_id": gateway}).to_string().as_bytes(),
                ),
            )
            .await
            .err()
            .unwrap();
        assert!(
            matches!(error, AppError::NotFound),
            "a foreign team's id is a 404: {error:?}"
        );

        let mut plain = target.clone();
        plain.deployment = None;
        let error = w
            .service
            .call(
                Caller::Keyed(&w.principal),
                &plain,
                request(
                    Post,
                    "/pt/ids/files",
                    json!({"file_id": gateway}).to_string().as_bytes(),
                ),
            )
            .await
            .err()
            .unwrap();
        assert!(
            matches!(error, AppError::InvalidRequest { .. }),
            "{error:?}"
        );
        assert_eq!(
            w.capture.seen().len(),
            1,
            "only the first request was forwarded"
        );
        w.close().await;
    })
    .await;
}

impl World {
    async fn target_of_new(
        &self,
        path: &str,
        target: &str,
    ) -> std::sync::Arc<litellm_app::passthrough::PassthroughTarget> {
        self.register(&draft(path, target)).await;
        match self
            .table
            .lookup(Get, &format!("{path}/x"), Audience::Org(self.principal.org))
        {
            Hit::Endpoint(target) => target,
            Hit::Pass => panic!("not registered"),
        }
    }
}

#[tokio::test]
async fn org_endpoint_of_another_org_is_not_found() {
    bounded(async {
        let w = world("pt_other_org").await;
        let other_org = w.rig.other_org().await;
        let mut d = draft("/pt/theirs", &w.capture.url());
        d.org = Some(other_org);
        w.register(&d).await;
        let target = match w
            .table
            .lookup(Get, "/pt/theirs/x", Audience::Org(other_org))
        {
            Hit::Endpoint(target) => target,
            Hit::Pass => panic!("the other organization's route is registered"),
        };
        let error = w
            .service
            .call(
                Caller::Keyed(&w.principal),
                &target,
                request(Get, "/pt/theirs/x", b""),
            )
            .await
            .err()
            .unwrap();
        assert!(matches!(error, AppError::NotFound), "{error:?}");
        assert!(w.capture.seen().is_empty());
        w.close().await;
    })
    .await;
}

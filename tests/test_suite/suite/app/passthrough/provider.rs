//! The built-in provider passthrough over the real ledger, PostgreSQL and Redis (UD-28; design
//! §8.18.9): the model group comes from the request, the deployment from the group, and the base
//! URL and credential from the deployment alone.
//!
//! D2 exception as in the parent module: the upstream is a local server that records what it
//! received and the credential comes from the typed stub that records whom it was asked for.

use litellm_app::error::AppError;
use litellm_app::passthrough::{Hit, RouteTable};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{CredentialId, DeploymentId, OrgId};
use litellm_domain::passthrough::provider::routes;
use litellm_domain::passthrough::route::HttpMethod::{self, Delete, Get, Post, Put};
use litellm_domain::passthrough::route::PassthroughRoute;
use litellm_domain::passthrough::usage::Handler;
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::json;
use ulid::Ulid;
use url::Url;

use super::{CLIENT_KEY, Capture, SECRET, World, principal_of, read_all, request, world};
use crate::app::inference::rig::{Rig, public_base};
use crate::support::bounded;

pub(crate) async fn credential(rig: &Rig, owner: Option<OrgId>) -> CredentialId {
    let id = CredentialId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, $2, $3, 'api_key', '\\x00'::bytea, '\\x00'::bytea, 'kek')",
        to_uuid(id.ulid()),
        owner.map(|org| to_uuid(org.ulid())),
        format!("ptp-cred-{id}")
    )
    .execute(rig.pg())
    .await
    .unwrap();
    id
}

pub(crate) async fn equip(
    rig: &Rig,
    deployment: DeploymentId,
    credential: Option<CredentialId>,
    weight: i32,
) {
    sqlx::query!(
        "UPDATE deployments SET credential_id = $2, weight = $3 WHERE id = $1",
        to_uuid(deployment.ulid()),
        credential.map(|id| to_uuid(id.ulid())),
        weight
    )
    .execute(rig.pg())
    .await
    .unwrap();
}

fn at(capture: &Capture, path: &str) -> Url {
    Url::parse(&format!("{}{path}", capture.url())).unwrap()
}

async fn republish(w: &mut World) {
    w.rig.publish().await;
    w.principal = principal_of(&w.rig, w.rig.key_secret()).await;
}

fn body_of(model: &str) -> Vec<u8> {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
        .to_string()
        .into_bytes()
}

fn owners(w: &World) -> Vec<(Option<OrgId>, CredentialId)> {
    w.creds.owners.lock().unwrap().clone()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_provider_route_serves_the_deployment_of_the_named_group_with_its_own_credential() {
    bounded(async {
        let mut w = world("ptp_serve").await;
        let group = w
            .rig
            .group("ptp-model", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let cred = credential(&w.rig, None).await;
        let dep = w
            .rig
            .deployment(group, "openai", at(&w.capture, "/v1"), "gpt-4o")
            .await;
        equip(&w.rig, dep, Some(cred), 1).await;
        republish(&mut w).await;

        let mut req = request(Post, "/openai/v1/chat/completions", &body_of("ptp-model"));
        req.query = Some("url=http://evil.example/x&k=1".to_owned());
        for (name, value) in [
            ("openai-beta", "assistants=v2"),
            ("openai-organization", "org-other"),
            ("x-goog-user-project", "someone-elses"),
            ("cookie", "sid=1"),
            ("x-forwarded-host", "evil.example"),
            ("host", "evil.example"),
        ] {
            req.headers.push((name.to_owned(), value.to_owned()));
        }
        let response = w
            .service
            .call_provider(&w.principal, Handler::Openai, req)
            .await
            .unwrap();
        assert_eq!(read_all(response).await.0, 200);

        let seen = w.capture.seen();
        assert_eq!(seen.len(), 1);
        assert_eq!(
            seen[0].target,
            "/v1/chat/completions?url=http://evil.example/x&k=1"
        );
        assert_eq!(seen[0].header("x-api-key"), vec![SECRET]);
        assert!(seen[0].header("authorization").is_empty());
        assert_eq!(seen[0].header("openai-beta"), vec!["assistants=v2"]);
        for name in [
            "openai-organization",
            "x-goog-user-project",
            "cookie",
            "x-forwarded-host",
        ] {
            assert!(
                seen[0].header(name).is_empty(),
                "{name} reached the provider"
            );
        }
        assert_eq!(
            seen[0].header("host"),
            vec![format!("127.0.0.1:{}", w.capture.addr.port())],
            "the client does not choose the host"
        );
        assert!(
            !seen[0].headers.iter().any(|(_, v)| v.contains(CLIENT_KEY)),
            "the client's own key stays at the gateway"
        );
        assert_eq!(owners(&w), vec![(None, cred)]);
        assert_eq!(
            w.creds.origins.lock().unwrap().clone(),
            vec![format!("http://127.0.0.1:{}", w.capture.addr.port())]
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn anthropic_headers_cross_and_a_provider_cannot_be_reached_through_another_providers_route()
{
    bounded(async {
        let mut w = world("ptp_anthropic").await;
        let group = w
            .rig
            .group("ptp-claude", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let cred = credential(&w.rig, None).await;
        let dep = w
            .rig
            .deployment(group, "anthropic", at(&w.capture, ""), "claude-x")
            .await;
        equip(&w.rig, dep, Some(cred), 1).await;
        republish(&mut w).await;

        let wrong = w
            .service
            .call_provider(
                &w.principal,
                Handler::Openai,
                request(Post, "/openai/v1/chat/completions", &body_of("ptp-claude")),
            )
            .await
            .unwrap_err();
        assert!(matches!(wrong, AppError::ModelNotFound), "{wrong:?}");
        assert!(w.capture.seen().is_empty());
        assert!(owners(&w).is_empty());

        let mut req = request(Post, "/anthropic/v1/messages", &body_of("ptp-claude"));
        req.headers
            .push(("anthropic-version".to_owned(), "2023-06-01".to_owned()));
        req.headers
            .push(("anthropic-beta".to_owned(), "tools-2024".to_owned()));
        let response = w
            .service
            .call_provider(&w.principal, Handler::Anthropic, req)
            .await
            .unwrap();
        assert_eq!(read_all(response).await.0, 200);
        let seen = w.capture.seen();
        assert_eq!(seen[0].target, "/v1/messages");
        assert_eq!(seen[0].header("anthropic-version"), vec!["2023-06-01"]);
        assert_eq!(seen[0].header("anthropic-beta"), vec!["tools-2024"]);
        assert_eq!(seen[0].header("x-api-key"), vec![SECRET]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_request_without_a_readable_model_is_a_400_and_reaches_nothing() {
    bounded(async {
        let w = world("ptp_nomodel").await;
        let cases: [(HttpMethod, &str, &[u8]); 6] = [
            (Post, "/openai/v1/chat/completions", b"{}"),
            (Post, "/openai/v1/chat/completions", b"not json"),
            (Post, "/openai/v1/chat/completions", br#"{"model":""}"#),
            (Post, "/openai/v1/chat/completions", br#"{"model":7}"#),
            (Get, "/openai/v1/models", b""),
            (Post, "/assemblyai/v2/transcript", br#"{"model":"m"}"#),
        ];
        for (i, (method, path, body)) in cases.into_iter().enumerate() {
            let handler = if path.starts_with("/assemblyai") {
                Handler::Assembly
            } else {
                Handler::Openai
            };
            let error = w
                .service
                .call_provider(&w.principal, handler, request(method, path, body))
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::InvalidRequest { .. }),
                "{i}: {error:?}"
            );
        }
        assert!(w.capture.seen().is_empty());
        assert!(owners(&w).is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_model_the_caller_cannot_use_does_not_exist_for_it() {
    bounded(async {
        let mut w = world("ptp_hidden").await;
        let other = w.rig.other_org().await;
        let theirs = w.rig.private_group(other, "ptp-theirs").await;
        w.rig
            .deployment(theirs, "openai", at(&w.capture, ""), "gpt")
            .await;
        let ungranted = w.rig.ungranted_group("ptp-ungranted").await;
        w.rig
            .deployment(ungranted, "openai", at(&w.capture, ""), "gpt")
            .await;
        w.rig.bump_org(other).await;
        w.rig.bump_org(w.rig.org()).await;
        republish(&mut w).await;

        for model in ["no-such-model", "ptp-theirs", "ptp-ungranted"] {
            let error = w
                .service
                .call_provider(
                    &w.principal,
                    Handler::Openai,
                    request(Post, "/openai/v1/chat/completions", &body_of(model)),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::ModelNotFound),
                "{model}: {error:?}"
            );
        }
        assert!(w.capture.seen().is_empty());
        assert!(owners(&w).is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_deployment_without_its_own_credential_is_unavailable_and_never_borrows_another() {
    bounded(async {
        let mut w = world("ptp_nocred").await;
        let group = w
            .rig
            .group(
                "ptp-platform",
                ModelGroupKind::Exact,
                GroupPolicy::default(),
            )
            .await;
        let global = w
            .rig
            .deployment(group, "openai", at(&w.capture, ""), "gpt")
            .await;
        equip(&w.rig, global, None, 1).await;
        let own = w.rig.private_group(w.rig.org(), "ptp-own").await;
        w.rig.deployment(own, "openai", public_base(), "gpt").await;
        w.rig.bump_org(w.rig.org()).await;
        republish(&mut w).await;

        for model in ["ptp-platform", "ptp-own"] {
            let error = w
                .service
                .call_provider(
                    &w.principal,
                    Handler::Openai,
                    request(Post, "/openai/v1/chat/completions", &body_of(model)),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::ModelUnavailable { .. }),
                "{model}: {error:?}"
            );
        }
        assert!(w.capture.seen().is_empty());
        assert!(owners(&w).is_empty(), "no credential was asked for");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_organization_deployment_injects_only_its_own_organizations_credential() {
    bounded(async {
        let mut w = world("ptp_private").await;
        let org = w.rig.org();
        let own_cred = credential(&w.rig, Some(org)).await;
        let own = w.rig.private_group(org, "ptp-own").await;
        let dep = w.rig.deployment(own, "openai", public_base(), "gpt").await;
        equip(&w.rig, dep, Some(own_cred), 1).await;
        w.rig.bump_org(org).await;
        republish(&mut w).await;

        let error = w
            .service
            .call_provider(
                &w.principal,
                Handler::Openai,
                request(Post, "/openai/v1/chat/completions", &body_of("ptp-own")),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&error, AppError::Upstream(e) if !e.sent),
            "an organization's deployment never reaches the platform's own networks: {error:?}"
        );
        assert_eq!(owners(&w), vec![(Some(org), own_cred)]);
        assert!(w.capture.seen().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_deployment_is_chosen_by_weight_then_by_id() {
    bounded(async {
        let mut w = world("ptp_order").await;
        let second = Capture::start().await;
        let cred = credential(&w.rig, None).await;
        let weighted = w
            .rig
            .group(
                "ptp-weighted",
                ModelGroupKind::Exact,
                GroupPolicy::default(),
            )
            .await;
        let light = w
            .rig
            .deployment(weighted, "openai", at(&w.capture, ""), "gpt")
            .await;
        let heavy = w
            .rig
            .deployment(weighted, "openai", at(&second, ""), "gpt")
            .await;
        equip(&w.rig, light, Some(cred), 5).await;
        equip(&w.rig, heavy, Some(cred), 9).await;
        let tied = w
            .rig
            .group("ptp-tied", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let on_first = w
            .rig
            .deployment(tied, "openai", at(&w.capture, ""), "gpt")
            .await;
        let on_second = w
            .rig
            .deployment(tied, "openai", at(&second, ""), "gpt")
            .await;
        equip(&w.rig, on_first, Some(cred), 3).await;
        equip(&w.rig, on_second, Some(cred), 3).await;
        republish(&mut w).await;

        let send = |model: &'static str| {
            let service = std::sync::Arc::clone(&w.service);
            let principal = std::sync::Arc::clone(&w.principal);
            async move {
                let response = service
                    .call_provider(
                        &principal,
                        Handler::Openai,
                        request(Post, "/openai/v1/chat/completions", &body_of(model)),
                    )
                    .await
                    .unwrap();
                assert_eq!(read_all(response).await.0, 200);
            }
        };
        send("ptp-weighted").await;
        assert_eq!((w.capture.seen().len(), second.seen().len()), (0, 1));
        send("ptp-tied").await;
        let expected = if on_first < on_second { (1, 1) } else { (0, 2) };
        assert_eq!((w.capture.seen().len(), second.seen().len()), expected);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_caller_cannot_leave_the_deployments_origin_or_the_provider_prefix() {
    bounded(async {
        let mut w = world("ptp_escape").await;
        let group = w
            .rig
            .group("ptp-model", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let cred = credential(&w.rig, None).await;
        let dep = w
            .rig
            .deployment(group, "openai", at(&w.capture, "/v1"), "gpt")
            .await;
        equip(&w.rig, dep, Some(cred), 1).await;
        republish(&mut w).await;

        for path in [
            "/openai/v1/../../etc/passwd",
            "/openai/v1/%2e%2e/admin",
            "/openai//evil.example/x",
            "/openai/v1/a\\b",
        ] {
            let error = w
                .service
                .call_provider(
                    &w.principal,
                    Handler::Openai,
                    request(Post, path, &body_of("ptp-model")),
                )
                .await
                .unwrap_err();
            assert!(matches!(error, AppError::NotFound), "{path}: {error:?}");
        }
        for (handler, method, path) in [
            (Handler::Openai, Post, "/anthropic/v1/messages"),
            (Handler::Openai, Post, "/openai"),
            (Handler::Openai, Post, "/mystery/v1/x"),
            (Handler::Tinyfish, Put, "/tinyfish/v1/run"),
            (Handler::Tinyfish, Delete, "/tinyfish/v1/run"),
        ] {
            let error = w
                .service
                .call_provider(
                    &w.principal,
                    handler,
                    request(method, path, &body_of("ptp-model")),
                )
                .await
                .unwrap_err();
            assert!(matches!(error, AppError::NotFound), "{path}: {error:?}");
        }
        assert!(w.capture.seen().is_empty());
        assert!(owners(&w).is_empty());
        w.close().await;
    })
    .await;
}

#[test]
fn only_a_path_no_other_route_claims_is_a_provider_route() {
    let mut builtin = routes().unwrap();
    builtin.push(
        PassthroughRoute::builtin("/openai/v1/chat/completions", &HttpMethod::DEFAULT, false)
            .unwrap(),
    );
    let table = RouteTable::new(builtin, false);
    assert_eq!(
        table.provider(Post, "/openai/v1/files/abc"),
        Some(Handler::Openai)
    );
    assert_eq!(table.provider(Post, "/openai/v1/chat/completions"), None);
    assert_eq!(table.provider(Post, "/mystery/v1/x"), None);
    assert_eq!(table.provider(Put, "/tinyfish/v1/run"), None);
    assert_eq!(
        table.provider(Post, "/tinyfish/v1/run"),
        Some(Handler::Tinyfish)
    );
    assert_eq!(
        table.provider(Post, "/vertex-ai/v1/projects/p"),
        Some(Handler::Vertex)
    );
    assert!(matches!(
        table.lookup(
            Post,
            "/openai/v1/files/abc",
            litellm_app::passthrough::Audience::Global
        ),
        Hit::Pass
    ));
}

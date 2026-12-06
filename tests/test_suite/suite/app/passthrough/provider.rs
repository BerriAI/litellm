//! The built-in provider passthrough over the real ledger, PostgreSQL and Redis (UD-28; design
//! §8.18.9): the model group comes from the request, the deployment from the group, and the base
//! URL and credential from the deployment alone.
//!
//! D2 exception as in the parent module: the upstream is a local server that records what it
//! received and the credential comes from the typed stub that records whom it was asked for.

use std::sync::Arc;

use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_app::passthrough::{Hit, RouteTable};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cost::bound::PRICE_REQUIRED;
use litellm_domain::ids::{CredentialId, DeploymentId, OrgId};
use litellm_domain::passthrough::provider::routes;
use litellm_domain::passthrough::route::HttpMethod::{self, Delete, Get, Post, Put};
use litellm_domain::passthrough::route::PassthroughRoute;
use litellm_domain::passthrough::usage::Handler;
use litellm_domain::router::policy::DeploymentParams;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::passthrough::CredentialRefusal;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::json;
use ulid::Ulid;
use url::Url;

use super::{
    CLIENT_KEY, Capture, CloudCred, SECRET, SIGNATURE, Seen, Signer, World, principal_of, read_all,
    request, world,
};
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
            .deployment(
                group,
                "anthropic",
                at(&w.capture, ""),
                "claude-haiku-4-5-20251001",
            )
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
async fn a_model_the_caller_cannot_use_does_not_exist_for_it() {
    bounded(async {
        let mut w = world("ptp_hidden").await;
        let other = w.rig.other_org().await;
        let theirs = w.rig.private_group(other, "ptp-theirs").await;
        w.rig
            .deployment(theirs, "openai", at(&w.capture, ""), "gpt-4o")
            .await;
        let ungranted = w.rig.ungranted_group("ptp-ungranted").await;
        w.rig
            .deployment(ungranted, "openai", at(&w.capture, ""), "gpt-4o")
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
            .deployment(group, "openai", at(&w.capture, ""), "gpt-4o")
            .await;
        equip(&w.rig, global, None, 1).await;
        let own = w.rig.private_group(w.rig.org(), "ptp-own").await;
        w.rig
            .deployment(own, "openai", public_base(), "gpt-4o")
            .await;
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
async fn an_organization_deployment_injects_only_its_own_organizations_credential() {
    bounded(async {
        let mut w = world("ptp_private").await;
        let org = w.rig.org();
        let own_cred = credential(&w.rig, Some(org)).await;
        let own = w.rig.private_group(org, "ptp-own").await;
        let dep = w
            .rig
            .deployment(own, "openai", public_base(), "gpt-4o")
            .await;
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
            .deployment(weighted, "openai", at(&w.capture, ""), "gpt-4o")
            .await;
        let heavy = w
            .rig
            .deployment(weighted, "openai", at(&second, ""), "gpt-4o")
            .await;
        equip(&w.rig, light, Some(cred), 5).await;
        equip(&w.rig, heavy, Some(cred), 9).await;
        let tied = w
            .rig
            .group("ptp-tied", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let on_first = w
            .rig
            .deployment(tied, "openai", at(&w.capture, ""), "gpt-4o")
            .await;
        let on_second = w
            .rig
            .deployment(tied, "openai", at(&second, ""), "gpt-4o")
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
            .deployment(group, "openai", at(&w.capture, "/v1"), "gpt-4o")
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

fn params(provider: &[(&str, &str)]) -> DeploymentParams {
    DeploymentParams {
        provider: provider
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        ..DeploymentParams::default()
    }
}

/// A gateway-wide group `name` served by one deployment of `provider` with its own credential.
async fn cloud_group(
    w: &World,
    name: &str,
    provider: &str,
    base: Url,
    upstream: &str,
    params: &DeploymentParams,
) -> DeploymentId {
    let group = w
        .rig
        .group(name, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let cred = credential(&w.rig, None).await;
    let dep = w
        .rig
        .deployment_with(group, provider, base, upstream, params)
        .await;
    equip(&w.rig, dep, Some(cred), 1).await;
    dep
}

fn cloud_asked(w: &World) -> Vec<(DeploymentId, Option<OrgId>, String)> {
    w.creds.deployments.lock().unwrap().clone()
}

fn price_refused(error: &AppError) -> bool {
    matches!(
        error,
        AppError::Admission(AdmissionFailure::Unboundable(unboundable))
            if unboundable.reason == PRICE_REQUIRED && unboundable.refused_under_every_scope()
    )
}

fn sent_json(seen: &Seen) -> serde_json::Value {
    serde_json::from_slice(&seen.body).unwrap()
}

#[tokio::test]
async fn azure_route_sends_the_deployment_name_its_api_version_and_its_ad_token_never_the_clients_key()
 {
    bounded(async {
        let mut w = world("ptp_azure").await;
        let dep = cloud_group(
            &w,
            "ptp-azure",
            "azure",
            at(&w.capture, ""),
            "gpt-4o",
            &params(&[("api_version", "2024-10-21")]),
        )
        .await;
        republish(&mut w).await;
        *w.creds.cloud.lock().unwrap() = CloudCred::AzureAd;

        let mut req = request(
            Post,
            "/azure/openai/deployments/ptp-azure/chat/completions",
            br#"{"messages":[{"role":"user","content":"hi"}]}"#,
        );
        req.headers
            .push(("api-key".to_owned(), CLIENT_KEY.to_owned()));
        let response = w
            .service
            .call_provider(&w.principal, Handler::Azure, req)
            .await
            .unwrap();
        assert_eq!(read_all(response).await.0, 200);

        let seen = w.capture.seen();
        assert_eq!(seen.len(), 1);
        assert_eq!(
            seen[0].target,
            "/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21"
        );
        assert_eq!(
            seen[0].header("authorization"),
            vec![format!("Bearer {SECRET}")]
        );
        assert!(seen[0].header("api-key").is_empty());
        assert!(seen[0].header("x-api-key").is_empty());
        assert!(
            !seen[0].headers.iter().any(|(_, v)| v.contains(CLIENT_KEY)),
            "the client's own key stays at the gateway"
        );
        assert_eq!(
            cloud_asked(&w),
            vec![(
                dep,
                None,
                format!("http://127.0.0.1:{}", w.capture.addr.port())
            )]
        );
        assert!(
            owners(&w).is_empty(),
            "only the deployment's credential is asked for"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn azure_client_api_version_is_kept_only_when_the_deployment_lists_it() {
    bounded(async {
        let mut w = world("ptp_azure_version").await;
        let listed = DeploymentParams {
            client_api_versions: ["2024-06-01".to_owned()].into(),
            ..params(&[("api_version", "2024-10-21")])
        };
        cloud_group(
            &w,
            "ptp-azure-v",
            "azure",
            at(&w.capture, ""),
            "gpt-4o",
            &listed,
        )
        .await;
        republish(&mut w).await;
        let path = "/azure/openai/deployments/ptp-azure-v/chat/completions";
        let body = br#"{"messages":[]}"#;

        for query in [
            "api-version=2099-01-01",
            "api-version=2024-06-01&api-version=2024-06-01",
            "api-version=2024-06-01&api%2Dversion=2099-01-01",
        ] {
            let mut req = request(Post, path, body);
            req.query = Some(query.to_owned());
            let error = w
                .service
                .call_provider(&w.principal, Handler::Azure, req)
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::InvalidRequest { .. }),
                "{query}: {error:?}"
            );
        }
        assert!(w.capture.seen().is_empty());

        let mut req = request(Post, path, body);
        req.query = Some("api-version=2024-06-01".to_owned());
        let response = w
            .service
            .call_provider(&w.principal, Handler::Azure, req)
            .await
            .unwrap();
        assert_eq!(read_all(response).await.0, 200);
        assert_eq!(
            w.capture.seen()[0].target,
            "/openai/deployments/gpt-4o/chat/completions?api-version=2024-06-01"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn bedrock_route_signs_the_rewritten_model_path_for_the_deployment_region_with_its_identity()
{
    bounded(async {
        let mut w = world("ptp_bedrock").await;
        let model = "anthropic.claude-3-5-sonnet-20240620-v1:0";
        cloud_group(
            &w,
            "ptp-bedrock",
            "bedrock",
            at(&w.capture, ""),
            model,
            &params(&[("region", "us-west-2")]),
        )
        .await;
        republish(&mut w).await;
        let signer = Arc::new(Signer::default());
        *w.creds.cloud.lock().unwrap() = CloudCred::SigV4(Arc::clone(&signer));

        let mut req = request(
            Post,
            "/bedrock/model/ptp-bedrock/converse",
            br#"{"messages":[{"role":"user","content":[{"text":"hi"}]}],"inferenceConfig":{"maxTokens":16}}"#,
        );
        for (name, value) in [
            ("x-amz-security-token", "client-session"),
            ("x-amz-date", "19990101T000000Z"),
            ("x-amz-content-sha256", "UNSIGNED-PAYLOAD"),
        ] {
            req.headers.push((name.to_owned(), value.to_owned()));
        }
        let response = w
            .service
            .call_provider(&w.principal, Handler::Bedrock, req)
            .await
            .unwrap();
        assert_eq!(read_all(response).await.0, 200);

        let upstream = "/model/anthropic.claude-3-5-sonnet-20240620-v1%3A0/converse";
        let seen = w.capture.seen();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].target, upstream);
        assert_eq!(seen[0].header("authorization"), vec![SIGNATURE]);
        assert_eq!(seen[0].header("x-amz-date"), vec!["20261205T000000Z"]);
        assert!(seen[0].header("x-amz-security-token").is_empty());
        assert!(seen[0].header("x-amz-content-sha256").is_empty());
        assert!(seen[0].header("x-api-key").is_empty());

        let signed = signer.signed.lock().unwrap().clone();
        assert_eq!(signed.len(), 1);
        assert_eq!(
            (signed[0].service.as_str(), signed[0].region.as_str()),
            ("bedrock", "us-west-2")
        );
        assert_eq!(signed[0].uri, format!("{}{upstream}", w.capture.url()));
        assert!(
            !signed[0]
                .headers
                .iter()
                .any(|name| name.starts_with("x-amz-") || name == "authorization"),
            "no client header is signed: {:?}",
            signed[0].headers
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_organization_bedrock_deployment_off_its_official_runtime_host_is_unavailable_and_signs_nothing()
 {
    bounded(async {
        let mut w = world("ptp_bedrock_org").await;
        let org = w.rig.org();
        let model = "anthropic.claude-3-5-sonnet-20240620-v1:0";
        for (group, base, region) in [
            ("ptp-bedrock-custom", public_base(), "us-east-1"),
            (
                "ptp-bedrock-region",
                Url::parse("https://bedrock-runtime.us-east-1.amazonaws.com").unwrap(),
                "eu-west-1",
            ),
            (
                "ptp-bedrock-port",
                Url::parse("https://bedrock-runtime.us-east-1.amazonaws.com:8443").unwrap(),
                "us-east-1",
            ),
            (
                "ptp-bedrock-http",
                Url::parse("http://bedrock-runtime.us-east-1.amazonaws.com").unwrap(),
                "us-east-1",
            ),
        ] {
            let own = w.rig.private_group(org, group).await;
            let cred = credential(&w.rig, Some(org)).await;
            let dep = w
                .rig
                .deployment_with(own, "bedrock", base, model, &params(&[("region", region)]))
                .await;
            equip(&w.rig, dep, Some(cred), 1).await;
        }
        w.rig.bump_org(org).await;
        republish(&mut w).await;
        let signer = Arc::new(Signer::default());
        *w.creds.cloud.lock().unwrap() = CloudCred::SigV4(Arc::clone(&signer));

        for group in [
            "ptp-bedrock-custom",
            "ptp-bedrock-region",
            "ptp-bedrock-port",
            "ptp-bedrock-http",
        ] {
            let error = w
                .service
                .call_provider(
                    &w.principal,
                    Handler::Bedrock,
                    request(Post, &format!("/bedrock/model/{group}/converse"), b"{}"),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::ModelUnavailable { .. }),
                "{group}: {error:?}"
            );
        }
        assert!(signer.signed.lock().unwrap().is_empty());
        assert!(cloud_asked(&w).is_empty(), "no credential was asked for");
        assert!(w.capture.seen().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_cloud_route_the_gateway_cannot_price_or_meter_is_refused_before_anything_is_sent() {
    bounded(async {
        let mut w = world("ptp_cloud_unpriced").await;
        cloud_group(
            &w,
            "ptp-vllm-unpriced",
            "hosted_vllm",
            at(&w.capture, "/v1"),
            "ptp-model-without-a-price",
            &DeploymentParams::default(),
        )
        .await;
        cloud_group(
            &w,
            "ptp-mistral",
            "mistral",
            at(&w.capture, "/v1"),
            "mistral-large-latest",
            &DeploymentParams::default(),
        )
        .await;
        cloud_group(
            &w,
            "ptp-nim",
            "nvidia_nim",
            at(&w.capture, "/v1"),
            "gpt-4o",
            &DeploymentParams::default(),
        )
        .await;
        republish(&mut w).await;

        for (handler, method, path, model) in [
            (
                Handler::Vllm,
                Post,
                "/vllm/v1/chat/completions",
                "ptp-vllm-unpriced",
            ),
            (Handler::Mistral, Post, "/mistral/v1/ocr", "ptp-mistral"),
            (
                Handler::Mistral,
                Delete,
                "/mistral/v1/files/f1",
                "ptp-mistral",
            ),
            (
                Handler::Mistral,
                Put,
                "/mistral/v1/chat/completions",
                "ptp-mistral",
            ),
            (
                Handler::NvidiaNim,
                Post,
                "/nvidia_nim/ptp-nim/v1/infer",
                "ptp-nim",
            ),
        ] {
            let error = w
                .service
                .call_provider(
                    &w.principal,
                    handler,
                    request(method, path, &body_of(model)),
                )
                .await
                .unwrap_err();
            assert!(price_refused(&error), "{path}: {error:?}");
        }
        assert!(w.capture.seen().is_empty());
        assert!(cloud_asked(&w).is_empty(), "no credential was asked for");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn openai_shaped_cloud_routes_send_the_deployments_upstream_model_and_its_own_key() {
    bounded(async {
        let mut w = world("ptp_cloud_openai").await;
        for (group, provider, base, upstream) in [
            ("ptp-mistral", "mistral", "/v1", "mistral-large-latest"),
            ("ptp-openrouter", "openrouter", "/api/v1", "gpt-4o"),
            ("ptp-vllm", "hosted_vllm", "/v1", "gpt-4o"),
            ("ptp-nim", "nvidia_nim", "/v1", "gpt-4o"),
        ] {
            cloud_group(
                &w,
                group,
                provider,
                at(&w.capture, base),
                upstream,
                &DeploymentParams::default(),
            )
            .await;
        }
        republish(&mut w).await;

        let cases = [
            (
                Handler::Mistral,
                "/mistral/v1/chat/completions",
                "ptp-mistral",
                "/v1/chat/completions",
                "mistral-large-latest",
            ),
            (
                Handler::Openrouter,
                "/openrouter/v1/chat/completions",
                "ptp-openrouter",
                "/api/v1/chat/completions",
                "gpt-4o",
            ),
            (
                Handler::Vllm,
                "/vllm/v1/chat/completions",
                "ptp-vllm",
                "/v1/chat/completions",
                "gpt-4o",
            ),
            (
                Handler::NvidiaNim,
                "/nvidia_nim/ptp-nim/v1/chat/completions",
                "client-named",
                "/v1/chat/completions",
                "client-named",
            ),
        ];
        for (i, (handler, path, named, upstream, sent_model)) in cases.into_iter().enumerate() {
            let response = w
                .service
                .call_provider(&w.principal, handler, request(Post, path, &body_of(named)))
                .await
                .unwrap();
            assert_eq!(read_all(response).await.0, 200, "{path}");
            let seen = w.capture.seen();
            let last = &seen[i];
            assert_eq!(last.target, upstream, "{path}");
            assert_eq!(sent_json(last)["model"], json!(sent_model), "{path}");
            assert_eq!(last.header("api-key"), vec![SECRET], "{path}");
            assert!(last.header("authorization").is_empty(), "{path}");
            assert!(
                !last.headers.iter().any(|(_, v)| v.contains(CLIENT_KEY)),
                "{path}"
            );
        }
        assert_eq!(cloud_asked(&w).len(), 4);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn watsonx_route_forces_the_deployments_project_and_model_over_the_clients() {
    bounded(async {
        let mut w = world("ptp_watsonx").await;
        let model = "ibm/granite-3-8b-instruct";
        cloud_group(
            &w,
            "ptp-watsonx",
            "watsonx",
            at(&w.capture, ""),
            model,
            &params(&[("project_id", "proj-deployment")]),
        )
        .await;
        cloud_group(
            &w,
            "ptp-watsonx-unscoped",
            "watsonx",
            at(&w.capture, ""),
            model,
            &DeploymentParams::default(),
        )
        .await;
        republish(&mut w).await;
        let body = |group: &str| {
            json!({
                "model_id": group,
                "project_id": "someone-elses",
                "space_id": "someone-elses-space",
                "messages": [{"role": "user", "content": "hi"}],
            })
            .to_string()
            .into_bytes()
        };

        let response = w
            .service
            .call_provider(
                &w.principal,
                Handler::Watsonx,
                request(Post, "/watsonx/ml/v1/text/chat", &body("ptp-watsonx")),
            )
            .await
            .unwrap();
        assert_eq!(read_all(response).await.0, 200);
        let mut req = request(Post, "/watsonx/ml/v1/text/chat", &body("ptp-watsonx"));
        req.query = Some("version=2023-05-29".to_owned());
        let response = w
            .service
            .call_provider(&w.principal, Handler::Watsonx, req)
            .await
            .unwrap();
        assert_eq!(read_all(response).await.0, 200);

        let seen = w.capture.seen();
        assert_eq!(seen[0].target, "/ml/v1/text/chat?version=2024-03-13");
        assert_eq!(seen[1].target, "/ml/v1/text/chat?version=2023-05-29");
        let sent = sent_json(&seen[0]);
        assert_eq!(sent["model_id"], json!(model));
        assert_eq!(sent["project_id"], json!("proj-deployment"));
        assert!(sent.get("space_id").is_none());
        assert_eq!(seen[0].header("api-key"), vec![SECRET]);

        let error = w
            .service
            .call_provider(
                &w.principal,
                Handler::Watsonx,
                request(
                    Post,
                    "/watsonx/ml/v1/text/chat",
                    &body("ptp-watsonx-unscoped"),
                ),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(error, AppError::ModelUnavailable { .. }),
            "{error:?}"
        );
        assert_eq!(w.capture.seen().len(), 2);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_refused_deployment_credential_fails_closed_and_reaches_nothing() {
    bounded(async {
        let mut w = world("ptp_cloud_refused").await;
        cloud_group(
            &w,
            "ptp-mistral",
            "mistral",
            at(&w.capture, "/v1"),
            "mistral-large-latest",
            &DeploymentParams::default(),
        )
        .await;
        republish(&mut w).await;
        for refusal in [
            CredentialRefusal::OriginNotAllowed,
            CredentialRefusal::NotOwned,
            CredentialRefusal::Unusable,
        ] {
            *w.creds.cloud.lock().unwrap() = CloudCred::Refused(refusal);
            let error = w
                .service
                .call_provider(
                    &w.principal,
                    Handler::Mistral,
                    request(
                        Post,
                        "/mistral/v1/chat/completions",
                        &body_of("ptp-mistral"),
                    ),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::Internal(_)),
                "{refusal}: {error:?}"
            );
        }
        assert!(w.capture.seen().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_cloud_route_to_a_group_the_caller_cannot_use_does_not_exist_and_asks_no_credential() {
    bounded(async {
        let mut w = world("ptp_cloud_hidden").await;
        let other = w.rig.other_org().await;
        let theirs = w.rig.private_group(other, "ptp-their-azure").await;
        let their_cred = credential(&w.rig, Some(other)).await;
        let dep = w
            .rig
            .deployment(theirs, "azure", at(&w.capture, ""), "gpt-4o")
            .await;
        equip(&w.rig, dep, Some(their_cred), 1).await;
        let ungranted = w.rig.ungranted_group("ptp-ungranted-mistral").await;
        let cred = credential(&w.rig, None).await;
        let dep = w
            .rig
            .deployment(
                ungranted,
                "mistral",
                at(&w.capture, "/v1"),
                "mistral-large-latest",
            )
            .await;
        equip(&w.rig, dep, Some(cred), 1).await;
        w.rig.bump_org(other).await;
        w.rig.bump_org(w.rig.org()).await;
        republish(&mut w).await;

        for (handler, path, model) in [
            (
                Handler::Azure,
                "/azure/openai/deployments/ptp-their-azure/chat/completions",
                "ptp-their-azure",
            ),
            (
                Handler::Mistral,
                "/mistral/v1/chat/completions",
                "ptp-ungranted-mistral",
            ),
            (
                Handler::Bedrock,
                "/bedrock/model/no-such-model/converse",
                "no-such-model",
            ),
        ] {
            let error = w
                .service
                .call_provider(&w.principal, handler, request(Post, path, &body_of(model)))
                .await
                .unwrap_err();
            assert!(
                matches!(error, AppError::ModelNotFound),
                "{path}: {error:?}"
            );
        }
        assert!(w.capture.seen().is_empty());
        assert!(cloud_asked(&w).is_empty());
        w.close().await;
    })
    .await;
}

/// Ruling 114: every built-in provider route, not only the cloud ones, refuses before anything is
/// sent with `price_required` when its deployment's upstream model is unpriced or a non-GET path
/// is one its parser does not meter; neither could settle at anything but 0.
#[tokio::test]
async fn a_builtin_route_with_an_unpriced_deployment_or_an_unmetered_path_is_refused_before_anything_is_sent()
 {
    bounded(async {
        let mut w = world("ptp_builtin_unpriced").await;
        let unpriced = w
            .rig
            .group(
                "ptp-unpriced",
                ModelGroupKind::Exact,
                GroupPolicy::default(),
            )
            .await;
        let cred = credential(&w.rig, None).await;
        let dep = w
            .rig
            .deployment(
                unpriced,
                "openai",
                at(&w.capture, "/v1"),
                "ptp-model-without-a-price",
            )
            .await;
        equip(&w.rig, dep, Some(cred), 1).await;
        let priced = w
            .rig
            .group("ptp-claude", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let dep = w
            .rig
            .deployment(
                priced,
                "anthropic",
                at(&w.capture, ""),
                "claude-haiku-4-5-20251001",
            )
            .await;
        equip(&w.rig, dep, Some(cred), 1).await;
        republish(&mut w).await;

        for (handler, path, model) in [
            (
                Handler::Openai,
                "/openai/v1/chat/completions",
                "ptp-unpriced",
            ),
            (Handler::Anthropic, "/anthropic/v1/files", "ptp-claude"),
        ] {
            let error = w
                .service
                .call_provider(&w.principal, handler, request(Post, path, &body_of(model)))
                .await
                .unwrap_err();
            assert!(price_refused(&error), "{path}: {error:?}");
        }
        assert!(w.capture.seen().is_empty(), "nothing reached the provider");
        assert!(owners(&w).is_empty(), "no credential was asked for");
        assert!(super::usage::settled(&w).is_empty(), "nothing was admitted");
        w.close().await;
    })
    .await;
}

/// Ruling 119: a Cursor write (launching a cloud agent, a follow-up, stop, delete) is billed by
/// Cursor per run and has no catalog price, so it is refused with `price_required` before its model
/// is read, a credential is asked for or anything is sent.
#[tokio::test]
async fn a_cursor_write_is_refused_price_required_and_nothing_is_sent() {
    bounded(async {
        let w = world("ptp_cursor_write").await;
        for (method, path, body) in [
            (Post, "/cursor/v0/agents", body_of("ptp-cursor")),
            (
                Post,
                "/cursor/v0/agents/bc_1/followup",
                body_of("ptp-cursor"),
            ),
            (Post, "/cursor/v0/agents/bc_1/stop", Vec::new()),
            (Delete, "/cursor/v0/agents/bc_1", Vec::new()),
        ] {
            let error = w
                .service
                .call_provider(&w.principal, Handler::Cursor, request(method, path, &body))
                .await
                .unwrap_err();
            assert!(price_refused(&error), "{path}: {error:?}");
        }
        assert!(w.capture.seen().is_empty(), "nothing reached Cursor");
        assert!(owners(&w).is_empty(), "no credential was asked for");
        assert!(super::usage::settled(&w).is_empty(), "nothing was admitted");
        w.close().await;
    })
    .await;
}

/// Ruling 114: a response of a built-in provider route that names a model the catalog does not
/// price is priced under the deployment's upstream model, never settled at 0.
#[tokio::test]
async fn a_builtin_route_response_naming_an_unknown_model_settles_at_the_deployment_models_price() {
    bounded(async {
        let mut w = world("ptp_builtin_fallback").await;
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

        let usage = json!({"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500});
        w.capture.reply_with(super::usage::json_reply(
            200,
            &json!({"model": "no-such-model", "choices": [], "usage": usage}),
        ));
        let response = w
            .service
            .call_provider(
                &w.principal,
                Handler::Openai,
                request(Post, "/openai/v1/chat/completions", &body_of("ptp-model")),
            )
            .await
            .unwrap();
        assert_eq!(read_all(response).await.0, 200);
        let items = super::usage::settled(&w);
        assert_eq!(items.len(), 1);
        super::usage::priced_like_the_catalog(&w, &items[0], "openai", "gpt-4o");
        w.close().await;
    })
    .await;
}

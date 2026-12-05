//! The anthropic adapter's model listing (design §8.4.2.4): `GET /v1/models` with the
//! deployment's own version, betas and credential, pages followed by `after_id`, at most 20 pages
//! as the reference lists them (`a713ed6bab:litellm/llms/anthropic/common_utils.py`
//! `_fetch_anthropic_model_ids`). The upstream is the parent module's `Upstream` (narrow D2
//! exception). The page bodies follow the List Models API reference
//! (https://docs.anthropic.com/en/api/models-list, read 2026-12-05): doc example, not recorded.

use litellm_domain::ids::OrgId;
use litellm_ports::provider::{ListedModel, ModelListingProvider};

use super::*;

/// The reference's `_MODEL_LIST_PAGE_CAP`.
const PAGE_CAP: usize = 20;

fn page(ids: &[(&str, Option<&str>)], has_more: bool) -> Reply {
    let data: Vec<Value> = ids
        .iter()
        .map(|(id, created_at)| {
            json!({
                "type": "model",
                "id": id,
                "display_name": id,
                "created_at": created_at,
            })
        })
        .collect();
    let body = json!({
        "data": data,
        "has_more": has_more,
        "first_id": ids.first().map(|(id, _)| *id),
        "last_id": ids.last().map(|(id, _)| *id),
    });
    Reply::Json(200, body.to_string(), Vec::new())
}

async fn list(target: &Target) -> Result<Vec<ListedModel>, UpstreamError> {
    let view = target.view();
    target.adapter.list_models(&view, &target.credentials).await
}

#[tokio::test]
async fn listing_follows_after_id_until_has_more_is_false_with_the_deployment_headers() {
    let up = upstream(vec![
        page(
            &[
                ("claude-sonnet-4-5", Some("2025-09-29T00:00:00Z")),
                ("claude-opus-4-1", None),
            ],
            true,
        ),
        page(&[("claude-3-5-haiku-20241022", None)], false),
    ])
    .await;
    let target = Target::with(
        &up,
        params(
            &[
                (PARAM_ANTHROPIC_VERSION, "2023-06-01"),
                (
                    PARAM_ANTHROPIC_BETA,
                    "web-search-2025-03-05,not-allowed-beta",
                ),
            ],
            UnsupportedPolicy::Reject,
        ),
    );

    let models = list(&target).await.unwrap();

    assert_eq!(
        models,
        vec![
            ListedModel {
                id: "claude-sonnet-4-5".to_owned(),
                created: Some(1_759_104_000),
                owned_by: None,
            },
            ListedModel {
                id: "claude-opus-4-1".to_owned(),
                created: None,
                owned_by: None,
            },
            ListedModel {
                id: "claude-3-5-haiku-20241022".to_owned(),
                created: None,
                owned_by: None,
            },
        ]
    );
    let seen = up.seen();
    assert_eq!(seen.len(), 2);
    for request in &seen {
        assert_eq!(request.method, "GET");
        assert_eq!(request.path, "/v1/models");
        assert_eq!(request.headers["x-api-key"], "sk-ant-api-test");
        assert_eq!(request.headers["anthropic-version"], "2023-06-01");
        assert_eq!(request.headers["anthropic-beta"], "web-search-2025-03-05");
        assert_eq!(request.headers["accept"], "application/json");
    }
    assert_eq!(seen[0].query, None);
    assert_eq!(seen[1].query.as_deref(), Some("after_id=claude-opus-4-1"));
}

#[tokio::test]
async fn a_base_url_ending_in_v1_lists_v1_models_once() {
    let up = upstream(vec![page(&[("claude-sonnet-4-5", None)], false)]).await;
    let mut target = Target::new(&up);
    target.base = up.base.join("/v1").unwrap();

    list(&target).await.unwrap();

    assert_eq!(up.only().path, "/v1/models");
}

#[tokio::test]
async fn has_more_without_a_last_id_ends_the_list() {
    let body = json!({"data": [{"type": "model", "id": "claude-sonnet-4-5"}], "has_more": true});
    let up = upstream(vec![Reply::Json(200, body.to_string(), Vec::new())]).await;
    let target = Target::new(&up);

    let models = list(&target).await.unwrap();

    assert_eq!(models.len(), 1);
    assert_eq!(up.seen().len(), 1);
}

#[tokio::test]
async fn a_list_that_does_not_end_within_the_page_cap_is_a_sent_server_error() {
    let up = upstream(vec![page(&[("claude-sonnet-4-5", None)], true)]).await;
    let target = Target::new(&up);

    let error = list(&target).await.unwrap_err();

    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    assert_eq!(up.seen().len(), PAGE_CAP);
}

#[tokio::test]
async fn an_upstream_refusal_is_a_sent_auth_failure_with_its_error_type() {
    let up = upstream(vec![Reply::Json(
        401,
        error_body("authentication_error", "invalid x-api-key"),
        Vec::new(),
    )])
    .await;
    let target = Target::new(&up);

    let error = list(&target).await.unwrap_err();

    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, true));
    assert_eq!(error.provider_code.as_deref(), Some("authentication_error"));
}

#[tokio::test]
async fn an_answer_that_is_not_a_model_page_is_a_sent_server_error() {
    let up = upstream(vec![Reply::Json(
        200,
        json!({"data": "not a list"}).to_string(),
        Vec::new(),
    )])
    .await;
    let target = Target::new(&up);

    let error = list(&target).await.unwrap_err();

    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn an_invalid_deployment_version_is_refused_before_anything_is_sent() {
    let up = upstream(vec![page(&[("claude-sonnet-4-5", None)], false)]).await;
    let target = Target::with(
        &up,
        params(
            &[(PARAM_ANTHROPIC_VERSION, "latest")],
            UnsupportedPolicy::Reject,
        ),
    );

    let error = list(&target).await.unwrap_err();

    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
    assert!(up.seen().is_empty());
}

#[tokio::test]
async fn an_organization_deployment_never_lists_a_private_address() {
    let up = upstream(vec![page(&[("claude-sonnet-4-5", None)], false)]).await;
    let mut target = Target::new(&up);
    target.row.owner_org = Some(OrgId::new(Ulid::new()));

    assert!(list(&target).await.is_err());
    assert!(up.seen().is_empty());
}

#[tokio::test]
async fn a_deployment_without_a_header_credential_is_refused_before_anything_is_sent() {
    let up = upstream(vec![page(&[("claude-sonnet-4-5", None)], false)]).await;
    let mut target = Target::new(&up);
    target.credentials = ResolvedCredentials::None;

    let error = list(&target).await.unwrap_err();

    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    assert!(up.seen().is_empty());
}

#[test]
fn the_adapter_registers_its_model_listing() {
    let ports = adapter().ports();

    let lister = ports.models.expect("anthropic lists its models");
    assert_eq!(lister.id(), ProviderId(PROVIDER_ID.to_owned()));
}

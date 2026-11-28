//! Task 15c: the decisions-only providers declared as built-in compat specs (plan P9 Task 15c,
//! design §8.23.3): the path and credential each one sends, the model a deployment may name, the
//! server root a base URL is read as, and what each one takes of a request. The upstream is a
//! recording server whose answers the tests write; the answer shape follows the reference source
//! `litellm/llms/base_llm/decisions/transformation.py` (SystemOne form), not provider bytes.
//! Real bytes are `live::decisions_b`, skipped without credentials.

use std::sync::{Arc, OnceLock};

use litellm_domain::decisions::extraction::{
    self, DropPolicy, ExtractionRequest as ExtractionInput,
};
use litellm_domain::decisions::ir::{IrAnswer, IrRequest};
use litellm_domain::decisions::{openai, systemone};
use litellm_domain::passthrough::usage::Handler;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_ports::decisions::{
    DecisionsCall, DecisionsProvider, ExtractionCall, ExtractionProvider,
};
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::p5_services::deps;
use super::wire::{SECRET, Target, call};

const TOKENIZERS: [&str; 2] = litellm_infra_providers_openai::adapter::TOKENIZERS;

fn specs() -> &'static SpecSet {
    static SET: OnceLock<SpecSet> = OnceLock::new();
    SET.get_or_init(|| {
        SpecSet::builtin(&TOKENIZERS, &litellm_infra_providers_openai::QUIRKS).unwrap()
    })
}

fn provider(id: &str) -> CompatAdapter {
    CompatAdapter::new(deps(), Arc::clone(specs().get(id).unwrap())).unwrap()
}

fn request() -> IrRequest {
    systemone::to_ir(
        &systemone::parse(&json!({
            "state": "the ticket",
            "questions": { "urgent": { "type": "noul", "instructions": "Is it urgent?" } },
        }))
        .unwrap(),
    )
}

fn answered() -> Reply {
    Reply::json(
        200,
        &json!({
            "model": "m",
            "answers": { "urgent": { "type": "noul", "noul": 0.25 } },
            "usage": { "input_tokens": 10, "output_tokens": 4 },
        }),
    )
}

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
}

impl Rig {
    async fn new(id: &str, model: &str, base_suffix: &str) -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}{base_suffix}", server.base_url());
        Rig {
            target: Target::new(id, &base, model),
            server,
            adapter: provider(id),
        }
    }

    async fn decide(&self, credentials: &ResolvedCredentials) -> Result<(), UpstreamError> {
        let view = self.target.view();
        let span = tracing::Span::none();
        let (response, _) = self
            .adapter
            .decide(call(
                DecisionsCall { request: request() },
                &view,
                credentials,
                &span,
            ))
            .await?;
        assert!(matches!(response.answers[0], IrAnswer::Predicate { .. }));
        Ok(())
    }

    fn credentials(&self) -> ResolvedCredentials {
        self.adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap()
    }
}

#[tokio::test]
async fn eu_jev_and_nace_send_the_systemone_wire_with_a_bearer_credential() {
    for id in ["eu_jev", "nace"] {
        let rig = Rig::new(id, "any-model", "").await;
        rig.server.queue(answered());
        rig.decide(&rig.credentials()).await.unwrap();
        let sent = &rig.server.requests()[0];
        assert_eq!(
            (sent.method.as_str(), sent.path.as_str()),
            ("POST", "/v1/systemone"),
            "{id}"
        );
        assert_eq!(
            sent.header("authorization"),
            Some(&*format!("Bearer {SECRET}")),
            "{id}"
        );
        assert_eq!(sent.json()["model"], "any-model");
        assert_eq!(sent.json()["state"], "the ticket");
    }
}

#[tokio::test]
async fn a_base_url_ending_in_v1_is_read_as_the_server_root() {
    for suffix in ["", "/", "/v1", "/v1/"] {
        let rig = Rig::new("eu_jev", "m", suffix).await;
        rig.server.queue(answered());
        rig.decide(&rig.credentials()).await.unwrap();
        assert_eq!(rig.server.requests()[0].path, "/v1/systemone", "{suffix:?}");
    }
    let nested = Rig::new("eu_jev", "m", "/inference/v1").await;
    nested.server.queue(answered());
    nested.decide(&nested.credentials()).await.unwrap();
    assert_eq!(nested.server.requests()[0].path, "/inference/v1/systemone");
}

#[tokio::test]
async fn laya_and_bespoke_need_no_key_and_only_serve_their_own_models() {
    for (id, model, other) in [
        ("laya", "multilingual", "nimble"),
        ("bespoke", "nimble-latest", "english"),
    ] {
        let rig = Rig::new(id, model, "").await;
        rig.server.queue(answered());
        rig.decide(&ResolvedCredentials::None).await.unwrap();
        let sent = &rig.server.requests()[0];
        assert_eq!(sent.header("authorization"), None, "{id}");
        assert_eq!(sent.json()["model"], model);

        let foreign = Rig::new(id, other, "").await;
        let refused = foreign
            .decide(&ResolvedCredentials::None)
            .await
            .unwrap_err();
        assert_eq!(refused.class, UpstreamErrorClass::BadRequest, "{id}");
        assert!(!refused.sent);
        assert!(
            foreign.server.requests().is_empty(),
            "{id}: a model the provider does not serve is refused before anything is sent"
        );
    }
}

#[tokio::test]
async fn providers_without_a_model_list_serve_any_model() {
    for id in ["eu_jev", "nace"] {
        let rig = Rig::new(id, "whatever-the-deployment-names", "").await;
        rig.server.queue(answered());
        rig.decide(&rig.credentials()).await.unwrap();
    }
}

#[test]
fn the_decisions_only_specs_serve_decisions_and_nothing_else() {
    for id in ["eu_jev", "nace", "laya", "bespoke"] {
        let ports = provider(id).ports();
        assert!(ports.families.decisions.is_some(), "{id}");
        assert!(ports.chat.is_none() && ports.embeddings.is_none(), "{id}");
    }
}

fn wrapped(body: &Value) -> Reply {
    Reply::json(
        200,
        &json!({ "result": body, "success": true, "errors": [], "messages": [] }),
    )
}

fn answers_body() -> Value {
    json!({
        "model": "clef",
        "answers": { "urgent": { "type": "noul", "noul": 0.25 } },
        "usage": { "input_tokens": 10, "output_tokens": 4 },
    })
}

#[tokio::test]
async fn cloudflare_runs_the_model_below_the_account_and_unwraps_the_result_envelope() {
    for (model, path, sent_model) in [
        ("clef", "/ai/run/@cf/cloudflare/clef", "clef"),
        ("@cf/cloudflare/clef", "/ai/run/@cf/cloudflare/clef", "clef"),
        ("@cf/meta/other", "/ai/run/@cf/meta/other", "other"),
    ] {
        let rig = Rig::new("cloudflare", model, "").await;
        rig.server.queue(wrapped(&answers_body()));
        rig.decide(&rig.credentials()).await.unwrap();
        let sent = &rig.server.requests()[0];
        assert_eq!(sent.path, path, "{model}");
        assert_eq!(sent.json()["model"], sent_model, "{model}");
        assert_eq!(
            sent.header("authorization"),
            Some(&*format!("Bearer {SECRET}"))
        );
    }
    let bare = Rig::new("cloudflare", "clef", "").await;
    bare.server.queue(Reply::json(200, &answers_body()));
    bare.decide(&bare.credentials()).await.unwrap();

    let own = Rig::new("cloudflare", "clef", "").await;
    let mut with_answers = answers_body();
    with_answers["result"] = json!({ "junk": true });
    own.server.queue(Reply::json(200, &with_answers));
    own.decide(&own.credentials()).await.unwrap();
}

#[tokio::test]
async fn cloudflare_takes_up_to_four_images_and_nothing_else_of_the_media() {
    let rig = Rig::new("cloudflare", "clef", "").await;
    let caps = rig.adapter.caps(&rig.target.view());
    let images = caps.images.unwrap();
    assert_eq!(images.max_images, Some(4));
    assert_eq!(images.max_image_bytes, Some(4 * 1024 * 1024));
    assert_eq!(images.max_total_bytes, Some(8 * 1024 * 1024));
    assert!(images.media_types.unwrap().contains("image/webp"));
    assert!(!caps.audio && !caps.video && !caps.assets);
    let plain = Rig::new("eu_jev", "m", "").await;
    assert!(plain.adapter.caps(&plain.target.view()).images.is_none());
}

fn extraction_request(extra: Value) -> ExtractionInput {
    let mut body = json!({
        "state": "invoice total 12.50 USD",
        "fields": { "amount": { "type": "number", "unit": "USD", "decimals": 2 } },
    });
    body.as_object()
        .unwrap()
        .clone()
        .into_iter()
        .chain(extra.as_object().unwrap().clone())
        .for_each(|(key, value)| body[key] = value);
    extraction::parse(&body, &DropPolicy::default())
        .unwrap()
        .request
}

#[tokio::test]
async fn cloudflare_extraction_builds_the_declared_request_and_maps_the_fields_by_kind() {
    let rig = Rig::new("cloudflare", "clairic", "").await;
    rig.server.queue(wrapped(&json!({
        "model": "clairic",
        "answers": { "amount": { "type": "number", "value": 12.5 } },
        "truncated": false,
        "usage": { "input_tokens": 30, "output_tokens": 6, "image_tokens": 12 },
    })));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let (response, usage) = rig
        .adapter
        .extract(call(
            ExtractionCall {
                request: extraction_request(json!({ "reference_date": "2026-11-24" })),
            },
            &view,
            &rig.credentials(),
            &span,
        ))
        .await
        .unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/ai/run/@cf/cloudflare/clairic");
    assert_eq!(
        sent.json(),
        json!({
            "model": "clairic",
            "state": "invoice total 12.50 USD",
            "fields": { "amount": { "type": "number", "unit": "USD", "decimals": 2 } },
            "reference_date": "2026-11-24",
        }),
        "only what the caller set, under the deployment's own model"
    );
    assert_eq!(response.0["answers"]["amount"]["value"], 12.5);
    assert_eq!((usage.input_uncached, usage.output_text), (30, 6));
    assert_eq!(
        usage.usage_source,
        litellm_domain::usage::UsageSource::Upstream
    );
}

#[tokio::test]
async fn an_extraction_response_missing_its_required_parts_is_a_typed_error() {
    let rig = Rig::new("cloudflare", "clairic", "").await;
    let view = rig.target.view();
    let span = tracing::Span::none();
    for body in [
        json!({ "answers": {}, "truncated": false, "usage": { "input_tokens": 1, "output_tokens": 1 } }),
        json!({ "model": "m", "truncated": false, "usage": { "input_tokens": 1, "output_tokens": 1 } }),
        json!({ "model": "m", "answers": {}, "usage": { "input_tokens": 1, "output_tokens": 1 } }),
        json!({ "model": "m", "answers": {}, "truncated": false }),
        json!({ "model": "m", "answers": {}, "truncated": false, "usage": { "input_tokens": 1 } }),
    ] {
        rig.server.queue(Reply::json(200, &body));
        let error = rig
            .adapter
            .extract(call(
                ExtractionCall {
                    request: extraction_request(json!({})),
                },
                &view,
                &rig.credentials(),
                &span,
            ))
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{body}");
        assert!(error.sent);
    }
}

#[test]
fn only_cloudflare_serves_extraction() {
    for spec in specs().iter() {
        let id = spec.spec().id.clone();
        let adapter = CompatAdapter::new(deps(), Arc::clone(spec)).unwrap();
        let has_port = adapter.ports().families.extraction.is_some();
        assert_eq!(has_port, id == "cloudflare", "{id}");
    }
}

#[test]
fn laya_bespoke_eu_jev_passthrough_and_adapter_share_one_credential_source() {
    for (handler, id) in [
        (Handler::Laya, "laya"),
        (Handler::Bespoke, "bespoke"),
        (Handler::EuJev, "eu_jev"),
    ] {
        assert_eq!(
            handler.catalog_provider(),
            id,
            "the passthrough picks the deployment of the provider the adapter serves"
        );
        assert_eq!(provider(id).spec().spec().id, id);
    }
}

fn messages_request(images: &[&str]) -> IrRequest {
    let mut content = vec![json!({ "type": "input_text", "text": "look at this" })];
    content.extend(
        images
            .iter()
            .map(|url| json!({ "type": "input_image", "image_url": url })),
    );
    openai::to_ir(
        &openai::parse(&json!({
            "input": [{ "role": "user", "type": "message", "content": content }],
            "questions": [{ "type": "predicate", "name": "urgent", "instructions": "Urgent?" }],
        }))
        .unwrap(),
    )
}

fn typesafe_params(pairs: &[(&str, &str)]) -> DeploymentParams {
    DeploymentParams {
        provider: pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect(),
        ..DeploymentParams::default()
    }
}

#[tokio::test]
async fn typesafe_takes_images_only_when_the_deployment_opts_in_and_never_by_a_caller_header() {
    let closed = Target::owned(
        "typesafe",
        "http://127.0.0.1:1",
        "m",
        None,
        typesafe_params(&[("box_questions", "true")]),
    );
    let adapter = provider("typesafe");
    let caps = adapter.caps(&closed.view());
    assert!(caps.images.is_none() && !caps.assets);
    assert!(
        !caps.box_questions,
        "box questions need the images opt-in too"
    );
    let open = Target::owned(
        "typesafe",
        "http://127.0.0.1:1",
        "m",
        None,
        typesafe_params(&[("danger_zone_images", "true"), ("box_questions", "true")]),
    );
    let caps = adapter.caps(&open.view());
    let images = caps.images.unwrap();
    assert!(caps.assets && caps.box_questions);
    assert_eq!(
        images.media_types.unwrap().into_iter().collect::<Vec<_>>(),
        ["image/jpeg", "image/jpg", "image/png"]
    );
    let off = Target::owned(
        "typesafe",
        "http://127.0.0.1:1",
        "m",
        None,
        typesafe_params(&[("danger_zone_images", "yes")]),
    );
    assert!(
        adapter.caps(&off.view()).images.is_none(),
        "only true opens it"
    );
    let open_without_box = Target::owned(
        "typesafe",
        "http://127.0.0.1:1",
        "m",
        None,
        typesafe_params(&[("danger_zone_images", "true")]),
    );
    assert!(!adapter.caps(&open_without_box.view()).box_questions);
}

#[tokio::test]
async fn typesafe_sends_png_and_jpeg_images_as_assets_named_in_the_state() {
    let rig = Rig::new("typesafe", "m", "").await;
    rig.server.queue(answered());
    let png = "data:image/png;base64,iVBO-_AA";
    let webp = "data:image/webp;base64,UklG";
    let view = rig.target.view();
    let span = tracing::Span::none();
    rig.adapter
        .decide(call(
            DecisionsCall {
                request: messages_request(&[png, webp]),
            },
            &view,
            &rig.credentials(),
            &span,
        ))
        .await
        .unwrap();
    let body = rig.server.requests()[0].json();
    let assets = body["assets"].as_object().unwrap();
    assert_eq!(assets.len(), 1, "only the png moves into assets");
    let (reference, asset) = assets.iter().next().unwrap();
    assert!(reference.starts_with("image-") && reference.len() == "image-".len() + 32);
    assert_eq!(
        asset,
        &json!({ "type": "image", "format": "png", "data_base64": "iVBO+/AA" }),
        "url-safe base64 is written in the standard alphabet"
    );
    assert_eq!(
        body["state"],
        format!("look at this\n\n{reference}\n\n{webp}"),
        "the state names the asset, and an image that is not moved stays as its URL"
    );
    assert!(body.get("images").is_none());
}

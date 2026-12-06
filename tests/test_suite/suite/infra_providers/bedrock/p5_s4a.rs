//! P5 Task 21a: bedrock rerank, images, image edits and Responses (design §7.4.2 E-P5T21-1 to
//! E-P5T21-3). The upstream is the `Fake` of the parent module (narrow D2 exception), request
//! bodies follow the AWS pages named in the design and are not claimed to be recorded; the facts
//! not verified live are in live register 38.

use std::str::FromStr;

use futures_util::StreamExt;
use litellm_domain::usage::{ImageQuality, ImageSize, ServiceUnit};
use litellm_infra_providers_aws::{agent_runtime_url, family_protocols};
use litellm_ports::media::{MediaBody, Staged};
use litellm_ports::provider::{
    ImagesProvider, RerankProvider, ResponsesProvider, Upload, UploadPart,
};
use litellm_protocol::{images, rerank, responses};
use rust_decimal::Decimal;

use super::*;

const RERANK: &str = "amazon.rerank-v1:0";
const COHERE_RERANK: &str = "cohere.rerank-v3-5:0";
const CANVAS: &str = "amazon.nova-canvas-v1:0";
const TITAN_IMAGE: &str = "amazon.titan-image-generator-v1";
const GPT: &str = "us.openai.gpt-5.6-sol";
const REGION: [(&str, &str); 1] = [("region", "us-east-1")];
const CANVAS_PATH: &str = "/model/amazon.nova-canvas-v1%3A0/invoke";

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

fn dec(text: &str) -> Decimal {
    Decimal::from_str(text).unwrap()
}

fn rerank_request(documents: Value) -> rerank::Request {
    serde_json::from_value(json!({"model": "client", "query": "q", "documents": documents}))
        .unwrap()
}

fn short_documents(count: usize) -> Value {
    Value::Array((0..count).map(|_| json!("d")).collect())
}

fn rerank_reply() -> Behavior {
    json_reply(&json!({"results": []}))
}

fn queries_of(usage: &Usage) -> Decimal {
    usage
        .service
        .get(&ServiceUnit::RerankQueries)
        .unwrap()
        .value()
}

async fn rerank_call(
    target: &Target,
    request: rerank::Request,
    credentials: &ResolvedCredentials,
) -> Result<(rerank::Response, Usage), UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    target
        .adapter
        .rerank(call(request, &view, credentials, &span))
        .await
}

fn rerank_bound(model: &str, request: rerank::Request) -> Decimal {
    Target::new("http://127.0.0.1:1", model, &[])
        .bound(FrozenBody::Media(MediaBody::Rerank(request)), None)
        .unwrap()
        .amount
        .amount()
}

#[tokio::test]
async fn rerank_posts_the_documented_body_signed_for_the_bedrock_service() {
    let fake = Fake::start(vec![json_reply(&json!({"results": [
        {"index": 1, "relevanceScore": 0.9}, {"index": 0, "relevanceScore": 0.1}]}))])
    .await;
    let target = Target::new(&fake.base, RERANK, &REGION);
    let (response, usage) = rerank_call(&target, rerank_request(json!(["a", "b"])), &sigv4())
        .await
        .unwrap();
    let sent = fake.only();
    assert_eq!(sent.path, "/rerank");
    assert_eq!(
        sent.json(),
        json!({
            "queries": [{"type": "TEXT", "textQuery": {"text": "q"}}],
            "sources": [
                {"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": "a"}}},
                {"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": "b"}}}
            ],
            "rerankingConfiguration": {
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "modelConfiguration": {
                        "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.rerank-v1:0"
                    },
                    "numberOfResults": 2
                }
            }
        })
    );
    assert!(
        sent.headers["authorization"].contains("/us-east-1/bedrock/aws4_request"),
        "{}",
        sent.headers["authorization"]
    );
    let ranked: Vec<(u32, f64)> = response
        .results
        .iter()
        .map(|result| (result.index, result.relevance_score))
        .collect();
    assert_eq!(ranked, vec![(1, 0.9), (0, 0.1)]);
    assert!(
        response
            .results
            .iter()
            .all(|result| result.document.is_none())
    );
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    assert_eq!(usage.requests, 1);
    assert_eq!(queries_of(&usage), dec("1"));
}

#[tokio::test]
async fn rerank_maps_top_n_object_documents_and_echoed_documents() {
    let fake = Fake::start(vec![json_reply(&json!({"results": [
        {"index": 0, "relevanceScore": 0.5,
         "document": {"type": "TEXT", "textDocument": {"text": "a"}}},
        {"index": 1, "relevanceScore": 0.4,
         "document": {"type": "JSON", "jsonDocument": {"title": "t"}}}]}))])
    .await;
    let target = Target::new(&fake.base, COHERE_RERANK, &REGION);
    let request = serde_json::from_value(json!({
        "model": "client", "query": "q", "top_n": 1, "return_documents": true,
        "documents": [{"text": "a"}, {"title": "t"}, "c", {"text": "a", "title": "t"}]
    }))
    .unwrap();
    let (response, _) = rerank_call(&target, request, &sigv4()).await.unwrap();
    let body = fake.only().json();
    let config = &body["rerankingConfiguration"]["bedrockRerankingConfiguration"];
    assert_eq!(config["numberOfResults"], 1);
    assert_eq!(
        config["modelConfiguration"]["modelArn"],
        "arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0"
    );
    assert_eq!(
        body["sources"][0]["inlineDocumentSource"],
        json!({"type": "TEXT", "textDocument": {"text": "a"}})
    );
    assert_eq!(
        body["sources"][1]["inlineDocumentSource"],
        json!({"type": "JSON", "jsonDocument": {"title": "t"}})
    );
    assert_eq!(
        body["sources"][3]["inlineDocumentSource"],
        json!({"type": "JSON", "jsonDocument": {"text": "a", "title": "t"}})
    );
    let echoed: Vec<Option<Value>> = response
        .results
        .iter()
        .map(|result| result.document.clone())
        .collect();
    assert_eq!(
        echoed,
        vec![Some(json!({"text": "a"})), Some(json!({"title": "t"}))]
    );
}

#[tokio::test]
async fn rerank_is_billed_in_queries_of_one_hundred_document_chunks() {
    let long = "x".repeat(1200);
    let mut with_long = vec![json!(long)];
    with_long.extend((0..99).map(|_| json!("d")));
    let cases = [
        (short_documents(100), "1"),
        (short_documents(101), "2"),
        (Value::Array(with_long), "2"),
    ];
    for (documents, queries) in cases {
        let fake = Fake::start(vec![rerank_reply()]).await;
        let target = Target::new(&fake.base, RERANK, &REGION);
        let request = rerank_request(documents);
        let bound = rerank_bound(RERANK, request.clone());
        let (_, usage) = rerank_call(&target, request, &sigv4()).await.unwrap();
        assert_eq!(queries_of(&usage), dec(queries));
        assert_eq!(bound, dec(queries) * dec("0.001"), "{queries}");
    }
    assert_eq!(
        rerank_bound(COHERE_RERANK, rerank_request(short_documents(1))),
        dec("0.002")
    );
}

#[tokio::test]
async fn rerank_refuses_what_it_cannot_express_before_sending() {
    let fake = Fake::start(vec![rerank_reply()]).await;
    let target = Target::new(&fake.base, RERANK, &REGION);
    let arn_elsewhere = Target::new(
        &fake.base,
        "arn:aws:bedrock:eu-west-1::foundation-model/amazon.rerank-v1:0",
        &REGION,
    );
    let not_rerank = Target::new(&fake.base, NOVA, &REGION);
    let bad = [
        (&target, json!({"documents": ["a"], "top_n": 0})),
        (&target, json!({"documents": []})),
        (&target, json!({"documents": short_documents(1001)})),
        (&target, json!({"documents": [1]})),
        (&target, json!({"documents": ["a"], "rank_fields": ["x"]})),
        (&target, json!({"documents": ["a"], "unknown": 1})),
        (&arn_elsewhere, json!({"documents": ["a"]})),
        (&not_rerank, json!({"documents": ["a"]})),
    ];
    for (index, (target, fields)) in bad.into_iter().enumerate() {
        let mut body = json!({"model": "client", "query": "q"});
        for (key, value) in fields.as_object().unwrap() {
            body[key] = value.clone();
        }
        let error = rerank_call(target, serde_json::from_value(body).unwrap(), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{index}"
        );
    }
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn rerank_drops_what_the_deployment_lets_it_drop() {
    let fake = Fake::start(vec![rerank_reply()]).await;
    let target = Target::with_policy(&fake.base, RERANK, &REGION, UnsupportedPolicy::Drop);
    let request = serde_json::from_value(json!({
        "model": "client", "query": "q", "documents": ["a"], "rank_fields": ["x"]
    }))
    .unwrap();
    rerank_call(&target, request, &sigv4()).await.unwrap();
    assert!(!fake.only().json().to_string().contains("rank_fields"));
}

#[tokio::test]
async fn rerank_result_index_outside_the_documents_is_a_malformed_answer() {
    let fake = Fake::start(vec![json_reply(
        &json!({"results": [{"index": 1, "relevanceScore": 0.1}]}),
    )])
    .await;
    let target = Target::new(&fake.base, RERANK, &REGION);
    let error = rerank_call(&target, rerank_request(json!(["a"])), &sigv4())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

#[test]
fn the_agent_runtime_endpoint_sits_beside_the_runtime_endpoint_of_the_same_region() {
    let url = |base: &str| agent_runtime_url(&Url::parse(base).unwrap(), "rerank").unwrap();
    assert_eq!(
        url("https://bedrock-runtime.us-east-1.amazonaws.com"),
        "https://bedrock-agent-runtime.us-east-1.amazonaws.com/rerank"
    );
    assert_eq!(
        url("https://bedrock-runtime-fips.us-gov-west-1.amazonaws.com"),
        "https://bedrock-agent-runtime-fips.us-gov-west-1.amazonaws.com/rerank"
    );
    assert_eq!(
        url("https://bedrock-runtime.cn-north-1.amazonaws.com.cn/"),
        "https://bedrock-agent-runtime.cn-north-1.amazonaws.com.cn/rerank"
    );
    assert_eq!(url("http://127.0.0.1:9"), "http://127.0.0.1:9/rerank");
}

fn org_target(base: &str, model: &str) -> Target {
    let mut target = Target::new(base, model, &REGION);
    target.row.owner_org = Some(OrgId::new(Ulid::new()));
    target
}

#[tokio::test]
async fn an_organization_deployment_never_reaches_a_host_outside_the_aws_runtime() {
    let fake = Fake::start(vec![rerank_reply()]).await;
    let creds = adapter().credentials_for(&SecretValue::new("k")).unwrap();
    let span = tracing::Span::none();

    let target = org_target(&fake.base, RERANK);
    let error = rerank_call(&target, rerank_request(json!(["a"])), &creds)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));

    let target = org_target(&fake.base, CANVAS);
    let view = target.view();
    let request = serde_json::from_value(json!({"model": "client", "prompt": "p"})).unwrap();
    let error = failure(
        target
            .adapter
            .generate(call(request, &view, &creds, &span))
            .await,
    );
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));

    let target = org_target(&fake.base, GPT);
    let view = target.view();
    let request = serde_json::from_value(json!({"model": "client", "input": "hi"})).unwrap();
    let error = failure(
        target
            .adapter
            .responses(call(request, &view, &creds, &span))
            .await,
    );
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    assert!(fake.requests().is_empty());
}

fn generate_request(extra: Value) -> images::GenerateRequest {
    let mut body = json!({"model": "client", "prompt": "a cat"});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    serde_json::from_value(body).unwrap()
}

fn image_reply(count: usize) -> Behavior {
    let images: Vec<String> = (0..count).map(|index| format!("aW1hZ2Ux{index}")).collect();
    json_reply(&json!({"images": images}))
}

async fn generate(
    target: &Target,
    request: images::GenerateRequest,
) -> Result<Outcome<images::Response, litellm_ports::provider::ImageStreamEvent>, UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    let credentials = sigv4();
    target
        .adapter
        .generate(call(request, &view, &credentials, &span))
        .await
}

fn image_count(usage: &Usage, size: &str, quality: &str) -> Decimal {
    usage
        .service
        .get(&ServiceUnit::ImageCount {
            size: ImageSize::new(size),
            quality: ImageQuality::new(quality),
        })
        .unwrap()
        .value()
}

#[tokio::test]
async fn image_generation_posts_text_image_and_bills_the_images_returned_at_the_sent_tier() {
    let fake = Fake::start(vec![image_reply(2), image_reply(1)]).await;
    let target = Target::new(&fake.base, CANVAS, &REGION);
    let request = generate_request(json!({"n": 2, "size": "512x512", "quality": "hd"}));
    let (response, usage) = complete(generate(&target, request).await);
    let sent = fake.requests()[0].clone();
    assert_eq!(sent.path, CANVAS_PATH);
    assert!(sent.headers["authorization"].contains("/us-east-1/bedrock/aws4_request"));
    assert_eq!(
        sent.json(),
        json!({
            "taskType": "TEXT_IMAGE",
            "textToImageParams": {"text": "a cat"},
            "imageGenerationConfig": {
                "numberOfImages": 2, "width": 512, "height": 512, "quality": "premium"
            }
        })
    );
    let produced: Vec<Option<String>> = response.data.iter().map(|d| d.b64_json.clone()).collect();
    assert_eq!(
        produced,
        vec![Some("aW1hZ2Ux0".to_owned()), Some("aW1hZ2Ux1".to_owned())]
    );
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    assert_eq!(image_count(&usage, "512x512", "premium"), dec("2"));

    let (_, defaults) = complete(generate(&target, generate_request(json!({}))).await);
    assert_eq!(
        fake.requests()[1].json()["imageGenerationConfig"],
        json!({})
    );
    assert_eq!(image_count(&defaults, "1024x1024", "standard"), dec("1"));
}

#[tokio::test]
async fn image_generation_without_images_is_a_policy_block_or_a_malformed_answer() {
    let blocked = Fake::start(vec![json_reply(
        &json!({"images": [], "error": "blocked by the content policy"}),
    )])
    .await;
    let target = Target::new(&blocked.base, TITAN_IMAGE, &REGION);
    let error = failure(generate(&target, generate_request(json!({}))).await);
    assert_eq!(unsent(&error), (UpstreamErrorClass::ContentPolicy, true));

    let empty = Fake::start(vec![json_reply(&json!({"images": []}))]).await;
    let target = Target::new(&empty.base, TITAN_IMAGE, &REGION);
    let error = failure(generate(&target, generate_request(json!({}))).await);
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn image_generation_refuses_what_the_wire_cannot_carry_before_sending() {
    let fake = Fake::start(vec![image_reply(1)]).await;
    let target = Target::new(&fake.base, CANVAS, &REGION);
    let not_image = Target::new(&fake.base, NOVA, &REGION);
    let bad = [
        (&target, json!({"response_format": "url"})),
        (&target, json!({"stream": true})),
        (&target, json!({"quality": "ultra"})),
        (&target, json!({"size": "large"})),
        (&target, json!({"style": "vivid"})),
        (&not_image, json!({})),
    ];
    for (index, (target, extra)) in bad.into_iter().enumerate() {
        let error = failure(generate(target, generate_request(extra)).await);
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{index}"
        );
    }
    assert!(fake.requests().is_empty());
}

fn edit_upload(fields: Value, parts: &[(&str, &'static [u8])]) -> Upload<images::EditRequest> {
    let mut body = json!({"model": "client", "prompt": "a hat"});
    for (key, value) in fields.as_object().unwrap() {
        body[key] = value.clone();
    }
    Upload {
        fields: serde_json::from_value(body).unwrap(),
        files: parts
            .iter()
            .map(|(field, data)| UploadPart {
                field: (*field).to_owned(),
                filename: Some("a.png".to_owned()),
                content_type: Some("image/png".to_owned()),
                body: futures_util::stream::iter([Ok(Bytes::from_static(data))]).boxed(),
            })
            .collect(),
    }
}

async fn edit(
    target: &Target,
    upload: Upload<images::EditRequest>,
) -> Result<Outcome<images::Response, litellm_ports::provider::ImageStreamEvent>, UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    let credentials = sigv4();
    target
        .adapter
        .edit(call(upload, &view, &credentials, &span))
        .await
}

#[tokio::test]
async fn an_image_edit_is_an_inpainting_of_the_image_selected_by_the_mask_prompt() {
    let fake = Fake::start(vec![image_reply(1)]).await;
    let target = Target::new(&fake.base, CANVAS, &REGION);
    let upload = edit_upload(
        json!({"mask_prompt": "the sky", "quality": "standard"}),
        &[("image", b"png-bytes")],
    );
    let (_, usage) = complete(edit(&target, upload).await);
    let sent = fake.only();
    assert_eq!(sent.path, CANVAS_PATH);
    assert_eq!(
        sent.json(),
        json!({
            "taskType": "INPAINTING",
            "inPaintingParams": {
                "image": STANDARD.encode(b"png-bytes"),
                "maskPrompt": "the sky",
                "text": "a hat"
            },
            "imageGenerationConfig": {"quality": "standard"}
        })
    );
    assert_eq!(image_count(&usage, "auto", "standard"), dec("1"));
}

#[tokio::test]
async fn an_image_edit_refuses_what_does_not_convert_before_sending() {
    let fake = Fake::start(vec![image_reply(1)]).await;
    let target = Target::new(&fake.base, CANVAS, &REGION);
    let uploads = [
        edit_upload(json!({}), &[("image", b"i")]),
        edit_upload(
            json!({"mask_prompt": "x"}),
            &[("image", b"i"), ("mask", b"m")],
        ),
        edit_upload(
            json!({"mask_prompt": "x"}),
            &[("image", b"i"), ("image", b"j")],
        ),
        edit_upload(json!({"mask_prompt": "x"}), &[]),
        edit_upload(
            json!({"mask_prompt": "x", "size": "512x512"}),
            &[("image", b"i")],
        ),
        edit_upload(
            json!({"mask_prompt": "x", "stream": true}),
            &[("image", b"i")],
        ),
    ];
    for (index, upload) in uploads.into_iter().enumerate() {
        let error = failure(edit(&target, upload).await);
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{index}"
        );
    }
    let view = target.view();
    let span = tracing::Span::none();
    let credentials = sigv4();
    let variation = Upload {
        fields: serde_json::from_value(json!({})).unwrap(),
        files: Vec::new(),
    };
    let error = target
        .adapter
        .variation(call(variation, &view, &credentials, &span))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert!(fake.requests().is_empty());
}

#[test]
fn image_bound_is_the_flat_rate_times_the_images_requested() {
    let bound = |model: &str, extra: Value| {
        Target::new("http://127.0.0.1:1", model, &[])
            .bound(
                FrozenBody::Media(MediaBody::ImageGeneration(generate_request(extra))),
                None,
            )
            .unwrap()
            .amount
            .amount()
    };
    assert_eq!(bound(CANVAS, json!({"n": 2})), dec("0.12"));
    assert_eq!(bound(CANVAS, json!({})), dec("0.06"));
    assert_eq!(
        bound(
            TITAN_IMAGE,
            json!({"n": 2, "size": "1024x1024", "quality": "standard"})
        ),
        dec("0.016")
    );
    let edit = Staged {
        fields: serde_json::from_value(json!({"model": "m", "prompt": "p", "n": 3})).unwrap(),
        files: Vec::new(),
    };
    let edited = Target::new("http://127.0.0.1:1", CANVAS, &[])
        .bound(FrozenBody::Media(MediaBody::ImageEdit(edit)), None)
        .unwrap();
    assert_eq!(edited.amount.amount(), dec("0.18"));
    let error = Target::new("http://127.0.0.1:1", NOVA, &[])
        .bound(
            FrozenBody::Media(MediaBody::ImageGeneration(generate_request(json!({})))),
            None,
        )
        .unwrap_err();
    assert_eq!((error.unit, error.reason), ("media", "protocol_not_served"));
}

fn responses_request() -> responses::Request {
    serde_json::from_value(json!({"model": "client", "input": "hi"})).unwrap()
}

fn responses_reply() -> Behavior {
    json_reply(&json!({
        "id": "resp_1", "object": "response", "created_at": 1, "status": "completed",
        "model": GPT, "output": [],
        "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
    }))
}

#[tokio::test]
async fn responses_go_to_the_openai_route_of_the_runtime_endpoint_with_the_api_key() {
    let fake = Fake::start(vec![responses_reply()]).await;
    let target = Target::new(&fake.base, GPT, &[]);
    let view = target.view();
    let span = tracing::Span::none();
    let key = target
        .adapter
        .credentials_for(&SecretValue::new("bedrock-key"))
        .unwrap();
    let (_, usage) = complete(
        target
            .adapter
            .responses(call(responses_request(), &view, &key, &span))
            .await,
    );
    let sent = fake.only();
    assert_eq!(sent.path, "/openai/v1/responses");
    assert_eq!(sent.headers["authorization"], "Bearer bedrock-key");
    assert_eq!(sent.json()["model"], GPT);
    assert_eq!((usage.input_uncached, usage.output_text), (3, 4));
}

#[tokio::test]
async fn responses_refuse_sigv4_and_models_the_runtime_endpoint_does_not_serve() {
    let fake = Fake::start(vec![responses_reply()]).await;
    let span = tracing::Span::none();
    let signed = Target::new(&fake.base, GPT, &REGION);
    let view = signed.view();
    let credentials = sigv4();
    let error = failure(
        signed
            .adapter
            .responses(call(responses_request(), &view, &credentials, &span))
            .await,
    );
    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    for model in ["openai.gpt-oss-120b-1:0", CLAUDE, NOVA] {
        let target = Target::new(&fake.base, model, &REGION);
        let view = target.view();
        let key = target
            .adapter
            .credentials_for(&SecretValue::new("k"))
            .unwrap();
        let error = failure(
            target
                .adapter
                .responses(call(responses_request(), &view, &key, &span))
                .await,
        );
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{model}"
        );
    }
    assert!(fake.requests().is_empty());
}

#[test]
fn the_endpoints_a_model_serves_follow_its_family() {
    let served = |model: &str| -> Vec<Protocol> { family_protocols(model).iter().collect() };
    assert_eq!(served(RERANK), vec![Protocol::Rerank]);
    assert_eq!(served(COHERE_RERANK), vec![Protocol::Rerank]);
    assert_eq!(
        served(CANVAS),
        vec![Protocol::ImageGeneration, Protocol::ImageEdit]
    );
    assert_eq!(served(TITAN_IMAGE), served(CANVAS));
    assert_eq!(served(GPT), vec![Protocol::Responses]);
    assert_eq!(
        served("global.openai.gpt-5.6-sol"),
        vec![Protocol::Responses]
    );
    assert_eq!(served("openai.gpt-5.6-sol"), vec![Protocol::Responses]);
    for model in [
        CLAUDE,
        NOVA,
        "openai.gpt-oss-120b-1:0",
        "us.openai.gpt-oss-20b-1:0",
    ] {
        assert!(served(model).is_empty(), "{model}");
    }
    let native = Target::new("http://127.0.0.1:1", GPT, &[]);
    let capabilities = native.adapter.capabilities(&native.view());
    assert!(capabilities.native.contains(Protocol::Chat));
    assert!(capabilities.native.contains(Protocol::Responses));
    assert_eq!(
        capabilities.usage_source.get(&Protocol::Responses),
        Some(&UsageSource::Upstream)
    );
    let rerank = Target::new("http://127.0.0.1:1", RERANK, &[]);
    assert_eq!(
        rerank
            .adapter
            .capabilities(&rerank.view())
            .usage_source
            .get(&Protocol::Rerank),
        Some(&UsageSource::Estimated)
    );
}

#[test]
fn a_responses_bound_for_a_model_the_endpoint_does_not_serve_fails_closed() {
    let target = Target::new("http://127.0.0.1:1", CLAUDE, &[]);
    let error = target
        .bound(FrozenBody::Responses(responses_request()), None)
        .unwrap_err();
    assert_eq!(
        (error.unit, error.reason),
        ("output_text", "protocol_not_served")
    );
}

/// Ruling 118: an unpriced model is refused for its price under every scope, never for a body it
/// does not serve, which a soft budget would admit.
#[test]
fn an_unpriced_model_is_refused_for_its_price_before_the_body_it_does_not_serve() {
    let unpriced = Target::new("http://127.0.0.1:1", "no.such-model-v1:0", &[]);
    for body in [
        FrozenBody::Media(MediaBody::ImageGeneration(generate_request(json!({})))),
        FrozenBody::Responses(responses_request()),
    ] {
        let error = unpriced.bound(body, None).unwrap_err();
        assert_eq!((error.unit, error.reason), ("cost", "price_missing"));
        assert!(error.refused_under_every_scope());
    }
}

#[tokio::test]
async fn the_model_arn_carries_the_partition_of_the_region() {
    for (region, partition) in [
        ("cn-north-1", "aws-cn"),
        ("us-gov-west-1", "aws-us-gov"),
        ("eu-west-1", "aws"),
    ] {
        let fake = Fake::start(vec![rerank_reply()]).await;
        let target = Target::new(&fake.base, RERANK, &[("region", region)]);
        rerank_call(&target, rerank_request(json!(["a"])), &sigv4())
            .await
            .unwrap();
        let body = fake.only().json();
        assert_eq!(
            body["rerankingConfiguration"]["bedrockRerankingConfiguration"]["modelConfiguration"]["modelArn"],
            format!("arn:{partition}:bedrock:{region}::foundation-model/amazon.rerank-v1:0")
        );
    }
}

#[test]
fn image_endpoints_report_an_estimated_usage_source_and_chat_stays_upstream() {
    let target = Target::new("http://127.0.0.1:1", CANVAS, &[]);
    let capabilities = target.adapter.capabilities(&target.view());
    for protocol in [Protocol::ImageGeneration, Protocol::ImageEdit] {
        assert_eq!(
            capabilities.usage_source.get(&protocol),
            Some(&UsageSource::Estimated),
            "{protocol:?}"
        );
    }
    let chat = Target::new("http://127.0.0.1:1", GPT, &[]);
    assert_eq!(
        chat.adapter
            .capabilities(&chat.view())
            .usage_source
            .get(&Protocol::Chat),
        Some(&UsageSource::Upstream)
    );
}

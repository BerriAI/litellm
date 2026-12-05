//! Vertex AI Imagen edits (ruling 44): the `predict` body the reference
//! `litellm/llms/vertex_ai/image_edit/vertex_imagen_transformation.py` builds, the images it is
//! billed for and the per-image bound. Doc example, not recorded; served by the parent module's
//! `Upstream`. Live acceptance is debt in `docs/superpowers/live-acceptance-register.md`.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_ports::media::{MediaBody, Staged, StagedFile, image_unit};
use litellm_ports::provider::{ImagesProvider, Upload};
use litellm_protocol::images;

use super::p5_s5a::{InlinePrices, media_bound};
use super::*;

const IMAGEN_EDIT: &str = "imagen-3.0-capability-001";
const EDIT_PATH: &str = "/v1/projects/proj-1/locations/us-central1/publishers/google/models/imagen-3.0-capability-001:predict";

fn file(field: &str, data: &'static [u8]) -> StagedFile {
    StagedFile {
        field: field.to_owned(),
        filename: Some(format!("{field}.png")),
        content_type: Some("image/png".to_owned()),
        data: bytes::Bytes::from_static(data),
        duration_seconds: None,
        dimensions: Some((1024, 1024)),
    }
}

fn staged(fields: Value, files: Vec<StagedFile>) -> Staged<images::EditRequest> {
    let mut body = json!({"model": "client", "prompt": "add a hat"});
    body.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    Staged {
        fields: serde_json::from_value(body).unwrap(),
        files,
    }
}

async fn edit(
    target: &Target,
    upload: Upload<images::EditRequest>,
) -> Result<Outcome<images::Response, litellm_ports::provider::ImageStreamEvent>, UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    VertexAdapter::new(deps())
        .edit(call(upload, &view, &creds, &span))
        .await
}

fn b64(data: &[u8]) -> String {
    STANDARD.encode(data)
}

#[tokio::test]
async fn an_imagen_edit_sends_raw_references_then_the_mask_and_bills_each_image_returned() {
    let answer = json!({"predictions": [
        {"bytesBase64Encoded": "aW1nMQ==", "mimeType": "image/png"},
        {"bytesBase64Encoded": "aW1nMg==", "mimeType": "image/png"}
    ]});
    let upstream = Upstream::start(Reply::json(200, &answer)).await;
    let target = Target::vertex(&upstream.base(), IMAGEN_EDIT, &[]);
    let upload = staged(
        json!({"n": 2, "size": "1024x1024", "response_format": "b64_json"}),
        vec![
            file("mask", b"mask"),
            file("image[]", b"first"),
            file("image[]", b"second"),
        ],
    )
    .into_upload();
    let Outcome::Complete(response, usage) = edit(&target, upload).await.unwrap() else {
        panic!("a unary answer");
    };
    assert_eq!(response.data.len(), 2);
    assert_eq!(response.data[0].b64_json.as_deref(), Some("aW1nMQ=="));
    assert_eq!(
        usage.service.get(&image_unit(None, None)),
        Some(&Quantity::from_u64(2)),
        "billed per image returned"
    );
    let seen = upstream.only_request();
    assert_eq!(seen.path, EDIT_PATH);
    assert_eq!(
        seen.headers
            .get("authorization")
            .map(|value| value.to_str().unwrap().to_owned()),
        Some(format!("Bearer {TOKEN}"))
    );
    assert_eq!(
        seen.body,
        json!({
            "instances": [{
                "prompt": "add a hat",
                "referenceImages": [
                    {"referenceType": "REFERENCE_TYPE_RAW", "referenceId": 1,
                     "referenceImage": {"bytesBase64Encoded": b64(b"first")}},
                    {"referenceType": "REFERENCE_TYPE_RAW", "referenceId": 2,
                     "referenceImage": {"bytesBase64Encoded": b64(b"second")}},
                    {"referenceType": "REFERENCE_TYPE_MASK", "referenceId": 3,
                     "referenceImage": {"bytesBase64Encoded": b64(b"mask")},
                     "maskImageConfig": {"maskMode": "MASK_MODE_USER_PROVIDED", "dilation": 0.03}}
                ]
            }],
            "parameters": {
                "sampleCount": 2,
                "editMode": "EDIT_MODE_INPAINT_INSERTION",
                "editConfig": {"baseSteps": 50},
                "aspectRatio": "1:1",
                "guidanceScale": 7.5
            }
        })
    );
}

#[tokio::test]
async fn an_imagen_edit_refuses_what_it_cannot_express_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &json!({"predictions": []}))).await;
    let target = Target::vertex(&upstream.base(), IMAGEN_EDIT, &[]);
    let image = || file("image", b"img");
    let cases = [
        staged(
            json!({}),
            vec![image(), file("mask", b"a"), file("mask", b"b")],
        ),
        staged(json!({}), vec![file("mask", b"a")]),
        staged(json!({}), vec![image(), file("reference", b"x")]),
        staged(json!({"response_format": "url"}), vec![image()]),
        staged(json!({"stream": true}), vec![image()]),
        staged(json!({"n": 5}), vec![image()]),
        staged(json!({"size": "1000x700"}), vec![image()]),
        staged(json!({"quality": "high"}), vec![image()]),
        staged(json!({"prompt": ""}), vec![image()]),
    ];
    for case in cases {
        let error = edit(&target, case.into_upload()).await.err().unwrap();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    let claude = Target::vertex(&upstream.base(), CLAUDE_MODEL, &[]);
    let error = edit(&claude, staged(json!({}), vec![image()]).into_upload())
        .await
        .err()
        .unwrap();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(upstream.requests(), 0);
}

#[test]
fn the_imagen_edit_bound_is_the_flat_rate_times_the_samples_and_an_unpriced_model_is_refused() {
    let doc = json!({
        "vertex_ai/imagen-3.0-capability-001": {
            "litellm_provider": "vertex_ai",
            "mode": "image_generation",
            "output_cost_per_image": 0.04
        }
    });
    let priced = InlinePrices(Arc::new(
        parse_document(doc.to_string().as_bytes()).unwrap(),
    ));
    let target = Target::vertex("http://127.0.0.1:1", IMAGEN_EDIT, &[]);
    let body = || MediaBody::ImageEdit(staged(json!({"n": 3}), vec![file("image", b"img")]));
    let bound = media_bound(&target, body(), &priced).unwrap();
    assert_eq!(
        bound.amount.amount(),
        "0.12".parse::<rust_decimal::Decimal>().unwrap()
    );
    let missing = media_bound(&target, body(), &InlinePrices::real()).unwrap_err();
    assert_eq!((missing.unit, missing.reason), ("cost", "price_missing"));
}

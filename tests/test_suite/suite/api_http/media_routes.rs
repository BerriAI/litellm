//! The media routes over HTTP (plan Task 21): speech answers with audio bytes and not a JSON
//! document, the multipart routes authenticate before reading the upload, the Azure deployment
//! paths take the model from the path, and OCR refuses a stored file.
//!
//! D2 exception: the upstream is the typed `StubMedia` of the pipeline rig.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{StatusCode, header};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_api_http::media::attach;
use litellm_app::inference::{MediaUploads, OcrDocuments};
use litellm_app::uploads::BodyLimits;
use litellm_infra_http::multipart::MultipartUploadParser;
use litellm_infra_http::{HttpClients, HttpConfig, HttpDocumentFetcher, UrlPolicy};
use serde_json::{Value, json};

use super::inference::{Site, json_of, request, with_headers};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::inference::images::{
    IMAGE_MODEL, MODERATION_MODEL, OCR_MODEL, RERANK_MODEL, TTS, WHISPER, media_group, multipart,
    png,
};
use crate::support::bounded;

async fn media_site(case: &str, groups: &[(&str, &str)]) -> (Site, axum::Router) {
    let mut site = Site::open(case, Setup::default(), 100).await;
    for (group, model) in groups {
        media_group(&mut site.rig, group, model, 1).await;
    }
    let uploads = Arc::new(MediaUploads::new(
        Arc::new(MultipartUploadParser),
        BodyLimits::default(),
    ));
    let clients = Arc::new(HttpClients::new(HttpConfig::default()).unwrap());
    let documents = Arc::new(OcrDocuments::new(Arc::new(HttpDocumentFetcher::new(
        clients,
        UrlPolicy::public_only(),
    ))));
    let app = attach(site.app.clone(), uploads, documents);
    (site, app)
}

fn json_post(path: &str, key: Option<&str>, body: &Value) -> axum::http::Request<Body> {
    with_headers(
        request("POST", path, key, Body::from(body.to_string())),
        &[("content-type", "application/json")],
    )
}

fn upload_post(path: &str, key: Option<&str>, body: Vec<u8>) -> axum::http::Request<Body> {
    with_headers(
        request("POST", path, key, Body::from(body)),
        &[("content-type", "multipart/form-data; boundary=B")],
    )
}

fn wav() -> Vec<u8> {
    let mut out = b"RIFF\x24\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\0\0\0\0".to_vec();
    out.extend_from_slice(&[0u8; 16_000]);
    out
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn speech_route_answers_with_the_audio_bytes_and_their_media_type() {
    bounded(async {
        let (site, app) = media_site("media_http_speech", &[("sp", TTS)]).await;
        let key = site.key().to_owned();
        for path in ["/v1/audio/speech", "/audio/speech", "/openai/deployments/sp/audio/speech"] {
            let (status, headers, body) =
                send(&app, json_post(path, Some(&key), &json!({ "model": "sp", "input": "hi", "voice": "alloy", "response_format": "wav" }))).await;
            assert_eq!(status, StatusCode::OK, "{path}: {}", String::from_utf8_lossy(&body));
            assert_eq!(headers[header::CONTENT_TYPE], "audio/wav", "{path}");
            assert_eq!(&body[..], b"AUDIO", "{path}: the bytes themselves, not a JSON form of them");
        }
        let (status, _, _) = send(&app, json_post("/v1/audio/speech", None, &json!({ "model": "sp", "input": "hi", "voice": "alloy" }))).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(site.rig.stub_media.calls(), 3);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn json_routes_serve_each_family_under_every_path() {
    bounded(async {
        let (site, app) = media_site(
            "media_http_json",
            &[
                ("img", IMAGE_MODEL),
                ("mod", MODERATION_MODEL),
                ("rr", RERANK_MODEL),
            ],
        )
        .await;
        let key = site.key().to_owned();
        let cases: [(&str, Value, &str); 7] = [
            (
                "/v1/images/generations",
                json!({ "model": "img", "prompt": "a cat" }),
                "data",
            ),
            (
                "/images/generations",
                json!({ "model": "img", "prompt": "a cat" }),
                "data",
            ),
            (
                "/openai/deployments/img/images/generations",
                json!({ "prompt": "a cat" }),
                "data",
            ),
            (
                "/v1/moderations",
                json!({ "model": "mod", "input": "hello" }),
                "results",
            ),
            (
                "/v1/rerank",
                json!({ "model": "rr", "query": "q", "documents": ["a"] }),
                "results",
            ),
            (
                "/v2/rerank",
                json!({ "model": "rr", "query": "q", "documents": ["a"] }),
                "results",
            ),
            (
                "/rerank",
                json!({ "model": "rr", "query": "q", "documents": ["a"] }),
                "results",
            ),
        ];
        for (path, body, field) in cases {
            let (status, headers, bytes) = send(&app, json_post(path, Some(&key), &body)).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&bytes)
            );
            assert_eq!(headers[header::CONTENT_TYPE], "application/json", "{path}");
            assert!(json_of(&bytes)[field].is_array(), "{path}");
        }
        let (status, _, _) = send(
            &app,
            json_post(
                "/v1/images/generations",
                Some(&key),
                &json!({ "model": "img", "prompt": "p", "image_url": "https://169.254.169.254/" }),
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "a pointer in the body is refused at the edge"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn multipart_routes_authenticate_before_the_upload_is_read() {
    bounded(async {
        let (site, app) = media_site(
            "media_http_upload",
            &[("tr", WHISPER), ("img", IMAGE_MODEL)],
        )
        .await;
        let key = site.key().to_owned();
        let wav = wav();
        let body = multipart(
            "B",
            &[("model", "tr")],
            &[("file", "a.wav", "audio/wav", &wav)],
        );

        let (status, _, _) = send(
            &app,
            upload_post("/v1/audio/transcriptions", None, body.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(site.rig.stub_media.calls(), 0);

        for path in ["/v1/audio/transcriptions", "/audio/transcriptions"] {
            let (status, _, bytes) = send(&app, upload_post(path, Some(&key), body.clone())).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&bytes)
            );
            assert_eq!(json_of(&bytes)["text"], "hello");
        }
        let by_path = multipart("B", &[], &[("file", "a.wav", "audio/wav", &wav)]);
        let (status, _, bytes) = send(
            &app,
            upload_post(
                "/openai/deployments/tr/audio/transcriptions",
                Some(&key),
                by_path,
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );

        let translation = multipart(
            "B",
            &[("model", "tr")],
            &[("file", "a.wav", "audio/wav", &wav)],
        );
        let (status, _, _) = send(
            &app,
            upload_post("/v1/audio/translations", Some(&key), translation),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let image = png(16, 16);
        let edit = multipart(
            "B",
            &[("model", "img"), ("prompt", "paint")],
            &[("image", "a.png", "image/png", &image)],
        );
        let (status, _, bytes) =
            send(&app, upload_post("/v1/images/edits", Some(&key), edit)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let variation = multipart(
            "B",
            &[("model", "img")],
            &[("image", "a.png", "image/png", &image)],
        );
        let (status, _, _) = send(
            &app,
            upload_post("/v1/images/variations", Some(&key), variation),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let lying = multipart(
            "B",
            &[("model", "img"), ("prompt", "p")],
            &[("image", "a.png", "image/png", b"not a png")],
        );
        let (status, _, _) = send(&app, upload_post("/v1/images/edits", Some(&key), lying)).await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ocr_route_takes_an_inline_document_and_refuses_a_stored_file() {
    bounded(async {
        let (site, app) = media_site("media_http_ocr", &[("ocr", OCR_MODEL)]).await;
        let key = site.key().to_owned();
        let inline = format!("data:image/png;base64,{}", STANDARD.encode(png(8, 8)));
        let ok = json!({ "model": "ocr", "document": { "type": "document_url", "document_url": inline } });
        let (status, _, bytes) = send(&app, json_post("/v1/ocr", Some(&key), &ok)).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
        assert!(json_of(&bytes)["pages"].is_array());

        let stored = json!({ "model": "ocr", "document": { "type": "file", "file_id": "file-other-tenant" } });
        let (status, _, _) = send(&app, json_post("/v1/ocr", Some(&key), &stored)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let internal = json!({ "model": "ocr", "document": { "type": "document_url", "document_url": "http://169.254.169.254/latest/meta-data" } });
        let (status, _, _) = send(&app, json_post("/v1/ocr", Some(&key), &internal)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "the address is checked by the gateway and never reaches the upstream");
        let (status, _, _) = send(&app, json_post("/v1/ocr", None, &ok)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(site.rig.stub_media.calls(), 1);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_ocr_document_is_fetched_for_the_callers_organization_only() {
    use litellm_ports::media::{DocumentFetcher, FetchScope};
    bounded(async {
        let mut site = Site::open("media_http_ocr_scope", Setup::default(), 100).await;
        media_group(&mut site.rig, "ocr", OCR_MODEL, 1).await;
        let fetcher = Arc::new(super::decisions::ScopeFetcher::default());
        let uploads = Arc::new(MediaUploads::new(
            Arc::new(MultipartUploadParser),
            BodyLimits::default(),
        ));
        let documents = Arc::new(OcrDocuments::new(
            Arc::clone(&fetcher) as Arc<dyn DocumentFetcher>
        ));
        let app = attach(site.app.clone(), uploads, documents);
        let key = site.key().to_owned();
        let body = json!({ "model": "ocr", "document": {
            "type": "document_url", "document_url": "https://example.com/a.png" } });
        let (status, _, bytes) = send(&app, json_post("/v1/ocr", Some(&key), &body)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(
            *fetcher.scopes.lock().unwrap(),
            [FetchScope::Org(site.rig.org())]
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn deployment_image_edit_and_variation_routes_take_the_model_from_the_path() {
    bounded(async {
        let (site, app) = media_site("media_http_deployment_images", &[("img", IMAGE_MODEL)]).await;
        let key = site.key().to_owned();
        let image = png(16, 16);
        let edit = multipart(
            "B",
            &[("prompt", "paint")],
            &[("image", "a.png", "image/png", &image)],
        );
        let variation = multipart("B", &[], &[("image", "a.png", "image/png", &image)]);

        for (path, body) in [
            ("/openai/deployments/img/images/edits", &edit),
            ("/openai/deployments/img/images/variations", &variation),
        ] {
            let (status, _, _) = send(&app, upload_post(path, None, body.clone())).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
            let (status, _, bytes) = send(&app, upload_post(path, Some(&key), body.clone())).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&bytes)
            );
        }

        let lying = multipart(
            "B",
            &[("prompt", "p")],
            &[("image", "a.png", "image/png", b"not a png")],
        );
        let (status, _, _) = send(
            &app,
            upload_post("/openai/deployments/img/images/edits", Some(&key), lying),
        )
        .await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        site.close().await;
    })
    .await;
}

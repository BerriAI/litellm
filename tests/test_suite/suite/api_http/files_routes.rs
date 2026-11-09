//! The files routes over HTTP (plan P4 Task 13; design §8.18.3 C): every route under the `/v1`,
//! bare, `/openai/v1` and `/{provider}/v1` prefixes reaches the one handler, authenticates before
//! anything else, answers every id the caller may not address with the same 404, and an upload
//! goes through the real multipart parser, the tee and the resource service.
//!
//! D2 exception (plan Global Constraints): the provider side is a typed `FilesProvider` stub that
//! keeps the bytes it is given. It imitates no provider's wire format.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{StatusCode, header};
use bytes::Bytes;
use futures_util::stream::BoxStream;
use futures_util::{StreamExt, stream};
use litellm_api_http::files::attach;
use litellm_app::resources::files::{FilesConfig, FilesEndpoint, FilesService};
use litellm_domain::managed::ManagedId;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::multipart::MultipartUploadParser;
use litellm_ports::provider::{
    Call, Capabilities, Created, DeleteOutcome, DeploymentView, FamilyPorts, FilesProvider,
    ParamMatrix, ProtocolSet, Provider, ProviderFuture, ProviderId, ProviderPorts,
    ProviderRegistry, ProviderResourceRef, ResolvedCredentials, Upload, UpstreamError,
};
use litellm_protocol::{Nullable, files};
use litellm_test_suite::stubs::StubBound;
use ulid::Ulid;

use super::inference::{Site, json_of, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::STUB;
use crate::support::bounded;

const PREFIXES: [&str; 4] = ["/v1", "", "/openai/v1", "/azure/v1"];
const UPLOAD_PREFIXES: [&str; 3] = ["/v1", "", "/stubchat/v1"];
const BOUNDARY: &str = "X-HTTP-FILES";

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn lost() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Connection,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

/// Keeps what it is given, by the reference it hands out.
struct Memory {
    held: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl Provider for Memory {
    fn id(&self) -> ProviderId {
        ProviderId(STUB.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY,
            params: ParamMatrix::default(),
            usage_source: Default::default(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

fn bare_file(id: &str) -> files::File {
    files::File {
        id: id.to_owned(),
        object: None,
        bytes: None,
        filename: None,
        purpose: None,
        status: None,
        expires_at: Nullable::Absent,
        extra: Default::default(),
    }
}

impl FilesProvider for Memory {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>> {
        Box::pin(async move {
            let Upload { mut files, .. } = call.request;
            let mut body = files.pop().ok_or_else(lost)?.body;
            let mut bytes = Vec::new();
            while let Some(chunk) = body.next().await {
                bytes.extend_from_slice(&chunk.map_err(|_| lost())?);
            }
            let reference = format!("prov-{}", Ulid::new());
            locked(&self.held).insert(reference.clone(), bytes);
            Ok(Created {
                reference: ProviderResourceRef::new(reference.clone()),
                view: bare_file(&reference),
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File> {
        Box::pin(async move { Ok(bare_file(file.expose())) })
    }

    fn delete_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            locked(&self.held).remove(file.expose());
            Ok(DeleteOutcome::Deleted)
        })
    }

    fn content_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>> {
        Box::pin(async move {
            let bytes = locked(&self.held)
                .get(file.expose())
                .cloned()
                .ok_or_else(lost)?;
            Ok(stream::iter(vec![Ok(Bytes::from(bytes))]).boxed())
        })
    }
}

struct Files {
    site: Site,
    app: Router,
    memory: Arc<Memory>,
}

async fn open(case: &str) -> Files {
    let mut site = Site::open(case, Setup::default(), 100).await;
    site.stub_group("files-model").await;
    let memory = Arc::new(Memory {
        held: Mutex::new(BTreeMap::new()),
    });
    let ports = ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            files: Some(Arc::clone(&memory) as Arc<dyn FilesProvider>),
            ..FamilyPorts::default()
        },
        bound: Arc::new(StubBound { id: STUB }),
    };
    let registry = Arc::new(ProviderRegistry::new([ports]).unwrap());
    let services = site.rig.services();
    let endpoint = Arc::new(FilesEndpoint::new(
        registry,
        Arc::clone(&services.credentials),
        Timeouts::default(),
        Duration::from_secs(60),
    ));
    let service = Arc::new(FilesService::new(
        Arc::clone(&services.resources),
        endpoint,
        Arc::new(MultipartUploadParser),
        services.snapshot.clone(),
        Arc::clone(&services.clock),
        FilesConfig::default(),
    ));
    let app = attach(site.app.clone(), service);
    Files { site, app, memory }
}

fn multipart(
    filename: &str,
    content_type: &str,
    content: &[u8],
    extra: &[(&str, &str)],
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut text = vec![
        ("purpose", "assistants"),
        ("target_model_names", "files-model"),
    ];
    text.extend_from_slice(extra);
    for (name, value) in text {
        out.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    out.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    out.extend_from_slice(content);
    out.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    out
}

fn upload(path: &str, key: &str, raw: Vec<u8>) -> axum::http::Request<Body> {
    let mut req = request("POST", path, Some(key), Body::from(raw));
    req.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_str(&format!("multipart/form-data; boundary={BOUNDARY}"))
            .unwrap(),
    );
    req
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn file_routes_authenticate_first_and_answer_every_unknown_id_with_one_404() {
    bounded(async {
        let f = open("http_files_prefixes").await;
        let ghost = ManagedId::generate("file", Ulid::new())
            .unwrap()
            .to_string();
        let routes: Vec<(&str, String)> = vec![
            ("GET", "/files".to_owned()),
            ("POST", "/files".to_owned()),
            ("GET", format!("/files/{ghost}")),
            ("DELETE", format!("/files/{ghost}")),
            ("GET", format!("/files/{ghost}/content")),
        ];
        for (method, tail) in &routes {
            let mut answers = Vec::new();
            for prefix in PREFIXES {
                let path = format!("{prefix}{tail}");
                let (status, _, _) =
                    send(&f.app, request(method, &path, None, Body::empty())).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
                if tail == "/files" {
                    continue;
                }
                let (status, _, body) = send(
                    &f.app,
                    request(method, &path, Some(f.site.key()), Body::empty()),
                )
                .await;
                assert_eq!(status, StatusCode::NOT_FOUND, "{method} {path}");
                answers.push(json_of(&body));
            }
            assert!(
                answers.windows(2).all(|pair| pair[0] == pair[1]),
                "{method} {tail}: {answers:?}"
            );
        }
        f.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_upload_over_http_is_stored_listed_read_back_and_deleted() {
    bounded(async {
        let f = open("http_files_roundtrip").await;
        let key = f.site.key().to_owned();
        let content = b"over the wire\n".repeat(300);
        for prefix in UPLOAD_PREFIXES {
            let path = format!("{prefix}/files");
            let raw = multipart("notes.txt", "text/plain", &content, &[]);
            let (status, _, body) = send(&f.app, upload(&path, &key, raw)).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&body)
            );
            let made = json_of(&body);
            let id = made["id"].as_str().unwrap().to_owned();
            assert!(id.starts_with("file-lgw_"), "{made}");
            assert_eq!(made["bytes"], content.len());
            assert_eq!(made["purpose"], "assistants");
            assert!(
                !made.to_string().contains("prov-"),
                "a provider id reached the client: {made}"
            );

            let (status, _, body) = send(
                &f.app,
                request("GET", &format!("{path}/{id}"), Some(&key), Body::empty()),
            )
            .await;
            assert_eq!(
                (status, json_of(&body)["id"].as_str()),
                (StatusCode::OK, Some(id.as_str()))
            );

            let (status, headers, body) = send(
                &f.app,
                request(
                    "GET",
                    &format!("{path}/{id}/content"),
                    Some(&key),
                    Body::empty(),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(headers[header::CONTENT_TYPE], "application/octet-stream");
            assert_eq!(body.as_ref(), content.as_slice());

            let (status, _, body) =
                send(&f.app, request("GET", &path, Some(&key), Body::empty())).await;
            assert_eq!(status, StatusCode::OK);
            let listed: Vec<String> = json_of(&body)["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(|file| file["id"].as_str().unwrap().to_owned())
                .collect();
            assert!(listed.contains(&id), "{listed:?}");

            let (status, _, body) = send(
                &f.app,
                request("DELETE", &format!("{path}/{id}"), Some(&key), Body::empty()),
            )
            .await;
            assert_eq!(
                (status, json_of(&body)["deleted"].as_bool()),
                (StatusCode::OK, Some(true))
            );
            let (status, _, _) = send(
                &f.app,
                request("GET", &format!("{path}/{id}"), Some(&key), Body::empty()),
            )
            .await;
            assert_eq!(status, StatusCode::NOT_FOUND);
        }
        f.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_file_is_invisible_to_another_team_over_http() {
    bounded(async {
        let mut f = open("http_files_foreign").await;
        let key = f.site.key().to_owned();
        let (status, _, body) = send(
            &f.app,
            upload(
                "/v1/files",
                &key,
                multipart("a.txt", "text/plain", b"mine", &[]),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let id = json_of(&body)["id"].as_str().unwrap().to_owned();
        let other =
            crate::app::responses::other_team_key(&mut f.site.rig, "files-http-other").await;
        for (method, tail) in [("GET", ""), ("GET", "/content"), ("DELETE", "")] {
            let path = format!("/v1/files/{id}{tail}");
            let (status, _, _) = send(
                &f.app,
                request(method, &path, Some(other.expose()), Body::empty()),
            )
            .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{method} {path}");
        }
        let (status, _, body) = send(
            &f.app,
            request("GET", "/v1/files", Some(other.expose()), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(json_of(&body)["data"].as_array().unwrap().is_empty());
        let (status, _, _) = send(
            &f.app,
            request("GET", &format!("/v1/files/{id}"), Some(&key), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "the refusals deleted nothing");
        f.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn upload_refusals_have_their_protocol_status() {
    bounded(async {
        let f = open("http_files_refusals").await;
        let key = f.site.key().to_owned();
        let cases: Vec<(&str, axum::http::Request<Body>, StatusCode)> = vec![
            (
                "executable",
                upload(
                    "/v1/files",
                    &key,
                    multipart("run.exe", "application/octet-stream", b"MZ", &[]),
                ),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
            ),
            (
                "path in the name",
                upload(
                    "/v1/files",
                    &key,
                    multipart("../../a.txt", "text/plain", b"x", &[]),
                ),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
            ),
            (
                "unknown part",
                upload(
                    "/v1/files",
                    &key,
                    multipart("a.txt", "text/plain", b"x", &[("admin", "1")]),
                ),
                StatusCode::BAD_REQUEST,
            ),
            (
                "not multipart",
                {
                    let mut req = request("POST", "/v1/files", Some(&key), Body::from("{}"));
                    req.headers_mut().insert(
                        header::CONTENT_TYPE,
                        header::HeaderValue::from_static("application/json"),
                    );
                    req
                },
                StatusCode::BAD_REQUEST,
            ),
            (
                "declared length over the limit",
                {
                    let mut req = upload(
                        "/v1/files",
                        &key,
                        multipart("a.txt", "text/plain", b"x", &[]),
                    );
                    req.headers_mut().insert(
                        header::CONTENT_LENGTH,
                        header::HeaderValue::from(600_u64 * 1024 * 1024),
                    );
                    req
                },
                StatusCode::PAYLOAD_TOO_LARGE,
            ),
        ];
        for (name, req, expected) in cases {
            let (status, _, body) = send(&f.app, req).await;
            assert_eq!(
                status,
                expected,
                "{name}: {}",
                String::from_utf8_lossy(&body)
            );
            assert!(json_of(&body).get("error").is_some(), "{name}");
        }
        assert!(locked(&f.memory.held).is_empty());
        f.site.close().await;
    })
    .await;
}

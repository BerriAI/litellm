//! P5 Task 22b: vertex_ai job and resource services (design §7.4.2 E-P5T22-4). The upstream is the
//! `Upstream` of the parent module (narrow D2 exception), request bodies follow the Google pages
//! named in the design and are not claimed to be recorded; the facts not verified live are in
//! live register 41.

use futures_util::StreamExt;
use litellm_domain::usage::{ServiceUnit, VideoResolution};
use litellm_ports::provider::{
    BatchesProvider, CancelAck, Created, DeleteOutcome, FilesProvider, FineTuningProvider, JobPoll,
    JobTerminal, ProviderJobRef, ProviderResourceRef, TrainingReport, Upload, UploadPart,
    VideoProvider, VideoRequest,
};
use litellm_protocol::{batches, files, fine_tuning, video};

use super::*;

const VEO: &str = "veo-3.1-generate-001";
const VEO_PATH: &str =
    "/v1/projects/proj-1/locations/us-central1/publishers/google/models/veo-3.1-generate-001";
const OPERATION: &str = "projects/proj-1/locations/us-central1/publishers/google/models/veo-3.1-generate-001/operations/op-1";

fn job() -> ProviderJobRef {
    ProviderJobRef::new(format!("8|1280x720|{OPERATION}"))
}

fn create(extra: Value) -> video::CreateRequest {
    let mut body = json!({"model": "client", "prompt": "a fox", "seconds": "8"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

async fn submit(target: &Target, request: VideoRequest) -> Result<ProviderJobRef, UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    VideoProvider::submit(
        &VertexAdapter::new(deps()),
        call(request, &view, &creds, &span),
    )
    .await
}

async fn poll(
    target: &Target,
    job: &ProviderJobRef,
) -> Result<JobPoll<video::Video>, UpstreamError> {
    let (view, creds) = (target.view(), bearer());
    VideoProvider::poll(&VertexAdapter::new(deps()), &view, &creds, job).await
}

async fn content(target: &Target, job: &ProviderJobRef) -> Result<Vec<u8>, UpstreamError> {
    let (view, creds) = (target.view(), bearer());
    let mut stream =
        VideoProvider::content_on(&VertexAdapter::new(deps()), &view, &creds, job).await?;
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        out.extend_from_slice(&chunk?);
    }
    Ok(out)
}

async fn rejected(target: &Target, request: VideoRequest) -> (UpstreamErrorClass, bool) {
    let error = submit(target, request).await.unwrap_err();
    unsent(&error)
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

#[tokio::test]
async fn video_submit_posts_the_long_running_body_and_keeps_the_clip_facts_in_the_job() {
    let upstream = Upstream::start(Reply::json(200, &json!({"name": OPERATION}))).await;
    let target = Target::vertex(&upstream.base(), VEO, &[]);
    let request = create(json!({"size": "1920x1080", "seconds": "6"}));
    let job = submit(&target, VideoRequest::Create(request))
        .await
        .unwrap();
    let sent = upstream.only_request();
    assert_eq!(sent.method, "POST");
    assert_eq!(sent.path, format!("{VEO_PATH}:predictLongRunning"));
    assert_eq!(
        sent.body,
        json!({
            "instances": [{"prompt": "a fox"}],
            "parameters": {
                "sampleCount": 1,
                "durationSeconds": 6,
                "aspectRatio": "16:9",
                "resolution": "1080p"
            }
        })
    );
    assert_eq!(
        sent.headers["authorization"].to_str().unwrap(),
        format!("Bearer {TOKEN}")
    );
    assert_eq!(job.expose(), format!("6|1920x1080|{OPERATION}"));
}

#[tokio::test]
async fn video_submit_without_a_size_sends_no_aspect_ratio_or_resolution() {
    let upstream = Upstream::start(Reply::json(200, &json!({"name": OPERATION}))).await;
    let target = Target::vertex(&upstream.base(), VEO, &[]);
    let job = submit(&target, VideoRequest::Create(create(json!({}))))
        .await
        .unwrap();
    assert_eq!(
        upstream.only_request().body["parameters"],
        json!({"sampleCount": 1, "durationSeconds": 8})
    );
    assert_eq!(job.expose(), format!("8||{OPERATION}"));
}

#[tokio::test]
async fn video_sizes_map_to_an_aspect_ratio_and_a_resolution() {
    let cases = [
        ("1280x720", "16:9", "720p"),
        ("720x1280", "9:16", "720p"),
        ("1080x1920", "9:16", "1080p"),
        ("3840x2160", "16:9", "4k"),
    ];
    for (size, aspect, resolution) in cases {
        let upstream = Upstream::start(Reply::json(200, &json!({"name": OPERATION}))).await;
        let target = Target::vertex(&upstream.base(), VEO, &[]);
        submit(&target, VideoRequest::Create(create(json!({"size": size}))))
            .await
            .unwrap();
        let parameters = upstream.only_request().body["parameters"].clone();
        assert_eq!(parameters["aspectRatio"], json!(aspect), "{size}");
        assert_eq!(parameters["resolution"], json!(resolution), "{size}");
    }
}

#[tokio::test]
async fn video_requests_that_cannot_be_expressed_are_refused_before_anything_is_sent() {
    let refused = (UpstreamErrorClass::BadRequest, false);
    let upstream = Upstream::start(Reply::json(200, &json!({"name": OPERATION}))).await;
    let target = Target::vertex(&upstream.base(), VEO, &[]);
    for extra in [
        json!({"seconds": "5"}),
        json!({"seconds": "12"}),
        json!({"seconds": "eight"}),
        json!({"size": "1024x1024"}),
        json!({"size": "1280x800"}),
        json!({"size": "1920x1081"}),
        json!({"size": "wide"}),
        json!({"input_reference": "x"}),
    ] {
        assert_eq!(
            rejected(&target, VideoRequest::Create(create(extra.clone()))).await,
            refused,
            "{extra}"
        );
    }
    let mut without_seconds = create(json!({}));
    without_seconds.seconds = None;
    assert_eq!(
        rejected(&target, VideoRequest::Create(without_seconds)).await,
        refused
    );
    let remix = VideoRequest::Remix {
        source: litellm_ports::provider::ProviderResourceRef::new("x"),
        request: serde_json::from_value(json!({"prompt": "again"})).unwrap(),
    };
    assert_eq!(rejected(&target, remix).await, refused);
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn video_requests_for_a_model_that_is_not_google_veo_are_refused() {
    let upstream = Upstream::start(Reply::json(200, &json!({"name": OPERATION}))).await;
    let refused = (UpstreamErrorClass::BadRequest, false);
    let not_veo = Target::vertex(&upstream.base(), GEMINI_MODEL, &[]);
    assert_eq!(
        rejected(&not_veo, VideoRequest::Create(create(json!({})))).await,
        refused
    );
    let other = Target::vertex(&upstream.base(), VEO, &[("publisher", "anthropic")]);
    assert_eq!(
        rejected(&other, VideoRequest::Create(create(json!({})))).await,
        refused
    );
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn video_submit_refuses_an_operation_name_that_is_not_a_resource_name() {
    for name in ["gs://bucket/x", "projects/p/../x", "projects/p/o p"] {
        let upstream = Upstream::start(Reply::json(200, &json!({"name": name}))).await;
        let target = Target::vertex(&upstream.base(), VEO, &[]);
        let error = submit(&target, VideoRequest::Create(create(json!({}))))
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true), "{name}");
    }
}

#[tokio::test]
async fn video_poll_posts_the_operation_name_and_reads_a_running_job() {
    let upstream = Upstream::start(Reply::json(200, &json!({"name": OPERATION}))).await;
    let target = Target::vertex(&upstream.base(), VEO, &[]);
    let JobPoll::Running(status) = poll(&target, &job()).await.unwrap() else {
        panic!("not done is running");
    };
    let sent = upstream.only_request();
    assert_eq!(sent.method, "POST");
    assert_eq!(sent.path, format!("{VEO_PATH}:fetchPredictOperation"));
    assert_eq!(sent.body, json!({"operationName": OPERATION}));
    assert_eq!(status.id, "op-1");
    assert_eq!(status.status, "in_progress");
    assert_eq!(status.seconds.as_deref(), Some("8"));
    assert_eq!(status.size.as_deref(), Some("1280x720"));
}

#[tokio::test]
async fn video_poll_ends_a_job_by_what_the_operation_holds() {
    let finished = json!({"done": true, "response": {"videos": [
        {"bytesBase64Encoded": "AQID", "mimeType": "video/mp4"}
    ]}});
    let failed = json!({"done": true, "error": {"code": 3, "message": "bad"}});
    let filtered = json!({"done": true, "response": {"raiMediaFilteredCount": 1}});
    let cases = [
        (finished, JobTerminal::Completed, "completed"),
        (failed, JobTerminal::Failed, "failed"),
        (filtered, JobTerminal::Failed, "failed"),
    ];
    for (operation, terminal, literal) in cases {
        let upstream = Upstream::start(Reply::json(200, &operation)).await;
        let target = Target::vertex(&upstream.base(), VEO, &[]);
        let JobPoll::Terminal(status, ended) = poll(&target, &job()).await.unwrap() else {
            panic!("{operation} ends the job");
        };
        assert_eq!((ended, status.status.as_str()), (terminal, literal));
    }
}

#[tokio::test]
async fn video_poll_does_not_settle_on_a_done_operation_it_cannot_read() {
    let unreadable = [
        json!({"done": true}),
        json!({"done": true, "response": {"videos": [{"gcsUri": "gs://elsewhere/x.mp4"}]}}),
    ];
    for operation in unreadable {
        let upstream = Upstream::start(Reply::json(200, &operation)).await;
        let target = Target::vertex(&upstream.base(), VEO, &[]);
        let error = poll(&target, &job()).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, true),
            "{operation}"
        );
    }
}

#[tokio::test]
async fn video_poll_reads_a_missing_operation_as_not_found() {
    let upstream = Upstream::start(Reply::json(404, &json!({"error": {"code": 404}}))).await;
    let target = Target::vertex(&upstream.base(), VEO, &[]);
    assert!(matches!(
        poll(&target, &job()).await.unwrap(),
        JobPoll::NotFound
    ));
}

#[tokio::test]
async fn video_poll_refuses_a_job_reference_it_did_not_write() {
    let upstream = Upstream::start(Reply::json(200, &json!({"done": false}))).await;
    let target = Target::vertex(&upstream.base(), VEO, &[]);
    for reference in [
        "garbage".to_owned(),
        format!("9|1280x720|{OPERATION}"),
        format!("8|1280x720|gs://bucket/{OPERATION}"),
    ] {
        let error = poll(&target, &ProviderJobRef::new(reference.clone()))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{reference}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn video_content_is_the_clip_the_operation_carries() {
    let upstream = Upstream::start(Reply::json(
        200,
        &json!({"done": true, "response": {"videos": [{"bytesBase64Encoded": "AQID"}]}}),
    ))
    .await;
    let target = Target::vertex(&upstream.base(), VEO, &[]);
    assert_eq!(content(&target, &job()).await.unwrap(), vec![1, 2, 3]);
    assert_eq!(
        upstream.only_request().path,
        format!("{VEO_PATH}:fetchPredictOperation")
    );
}

#[tokio::test]
async fn video_content_never_follows_a_storage_address_the_upstream_names() {
    let upstream = Upstream::start(Reply::json(
        200,
        &json!({"done": true, "response": {"videos": [{"gcsUri": "gs://elsewhere/x.mp4"}]}}),
    ))
    .await;
    let target = Target::vertex(&upstream.base(), VEO, &[]);
    assert!(content(&target, &job()).await.is_err());
    assert_eq!(upstream.requests(), 1);
}

#[tokio::test]
async fn a_finished_video_is_billed_for_the_requested_seconds_at_its_resolution() {
    let target = Target::vertex("http://127.0.0.1:1", VEO, &[]);
    let (view, creds) = (target.view(), bearer());
    let status = video::Video {
        id: "op-1".to_owned(),
        status: "completed".to_owned(),
        object: None,
        model: None,
        size: Some("1280x720".to_owned()),
        seconds: Some("8".to_owned()),
        progress: None,
        completed_at: litellm_protocol::Nullable::Absent,
        extra: litellm_protocol::Extra::default(),
    };
    let usage =
        VideoProvider::finalize(&VertexAdapter::new(deps()), &view, &creds, &job(), &status)
            .await
            .unwrap();
    assert_eq!(usage.requests, 1);
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::VideoOutSeconds {
                resolution: VideoResolution::new("720p")
            })
            .unwrap()
            .value(),
        "8".parse().unwrap()
    );
}

#[tokio::test]
async fn video_jobs_cannot_be_cancelled() {
    let target = Target::vertex("http://127.0.0.1:1", VEO, &[]);
    let (view, creds) = (target.view(), bearer());
    let error = VideoProvider::cancel(&VertexAdapter::new(deps()), &view, &creds, &job())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert_eq!(error.status, Some(501));
}

// ---- Cloud Storage files, batches and tuning ----

const BUCKET: &str = "bkt-test";
const JOBS: &str = "/v1/projects/proj-1/locations/us-central1/batchPredictionJobs";
const TUNING: &str = "/v1/projects/proj-1/locations/us-central1/tuningJobs";
const FLASH: &str = "gemini-2.5-flash";
const INPUT_OBJECT: &str = "litellm/files/01input";
const TRAINING_OBJECT: &str = "litellm/files/01training";
const VALIDATION_OBJECT: &str = "litellm/files/01validation";
const BATCH_ID: &str = "01k0000000000000000000abcd";

fn gcs_target(base: &str, model: &str) -> Target {
    Target::vertex(base, model, &[("gcs_bucket", BUCKET)])
}

fn encoded(object: &str) -> String {
    object.replace('/', "%2F").replace(':', "%3A")
}

fn text_reply(body: &str) -> Reply {
    Reply {
        status: 200,
        content_type: "application/octet-stream",
        body: body.to_owned(),
        headers: Vec::new(),
    }
}

fn status_reply(status: u16) -> Reply {
    Reply {
        status,
        content_type: "application/json",
        body: String::new(),
        headers: Vec::new(),
    }
}

fn route(method: &'static str, path: &str, query: Option<&'static str>, reply: Reply) -> Route {
    Route {
        method,
        path: path.to_owned(),
        query,
        reply,
    }
}

fn object_path(object: &str) -> String {
    format!("/storage/v1/b/{BUCKET}/o/{}", encoded(object))
}

fn media(object: &str, body: &str) -> Route {
    route(
        "GET",
        &object_path(object),
        Some("alt=media"),
        text_reply(body),
    )
}

fn upload(query: &'static str) -> Route {
    route(
        "POST",
        &format!("/upload/storage/v1/b/{BUCKET}/o"),
        Some(query),
        Reply::json(200, &json!({"size": "10"})),
    )
}

fn listing(id: &str, names: &[&str]) -> Route {
    let items: Vec<Value> = names.iter().map(|name| json!({"name": name})).collect();
    route(
        "GET",
        &format!("/storage/v1/b/{BUCKET}/o"),
        Some(Box::leak(
            format!("prefix=litellm%2Fbatch-out%2F{id}%2F").into_boxed_str(),
        )),
        Reply::json(200, &json!({"items": items})),
    )
}

fn seen(upstream: &Upstream) -> Vec<Captured> {
    upstream
        .seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

fn mutating(upstream: &Upstream) -> Vec<(String, String)> {
    seen(upstream)
        .into_iter()
        .filter(|request| request.method != "GET")
        .map(|request| (request.method, request.path))
        .collect()
}

fn upload_part(field: &str, data: &str) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some("in.jsonl".to_owned()),
        content_type: None,
        body: futures_util::stream::once(std::future::ready(Ok(bytes::Bytes::from(
            data.to_owned(),
        ))))
        .boxed(),
    }
}

fn upload_request(fields: Value, parts: Vec<UploadPart>) -> Upload<files::CreateRequest> {
    Upload {
        fields: serde_json::from_value(fields).unwrap(),
        files: parts,
    }
}

async fn create_file(
    target: &Target,
    request: Upload<files::CreateRequest>,
) -> Result<Created<files::File>, UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    FilesProvider::create_on(
        &VertexAdapter::new(deps()),
        call(request, &view, &creds, &span),
    )
    .await
}

fn ref_of(object: &str) -> ProviderResourceRef {
    ProviderResourceRef::new(object)
}

async fn get_file(target: &Target, object: &str) -> Result<files::File, UpstreamError> {
    let (view, creds) = (target.view(), bearer());
    FilesProvider::get_on(&VertexAdapter::new(deps()), &view, &creds, &ref_of(object)).await
}

async fn delete_file(target: &Target, object: &str) -> Result<DeleteOutcome, UpstreamError> {
    let (view, creds) = (target.view(), bearer());
    FilesProvider::delete_on(&VertexAdapter::new(deps()), &view, &creds, &ref_of(object)).await
}

async fn file_text(target: &Target, object: &str) -> Result<String, UpstreamError> {
    let (view, creds) = (target.view(), bearer());
    let mut stream =
        FilesProvider::content_on(&VertexAdapter::new(deps()), &view, &creds, &ref_of(object))
            .await?;
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        out.extend_from_slice(&chunk?);
    }
    Ok(String::from_utf8(out).unwrap())
}

fn upload_name(request: &Captured) -> String {
    url::form_urlencoded::parse(request.query.as_deref().unwrap().as_bytes())
        .find(|(name, _)| name == "name")
        .map(|(_, value)| value.into_owned())
        .unwrap()
}

#[tokio::test]
async fn a_file_is_uploaded_to_an_object_the_gateway_names_in_the_deployments_bucket() {
    let upstream = Upstream::routed(vec![upload("uploadType=media")]).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let request = upload_request(
        json!({"purpose": "batch"}),
        vec![upload_part("file", "{\"a\":1}\n")],
    );
    let created = create_file(&target, request).await.unwrap();
    let sent = only(&upstream);
    assert_eq!(sent.method, "POST");
    assert_eq!(sent.path, format!("/upload/storage/v1/b/{BUCKET}/o"));
    assert_eq!(sent.raw, "{\"a\":1}\n");
    assert_eq!(
        sent.headers["content-type"].to_str().unwrap(),
        "application/octet-stream"
    );
    assert_eq!(
        sent.headers["authorization"].to_str().unwrap(),
        format!("Bearer {TOKEN}")
    );
    let object = created.reference.expose().to_owned();
    assert!(object.starts_with("litellm/files/"), "{object}");
    assert_eq!(upload_name(&sent), object);
    assert!(sent.query.as_deref().unwrap().contains("uploadType=media"));
    assert_eq!(created.view.id, object.rsplit('/').next().unwrap());
    assert_eq!(created.view.bytes, Some(10));
    assert_eq!(created.view.filename.as_deref(), Some("in.jsonl"));
    assert_eq!(created.view.purpose.as_deref(), Some("batch"));
}

fn only(upstream: &Upstream) -> Captured {
    upstream.only_request()
}

#[tokio::test]
async fn an_upload_that_cannot_be_stored_as_asked_is_refused_before_anything_is_sent() {
    let upstream = Upstream::routed(vec![upload("uploadType=media")]).await;
    let refused = (UpstreamErrorClass::BadRequest, false);
    let target = gcs_target(&upstream.base(), FLASH);
    let cases = [
        upload_request(
            json!({"purpose": "assistants"}),
            vec![upload_part("file", "x")],
        ),
        upload_request(
            json!({"purpose": "batch", "expires_after": {"anchor": "created_at", "seconds": 3600}}),
            vec![upload_part("file", "x")],
        ),
        upload_request(
            json!({"purpose": "batch", "other": 1}),
            vec![upload_part("file", "x")],
        ),
        upload_request(
            json!({"purpose": "batch"}),
            vec![upload_part("attachment", "x")],
        ),
        upload_request(json!({"purpose": "batch"}), Vec::new()),
        upload_request(
            json!({"purpose": "batch"}),
            vec![upload_part("file", "x"), upload_part("file", "y")],
        ),
    ];
    for request in cases {
        let error = create_file(&target, request).await.unwrap_err();
        assert_eq!(unsent(&error), refused);
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn a_deployment_without_a_valid_bucket_cannot_hold_files() {
    let upstream = Upstream::routed(vec![upload("uploadType=media")]).await;
    let none = Target::vertex(&upstream.base(), FLASH, &[]);
    let request = || upload_request(json!({"purpose": "batch"}), vec![upload_part("file", "x")]);
    let error = create_file(&none, request()).await.unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    for bucket in ["ab", "Upper-Case", "-leading", "has space", "gs://x", "a/b"] {
        let target = Target::vertex(&upstream.base(), FLASH, &[("gcs_bucket", bucket)]);
        let error = create_file(&target, request()).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{bucket}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn a_file_reference_outside_the_gateways_files_is_never_sent_upstream() {
    let upstream = Upstream::routed(Vec::new()).await;
    let target = gcs_target(&upstream.base(), FLASH);
    for object in [
        "gs://other-bucket/litellm/files/x",
        "other/files/x",
        "litellm/files/../batch-out/x",
        "litellm/files//x",
        "litellm/files/x y",
        "litellm/batch-in/x.jsonl",
        "",
    ] {
        let error = get_file(&target, object).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{object}"
        );
        let error = delete_file(&target, object).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{object}"
        );
        let error = file_text(&target, object).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{object}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn a_file_is_read_sized_and_deleted_through_its_object() {
    let object = "litellm/files/01abc";
    let upstream = Upstream::routed(vec![
        media(object, "line\n"),
        route(
            "GET",
            &object_path(object),
            None,
            Reply::json(200, &json!({"name": object, "size": "42"})),
        ),
        route("DELETE", &object_path(object), None, status_reply(204)),
    ])
    .await;
    let target = gcs_target(&upstream.base(), FLASH);
    let view = get_file(&target, object).await.unwrap();
    assert_eq!((view.id.as_str(), view.bytes), ("01abc", Some(42)));
    assert_eq!(file_text(&target, object).await.unwrap(), "line\n");
    assert_eq!(
        delete_file(&target, object).await.unwrap(),
        DeleteOutcome::Deleted
    );
    let sent = seen(&upstream);
    assert_eq!(sent.len(), 3);
    assert_eq!(sent[1].query.as_deref(), Some("alt=media"));
    assert_eq!(sent[2].method, "DELETE");
}

#[tokio::test]
async fn a_missing_object_is_not_found_or_already_gone() {
    let upstream = Upstream::routed(Vec::new()).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let error = get_file(&target, "litellm/files/gone").await.unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::NotFound);
    assert_eq!(
        delete_file(&target, "litellm/files/gone").await.unwrap(),
        DeleteOutcome::AlreadyGone
    );
}

#[test]
fn storage_requests_go_to_googles_storage_host_only_for_a_google_vertex_endpoint() {
    use litellm_infra_providers_google::gcs::object_url;
    let host_of = |base: &str| {
        let target = gcs_target(base, FLASH);
        let url = object_url(&target.view(), "litellm/files/a:b", true).unwrap();
        format!(
            "{}{}?{}",
            url.host_str().unwrap(),
            url.path(),
            url.query().unwrap()
        )
    };
    assert_eq!(
        host_of("https://us-central1-aiplatform.googleapis.com"),
        format!("storage.googleapis.com/storage/v1/b/{BUCKET}/o/litellm%2Ffiles%2Fa%3Ab?alt=media")
    );
    assert_eq!(
        host_of("https://proxy.example.com"),
        format!("proxy.example.com/storage/v1/b/{BUCKET}/o/litellm%2Ffiles%2Fa%3Ab?alt=media")
    );
}

fn input_line(custom_id: &str, content: &str) -> String {
    json!({
        "custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions",
        "body": {"model": "client", "messages": [{"role": "user", "content": content}]}
    })
    .to_string()
}

fn batch_request(input: &str) -> batches::CreateRequest {
    serde_json::from_value(json!({
        "input_file_id": input, "endpoint": "/v1/chat/completions", "completion_window": "24h"
    }))
    .unwrap()
}

async fn submit_batch(
    target: &Target,
    request: batches::CreateRequest,
) -> Result<ProviderJobRef, UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    BatchesProvider::submit(
        &VertexAdapter::new(deps()),
        call(request, &view, &creds, &span),
    )
    .await
}

fn batch_job(name_id: &str) -> ProviderJobRef {
    ProviderJobRef::new(format!(
        "{BATCH_ID}|projects/proj-1/locations/us-central1/batchPredictionJobs/{name_id}"
    ))
}

fn submit_routes(input: &str) -> Vec<Route> {
    vec![
        media(INPUT_OBJECT, input),
        upload(".jsonl"),
        upload(".ids.json"),
        route(
            "POST",
            JOBS,
            None,
            Reply::json(
                200,
                &json!({"name": "projects/proj-1/locations/us-central1/batchPredictionJobs/77"}),
            ),
        ),
    ]
}

#[tokio::test]
async fn a_batch_is_translated_staged_and_created_with_gcs_input_and_output() {
    let input = format!(
        "{}\n\n{}\n",
        input_line("first", "hi"),
        input_line("second", "yo")
    );
    let upstream = Upstream::routed(submit_routes(&input)).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let job = submit_batch(&target, batch_request(INPUT_OBJECT))
        .await
        .unwrap();
    let sent = seen(&upstream);
    let staged: Vec<&Captured> = sent
        .iter()
        .filter(|request| request.path.starts_with("/upload"))
        .collect();
    let (jsonl, ids) = (staged[0], staged[1]);
    let id = job.expose().split('|').next().unwrap().to_owned();
    assert_eq!(id.len(), 26);
    assert_eq!(upload_name(jsonl), format!("litellm/batch-in/{id}.jsonl"));
    assert_eq!(upload_name(ids), format!("litellm/batch-in/{id}.ids.json"));
    assert_eq!(
        serde_json::from_str::<Value>(&ids.raw).unwrap(),
        json!(["first", "second"])
    );
    let rows: Vec<Value> = jsonl
        .raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        rows,
        vec![
            json!({"request": {
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "labels": {"litellm_row": "0"}
            }}),
            json!({"request": {
                "contents": [{"role": "user", "parts": [{"text": "yo"}]}],
                "labels": {"litellm_row": "1"}
            }}),
        ]
    );
    let created = sent.last().unwrap();
    assert_eq!(created.path, JOBS);
    assert_eq!(
        created.body,
        json!({
            "displayName": format!("litellm-{id}"),
            "model": "publishers/google/models/gemini-2.5-flash",
            "inputConfig": {
                "instancesFormat": "jsonl",
                "gcsSource": {"uris": [format!("gs://{BUCKET}/litellm/batch-in/{id}.jsonl")]}
            },
            "outputConfig": {
                "predictionsFormat": "jsonl",
                "gcsDestination": {
                    "outputUriPrefix": format!("gs://{BUCKET}/litellm/batch-out/{id}/")
                }
            }
        })
    );
    assert_eq!(
        job.expose(),
        format!("{id}|projects/proj-1/locations/us-central1/batchPredictionJobs/77")
    );
}

#[tokio::test]
async fn a_batch_that_cannot_be_expressed_creates_nothing() {
    let good = input_line("a", "hi");
    let bad_lines = [
        String::new(),
        "not json".to_owned(),
        format!("{good}\n{good}"),
        input_line("", "hi"),
        json!({"custom_id": "a", "method": "GET", "url": "/v1/chat/completions", "body": {}})
            .to_string(),
        json!({"custom_id": "a", "method": "POST", "url": "/v1/embeddings",
            "body": {"model": "m", "input": "x"}})
        .to_string(),
        json!({"custom_id": "a", "method": "POST", "url": "/v1/chat/completions",
            "body": {"model": "m", "stream": true, "messages": [{"role": "user", "content": "x"}]}})
        .to_string(),
        json!({"custom_id": "a", "method": "POST", "url": "/v1/chat/completions",
            "body": {"model": "m"}})
        .to_string(),
    ];
    for input in bad_lines {
        let upstream = Upstream::routed(submit_routes(&input)).await;
        let target = gcs_target(&upstream.base(), FLASH);
        let error = submit_batch(&target, batch_request(INPUT_OBJECT))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{input}"
        );
        assert!(mutating(&upstream).is_empty(), "{input}");
    }
}

#[tokio::test]
async fn a_batch_request_the_deployment_cannot_serve_is_refused_before_anything_is_sent() {
    let upstream = Upstream::routed(submit_routes(&input_line("a", "hi"))).await;
    let refused = (UpstreamErrorClass::BadRequest, false);
    let target = gcs_target(&upstream.base(), FLASH);
    let mut cases: Vec<batches::CreateRequest> = vec![
        batch_request("gs://other-bucket/litellm/files/x"),
        batch_request("litellm/batch-out/01k0000000000000000000abcd"),
        batch_request("litellm/files/../x"),
        batch_request(""),
    ];
    for patch in [
        json!({"endpoint": "/v1/embeddings"}),
        json!({"metadata": {"k": "v"}}),
        json!({"output_expires_after": {"anchor": "created_at", "seconds": 3600}}),
        json!({"unknown": 1}),
    ] {
        let mut body = json!({
            "input_file_id": INPUT_OBJECT, "endpoint": "/v1/chat/completions",
            "completion_window": "24h"
        });
        body.as_object_mut()
            .unwrap()
            .extend(patch.as_object().unwrap().clone());
        cases.push(serde_json::from_value(body).unwrap());
    }
    for request in cases {
        let error = submit_batch(&target, request).await.unwrap_err();
        assert_eq!(unsent(&error), refused);
    }
    let other_model = gcs_target(&upstream.base(), "veo-3.1-generate-001");
    let error = submit_batch(&other_model, batch_request(INPUT_OBJECT))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), refused);
    let claude = Target::vertex(
        &upstream.base(),
        FLASH,
        &[("gcs_bucket", BUCKET), ("publisher", "anthropic")],
    );
    let error = submit_batch(&claude, batch_request(INPUT_OBJECT))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), refused);
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn a_batch_the_upstream_refuses_leaves_no_staged_input_behind() {
    let mut routes = submit_routes(&input_line("a", "hi"));
    routes.retain(|route| route.path != JOBS);
    routes.push(route(
        "POST",
        JOBS,
        None,
        Reply::json(500, &json!({"error": {"code": 500}})),
    ));
    routes.push(route(
        "DELETE",
        &object_path("litellm/batch-in/x"),
        None,
        status_reply(204),
    ));
    let upstream = Upstream::routed(routes).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let error = submit_batch(&target, batch_request(INPUT_OBJECT))
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
    let removed: Vec<String> = mutating(&upstream)
        .into_iter()
        .filter(|(method, _)| method == "DELETE")
        .map(|(_, path)| path)
        .collect();
    assert_eq!(removed.len(), 2);
    assert!(
        removed
            .iter()
            .all(|path| path.contains("litellm%2Fbatch-in%2F"))
    );
}

#[tokio::test]
async fn a_job_name_outside_the_deployments_project_is_not_followed() {
    let mut routes = submit_routes(&input_line("a", "hi"));
    routes.retain(|route| route.path != JOBS);
    routes.push(route(
        "POST",
        JOBS,
        None,
        Reply::json(
            200,
            &json!({"name": "projects/other/locations/us-central1/batchPredictionJobs/77"}),
        ),
    ));
    let upstream = Upstream::routed(routes).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let error = submit_batch(&target, batch_request(INPUT_OBJECT))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

async fn poll_batch(
    target: &Target,
    job: &ProviderJobRef,
) -> Result<JobPoll<batches::Batch>, UpstreamError> {
    let (view, creds) = (target.view(), bearer());
    BatchesProvider::poll(&VertexAdapter::new(deps()), &view, &creds, job).await
}

fn job_reply(state: &str, extra: Value) -> Reply {
    let mut body = json!({"state": state});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    Reply::json(200, &body)
}

#[tokio::test]
async fn a_batch_job_state_maps_to_the_batch_status_and_its_end() {
    let cases = [
        ("JOB_STATE_PENDING", "in_progress", None),
        ("JOB_STATE_RUNNING", "in_progress", None),
        ("JOB_STATE_CANCELLING", "cancelling", None),
        (
            "JOB_STATE_SUCCEEDED",
            "completed",
            Some(JobTerminal::Completed),
        ),
        (
            "JOB_STATE_PARTIALLY_SUCCEEDED",
            "completed",
            Some(JobTerminal::Completed),
        ),
        ("JOB_STATE_FAILED", "failed", Some(JobTerminal::Failed)),
        (
            "JOB_STATE_CANCELLED",
            "cancelled",
            Some(JobTerminal::Cancelled),
        ),
        ("JOB_STATE_EXPIRED", "expired", Some(JobTerminal::Expired)),
    ];
    for (state, literal, terminal) in cases {
        let upstream = Upstream::routed(vec![route(
            "GET",
            &format!("{JOBS}/77"),
            None,
            job_reply(state, json!({})),
        )])
        .await;
        let target = gcs_target(&upstream.base(), FLASH);
        let (status, ended) = match poll_batch(&target, &batch_job("77")).await.unwrap() {
            JobPoll::Running(status) => (status, None),
            JobPoll::Terminal(status, ended) => (status, Some(ended)),
            JobPoll::NotFound => panic!("{state}"),
        };
        assert_eq!(
            (status.status.as_str(), ended),
            (literal, terminal),
            "{state}"
        );
        assert_eq!(status.id, BATCH_ID);
    }
}

#[tokio::test]
async fn a_finished_batch_names_its_output_and_error_files_and_counts_its_rows() {
    let reply = job_reply(
        "JOB_STATE_SUCCEEDED",
        json!({
            "completionStats": {"successfulCount": "3", "failedCount": "1", "incompleteCount": "0"},
            "outputInfo": {"gcsOutputDirectory":
                format!("gs://{BUCKET}/litellm/batch-out/{BATCH_ID}/prediction-model-2026-11-12T10:20:30Z")}
        }),
    );
    let upstream = Upstream::routed(vec![route("GET", &format!("{JOBS}/77"), None, reply)]).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let JobPoll::Terminal(status, JobTerminal::Completed) =
        poll_batch(&target, &batch_job("77")).await.unwrap()
    else {
        panic!("succeeded ends the job");
    };
    assert_eq!(
        status.output_file_id.value().map(String::as_str),
        Some(format!("litellm/batch-out/{BATCH_ID}").as_str())
    );
    assert_eq!(
        status.error_file_id.value().map(String::as_str),
        Some(format!("litellm/batch-error/{BATCH_ID}").as_str())
    );
    let counts = status.request_counts.unwrap();
    assert_eq!((counts.total, counts.completed, counts.failed), (4, 3, 1));
}

#[tokio::test]
async fn a_batch_that_stopped_names_its_output_only_when_rows_were_completed() {
    let cases = [
        ("JOB_STATE_CANCELLED", "2", true),
        ("JOB_STATE_FAILED", "2", true),
        ("JOB_STATE_FAILED", "0", false),
        ("JOB_STATE_EXPIRED", "0", false),
        ("JOB_STATE_RUNNING", "2", false),
    ];
    for (state, successful, has_output) in cases {
        let reply = job_reply(
            state,
            json!({"completionStats": {"successfulCount": successful}}),
        );
        let upstream =
            Upstream::routed(vec![route("GET", &format!("{JOBS}/77"), None, reply)]).await;
        let target = gcs_target(&upstream.base(), FLASH);
        let status = match poll_batch(&target, &batch_job("77")).await.unwrap() {
            JobPoll::Running(status) | JobPoll::Terminal(status, _) => status,
            JobPoll::NotFound => panic!("{state}"),
        };
        assert_eq!(
            status.output_file_id.value().is_some(),
            has_output,
            "{state} {successful}"
        );
        assert!(status.error_file_id.value().is_none(), "{state}");
    }
}

#[tokio::test]
async fn a_batch_poll_fails_closed_on_what_it_cannot_read_or_trust() {
    let outside = job_reply(
        "JOB_STATE_SUCCEEDED",
        json!({"outputInfo": {"gcsOutputDirectory": "gs://elsewhere/litellm/batch-out/x/"}}),
    );
    let garbled = job_reply(
        "JOB_STATE_SUCCEEDED",
        json!({"completionStats": {"successfulCount": "many"}}),
    );
    for reply in [outside, garbled, Reply::json(200, &json!({}))] {
        let upstream =
            Upstream::routed(vec![route("GET", &format!("{JOBS}/77"), None, reply)]).await;
        let target = gcs_target(&upstream.base(), FLASH);
        let error = poll_batch(&target, &batch_job("77")).await.unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    }
    let upstream = Upstream::routed(Vec::new()).await;
    let target = gcs_target(&upstream.base(), FLASH);
    assert!(matches!(
        poll_batch(&target, &batch_job("77")).await.unwrap(),
        JobPoll::NotFound
    ));
    for reference in [
        "garbage".to_owned(),
        format!("{BATCH_ID}|projects/other/locations/us-central1/batchPredictionJobs/77"),
        format!("{BATCH_ID}|projects/proj-1/locations/europe-west4/batchPredictionJobs/77"),
        format!("{BATCH_ID}|projects/proj-1/locations/us-central1/tuningJobs/77"),
        format!("SHORT|projects/proj-1/locations/us-central1/batchPredictionJobs/77"),
    ] {
        let error = poll_batch(&target, &ProviderJobRef::new(reference.clone()))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{reference}"
        );
    }
}

#[tokio::test]
async fn a_batch_cancel_reads_a_finished_job_as_already_terminal() {
    for (status, ack) in [
        (200, Some(CancelAck::Accepted)),
        (409, Some(CancelAck::AlreadyTerminal)),
        (400, Some(CancelAck::AlreadyTerminal)),
        (500, None),
    ] {
        let upstream = Upstream::routed(vec![route(
            "POST",
            &format!("{JOBS}/77:cancel"),
            None,
            Reply {
                body: "{}".to_owned(),
                ..status_reply(status)
            },
        )])
        .await;
        let target = gcs_target(&upstream.base(), FLASH);
        let (view, creds) = (target.view(), bearer());
        let outcome =
            BatchesProvider::cancel(&VertexAdapter::new(deps()), &view, &creds, &batch_job("77"))
                .await;
        assert_eq!(outcome.ok(), ack, "{status}");
    }
}

fn answer_row(
    index: u32,
    prompt: u32,
    cached: u32,
    candidates: u32,
    thoughts: u32,
    tool: u32,
    text: &str,
) -> Value {
    json!({
        "status": "",
        "processed_time": "2026-11-12T10:21:00Z",
        "request": {"contents": [], "labels": {"litellm_row": index.to_string()}},
        "response": {
            "candidates": [{"content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP", "index": 0}],
            "usageMetadata": {
                "promptTokenCount": prompt, "cachedContentTokenCount": cached,
                "candidatesTokenCount": candidates, "thoughtsTokenCount": thoughts,
                "toolUsePromptTokenCount": tool, "totalTokenCount": 0
            },
            "modelVersion": "gemini-2.5-flash"
        }
    })
}

fn failed_row(index: u32) -> Value {
    json!({
        "status": "{\"error\":{\"code\":400,\"message\":\"secret upstream detail\"}}",
        "processed_time": "2026-11-12T10:21:00Z",
        "request": {"contents": [], "labels": {"litellm_row": index.to_string()}},
        "response": {}
    })
}

fn jsonl(rows: &[Value]) -> String {
    rows.iter().map(|row| format!("{row}\n")).collect()
}

fn output_routes(rows_by_object: &[(&str, String)]) -> Vec<Route> {
    let dir = format!("litellm/batch-out/{BATCH_ID}/prediction-model-2026-11-12T10:20:30.123456Z");
    let names: Vec<String> = rows_by_object
        .iter()
        .map(|(name, _)| format!("{dir}/{name}"))
        .collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut routes = vec![listing(BATCH_ID, &refs)];
    routes.extend(
        rows_by_object
            .iter()
            .zip(&names)
            .map(|((_, body), name)| media(name, body)),
    );
    routes.push(media(
        &format!("litellm/batch-in/{BATCH_ID}.ids.json"),
        &json!(["first", "second", "third", "fourth"]).to_string(),
    ));
    routes
}

#[tokio::test]
async fn a_batchs_usage_is_the_sum_of_its_answered_rows() {
    let mut answered_and_failed = answer_row(1, 100, 0, 100, 0, 0, "z");
    answered_and_failed["status"] = json!("boom");
    let rows = vec![
        answer_row(0, 10, 4, 5, 7, 3, "a"),
        failed_row(1),
        answered_and_failed,
        answer_row(2, 10, 4, 5, 7, 3, "b"),
        json!({"status": "", "request": {"labels": {"litellm_row": "3"}},
            "response": {"candidates": [{"content": {"role": "model", "parts": [{"text": "c"}]},
                "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 1, "cachedContentTokenCount": 2}}}),
    ];
    let upstream = Upstream::routed(output_routes(&[
        ("predictions_00001.jsonl", jsonl(&rows[..3])),
        ("predictions_00002.jsonl", jsonl(&rows[3..])),
        ("notes.txt", "ignored".to_owned()),
    ]))
    .await;
    let target = gcs_target(&upstream.base(), FLASH);
    let (view, creds) = (target.view(), bearer());
    let status: batches::Batch =
        serde_json::from_value(json!({"id": "x", "status": "completed"})).unwrap();
    let usage = BatchesProvider::finalize(
        &VertexAdapter::new(deps()),
        &view,
        &creds,
        &batch_job("77"),
        &status,
    )
    .await
    .unwrap();
    assert_eq!(usage.requests, 3);
    assert_eq!(usage.input_uncached, 18);
    assert_eq!(usage.cache_read, 8);
    assert_eq!(usage.output_text, 10);
    assert_eq!(usage.output_reasoning, 14);
    assert_eq!(
        usage.service_tier,
        litellm_domain::usage::ServiceTier::Batch
    );
    let read: Vec<String> = seen(&upstream)
        .into_iter()
        .filter(|request| request.query.as_deref() == Some("alt=media"))
        .map(|request| request.path)
        .collect();
    assert_eq!(read.len(), 2);
}

async fn output_view(target: &Target, view: &str) -> Result<String, UpstreamError> {
    file_text(target, &format!("{view}{BATCH_ID}")).await
}

#[tokio::test]
async fn the_output_file_has_the_chat_answers_under_their_custom_ids_whatever_the_row_order() {
    let rows = vec![
        answer_row(1, 10, 0, 5, 0, 0, "second answer"),
        failed_row(2),
        answer_row(0, 10, 0, 5, 0, 0, "first answer"),
    ];
    let upstream =
        Upstream::routed(output_routes(&[("predictions_00001.jsonl", jsonl(&rows))])).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let text = output_view(&target, "litellm/batch-out/").await.unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let summary: Vec<(String, u64, String)> = lines
        .iter()
        .map(|line| {
            (
                line["custom_id"].as_str().unwrap().to_owned(),
                line["response"]["status_code"].as_u64().unwrap(),
                line["response"]["body"]["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            ("second".to_owned(), 200, "second answer".to_owned()),
            ("first".to_owned(), 200, "first answer".to_owned()),
        ]
    );
    assert!(lines.iter().all(|line| line["error"].is_null()));
    assert!(
        lines
            .iter()
            .all(|line| line["id"].as_str().unwrap().starts_with("batch_req_"))
    );
}

#[tokio::test]
async fn the_error_file_names_the_failed_rows_without_the_upstreams_message() {
    let rows = vec![answer_row(0, 1, 0, 1, 0, 0, "ok"), failed_row(2)];
    let upstream =
        Upstream::routed(output_routes(&[("predictions_00001.jsonl", jsonl(&rows))])).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let text = output_view(&target, "litellm/batch-error/").await.unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["custom_id"], json!("third"));
    assert!(lines[0]["response"].is_null());
    assert_eq!(lines[0]["error"]["code"], json!("upstream_error"));
    assert!(!text.contains("secret upstream detail"));
}

#[tokio::test]
async fn an_output_row_that_cannot_be_tied_to_its_input_row_fails_the_read() {
    let unlabelled =
        json!({"status": "", "request": {"contents": []}, "response": {"candidates": []}});
    let out_of_range = answer_row(9, 1, 0, 1, 0, 0, "x");
    for row in [unlabelled, out_of_range] {
        let upstream =
            Upstream::routed(output_routes(&[("predictions_00001.jsonl", jsonl(&[row]))])).await;
        let target = gcs_target(&upstream.base(), FLASH);
        let error = output_view(&target, "litellm/batch-out/")
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    }
}

#[tokio::test]
async fn a_listed_object_outside_the_gateways_prefix_is_never_read() {
    let routes = vec![
        listing(BATCH_ID, &["other/x.jsonl"]),
        media(&format!("litellm/batch-in/{BATCH_ID}.ids.json"), "[\"a\"]"),
    ];
    let upstream = Upstream::routed(routes).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let error = output_view(&target, "litellm/batch-out/")
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    assert!(
        seen(&upstream)
            .iter()
            .all(|request| !request.path.contains("other"))
    );
}

#[tokio::test]
async fn deleting_the_output_file_removes_the_output_objects_and_the_error_file_is_a_view() {
    let dir = format!("litellm/batch-out/{BATCH_ID}/run-1");
    let names = [
        format!("{dir}/predictions_00001.jsonl"),
        format!("{dir}/predictions_00002.jsonl"),
    ];
    let mut routes = vec![listing(
        BATCH_ID,
        &names.iter().map(String::as_str).collect::<Vec<_>>(),
    )];
    routes.extend(
        names
            .iter()
            .map(|name| route("DELETE", &object_path(name), None, status_reply(204))),
    );
    let upstream = Upstream::routed(routes).await;
    let target = gcs_target(&upstream.base(), FLASH);
    assert_eq!(
        delete_file(&target, &format!("litellm/batch-out/{BATCH_ID}"))
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    assert_eq!(mutating(&upstream).len(), 2);
    assert_eq!(
        delete_file(&target, &format!("litellm/batch-error/{BATCH_ID}"))
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    assert_eq!(mutating(&upstream).len(), 2);
}

// ---- Tuning ----

fn tuning_name(id: &str) -> String {
    format!("projects/proj-1/locations/us-central1/tuningJobs/{id}")
}

fn tuning_job(epochs: &str, id: &str) -> ProviderJobRef {
    ProviderJobRef::new(format!("{epochs}|{}", tuning_name(id)))
}

fn tuning_request(patch: Value) -> fine_tuning::CreateRequest {
    let mut body = json!({"model": "client", "training_file": TRAINING_OBJECT});
    body.as_object_mut()
        .unwrap()
        .extend(patch.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

fn training_line(system: Option<&str>, user: &str, assistant: &str) -> String {
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(json!({"role": "system", "content": system}));
    }
    messages.push(json!({"role": "user", "content": user}));
    messages.push(json!({"role": "assistant", "content": assistant}));
    json!({"messages": messages}).to_string()
}

fn tuning_routes(training: &str) -> Vec<Route> {
    vec![
        media(TRAINING_OBJECT, training),
        media(VALIDATION_OBJECT, training),
        upload("-training.jsonl"),
        upload("-validation.jsonl"),
        route(
            "POST",
            TUNING,
            None,
            Reply::json(200, &json!({"name": tuning_name("55")})),
        ),
    ]
}

async fn submit_tuning(
    target: &Target,
    request: fine_tuning::CreateRequest,
) -> Result<ProviderJobRef, UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    FineTuningProvider::submit(
        &VertexAdapter::new(deps()),
        call(request, &view, &creds, &span),
    )
    .await
}

#[tokio::test]
async fn a_tuning_job_is_staged_translated_and_created_with_the_requested_hyperparameters() {
    let training = format!("{}\n", training_line(Some("be brief"), "q", "a"));
    let upstream = Upstream::routed(tuning_routes(&training)).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let request = tuning_request(json!({
        "validation_file": VALIDATION_OBJECT, "suffix": "my-model",
        "hyperparameters": {"n_epochs": 3, "learning_rate_multiplier": 0.5, "batch_size": "auto"}
    }));
    let job = submit_tuning(&target, request).await.unwrap();
    let sent = seen(&upstream);
    let staged: Vec<&Captured> = sent
        .iter()
        .filter(|r| r.path.starts_with("/upload"))
        .collect();
    let id = upload_name(staged[0])
        .strip_prefix("litellm/ft-in/")
        .and_then(|rest| rest.strip_suffix("-training.jsonl"))
        .unwrap()
        .to_owned();
    assert_eq!(
        upload_name(staged[1]),
        format!("litellm/ft-in/{id}-validation.jsonl")
    );
    let example: Value = serde_json::from_str(staged[0].raw.trim()).unwrap();
    assert_eq!(
        example,
        json!({
            "systemInstruction": {"parts": [{"text": "be brief"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "q"}]},
                {"role": "model", "parts": [{"text": "a"}]}
            ]
        })
    );
    assert_eq!(
        sent.last().unwrap().body,
        json!({
            "baseModel": FLASH,
            "supervisedTuningSpec": {
                "trainingDatasetUri": format!("gs://{BUCKET}/litellm/ft-in/{id}-training.jsonl"),
                "validationDatasetUri": format!("gs://{BUCKET}/litellm/ft-in/{id}-validation.jsonl"),
                "hyperParameters": {"epochCount": 3, "learningRateMultiplier": 0.5}
            },
            "tunedModelDisplayName": "my-model"
        })
    );
    assert_eq!(job.expose(), format!("3|{}", tuning_name("55")));
}

#[tokio::test]
async fn a_tuning_job_without_hyperparameters_leaves_them_to_the_upstream_and_keeps_no_epochs() {
    let training = format!("{}\n", training_line(None, "q", "a"));
    let upstream = Upstream::routed(tuning_routes(&training)).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let method =
        json!({"type": "supervised", "supervised": {"hyperparameters": {"n_epochs": "auto"}}});
    let job = submit_tuning(&target, tuning_request(json!({"method": method})))
        .await
        .unwrap();
    let body = seen(&upstream).last().unwrap().body.clone();
    assert!(
        body["supervisedTuningSpec"]
            .get("hyperParameters")
            .is_none()
    );
    assert!(
        body["supervisedTuningSpec"]
            .get("validationDatasetUri")
            .is_none()
    );
    assert!(body.get("tunedModelDisplayName").is_none());
    assert_eq!(job.expose(), format!("-|{}", tuning_name("55")));
}

#[tokio::test]
async fn the_current_method_form_of_the_hyperparameters_is_read_like_the_legacy_one() {
    let training = format!("{}\n", training_line(None, "q", "a"));
    let upstream = Upstream::routed(tuning_routes(&training)).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let method = json!({"type": "supervised", "supervised": {"hyperparameters": {"n_epochs": 2}}});
    submit_tuning(&target, tuning_request(json!({"method": method})))
        .await
        .unwrap();
    assert_eq!(
        seen(&upstream).last().unwrap().body["supervisedTuningSpec"]["hyperParameters"],
        json!({"epochCount": 2})
    );
}

#[tokio::test]
async fn a_tuning_request_that_cannot_be_expressed_creates_nothing() {
    let good = training_line(None, "q", "a");
    let patches = [
        json!({"seed": 1}),
        json!({"integrations": []}),
        json!({"metadata": {"k": "v"}}),
        json!({"unknown": 1}),
        json!({"suffix": "x".repeat(129)}),
        json!({"hyperparameters": {"n_epochs": 1}, "method": {"type": "supervised"}}),
        json!({"method": {"type": "dpo"}}),
        json!({"method": {"type": "supervised", "supervised": {"other": 1}}}),
        json!({"hyperparameters": {"n_epochs": 0}}),
        json!({"hyperparameters": {"n_epochs": "x"}}),
        json!({"hyperparameters": {"batch_size": 4}}),
        json!({"hyperparameters": {"learning_rate_multiplier": -1}}),
        json!({"hyperparameters": {"unknown": 1}}),
        json!({"training_file": "gs://other-bucket/litellm/files/x"}),
        json!({"training_file": "litellm/batch-in/x.jsonl"}),
        json!({"validation_file": "litellm/files/../x"}),
    ];
    for patch in patches {
        let upstream = Upstream::routed(tuning_routes(&good)).await;
        let target = gcs_target(&upstream.base(), FLASH);
        let error = submit_tuning(&target, tuning_request(patch.clone()))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{patch}"
        );
        assert!(mutating(&upstream).is_empty(), "{patch}");
    }
}

#[tokio::test]
async fn training_lines_that_are_not_plain_supervised_examples_are_refused() {
    let lines = [
        String::new(),
        "not json".to_owned(),
        json!({"messages": [{"role": "user", "content": "q"}]}).to_string(),
        json!({"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q"}]}).to_string(),
        json!({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
            "tools": []})
        .to_string(),
        json!({"prompt": "q"}).to_string(),
        "[1]".to_owned(),
    ];
    for line in lines {
        let upstream = Upstream::routed(tuning_routes(&line)).await;
        let target = gcs_target(&upstream.base(), FLASH);
        let error = submit_tuning(&target, tuning_request(json!({})))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{line}"
        );
        assert!(mutating(&upstream).is_empty(), "{line}");
    }
    let upstream = Upstream::routed(tuning_routes("")).await;
    let other = gcs_target(&upstream.base(), "veo-3.1-generate-001");
    let error = submit_tuning(&other, tuning_request(json!({})))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn a_tuning_job_the_upstream_refuses_leaves_no_staged_dataset_behind() {
    let training = format!("{}\n", training_line(None, "q", "a"));
    let mut routes = tuning_routes(&training);
    routes.retain(|route| route.path != TUNING);
    routes.push(route(
        "POST",
        TUNING,
        None,
        Reply::json(500, &json!({"error": {"code": 500}})),
    ));
    routes.push(route(
        "DELETE",
        &object_path("litellm/ft-in/x"),
        None,
        status_reply(204),
    ));
    let upstream = Upstream::routed(routes).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let request = tuning_request(json!({"validation_file": VALIDATION_OBJECT}));
    let error = submit_tuning(&target, request).await.unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
    let removed: Vec<String> = mutating(&upstream)
        .into_iter()
        .filter(|(method, _)| method == "DELETE")
        .map(|(_, path)| path)
        .collect();
    assert_eq!(removed.len(), 2);
    assert!(
        removed
            .iter()
            .all(|path| path.contains("litellm%2Fft-in%2F"))
    );
}

async fn poll_tuning(
    target: &Target,
    job: &ProviderJobRef,
) -> Result<JobPoll<fine_tuning::FineTuningJob>, UpstreamError> {
    let (view, creds) = (target.view(), bearer());
    FineTuningProvider::poll(&VertexAdapter::new(deps()), &view, &creds, job).await
}

fn tuned(state: &str, billable: Option<&str>, spec_epochs: Option<&str>, started: bool) -> Reply {
    let mut body = json!({
        "state": state, "baseModel": FLASH,
        "tunedModel": {"model": "projects/proj-1/locations/us-central1/models/9@1"}
    });
    let fields = body.as_object_mut().unwrap();
    if let Some(billable) = billable {
        fields.insert(
            "tuningDataStats".to_owned(),
            json!({"supervisedTuningDataStats": {"totalBillableTokenCount": billable}}),
        );
    }
    if let Some(epochs) = spec_epochs {
        fields.insert(
            "supervisedTuningSpec".to_owned(),
            json!({"hyperParameters": {"epochCount": epochs}}),
        );
    }
    if started {
        fields.insert("startTime".to_owned(), json!("2026-11-12T10:00:00Z"));
    }
    Reply::json(200, &body)
}

async fn tuning_upstream(reply: Reply) -> Upstream {
    Upstream::routed(vec![route("GET", &format!("{TUNING}/55"), None, reply)]).await
}

#[tokio::test]
async fn a_tuning_state_maps_to_the_job_status_and_its_end() {
    let cases = [
        ("JOB_STATE_QUEUED", "queued", None),
        ("JOB_STATE_PENDING", "queued", None),
        ("JOB_STATE_RUNNING", "running", None),
        ("JOB_STATE_CANCELLING", "running", None),
        (
            "JOB_STATE_SUCCEEDED",
            "succeeded",
            Some(JobTerminal::Completed),
        ),
        ("JOB_STATE_FAILED", "failed", Some(JobTerminal::Failed)),
        (
            "JOB_STATE_CANCELLED",
            "cancelled",
            Some(JobTerminal::Cancelled),
        ),
        ("JOB_STATE_EXPIRED", "failed", Some(JobTerminal::Expired)),
    ];
    for (state, literal, terminal) in cases {
        let upstream = tuning_upstream(tuned(state, None, None, false)).await;
        let target = gcs_target(&upstream.base(), FLASH);
        let (status, ended) = match poll_tuning(&target, &tuning_job("3", "55")).await.unwrap() {
            JobPoll::Running(status) => (status, None),
            JobPoll::Terminal(status, ended) => (status, Some(ended)),
            JobPoll::NotFound => panic!("{state}"),
        };
        assert_eq!(
            (status.status.as_str(), ended),
            (literal, terminal),
            "{state}"
        );
        assert_eq!(status.id, "55");
        assert_eq!(status.model.as_deref(), Some(FLASH));
    }
}

#[tokio::test]
async fn a_succeeded_tuning_job_trained_the_billable_tokens_times_its_epochs() {
    let cases = [
        (Some("1000"), None, "3", Some(3000)),
        (Some("1000"), Some("2"), "3", Some(2000)),
        (Some("1000"), None, "-", None),
        (None, None, "3", None),
        (Some("many"), None, "3", None),
    ];
    for (billable, spec_epochs, requested, trained) in cases {
        let upstream =
            tuning_upstream(tuned("JOB_STATE_SUCCEEDED", billable, spec_epochs, true)).await;
        let target = gcs_target(&upstream.base(), FLASH);
        let JobPoll::Terminal(status, _) = poll_tuning(&target, &tuning_job(requested, "55"))
            .await
            .unwrap()
        else {
            panic!("succeeded ends the job");
        };
        assert_eq!(
            status.trained_tokens.value().copied(),
            trained,
            "{billable:?} {spec_epochs:?}"
        );
        assert_eq!(
            status.fine_tuned_model.value().map(String::as_str),
            Some("projects/proj-1/locations/us-central1/models/9@1")
        );
        let (view, creds) = (target.view(), bearer());
        let report = FineTuningProvider::finalize(
            &VertexAdapter::new(deps()),
            &view,
            &creds,
            &tuning_job(requested, "55"),
            &status,
        )
        .await
        .unwrap();
        assert_eq!(
            report,
            trained.map_or(TrainingReport::Unreported, TrainingReport::Tokens)
        );
    }
}

#[tokio::test]
async fn a_tuning_job_that_did_not_succeed_reports_no_trained_tokens_and_names_no_model() {
    let upstream = tuning_upstream(tuned("JOB_STATE_RUNNING", Some("1000"), None, true)).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let JobPoll::Running(status) = poll_tuning(&target, &tuning_job("3", "55")).await.unwrap()
    else {
        panic!("running");
    };
    assert!(status.trained_tokens.value().is_none());
    assert!(status.fine_tuned_model.value().is_none());
}

#[tokio::test]
async fn an_unfinished_or_cut_short_tuning_job_settles_only_on_what_is_proven() {
    let cases = [
        ("JOB_STATE_FAILED", false, TrainingReport::NotStarted),
        ("JOB_STATE_CANCELLED", false, TrainingReport::NotStarted),
        ("JOB_STATE_EXPIRED", false, TrainingReport::NotStarted),
        ("JOB_STATE_FAILED", true, TrainingReport::Unreported),
        ("JOB_STATE_CANCELLED", true, TrainingReport::Unreported),
        ("JOB_STATE_RUNNING", false, TrainingReport::Unreported),
    ];
    for (state, started, expected) in cases {
        let upstream = tuning_upstream(tuned(state, Some("1000"), None, started)).await;
        let target = gcs_target(&upstream.base(), FLASH);
        let (view, creds) = (target.view(), bearer());
        let status: fine_tuning::FineTuningJob =
            serde_json::from_value(json!({"id": "55", "status": "failed"})).unwrap();
        let report = FineTuningProvider::finalize(
            &VertexAdapter::new(deps()),
            &view,
            &creds,
            &tuning_job("3", "55"),
            &status,
        )
        .await
        .unwrap();
        assert_eq!(report, expected, "{state} {started}");
    }
}

#[tokio::test]
async fn a_tuning_poll_fails_closed_and_reads_a_missing_job_as_not_found() {
    let upstream = tuning_upstream(Reply::json(200, &json!({}))).await;
    let target = gcs_target(&upstream.base(), FLASH);
    let error = poll_tuning(&target, &tuning_job("3", "55"))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    let empty = Upstream::routed(Vec::new()).await;
    let target = gcs_target(&empty.base(), FLASH);
    assert!(matches!(
        poll_tuning(&target, &tuning_job("3", "55")).await.unwrap(),
        JobPoll::NotFound
    ));
    for reference in [
        "garbage".to_owned(),
        format!("x|{}", tuning_name("55")),
        "3|projects/proj-1/locations/us-central1/batchPredictionJobs/55".to_owned(),
        "3|projects/proj-1/locations/us-central1/tuningJobs/a/b".to_owned(),
    ] {
        let error = poll_tuning(&target, &ProviderJobRef::new(reference.clone()))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{reference}"
        );
    }
}

#[tokio::test]
async fn a_tuning_cancel_reads_a_finished_job_as_already_terminal() {
    for (status, ack) in [
        (200, Some(CancelAck::Accepted)),
        (409, Some(CancelAck::AlreadyTerminal)),
        (400, Some(CancelAck::AlreadyTerminal)),
        (500, None),
    ] {
        let upstream = Upstream::routed(vec![route(
            "POST",
            &format!("{TUNING}/55:cancel"),
            None,
            Reply {
                body: "{}".to_owned(),
                ..status_reply(status)
            },
        )])
        .await;
        let target = gcs_target(&upstream.base(), FLASH);
        let (view, creds) = (target.view(), bearer());
        let outcome = FineTuningProvider::cancel(
            &VertexAdapter::new(deps()),
            &view,
            &creds,
            &tuning_job("3", "55"),
        )
        .await;
        assert_eq!(outcome.ok(), ack, "{status}");
    }
}

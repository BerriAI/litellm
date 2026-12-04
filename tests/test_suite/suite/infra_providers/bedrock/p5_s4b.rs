//! P5 Task 21b: bedrock files and batches over S3 (design §7.4.2 E-P5T21-6). The upstream is the
//! `Fake` of the parent module (narrow D2 exception), request bodies follow the AWS pages named in
//! the design and are not claimed to be recorded; the facts not verified live are in live
//! register 44.

use bytes::Bytes;
use litellm_ports::provider::{
    BatchesProvider, CancelAck, Created, DeleteOutcome, FilesProvider, JobPoll, JobTerminal,
    ProviderJobRef, ProviderResourceRef, Upload, UploadPart,
};
use litellm_protocol::{batches, files};

use super::*;

const BUCKET: &str = "bkt-test";
const ROLE: &str = "arn:aws:iam::123456789012:role/litellm-batch";
const ARN: &str = "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/abcdefgh1234";
const BATCH_ID: &str = "01k0000000000000000000abcd";
const INPUT: &str = "litellm/files/01input";

fn params() -> Vec<(&'static str, &'static str)> {
    vec![
        ("region", "us-east-1"),
        ("s3_bucket_name", BUCKET),
        ("role_arn", ROLE),
    ]
}

fn target(fake: &Fake) -> Target {
    Target::new(&fake.base, CLAUDE, &params())
}

fn refused() -> (UpstreamErrorClass, bool) {
    (UpstreamErrorClass::BadRequest, false)
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

fn sha_hex(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn bytes_reply(status: u16, body: &str) -> Behavior {
    Behavior::Reply {
        status,
        headers: vec![("content-type", "application/octet-stream".to_owned())],
        body: body.as_bytes().to_vec(),
    }
}

fn empty(status: u16) -> Behavior {
    bytes_reply(status, "")
}

fn part(field: &str, data: &str) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some("in.jsonl".to_owned()),
        content_type: None,
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from(data.to_owned()))))
            .boxed(),
    }
}

fn upload_of(fields: Value, parts: Vec<UploadPart>) -> Upload<files::CreateRequest> {
    Upload {
        fields: serde_json::from_value(fields).unwrap(),
        files: parts,
    }
}

async fn create_file(
    target: &Target,
    request: Upload<files::CreateRequest>,
    credentials: &ResolvedCredentials,
) -> Result<Created<files::File>, UpstreamError> {
    let (view, span) = (target.view(), tracing::Span::none());
    FilesProvider::create_on(&target.adapter, call(request, &view, credentials, &span)).await
}

fn reference(name: &str) -> ProviderResourceRef {
    ProviderResourceRef::new(name)
}

async fn get_file(target: &Target, name: &str) -> Result<files::File, UpstreamError> {
    let view = target.view();
    FilesProvider::get_on(&target.adapter, &view, &sigv4(), &reference(name)).await
}

async fn delete_file(target: &Target, name: &str) -> Result<DeleteOutcome, UpstreamError> {
    let view = target.view();
    FilesProvider::delete_on(&target.adapter, &view, &sigv4(), &reference(name)).await
}

async fn file_text(target: &Target, name: &str) -> Result<String, UpstreamError> {
    let view = target.view();
    let mut stream =
        FilesProvider::content_on(&target.adapter, &view, &sigv4(), &reference(name)).await?;
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        out.extend_from_slice(&chunk?);
    }
    Ok(String::from_utf8(out).unwrap())
}

fn object_path(key: &str) -> String {
    format!("/{BUCKET}/{key}")
}

fn scope_of(recorded: &Recorded) -> String {
    let authorization = &recorded.headers["authorization"];
    let credential = authorization
        .split("Credential=")
        .nth(1)
        .and_then(|rest| rest.split(',').next())
        .unwrap();
    credential.split_once('/').unwrap().1.to_owned()
}

#[tokio::test]
async fn an_upload_is_one_signed_put_to_an_object_the_gateway_names_in_the_deployments_bucket() {
    let fake = Fake::start(vec![empty(200)]).await;
    let request = upload_of(
        json!({"purpose": "batch"}),
        vec![part("file", "{\"a\":1}\n")],
    );
    let created = create_file(&target(&fake), request, &sigv4())
        .await
        .unwrap();
    let sent = fake.only();
    assert_eq!(sent.method, "PUT");
    assert_eq!(sent.body, b"{\"a\":1}\n");
    assert_eq!(sent.headers["content-type"], "application/octet-stream");
    assert_eq!(sent.headers["x-amz-content-sha256"], sha_hex(&sent.body));
    assert_eq!(scope_of(&sent), "20261105/us-east-1/s3/aws4_request");
    let object = created.reference.expose().to_owned();
    assert!(object.starts_with("litellm/files/"), "{object}");
    assert_eq!(sent.path, object_path(&object));
    assert_eq!(created.view.id, object.rsplit('/').next().unwrap());
    assert_eq!(created.view.bytes, Some(8));
    assert_eq!(created.view.filename.as_deref(), Some("in.jsonl"));
    assert_eq!(created.view.purpose.as_deref(), Some("batch"));
}

#[tokio::test]
async fn an_upload_that_cannot_be_stored_as_asked_is_refused_before_anything_is_sent() {
    let fake = Fake::start(vec![empty(200)]).await;
    let cases = [
        upload_of(json!({"purpose": "assistants"}), vec![part("file", "x")]),
        upload_of(
            json!({"purpose": "batch", "expires_after": {"anchor": "created_at", "seconds": 3600}}),
            vec![part("file", "x")],
        ),
        upload_of(
            json!({"purpose": "batch", "other": 1}),
            vec![part("file", "x")],
        ),
        upload_of(json!({"purpose": "batch"}), vec![part("attachment", "x")]),
        upload_of(json!({"purpose": "batch"}), Vec::new()),
        upload_of(
            json!({"purpose": "batch"}),
            vec![part("file", "x"), part("file", "y")],
        ),
    ];
    for request in cases {
        let error = create_file(&target(&fake), request, &sigv4())
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), refused());
    }
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn s3_is_never_reached_with_a_bearer_key_or_without_an_aws_identity() {
    let fake = Fake::start(vec![empty(200)]).await;
    let bearer = BedrockAdapter::new(BedrockDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    })
    .unwrap()
    .credentials_for(&SecretValue::new("bedrock-api-key"))
    .unwrap();
    let target = target(&fake);
    for credentials in [bearer, none()] {
        let request = upload_of(json!({"purpose": "batch"}), vec![part("file", "x")]);
        let error = create_file(&target, request, &credentials)
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
        let view = target.view();
        let error = FilesProvider::get_on(&target.adapter, &view, &credentials, &reference(INPUT))
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    }
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn a_deployment_without_a_valid_bucket_cannot_hold_files() {
    let fake = Fake::start(vec![empty(200)]).await;
    let request = || upload_of(json!({"purpose": "batch"}), vec![part("file", "x")]);
    let missing = Target::new(&fake.base, CLAUDE, &[("region", "us-east-1")]);
    let error = create_file(&missing, request(), &sigv4())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    for bucket in [
        "ab",
        "Upper-Case",
        "-leading",
        "has space",
        "s3://x",
        "a/b",
        "a.b.c",
        "trailing-",
    ] {
        let target = Target::new(
            &fake.base,
            CLAUDE,
            &[("region", "us-east-1"), ("s3_bucket_name", bucket)],
        );
        let error = create_file(&target, request(), &sigv4()).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{bucket}"
        );
    }
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn a_file_is_sized_read_and_deleted_through_its_object() {
    let fake = Fake::start(vec![
        Behavior::Reply {
            status: 200,
            headers: vec![("content-length", "42".to_owned())],
            body: Vec::new(),
        },
        bytes_reply(200, "line\n"),
        empty(204),
    ])
    .await;
    let target = target(&fake);
    let view = get_file(&target, INPUT).await.unwrap();
    assert_eq!((view.id.as_str(), view.bytes), ("01input", Some(42)));
    assert_eq!(file_text(&target, INPUT).await.unwrap(), "line\n");
    assert_eq!(
        delete_file(&target, INPUT).await.unwrap(),
        DeleteOutcome::Deleted
    );
    let sent = fake.requests();
    let seen: Vec<(&str, &str)> = sent
        .iter()
        .map(|request| (request.method.as_str(), request.path.as_str()))
        .collect();
    let path = object_path(INPUT);
    assert_eq!(
        seen,
        [
            ("HEAD", path.as_str()),
            ("GET", path.as_str()),
            ("DELETE", path.as_str())
        ]
    );
    assert!(
        sent.iter()
            .all(|request| scope_of(request).ends_with("/s3/aws4_request"))
    );
}

#[tokio::test]
async fn a_missing_object_is_not_found_or_already_gone() {
    let fake = Fake::start(vec![empty(404)]).await;
    let target = target(&fake);
    let error = get_file(&target, INPUT).await.unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::NotFound);
    assert_eq!(
        delete_file(&target, INPUT).await.unwrap(),
        DeleteOutcome::AlreadyGone
    );
}

#[tokio::test]
async fn a_reference_that_is_not_a_gateway_object_never_reaches_the_upstream() {
    let fake = Fake::start(vec![empty(200)]).await;
    let target = target(&fake);
    for name in [
        "s3://other-bucket/litellm/files/x",
        "s3://bkt-test/litellm/files/x",
        "gs://bucket/object",
        "https://evil.example.com/litellm/files/x",
        "litellm/files/../../etc/passwd",
        "litellm/files//x",
        "other/files/x",
        "litellm/files/x y",
        "/litellm/files/x",
        "litellm/files/",
        "",
    ] {
        assert_eq!(
            unsent(&get_file(&target, name).await.unwrap_err()),
            refused(),
            "{name}"
        );
        assert_eq!(
            unsent(&delete_file(&target, name).await.unwrap_err()),
            refused(),
            "{name}"
        );
        assert_eq!(
            unsent(&file_text(&target, name).await.unwrap_err()),
            refused(),
            "{name}"
        );
    }
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn another_organizations_file_id_only_ever_names_an_object_in_this_deployments_bucket() {
    let fake = Fake::start(vec![empty(404)]).await;
    let ours = target(&fake);
    let foreign = "litellm/files/01othersorg";
    let error = get_file(&ours, foreign).await.unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::NotFound);
    let sent = fake.only();
    assert_eq!(sent.path, format!("/{BUCKET}/{foreign}"));
    assert!(!sent.path.contains("other-org-bucket"));
    let theirs = Target::new(
        &fake.base,
        CLAUDE,
        &[
            ("region", "us-east-1"),
            ("s3_bucket_name", "other-org-bucket"),
        ],
    );
    get_file(&theirs, foreign).await.unwrap_err();
    assert_eq!(
        fake.requests().last().unwrap().path,
        format!("/other-org-bucket/{foreign}")
    );
}

#[tokio::test]
async fn an_organization_deployment_never_sends_s3_to_a_host_it_picked() {
    let fake = Fake::start(vec![empty(200)]).await;
    let mut target = target(&fake);
    target.row.owner_org = Some(OrgId::new(Ulid::new()));
    let error = get_file(&target, INPUT).await.unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    let (view, span) = (target.view(), tracing::Span::none());
    let request = upload_of(json!({"purpose": "batch"}), vec![part("file", "x")]);
    let error = FilesProvider::create_on(&target.adapter, call(request, &view, &sigv4(), &span))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    assert!(fake.requests().is_empty());
}

fn input_line(custom_id: &str, content: &str) -> String {
    json!({
        "custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions",
        "body": {"model": "client", "max_tokens": 100,
                 "messages": [{"role": "user", "content": content}]}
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
    credentials: &ResolvedCredentials,
) -> Result<ProviderJobRef, UpstreamError> {
    let (view, span) = (target.view(), tracing::Span::none());
    BatchesProvider::submit(&target.adapter, call(request, &view, credentials, &span)).await
}

fn job_reply() -> Behavior {
    json_reply(&json!({"jobArn": ARN}))
}

fn submit_script(input: &str) -> Vec<Behavior> {
    vec![bytes_reply(200, input), empty(200), empty(200), job_reply()]
}

#[tokio::test]
async fn a_batch_is_translated_to_converse_records_staged_in_s3_and_created() {
    let input = format!(
        "{}\n\n{}\n",
        input_line("first", "hi"),
        input_line("second", "yo")
    );
    let fake = Fake::start(submit_script(&input)).await;
    let job = submit_batch(&target(&fake), batch_request(INPUT), &sigv4())
        .await
        .unwrap();
    let sent = fake.requests();
    assert_eq!(sent.len(), 4);
    let id = sent[1]
        .path
        .rsplit('/')
        .next()
        .and_then(|name| name.strip_suffix(".jsonl"))
        .unwrap()
        .to_owned();
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("GET", object_path(INPUT).as_str())
    );
    assert_eq!(
        (sent[1].method.as_str(), sent[1].path.as_str()),
        (
            "PUT",
            object_path(&format!("litellm/batch-in/{id}.jsonl")).as_str()
        )
    );
    assert_eq!(
        (sent[2].method.as_str(), sent[2].path.as_str()),
        (
            "PUT",
            object_path(&format!("litellm/batch-in/{id}.ids.json")).as_str()
        )
    );
    let rows: Vec<Value> = String::from_utf8(sent[1].body.clone())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["recordId"], json!("00000000000"));
    assert_eq!(rows[1]["recordId"], json!("00000000001"));
    assert_eq!(
        rows[0]["modelInput"],
        json!({
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
            "inferenceConfig": {"maxTokens": 100}
        })
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&sent[2].body).unwrap(),
        json!(["first", "second"])
    );
    assert_eq!(
        (sent[3].method.as_str(), sent[3].path.as_str()),
        ("POST", "/model-invocation-job")
    );
    assert_eq!(
        scope_of(&sent[3]),
        "20261105/us-east-1/bedrock/aws4_request"
    );
    let body = sent[3].json();
    assert_eq!(body["jobName"], json!(format!("litellm{id}")));
    assert_eq!(body["modelId"], json!(CLAUDE));
    assert_eq!(body["roleArn"], json!(ROLE));
    assert_eq!(body["clientRequestToken"], json!(id));
    assert_eq!(body["modelInvocationType"], json!("Converse"));
    assert_eq!(
        body["inputDataConfig"],
        json!({"s3InputDataConfig": {
            "s3Uri": format!("s3://{BUCKET}/litellm/batch-in/{id}.jsonl"),
            "s3InputFormat": "JSONL"
        }})
    );
    assert_eq!(
        body["outputDataConfig"],
        json!({"s3OutputDataConfig": {"s3Uri": format!("s3://{BUCKET}/litellm/batch-out/{id}/")}})
    );
    assert_eq!(job.expose(), format!("{id}|{ARN}"));
}

/// User ruling 25 (2026-12-04): the bucket is the deployment's `s3_bucket_name` and the role its
/// `role_arn`, read from the deployment's own parameters only; a client never names a bucket or an
/// `s3://` address, and an organization's deployment reaches S3 only through the URL policy.
#[tokio::test]
async fn bedrock_batch_and_files_use_the_declared_s3_locations_through_url_policy() {
    let input = format!("{}\n", input_line("only", "hi"));
    let mut script = vec![empty(200)];
    script.extend(submit_script(&input));
    let fake = Fake::start(script).await;
    let target = target(&fake);
    let upload = upload_of(json!({"purpose": "batch"}), vec![part("file", &input)]);
    create_file(&target, upload, &sigv4()).await.unwrap();
    submit_batch(&target, batch_request(INPUT), &sigv4())
        .await
        .unwrap();
    let sent = fake.requests();
    assert_eq!(sent.len(), 5);
    for recorded in &sent[..4] {
        assert!(
            recorded.path.starts_with(&format!("/{BUCKET}/litellm/")),
            "{}",
            recorded.path
        );
    }
    let body = sent[4].json();
    assert_eq!(body["roleArn"], json!(ROLE));
    for pointer in [
        "/inputDataConfig/s3InputDataConfig/s3Uri",
        "/outputDataConfig/s3OutputDataConfig/s3Uri",
    ] {
        let uri = body.pointer(pointer).and_then(Value::as_str).unwrap();
        assert!(uri.starts_with(&format!("s3://{BUCKET}/litellm/")), "{uri}");
    }

    for client in [
        "s3://other-bucket/litellm/files/x",
        "s3://bkt-test/litellm/files/x",
    ] {
        assert_eq!(
            unsent(&get_file(&target, client).await.unwrap_err()),
            refused(),
            "{client}"
        );
        let error = submit_batch(&target, batch_request(client), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), refused(), "{client}");
    }
    let named_by_client = upload_of(
        json!({"purpose": "batch", "s3_bucket_name": "other-bucket"}),
        vec![part("file", &input)],
    );
    let error = create_file(&target, named_by_client, &sigv4())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), refused());
    let batch_named_by_client: batches::CreateRequest = serde_json::from_value(json!({
        "input_file_id": INPUT, "endpoint": "/v1/chat/completions",
        "completion_window": "24h", "s3_bucket_name": "other-bucket"
    }))
    .unwrap();
    let error = submit_batch(&target, batch_named_by_client, &sigv4())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), refused());

    let under_another_key = Target::new(
        &fake.base,
        CLAUDE,
        &[
            ("region", "us-east-1"),
            ("s3_bucket", BUCKET),
            ("role_arn", ROLE),
        ],
    );
    let upload = upload_of(json!({"purpose": "batch"}), vec![part("file", &input)]);
    let error = create_file(&under_another_key, upload, &sigv4())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    let error = submit_batch(&under_another_key, batch_request(INPUT), &sigv4())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));

    let mut organization = target;
    organization.row.owner_org = Some(OrgId::new(Ulid::new()));
    let error = submit_batch(&organization, batch_request(INPUT), &sigv4())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    assert_eq!(fake.requests().len(), 5, "nothing else was sent");
}

#[tokio::test]
async fn the_control_plane_host_is_derived_from_the_runtime_host() {
    let base = Url::parse("https://bedrock-runtime.us-east-1.amazonaws.com").unwrap();
    let derived = litellm_infra_providers_aws::control_url_of(&base, "/model-invocation-job");
    assert_eq!(
        derived.unwrap(),
        "https://bedrock.us-east-1.amazonaws.com/model-invocation-job"
    );
    let fips = Url::parse("https://bedrock-runtime-fips.us-east-1.amazonaws.com").unwrap();
    assert_eq!(
        litellm_infra_providers_aws::control_url_of(&fips, "/x").unwrap(),
        "https://bedrock-fips.us-east-1.amazonaws.com/x"
    );
    let overridden = Url::parse("http://127.0.0.1:9000").unwrap();
    assert_eq!(
        litellm_infra_providers_aws::control_url_of(&overridden, "/x").unwrap(),
        "http://127.0.0.1:9000/x"
    );
}

#[test]
fn s3_urls_are_virtual_hosted_for_an_official_endpoint_and_path_style_otherwise() {
    let url = |base: &str, params: &[(&str, &str)], key: &str, query: Option<&str>| {
        let target = Target::new(base, CLAUDE, params);
        litellm_infra_providers_aws::s3_object_url(&target.view(), key, query).unwrap()
    };
    let region = [("s3_bucket_name", BUCKET)];
    assert_eq!(
        url(
            "https://bedrock-runtime.eu-west-1.amazonaws.com",
            &region,
            "litellm/files/a:b+c",
            None
        ),
        "https://bkt-test.s3.eu-west-1.amazonaws.com/litellm/files/a%3Ab%2Bc"
    );
    assert_eq!(
        url(
            "https://bedrock-runtime.cn-north-1.amazonaws.com.cn",
            &region,
            "",
            Some("list-type=2")
        ),
        "https://bkt-test.s3.cn-north-1.amazonaws.com.cn/?list-type=2"
    );
    assert_eq!(
        url(
            "http://127.0.0.1:9000/",
            &[("s3_bucket_name", BUCKET), ("region", "us-east-1")],
            "litellm/files/x",
            None
        ),
        "http://127.0.0.1:9000/bkt-test/litellm/files/x"
    );
}

#[tokio::test]
async fn a_batch_the_upstream_cannot_be_asked_for_is_refused_before_anything_is_sent() {
    let fake = Fake::start(submit_script(&input_line("a", "x"))).await;
    let target = target(&fake);
    for input in [
        "s3://bkt-test/litellm/files/01input",
        "s3://other-bucket/in.jsonl",
        "gs://bucket/in.jsonl",
        "https://evil.example.com/in.jsonl",
        "litellm/batch-in/x.jsonl",
        "litellm/files/../x",
        "other/files/x",
    ] {
        let error = submit_batch(&target, batch_request(input), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), refused(), "{input}");
    }
    let mut other_endpoint = batch_request(INPUT);
    other_endpoint.endpoint = "/v1/embeddings".to_owned();
    let with_metadata: batches::CreateRequest = serde_json::from_value(json!({
        "input_file_id": INPUT, "endpoint": "/v1/chat/completions",
        "completion_window": "24h", "metadata": {"a": "b"}
    }))
    .unwrap();
    let with_extra: batches::CreateRequest = serde_json::from_value(json!({
        "input_file_id": INPUT, "endpoint": "/v1/chat/completions",
        "completion_window": "24h", "other": 1
    }))
    .unwrap();
    for request in [other_endpoint, with_metadata, with_extra] {
        let error = submit_batch(&target, request, &sigv4()).await.unwrap_err();
        assert_eq!(unsent(&error), refused());
    }
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn a_batch_needs_a_valid_role_and_an_aws_identity() {
    let fake = Fake::start(submit_script(&input_line("a", "x"))).await;
    for role in [
        "",
        "arn:aws:iam::123456789012:user/x",
        "arn:aws-cn:iam::123456789012:role/x",
        "arn:aws:iam::12345:role/x",
        "arn:aws:iam::123456789012:role/",
        "arn:aws:iam::123456789012:role/has space",
        "role-name",
    ] {
        let target = Target::new(
            &fake.base,
            CLAUDE,
            &[
                ("region", "us-east-1"),
                ("s3_bucket_name", BUCKET),
                ("role_arn", role),
            ],
        );
        let error = submit_batch(&target, batch_request(INPUT), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{role}"
        );
    }
    let no_role = Target::new(
        &fake.base,
        CLAUDE,
        &[("region", "us-east-1"), ("s3_bucket_name", BUCKET)],
    );
    let error = submit_batch(&no_role, batch_request(INPUT), &sigv4())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    let error = submit_batch(&target(&fake), batch_request(INPUT), &none())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn an_input_line_bedrock_cannot_run_as_converse_is_refused_before_the_job_is_created() {
    let streaming = json!({
        "custom_id": "a", "method": "POST", "url": "/v1/chat/completions",
        "body": {"model": "m", "stream": true, "messages": [{"role": "user", "content": "x"}]}
    })
    .to_string();
    let one_hour = json!({
        "custom_id": "a", "method": "POST", "url": "/v1/chat/completions",
        "body": {"model": "m", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "x", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}
    })
    .to_string();
    let wrong_url = json!({
        "custom_id": "a", "method": "POST", "url": "/v1/embeddings",
        "body": {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    })
    .to_string();
    let n_two = json!({
        "custom_id": "a", "method": "POST", "url": "/v1/chat/completions",
        "body": {"model": "m", "n": 2, "messages": [{"role": "user", "content": "x"}]}
    })
    .to_string();
    let good = input_line("a", "x");
    for input in [
        streaming,
        one_hour,
        wrong_url,
        n_two,
        String::new(),
        "not json".to_owned(),
        format!("{good}\n{good}"),
    ] {
        let fake = Fake::start(submit_script(&input)).await;
        let error = submit_batch(&target(&fake), batch_request(INPUT), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), refused(), "{input}");
        assert_eq!(
            fake.requests().len(),
            1,
            "only the input object was read: {input}"
        );
    }
}

#[tokio::test]
async fn a_job_the_upstream_names_outside_this_account_region_is_malformed_and_the_staged_input_removed()
 {
    for arn in [
        "arn:aws:bedrock:eu-west-1:123456789012:model-invocation-job/abcdefgh1234",
        "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/short",
        "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/ABCDEFGH1234",
        "arn:aws-cn:bedrock:us-east-1:123456789012:model-invocation-job/abcdefgh1234",
        "arn:aws:bedrock:us-east-1:12345:model-invocation-job/abcdefgh1234",
        "abcdefgh1234",
    ] {
        let script = vec![
            bytes_reply(200, &input_line("a", "x")),
            empty(200),
            empty(200),
            json_reply(&json!({"jobArn": arn})),
            empty(204),
        ];
        let fake = Fake::start(script).await;
        let error = submit_batch(&target(&fake), batch_request(INPUT), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{arn}");
        let methods: Vec<String> = fake.requests().iter().map(|r| r.method.clone()).collect();
        assert_eq!(
            methods,
            ["GET", "PUT", "PUT", "POST", "DELETE", "DELETE"],
            "{arn}"
        );
    }
}

fn job_ref() -> ProviderJobRef {
    ProviderJobRef::new(format!("{BATCH_ID}|{ARN}"))
}

fn job_body(status: &str, extra: Value) -> Value {
    let mut body = json!({"jobArn": ARN, "status": status});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

async fn polled(body: Value) -> Result<JobPoll<batches::Batch>, UpstreamError> {
    let fake = Fake::start(vec![json_reply(&body)]).await;
    let target = target(&fake);
    let view = target.view();
    let result = BatchesProvider::poll(&target.adapter, &view, &sigv4(), &job_ref()).await;
    let sent = fake.only();
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("GET", "/model-invocation-job/abcdefgh1234")
    );
    result
}

fn counts(total: u64, ok: u64, failed: u64) -> Value {
    json!({"totalRecordCount": total, "successRecordCount": ok, "errorRecordCount": failed})
}

#[tokio::test]
async fn a_running_job_is_in_progress_and_shows_no_output_file() {
    for status in [
        "Submitted",
        "Validating",
        "Scheduled",
        "InProgress",
        "SomethingNew",
    ] {
        let JobPoll::Running(batch) = polled(job_body(status, counts(5, 2, 1))).await.unwrap()
        else {
            panic!("{status} is not terminal");
        };
        assert_eq!(batch.status, "in_progress", "{status}");
        assert_eq!(batch.id, BATCH_ID);
        assert!(batch.output_file_id.value().is_none());
        let counted = batch.request_counts.unwrap();
        assert_eq!(
            (counted.total, counted.completed, counted.failed),
            (5, 2, 1)
        );
    }
    let JobPoll::Running(stopping) = polled(job_body("Stopping", counts(5, 2, 1))).await.unwrap()
    else {
        panic!("Stopping is not terminal");
    };
    assert_eq!(stopping.status, "cancelling");
}

#[tokio::test]
async fn a_terminal_job_maps_its_status_and_names_the_result_files() {
    let cases = [
        ("Completed", "completed", JobTerminal::Completed),
        ("PartiallyCompleted", "completed", JobTerminal::Completed),
        ("Failed", "failed", JobTerminal::Failed),
        ("Stopped", "cancelled", JobTerminal::Cancelled),
        ("Expired", "expired", JobTerminal::Expired),
    ];
    for (status, literal, ended) in cases {
        let JobPoll::Terminal(batch, got) =
            polled(job_body(status, counts(4, 3, 1))).await.unwrap()
        else {
            panic!("{status} is terminal");
        };
        assert_eq!((batch.status.as_str(), got), (literal, ended), "{status}");
        assert_eq!(
            batch.output_file_id.value().map(String::as_str),
            Some(format!("litellm/batch-out/{BATCH_ID}").as_str())
        );
        assert_eq!(
            batch.error_file_id.value().map(String::as_str),
            Some(format!("litellm/batch-error/{BATCH_ID}").as_str())
        );
    }
}

#[tokio::test]
async fn a_job_without_successful_rows_shows_no_output_unless_it_completed() {
    let JobPoll::Terminal(failed, _) = polled(job_body("Failed", counts(2, 0, 2))).await.unwrap()
    else {
        panic!("terminal");
    };
    assert!(failed.output_file_id.value().is_none());
    assert!(failed.error_file_id.value().is_none());
    let JobPoll::Terminal(done, _) = polled(job_body("Completed", counts(2, 2, 0)))
        .await
        .unwrap()
    else {
        panic!("terminal");
    };
    assert!(done.output_file_id.value().is_some());
    assert!(done.error_file_id.value().is_none());
}

#[tokio::test]
async fn a_job_answer_that_is_not_readable_is_malformed() {
    let outside = job_body(
        "Completed",
        json!({"outputDataConfig": {"s3OutputDataConfig": {"s3Uri": "s3://other-bucket/x/"}}}),
    );
    let other_job = json!({
        "jobArn": "arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/zzzzzzzzzzzz",
        "status": "InProgress"
    });
    for body in [json!({"jobArn": ARN}), outside, other_job] {
        let error = polled(body.clone()).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{body}");
    }
    let inside = job_body(
        "Completed",
        json!({"outputDataConfig": {"s3OutputDataConfig": {
            "s3Uri": format!("s3://{BUCKET}/litellm/batch-out/{BATCH_ID}/")}}}),
    );
    assert!(matches!(
        polled(inside).await.unwrap(),
        JobPoll::Terminal(..)
    ));
}

#[tokio::test]
async fn a_job_the_upstream_does_not_know_is_not_found() {
    let fake = Fake::start(vec![empty(404)]).await;
    let target = target(&fake);
    let view = target.view();
    let polled = BatchesProvider::poll(&target.adapter, &view, &sigv4(), &job_ref()).await;
    assert!(matches!(polled.unwrap(), JobPoll::NotFound));
}

#[tokio::test]
async fn a_job_reference_that_is_not_a_job_of_this_region_is_never_sent() {
    let fake = Fake::start(vec![empty(200)]).await;
    let target = target(&fake);
    let view = target.view();
    for name in [
        "short|arn:aws:bedrock:us-east-1:123456789012:model-invocation-job/abcdefgh1234".to_owned(),
        format!(
            "{BATCH_ID}|arn:aws:bedrock:eu-west-1:123456789012:model-invocation-job/abcdefgh1234"
        ),
        format!("{BATCH_ID}|https://evil.example.com/model-invocation-job/abcdefgh1234"),
        format!("{BATCH_ID}|abcdefgh1234"),
        String::new(),
    ] {
        let reference = ProviderJobRef::new(name.clone());
        let error = BatchesProvider::poll(&target.adapter, &view, &sigv4(), &reference)
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{name}"
        );
    }
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn stopping_posts_the_stop_path_and_reads_a_finished_job_as_terminal() {
    for (status, expected) in [
        (200u16, CancelAck::Accepted),
        (400, CancelAck::AlreadyTerminal),
    ] {
        let fake = Fake::start(vec![Behavior::Reply {
            status,
            headers: vec![("content-type", "application/json".to_owned())],
            body: b"{}".to_vec(),
        }])
        .await;
        let target = target(&fake);
        let view = target.view();
        let ack = BatchesProvider::cancel(&target.adapter, &view, &sigv4(), &job_ref())
            .await
            .unwrap();
        assert_eq!(ack, expected, "{status}");
        let sent = fake.only();
        assert_eq!(
            (sent.method.as_str(), sent.path.as_str()),
            ("POST", "/model-invocation-job/abcdefgh1234/stop")
        );
    }
}

fn converse_output(text: &str, usage: Option<(u64, u64)>) -> Value {
    let mut output = json!({
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn"
    });
    if let Some((input, out)) = usage {
        output["usage"] =
            json!({"inputTokens": input, "outputTokens": out, "totalTokens": input + out});
    }
    output
}

fn output_file() -> String {
    [
        json!({"recordId": "00000000000", "modelInput": {}, "modelOutput": converse_output("hello", Some((10, 5)))}),
        json!({"recordId": "00000000001", "modelInput": {}, "error": {"errorCode": 400, "errorMessage": "internal detail"}}),
        json!({"recordId": "00000000002", "modelInput": {}, "modelOutput": converse_output("no usage", None)}),
    ]
    .iter()
    .map(|row| format!("{row}\n"))
    .collect()
}

fn listing(keys: &[&str], truncated_with: Option<&str>) -> Behavior {
    let contents: String = keys
        .iter()
        .map(|key| format!("<Contents><Key>{key}</Key><Size>1</Size></Contents>"))
        .collect();
    let tail = match truncated_with {
        Some(token) => format!(
            "<IsTruncated>true</IsTruncated><NextContinuationToken>{token}</NextContinuationToken>"
        ),
        None => "<IsTruncated>false</IsTruncated>".to_owned(),
    };
    Behavior::Reply {
        status: 200,
        headers: vec![("content-type", "application/xml".to_owned())],
        body: format!(
            "<?xml version=\"1.0\"?><ListBucketResult><Name>{BUCKET}</Name><KeyCount>{}</KeyCount>{contents}{tail}</ListBucketResult>",
            keys.len()
        )
        .into_bytes(),
    }
}

fn out_key(name: &str) -> String {
    format!("litellm/batch-out/{BATCH_ID}/abcdefgh1234/{name}")
}

fn finalize_script() -> Vec<Behavior> {
    vec![
        listing(
            &[&out_key("a.jsonl.out"), &out_key("manifest.json.out")],
            None,
        ),
        bytes_reply(200, &output_file()),
    ]
}

fn running_status() -> batches::Batch {
    serde_json::from_value(json!({"id": BATCH_ID, "status": "completed"})).unwrap()
}

#[tokio::test]
async fn finalize_sums_the_answered_rows_and_counts_an_unreadable_row_as_one_request() {
    let fake = Fake::start(finalize_script()).await;
    let target = target(&fake);
    let view = target.view();
    let usage = BatchesProvider::finalize(
        &target.adapter,
        &view,
        &sigv4(),
        &job_ref(),
        &running_status(),
    )
    .await
    .unwrap();
    assert_eq!((usage.input_uncached, usage.output_text), (10, 5));
    assert_eq!(usage.requests, 2);
    assert_eq!(
        usage.usage_source,
        litellm_domain::usage::UsageSource::Estimated,
        "an unreadable answered row sends the batch to its admitted bound"
    );
    let sent = fake.requests();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0].path, format!("/{BUCKET}/"));
    assert_eq!(
        sent[0].query.as_deref(),
        Some(format!("list-type=2&prefix=litellm%2Fbatch-out%2F{BATCH_ID}%2F").as_str())
    );
    assert_eq!(sent[1].path, object_path(&out_key("a.jsonl.out")));
}

#[tokio::test]
async fn finalize_with_every_answered_row_readable_reports_upstream_usage() {
    let output: String = [
        json!({"recordId": "00000000000", "modelInput": {}, "modelOutput": converse_output("hello", Some((10, 5)))}),
        json!({"recordId": "00000000001", "modelInput": {}, "error": {"errorCode": 400, "errorMessage": "internal detail"}}),
    ]
    .iter()
    .map(|row| format!("{row}\n"))
    .collect();
    let fake = Fake::start(vec![
        listing(&[&out_key("a.jsonl.out")], None),
        bytes_reply(200, &output),
    ])
    .await;
    let target = target(&fake);
    let view = target.view();
    let usage = BatchesProvider::finalize(
        &target.adapter,
        &view,
        &sigv4(),
        &job_ref(),
        &running_status(),
    )
    .await
    .unwrap();
    assert_eq!((usage.input_uncached, usage.output_text), (10, 5));
    assert_eq!(usage.requests, 1, "a failed row is not billed");
    assert_eq!(
        usage.usage_source,
        litellm_domain::usage::UsageSource::Upstream
    );
}

#[tokio::test]
async fn the_listing_is_followed_across_pages_and_only_names_in_the_gateway_prefix_are_read() {
    let fake = Fake::start(vec![
        listing(&[&out_key("a.jsonl.out")], Some("tok+/=")),
        listing(&[&out_key("b.jsonl.out")], None),
        bytes_reply(200, &output_file()),
        bytes_reply(200, ""),
    ])
    .await;
    let target = target(&fake);
    let view = target.view();
    BatchesProvider::finalize(
        &target.adapter,
        &view,
        &sigv4(),
        &job_ref(),
        &running_status(),
    )
    .await
    .unwrap();
    let sent = fake.requests();
    assert_eq!(sent.len(), 4);
    assert!(
        sent[1]
            .query
            .as_deref()
            .unwrap()
            .ends_with("&continuation-token=tok%2B%2F%3D")
    );
    assert_eq!(sent[2].path, object_path(&out_key("a.jsonl.out")));
    assert_eq!(sent[3].path, object_path(&out_key("b.jsonl.out")));

    for key in [
        "other/prefix/a.jsonl.out",
        "litellm/../a.jsonl.out",
        "s3://other-bucket/a.jsonl.out",
    ] {
        let fake = Fake::start(vec![listing(&[key], None), bytes_reply(200, "")]).await;
        let target = target_for(&fake);
        let view = target.view();
        let error = BatchesProvider::finalize(
            &target.adapter,
            &view,
            &sigv4(),
            &job_ref(),
            &running_status(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{key}");
        assert_eq!(fake.requests().len(), 1, "{key}");
    }
}

fn target_for(fake: &Fake) -> Target {
    target(fake)
}

#[tokio::test]
async fn a_listing_that_cannot_be_read_is_malformed() {
    let entity = out_key("a&amp;b.jsonl.out");
    for body in [
        "<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>".to_owned(),
        "<ListBucketResult><IsTruncated>maybe</IsTruncated></ListBucketResult>".to_owned(),
        format!("<ListBucketResult><Contents><Key>{entity}</Key></Contents></ListBucketResult>"),
    ] {
        let fake = Fake::start(vec![bytes_reply(200, &body)]).await;
        let target = target(&fake);
        let view = target.view();
        let error = BatchesProvider::finalize(
            &target.adapter,
            &view,
            &sigv4(),
            &job_ref(),
            &running_status(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{body}");
    }
}

fn ids_script() -> Vec<Behavior> {
    vec![
        bytes_reply(200, &json!(["first", "second", "third"]).to_string()),
        listing(&[&out_key("a.jsonl.out")], None),
        bytes_reply(200, &output_file()),
    ]
}

#[tokio::test]
async fn the_output_file_is_read_as_openai_rows_keyed_by_the_custom_id() {
    let fake = Fake::start(ids_script()).await;
    let text = file_text(&target(&fake), &format!("litellm/batch-out/{BATCH_ID}"))
        .await
        .unwrap();
    let rows: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["custom_id"], json!("first"));
    assert_eq!(rows[0]["response"]["status_code"], json!(200));
    assert_eq!(
        rows[0]["response"]["body"]["choices"][0]["message"]["content"],
        json!("hello")
    );
    assert_eq!(rows[0]["error"], Value::Null);
    assert_eq!(rows[1]["custom_id"], json!("third"));
    assert!(!text.contains("internal detail"));
    assert_eq!(
        fake.requests()[0].path,
        object_path(&format!("litellm/batch-in/{BATCH_ID}.ids.json"))
    );
}

#[tokio::test]
async fn the_error_file_holds_only_failed_rows_with_a_fixed_message() {
    let fake = Fake::start(ids_script()).await;
    let text = file_text(&target(&fake), &format!("litellm/batch-error/{BATCH_ID}"))
        .await
        .unwrap();
    let rows: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["custom_id"], json!("second"));
    assert_eq!(rows[0]["response"], Value::Null);
    assert_eq!(rows[0]["error"]["code"], json!("upstream_error"));
    assert!(!text.contains("internal detail"));
}

#[tokio::test]
async fn a_result_row_whose_record_id_names_no_input_row_is_malformed_not_guessed() {
    for record in [json!("00000000009"), json!("abc"), json!(null), json!("")] {
        let row = json!({"recordId": record, "modelOutput": converse_output("x", Some((1, 1)))});
        let fake = Fake::start(vec![
            bytes_reply(200, &json!(["only"]).to_string()),
            listing(&[&out_key("a.jsonl.out")], None),
            bytes_reply(200, &format!("{row}\n")),
        ])
        .await;
        let error = file_text(&target(&fake), &format!("litellm/batch-out/{BATCH_ID}"))
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{record}");
    }
}

#[tokio::test]
async fn the_virtual_error_file_is_not_deletable_and_the_output_file_removes_the_output_directory()
{
    let fake = Fake::start(vec![
        listing(
            &[&out_key("a.jsonl.out"), &out_key("manifest.json.out")],
            None,
        ),
        empty(204),
    ])
    .await;
    let target = target(&fake);
    assert_eq!(
        delete_file(&target, &format!("litellm/batch-error/{BATCH_ID}"))
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    assert!(fake.requests().is_empty());
    assert_eq!(
        delete_file(&target, &format!("litellm/batch-out/{BATCH_ID}"))
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    let sent = fake.requests();
    let deleted: Vec<&str> = sent
        .iter()
        .filter(|request| request.method == "DELETE")
        .map(|request| request.path.as_str())
        .collect();
    assert_eq!(
        deleted,
        [
            object_path(&out_key("a.jsonl.out")).as_str(),
            object_path(&out_key("manifest.json.out")).as_str()
        ]
    );
}

/// An independent SigV4 implementation for S3: the path is encoded once (as received), the query
/// is sorted by name, and the payload hash is the signed `x-amz-content-sha256` header.
fn expected_s3_signature(recorded: &Recorded, authorization: &Authorization) -> String {
    let fields: Vec<&str> = authorization.scope.split('/').collect();
    let (date, region, service) = (fields[1], fields[2], fields[3]);
    let mut pairs: Vec<&str> = recorded
        .query
        .as_deref()
        .map(|query| query.split('&').collect())
        .unwrap_or_default();
    pairs.sort_unstable();
    let canonical_headers: String = authorization
        .signed
        .iter()
        .map(|name| format!("{name}:{}\n", recorded.headers[name].trim()))
        .collect();
    let canonical = format!(
        "{}\n{}\n{}\n{canonical_headers}\n{}\n{}",
        recorded.method,
        recorded.path,
        pairs.join("&"),
        authorization.signed.join(";"),
        recorded.headers["x-amz-content-sha256"]
    );
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{}\n{date}/{region}/{service}/aws4_request\n{}",
        recorded.headers["x-amz-date"],
        hex::encode(Sha256::digest(canonical.as_bytes()))
    );
    let key = [date, region, service, "aws4_request"]
        .iter()
        .fold(format!("AWS4{SECRET_KEY}").into_bytes(), |key, scope| {
            hmac_sha256(&key, scope.as_bytes())
        });
    hex::encode(hmac_sha256(&key, to_sign.as_bytes()))
}

#[tokio::test]
async fn s3_requests_carry_the_signature_an_independent_implementation_computes() {
    let fake = Fake::start(vec![bytes_reply(200, "x"), empty(200), listing(&[], None)]).await;
    let target = target(&fake);
    file_text(&target, "litellm/files/a:b+c").await.unwrap();
    let request = upload_of(json!({"purpose": "batch"}), vec![part("file", "payload")]);
    create_file(&target, request, &sigv4()).await.unwrap();
    let view = target.view();
    let listed = BatchesProvider::finalize(
        &target.adapter,
        &view,
        &sigv4(),
        &job_ref(),
        &running_status(),
    )
    .await
    .unwrap();
    assert_eq!(listed.requests, 0);
    let sent = fake.requests();
    assert_eq!(sent.len(), 3);
    assert_eq!(sent[0].path, "/bkt-test/litellm/files/a%3Ab%2Bc");
    for recorded in &sent {
        let authorization = parse_authorization(&recorded.headers["authorization"]);
        assert!(
            authorization
                .signed
                .contains(&"x-amz-content-sha256".to_owned())
        );
        assert_eq!(
            expected_s3_signature(recorded, &authorization),
            authorization.signature,
            "{} {}",
            recorded.method,
            recorded.path
        );
    }
}

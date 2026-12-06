//! P5 follow-up C-8: the service-aware host allowlist of the aws crate, Amazon Polly speech and
//! Amazon Textract text detection. The upstream is the `Fake` of the parent module (narrow D2
//! exception): request bodies follow the AWS pages named in the register and are not claimed to be
//! recorded. An organization's endpoint can only be an official host, so the positive host cases
//! stop at a signer that records the scope it is asked for and then refuses.

use std::str::FromStr;
use std::time::SystemTime;

use futures_util::future::BoxFuture;
use litellm_domain::usage::ServiceUnit;
use litellm_infra_providers_aws::{
    POLLY_ID, PollyAdapter, TEXTRACT_ID, TEXTRACT_MODEL, TextractAdapter,
};
use litellm_ports::media::{MediaBody, OcrCall};
use litellm_ports::provider::{
    AudioProvider, AwsCredentials, AwsSessionKeys, OcrProvider, SigningError,
};
use litellm_protocol::{audio, ocr};
use rust_decimal::Decimal;

use super::*;

const REGION: [(&str, &str); 1] = [("region", "us-east-1")];
const CHARACTERS: &str = "x-amzn-requestcharacters";

pub(super) fn deps() -> BedrockDeps {
    BedrockDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    }
}

fn dec(text: &str) -> Decimal {
    Decimal::from_str(text).unwrap()
}

pub(super) fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

pub(super) struct Rejecting(Mutex<Vec<(String, String, String)>>);

impl Rejecting {
    pub(super) fn new() -> (Arc<Rejecting>, ResolvedCredentials) {
        let signer = Arc::new(Rejecting(Mutex::new(Vec::new())));
        let credentials = ResolvedCredentials::AwsSigV4(signer.clone());
        (signer, credentials)
    }

    pub(super) fn seen(&self) -> Vec<(String, String, String)> {
        self.0.lock().unwrap().clone()
    }
}

impl AwsCredentials for Rejecting {
    fn sign<'a>(
        &'a self,
        req: &'a mut http::Request<Bytes>,
        service: &'a str,
        region: &'a str,
        _: SystemTime,
    ) -> BoxFuture<'a, Result<(), SigningError>> {
        Box::pin(async move {
            self.0.lock().unwrap().push((
                service.to_owned(),
                region.to_owned(),
                req.uri().host().unwrap_or_default().to_owned(),
            ));
            Err(SigningError("test signer refuses".to_owned()))
        })
    }

    fn session_keys(&self) -> BoxFuture<'_, Result<AwsSessionKeys, SigningError>> {
        Box::pin(std::future::ready(Err(SigningError(
            "test signer refuses".to_owned(),
        ))))
    }
}

pub(super) fn organization(target: &mut Target) {
    target.row.owner_org = Some(OrgId::new(Ulid::new()));
}

fn audio_reply(characters: Option<&str>, content_type: &str, body: &[u8]) -> Behavior {
    let mut headers = vec![("content-type", content_type.to_owned())];
    if let Some(characters) = characters {
        headers.push((CHARACTERS, characters.to_owned()));
    }
    Behavior::Reply {
        status: 200,
        headers,
        body: body.to_vec(),
    }
}

fn speech_request(extra: Value) -> audio::SpeechRequest {
    let mut body = json!({"model": "client", "input": "hello", "voice": "alloy"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

async fn speak(
    target: &Target,
    request: audio::SpeechRequest,
    credentials: &ResolvedCredentials,
) -> Result<(Bytes, Usage), UpstreamError> {
    let polly = PollyAdapter::new(deps()).unwrap();
    let view = target.view();
    let span = tracing::Span::none();
    match polly
        .speech(call(request, &view, credentials, &span))
        .await?
    {
        Outcome::Complete(audio, usage) => Ok((audio, usage)),
        Outcome::Stream(_) => panic!("audio is not streamed"),
    }
}

fn characters_of(usage: &Usage) -> Decimal {
    usage
        .service
        .get(&ServiceUnit::TtsCharacters)
        .unwrap()
        .value()
}

#[tokio::test]
async fn polly_posts_the_signed_synthesis_body_and_bills_the_characters_it_reports() {
    let fake = Fake::start(vec![audio_reply(Some("5"), "audio/mpeg", b"ID3-audio")]).await;
    let target = Target::new(&fake.base, "neural", &REGION);
    let request = speech_request(json!({"input": "<speak>hello</speak>"}));
    let (audio, usage) = speak(&target, request, &sigv4()).await.unwrap();
    assert_eq!(audio.as_ref(), b"ID3-audio");
    let sent = fake.only();
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/speech")
    );
    assert_eq!(
        sent.json(),
        json!({
            "Engine": "neural", "OutputFormat": "mp3", "Text": "<speak>hello</speak>",
            "TextType": "ssml", "VoiceId": "Joanna"
        })
    );
    assert!(
        sent.headers["authorization"].contains("/us-east-1/polly/aws4_request"),
        "{}",
        sent.headers["authorization"]
    );
    assert_eq!(characters_of(&usage), dec("5"));
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert_eq!(usage.requests, 1);
}

#[tokio::test]
async fn polly_maps_the_format_voice_and_polly_parameters() {
    let fake = Fake::start(vec![audio_reply(None, "audio/ogg", b"ogg")]).await;
    let target = Target::new(&fake.base, "long-form", &REGION);
    let request = speech_request(json!({
        "input": "plain text", "voice": {"name": "Zeina"}, "response_format": "opus",
        "language_code": "arb", "lexicon_names": ["lex1", "lex2"], "sample_rate": 16000
    }));
    let (_, usage) = speak(&target, request, &sigv4()).await.unwrap();
    assert_eq!(
        fake.only().json(),
        json!({
            "Engine": "long-form", "OutputFormat": "ogg_vorbis", "Text": "plain text",
            "TextType": "text", "VoiceId": "Zeina", "LanguageCode": "arb",
            "LexiconNames": ["lex1", "lex2"], "SampleRate": "16000"
        })
    );
    assert_eq!(characters_of(&usage), dec("10"));
    assert_eq!(usage.usage_source, UsageSource::Estimated);
}

#[tokio::test]
async fn polly_refuses_what_it_cannot_express_before_sending() {
    let cases = [
        ("neural", json!({"response_format": "wav"})),
        ("neural", json!({"response_format": "aac"})),
        ("neural", json!({"response_format": "flac"})),
        ("neural", json!({"stream_format": "sse"})),
        ("neural", json!({"speed": 1.5})),
        ("neural", json!({"instructions": "calm"})),
        ("neural", json!({"voice": 7})),
        ("neural", json!({"voice": "Jo anna"})),
        ("neural", json!({"voice": {"name": "Joanna", "id": "x"}})),
        ("neural", json!({"sample_rate": "16k"})),
        ("neural", json!({"language_code": "en US"})),
        (
            "neural",
            json!({"lexicon_names": ["a", "b", "c", "d", "e", "f"]}),
        ),
        ("neural", json!({"lexicon_names": "a"})),
        ("neural", json!({"surprise": true})),
        ("bogus", json!({})),
    ];
    for (engine, extra) in cases {
        let fake = Fake::start(vec![audio_reply(None, "audio/mpeg", b"x")]).await;
        let target = Target::new(&fake.base, engine, &REGION);
        let error = speak(&target, speech_request(extra.clone()), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
        assert!(fake.requests().is_empty(), "{extra}");
    }
}

#[tokio::test]
async fn polly_fails_closed_on_an_answer_that_is_not_audio_or_overstates_the_billing() {
    let replies = [
        audio_reply(Some("5"), "application/json", b"{}"),
        audio_reply(Some("5"), "audio/mpeg", b""),
        audio_reply(Some("6"), "audio/mpeg", b"x"),
        audio_reply(Some("many"), "audio/mpeg", b"x"),
    ];
    for reply in replies {
        let fake = Fake::start(vec![reply]).await;
        let target = Target::new(&fake.base, "standard", &REGION);
        let error = speak(&target, speech_request(json!({})), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    }
}

#[tokio::test]
async fn polly_only_sends_under_an_aws_identity() {
    let bearer = ResolvedCredentials::Header {
        name: http::HeaderName::from_static("authorization"),
        value: SecretValue::new("Bearer key"),
    };
    for credentials in [ResolvedCredentials::None, bearer] {
        let fake = Fake::start(vec![audio_reply(None, "audio/mpeg", b"x")]).await;
        let target = Target::new(&fake.base, "standard", &REGION);
        let error = speak(&target, speech_request(json!({})), &credentials)
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
        assert!(fake.requests().is_empty());
    }
}

#[tokio::test]
async fn polly_classifies_an_upstream_refusal_without_billing_it() {
    let fake = Fake::start(vec![error_reply(
        400,
        "InvalidSsmlException",
        r#"{"message":"bad ssml"}"#,
    )])
    .await;
    let target = Target::new(&fake.base, "standard", &REGION);
    let error = speak(&target, speech_request(json!({})), &sigv4())
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.status, error.sent),
        (UpstreamErrorClass::BadRequest, Some(400), true)
    );
}

#[test]
fn polly_bounds_a_call_by_the_characters_of_its_input() {
    let polly = PollyAdapter::new(deps()).unwrap();
    let target = Target::new("http://127.0.0.1:1", "neural", &REGION);
    let request = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Speech(speech_request(
            json!({"input": "x".repeat(100)}),
        ))),
        raw: Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let bound = polly.bound(&target.view(), &request, &price()).unwrap();
    assert_eq!(bound.amount.amount(), dec("100") * dec("0.000016"));
    let unpriced = Target::new("http://127.0.0.1:1", "bogus", &REGION);
    assert_eq!(
        polly
            .bound(&unpriced.view(), &request, &price())
            .unwrap_err()
            .reason,
        "price_missing"
    );
}

const POLLY_HOSTS: [(&str, Option<&str>, bool); 13] = [
    ("https://polly.us-east-1.amazonaws.com", None, true),
    ("https://polly-fips.us-east-1.amazonaws.com", None, true),
    ("https://polly.cn-north-1.amazonaws.com.cn", None, true),
    (
        "https://polly.us-east-1.amazonaws.com",
        Some("us-east-1"),
        true,
    ),
    (
        "https://polly.us-east-1.amazonaws.com",
        Some("us-west-2"),
        false,
    ),
    ("http://polly.us-east-1.amazonaws.com", None, false),
    ("https://polly.us-east-1.amazonaws.com:8443", None, false),
    ("https://user@polly.us-east-1.amazonaws.com", None, false),
    (
        "https://polly.us-east-1.amazonaws.com.evil.test",
        None,
        false,
    ),
    ("https://polly.us-east-1.amazonaws.org", None, false),
    ("https://textract.us-east-1.amazonaws.com", None, false),
    (
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        None,
        false,
    ),
    ("https://127.0.0.1", Some("us-east-1"), false),
];

#[tokio::test]
async fn an_organizations_polly_endpoint_must_be_an_official_polly_host_in_its_region() {
    for (base, region, allowed) in POLLY_HOSTS {
        let pairs: Vec<(&str, &str)> = region.map(|r| ("region", r)).into_iter().collect();
        let mut target = Target::new(base, "neural", &pairs);
        organization(&mut target);
        let (signer, credentials) = Rejecting::new();
        let error = speak(&target, speech_request(json!({})), &credentials)
            .await
            .unwrap_err();
        if allowed {
            assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false), "{base}");
            assert_eq!(signer.seen().len(), 1, "{base}");
            assert_eq!(signer.seen()[0].0, "polly", "{base}");
        } else {
            assert_eq!(
                unsent(&error),
                (UpstreamErrorClass::Server, false),
                "{base}"
            );
            assert!(signer.seen().is_empty(), "{base}");
        }
    }
}

#[tokio::test]
async fn an_organizations_bedrock_endpoint_cannot_name_another_services_host() {
    for base in [
        "https://polly.us-east-1.amazonaws.com",
        "https://textract.us-east-1.amazonaws.com",
        "https://bedrock.us-east-1.amazonaws.com",
    ] {
        let mut target = Target::new(base, NOVA, &[]);
        organization(&mut target);
        let (signer, credentials) = Rejecting::new();
        let outcome = target
            .chat(
                json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}),
                &credentials,
            )
            .await;
        assert_eq!(
            unsent(&failure(outcome)),
            (UpstreamErrorClass::Server, false),
            "{base}"
        );
        assert!(signer.seen().is_empty(), "{base}");
    }
    let mut target = Target::new("https://bedrock-runtime.us-west-2.amazonaws.com", NOVA, &[]);
    organization(&mut target);
    let (signer, credentials) = Rejecting::new();
    let outcome = target
        .chat(
            json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}),
            &credentials,
        )
        .await;
    assert_eq!(unsent(&failure(outcome)), (UpstreamErrorClass::Auth, false));
    assert_eq!(signer.seen()[0].0, "bedrock");
    assert_eq!(signer.seen()[0].1, "us-west-2");
}

fn document(mime: &str, bytes: &[u8]) -> Value {
    json!({"type": "image_url", "image_url": format!("data:{mime};base64,{}", STANDARD.encode(bytes))})
}

fn ocr_request(document: Value) -> ocr::Request {
    serde_json::from_value(json!({"model": "client", "document": document})).unwrap()
}

async fn detect(
    target: &Target,
    request: ocr::Request,
    credentials: &ResolvedCredentials,
) -> Result<(ocr::Response, Usage), UpstreamError> {
    let textract = TextractAdapter::new(deps()).unwrap();
    let view = target.view();
    let span = tracing::Span::none();
    textract.ocr(call(request, &view, credentials, &span)).await
}

fn detected(pages: u64, blocks: Value) -> Behavior {
    json_reply(&json!({"DocumentMetadata": {"Pages": pages}, "Blocks": blocks}))
}

#[tokio::test]
async fn textract_posts_the_inline_document_and_reads_the_lines_as_one_page() {
    let fake = Fake::start(vec![detected(
        1,
        json!([
            {"BlockType": "PAGE", "Page": 1},
            {"BlockType": "LINE", "Text": "Hello", "Page": 1},
            {"BlockType": "WORD", "Text": "Hello", "Page": 1},
            {"BlockType": "LINE", "Text": "World"}
        ]),
    )])
    .await;
    let target = Target::new(&fake.base, TEXTRACT_MODEL, &REGION);
    let bytes = b"\x89PNG-image-bytes";
    let (response, usage) = detect(&target, ocr_request(document("image/png", bytes)), &sigv4())
        .await
        .unwrap();
    let sent = fake.only();
    assert_eq!((sent.method.as_str(), sent.path.as_str()), ("POST", "/"));
    assert_eq!(sent.headers["x-amz-target"], "Textract.DetectDocumentText");
    assert_eq!(sent.headers["content-type"], "application/x-amz-json-1.1");
    assert_eq!(
        sent.json(),
        json!({"Document": {"Bytes": STANDARD.encode(bytes)}})
    );
    assert!(
        sent.headers["authorization"].contains("/us-east-1/textract/aws4_request"),
        "{}",
        sent.headers["authorization"]
    );
    assert_eq!(response.pages.len(), 1);
    assert_eq!(
        (response.pages[0].index, response.pages[0].markdown.as_str()),
        (0, "Hello\nWorld")
    );
    let info = response.usage_info.unwrap();
    assert_eq!(info.pages_processed, 1);
    assert_eq!(
        info.doc_size_bytes.value().copied(),
        u64::try_from(bytes.len()).ok()
    );
    assert_eq!(
        usage.service.get(&ServiceUnit::OcrPages).unwrap().value(),
        dec("1")
    );
    assert_eq!(usage.usage_source, UsageSource::Upstream);
}

#[tokio::test]
async fn textract_only_reads_an_inline_document_of_a_type_it_accepts() {
    let big = vec![0u8; 10 * 1024 * 1024 + 1];
    let cases = [
        json!({"type": "document_url", "document_url": "https://example.test/a.pdf"}),
        json!({"type": "file", "file_id": "file-1"}),
        json!({"type": "image_url", "image_url": "s3://bucket/key.png"}),
        json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}),
        document("text/plain", b"hello"),
        document("image/png", b""),
        document("image/png", &big),
        json!({"type": "image_url", "image_url": "data:image/png;base64,***"}),
        json!({"type": "image_url", "image_url": "data:image/png,rawbytes"}),
        json!("not-an-object"),
    ];
    for document in cases {
        let fake = Fake::start(vec![detected(1, json!([]))]).await;
        let target = Target::new(&fake.base, TEXTRACT_MODEL, &REGION);
        let error = detect(&target, ocr_request(document.clone()), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{}",
            document.to_string().chars().take(80).collect::<String>()
        );
        assert!(fake.requests().is_empty());
    }
}

#[tokio::test]
async fn textract_refuses_parameters_a_single_page_operation_cannot_honour() {
    let png = document("image/png", b"x");
    let requests = [
        json!({"model": "client", "document": png, "pages": [0]}),
        json!({"model": "client", "document": png, "include_image_base64": true}),
        json!({"model": "client", "document": png, "image_limit": 1}),
        json!({"model": "client", "document": png, "bbox_annotation_format": {}}),
    ];
    for request in requests {
        let fake = Fake::start(vec![detected(1, json!([]))]).await;
        let target = Target::new(&fake.base, TEXTRACT_MODEL, &REGION);
        let error = detect(&target, serde_json::from_value(request).unwrap(), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
        assert!(fake.requests().is_empty());
    }
    let fake = Fake::start(vec![detected(1, json!([]))]).await;
    let target = Target::new(&fake.base, "analyze-document", &REGION);
    let error = detect(&target, ocr_request(png), &sigv4())
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn textract_fails_closed_on_an_answer_it_cannot_read_or_that_exceeds_one_page() {
    let replies = [
        detected(2, json!([{"BlockType": "LINE", "Text": "a", "Page": 1}])),
        detected(0, json!([])),
        detected(1, json!([{"BlockType": "LINE", "Page": 1}])),
        detected(1, json!([{"BlockType": "LINE", "Text": "a", "Page": 2}])),
        json_reply(&json!({"Blocks": []})),
        json_reply(&json!({"DocumentMetadata": {"Pages": 1}})),
    ];
    for reply in replies {
        let fake = Fake::start(vec![reply]).await;
        let target = Target::new(&fake.base, TEXTRACT_MODEL, &REGION);
        let error = detect(&target, ocr_request(document("image/png", b"x")), &sigv4())
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    }
}

#[tokio::test]
async fn textract_only_sends_under_an_aws_identity_and_to_its_own_hosts() {
    let fake = Fake::start(vec![detected(1, json!([]))]).await;
    let target = Target::new(&fake.base, TEXTRACT_MODEL, &REGION);
    let error = detect(
        &target,
        ocr_request(document("image/png", b"x")),
        &ResolvedCredentials::None,
    )
    .await
    .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    assert!(fake.requests().is_empty());
    for (base, allowed) in [
        ("https://textract.eu-west-1.amazonaws.com", true),
        ("https://textract-fips.us-east-1.amazonaws.com", true),
        ("https://polly.us-east-1.amazonaws.com", false),
        ("https://bedrock-runtime.us-east-1.amazonaws.com", false),
        ("https://textract.us-east-1.amazonaws.com:8443", false),
    ] {
        let mut target = Target::new(base, TEXTRACT_MODEL, &[]);
        organization(&mut target);
        let (signer, credentials) = Rejecting::new();
        let error = detect(
            &target,
            ocr_request(document("image/png", b"x")),
            &credentials,
        )
        .await
        .unwrap_err();
        let expected = if allowed {
            (UpstreamErrorClass::Auth, false)
        } else {
            (UpstreamErrorClass::Server, false)
        };
        assert_eq!(unsent(&error), expected, "{base}");
        assert_eq!(signer.seen().len(), usize::from(allowed), "{base}");
    }
}

#[test]
fn textract_is_refused_at_admission_while_the_catalog_has_no_price_for_it() {
    let textract = TextractAdapter::new(deps()).unwrap();
    let target = Target::new("http://127.0.0.1:1", TEXTRACT_MODEL, &REGION);
    let request = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Ocr(OcrCall {
            request: ocr_request(document("image/png", b"x")),
            pages: None,
        })),
        raw: Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    assert_eq!(
        textract
            .bound(&target.view(), &request, &price())
            .unwrap_err()
            .reason,
        "price_missing"
    );
}

/// Ruling 118: a model with no price is refused for its price under every scope, also when the
/// body is one the adapter does not serve (a reason a soft budget would admit).
#[test]
fn polly_and_textract_refuse_an_unpriced_model_for_its_price_before_an_unserved_body() {
    let speech = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Speech(speech_request(json!({"input": "x"})))),
        raw: Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let ocr = FrozenRequest {
        body: FrozenBody::Media(MediaBody::Ocr(OcrCall {
            request: ocr_request(document("image/png", b"x")),
            pages: None,
        })),
        ..speech.clone()
    };
    let polly = PollyAdapter::new(deps()).unwrap();
    let unpriced = Target::new("http://127.0.0.1:1", "bogus", &REGION);
    let refused = polly.bound(&unpriced.view(), &ocr, &price()).unwrap_err();
    assert_eq!((refused.unit, refused.reason), ("cost", "price_missing"));
    assert!(refused.refused_under_every_scope());
    let textract = TextractAdapter::new(deps()).unwrap();
    let target = Target::new("http://127.0.0.1:1", TEXTRACT_MODEL, &REGION);
    let refused = textract
        .bound(&target.view(), &speech, &price())
        .unwrap_err();
    assert_eq!((refused.unit, refused.reason), ("cost", "price_missing"));
    assert!(refused.refused_under_every_scope());
}

#[test]
fn the_adapters_report_their_own_provider_ids() {
    assert_eq!(PollyAdapter::new(deps()).unwrap().id().0, POLLY_ID);
    assert_eq!(TextractAdapter::new(deps()).unwrap().id().0, TEXTRACT_ID);
}

//! Bedrock audio transcription over Converse, per the reference
//! `a713ed6bab:litellm-rust/crates/llms/src/bedrock/audio_transcription/mod.rs`. The upstream is the
//! `Fake` of the parent module; the reply bodies follow the reference's own test cases and are not
//! claimed to be recorded from AWS (live acceptance is debt in the register). Billing is by the
//! seconds of the audio sent ([用户裁定 2026-12-04]): the adapter reports no token, and a catalog row
//! without a per-second price is refused at admission.

use litellm_infra_providers_aws::family_protocols;
use litellm_ports::media::{MediaBody, Staged, StagedFile};
use litellm_ports::provider::{AudioProvider, Upload, UploadPart};
use litellm_protocol::audio;
use rust_decimal::Decimal;

use super::*;

const VOXTRAL: &str = "mistral.voxtral-mini-3b-2507";
const REGION: [(&str, &str); 1] = [("region", "us-east-1")];
const INSTRUCTION: &str = "Transcribe the audio. Respond with only the transcript.";

fn converse_reply(content: Value) -> Behavior {
    json_reply(&json!({
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 390, "outputTokens": 60, "totalTokens": 450}
    }))
}

async fn transcribe(
    target: &Target,
    extra: Value,
    filename: &str,
    content_type: Option<&str>,
) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
    let mut fields = json!({"model": "client"});
    fields
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let upload = Upload {
        fields: serde_json::from_value(fields).unwrap(),
        files: vec![UploadPart {
            field: "file".to_owned(),
            filename: Some(filename.to_owned()),
            content_type: content_type.map(str::to_owned),
            body: stream::once(std::future::ready(Ok(Bytes::from_static(&[1, 2])))).boxed(),
        }],
    };
    let view = target.view();
    let span = tracing::Span::none();
    let credentials = sigv4();
    match target
        .adapter
        .transcribe(call(upload, &view, &credentials, &span))
        .await?
    {
        Outcome::Complete(response, usage) => Ok((response, usage)),
        Outcome::Stream(_) => panic!("a transcription, not a stream"),
    }
}

fn staged(model: &str) -> FrozenBody {
    FrozenBody::Media(MediaBody::Transcription(Staged {
        fields: serde_json::from_value(json!({"model": model})).unwrap(),
        files: vec![StagedFile {
            field: "file".to_owned(),
            filename: Some("a.wav".to_owned()),
            content_type: Some("audio/wav".to_owned()),
            data: Bytes::from_static(b"x"),
            duration_seconds: Some(Decimal::ONE),
            dimensions: None,
        }],
    }))
}

#[tokio::test]
async fn transcription_posts_signed_converse_audio_and_returns_the_reply_text() {
    let fake = Fake::start(vec![converse_reply(
        json!([{"text": "hello "}, {"text": "world"}]),
    )])
    .await;
    let target = Target::new(&fake.base, VOXTRAL, &REGION);
    let (response, usage) = transcribe(&target, json!({}), "sample.wav", None)
        .await
        .unwrap();
    let sent = fake.only();
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/model/mistral.voxtral-mini-3b-2507/converse")
    );
    assert_eq!(
        sent.json(),
        json!({
            "messages": [{"role": "user", "content": [
                {"audio": {"format": "wav", "source": {"bytes": "AQI="}}},
                {"text": INSTRUCTION}
            ]}],
            "inferenceConfig": {"maxTokens": 4096, "temperature": 0}
        })
    );
    assert!(
        sent.headers["authorization"].contains("/us-east-1/bedrock/aws4_request"),
        "{}",
        sent.headers["authorization"]
    );
    assert_eq!(
        serde_json::to_value(&response).unwrap()["text"],
        "hello world"
    );
    assert_eq!(usage.requests, 1);
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    assert!(usage.service.is_empty(), "{:?}", usage.service);
    assert_eq!((usage.input_uncached, usage.audio_in), (0, 0));
    assert_eq!(usage.output_text, 0);
}

#[tokio::test]
async fn transcription_instruction_carries_language_prompt_and_client_temperature() {
    let fake = Fake::start(vec![converse_reply(json!([{"text": "hola"}]))]).await;
    let target = Target::new(&fake.base, VOXTRAL, &REGION);
    transcribe(
        &target,
        json!({"language": "en", "prompt": "Speaker names", "temperature": 0.4,
               "response_format": "json"}),
        "clip.bin",
        Some("audio/mpeg"),
    )
    .await
    .unwrap();
    let body = fake.only().json();
    assert_eq!(
        body["messages"][0]["content"][1]["text"],
        format!("{INSTRUCTION} The audio language is en. Additional context: Speaker names")
    );
    assert_eq!(body["messages"][0]["content"][0]["audio"]["format"], "mp3");
    assert_eq!(body["inferenceConfig"]["temperature"], json!(0.4));
}

#[tokio::test]
async fn transcription_refuses_what_it_cannot_express_before_sending() {
    let fake = Fake::start(vec![converse_reply(json!([{"text": "x"}]))]).await;
    let voxtral = Target::new(&fake.base, VOXTRAL, &REGION);
    let claude = Target::new(
        &fake.base,
        "anthropic.claude-3-haiku-20240307-v1:0",
        &REGION,
    );
    let cases = [
        (&claude, json!({}), "a.wav"),
        (
            &voxtral,
            json!({"response_format": "verbose_json"}),
            "a.wav",
        ),
        (&voxtral, json!({"response_format": "srt"}), "a.wav"),
        (&voxtral, json!({"stream": true}), "a.wav"),
        (
            &voxtral,
            json!({"timestamp_granularities": ["word"]}),
            "a.wav",
        ),
        (&voxtral, json!({}), "a.aiff"),
        (&voxtral, json!({}), "noextension"),
    ];
    for (target, extra, filename) in cases {
        let error = transcribe(target, extra.clone(), filename, None)
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra} {filename}"
        );
    }
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn transcription_reply_with_a_non_text_block_is_a_sent_server_error() {
    let fake = Fake::start(vec![converse_reply(json!([{"image": {}}]))]).await;
    let target = Target::new(&fake.base, VOXTRAL, &REGION);
    let error = transcribe(&target, json!({}), "a.wav", None)
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[test]
fn transcription_is_a_family_protocol_of_voxtral_models_and_profiles_only() {
    for model in [
        VOXTRAL,
        "mistral.voxtral-small-24b-2507",
        "us.mistral.voxtral-mini-3b-2507",
    ] {
        assert!(
            family_protocols(model).contains(Protocol::Transcription),
            "{model}"
        );
    }
    for model in [
        "anthropic.claude-3-haiku-20240307-v1:0",
        "mistral.mistral-large-2402-v1:0",
        "amazon.nova-2-sonic-v1:0",
    ] {
        assert!(
            !family_protocols(model).contains(Protocol::Transcription),
            "{model}"
        );
    }
}

#[test]
fn transcription_bound_refuses_a_model_without_a_per_second_price() {
    let target = Target::new(
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        VOXTRAL,
        &REGION,
    );
    let refused = target.bound(staged(VOXTRAL), None).unwrap_err();
    assert_eq!(refused.reason, "price_missing");
    assert!(
        refused.refused_under_every_scope(),
        "refused with or without a hard budget"
    );
    let claude = Target::new(
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        "anthropic.claude-3-haiku-20240307-v1:0",
        &REGION,
    );
    let refused = claude
        .bound(staged("anthropic.claude-3-haiku-20240307-v1:0"), None)
        .unwrap_err();
    assert_eq!(refused.reason, "protocol_not_served");
}

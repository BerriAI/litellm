//! Gemini TTS on vertex_ai through Cloud Text-to-Speech (ruling 44): the synthesize body of the
//! reference `litellm/llms/vertex_ai/text_to_speech/transformation.py` Gemini branch, the regional
//! host of the deployment's location, the audio tokens of the audio returned and the token-priced
//! bound. Doc example, not recorded; served by the parent module's `Upstream`. Live acceptance is
//! debt in `docs/superpowers/live-acceptance-register.md`.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_infra_providers_google::audio::{
    gemini_audio_tokens, gemini_synthesize_url, is_speech_endpoint,
};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::AudioProvider;
use litellm_protocol::audio;

use super::p5_s5a::{InlinePrices, media_bound};
use super::*;

const GEMINI_TTS: &str = "gemini-2.5-flash-tts";

fn speech_request(fields: Value) -> audio::SpeechRequest {
    let mut body = json!({"model": "client", "input": "Hello world", "voice": "alloy"});
    for (name, value) in fields.as_object().unwrap() {
        body[name] = value.clone();
    }
    serde_json::from_value(body).unwrap()
}

async fn speech(
    target: &Target,
    request: audio::SpeechRequest,
) -> Result<(Bytes, Usage), UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    match VertexAdapter::new(deps())
        .speech(call(request, &view, &creds, &span))
        .await?
    {
        Outcome::Complete(audio, usage) => Ok((audio, usage)),
        Outcome::Stream(_) => panic!("speech answers with one body"),
    }
}

/// One second of MP3 at 32 kbps: an ID3 tag padded to 4,000 bytes.
fn one_second_mp3() -> Vec<u8> {
    let mut audio = b"ID3".to_vec();
    audio.resize(4000, 0);
    audio
}

fn synthesized(audio: &[u8]) -> Value {
    json!({"audioContent": STANDARD.encode(audio)})
}

#[tokio::test]
async fn gemini_tts_sends_the_model_a_gemini_voice_and_the_prompt_and_bills_audio_tokens() {
    let audio = one_second_mp3();
    let upstream = Upstream::start(Reply::json(200, &synthesized(&audio))).await;
    let target = Target::vertex(&upstream.base(), GEMINI_TTS, &[]);
    let request = speech_request(json!({
        "voice": "echo", "instructions": "Speak warmly", "response_format": "mp3"
    }));
    let (returned, usage) = speech(&target, request).await.unwrap();
    assert_eq!(returned, Bytes::from(audio));
    let seen = upstream.only_request();
    assert_eq!(
        (seen.method.as_str(), seen.path.as_str()),
        ("POST", "/v1/text:synthesize")
    );
    assert_eq!(
        seen.headers["authorization"].to_str().unwrap(),
        format!("Bearer {TOKEN}")
    );
    assert_eq!(seen.headers["x-goog-user-project"], "proj-1");
    assert_eq!(
        seen.body,
        json!({
            "input": {"text": "Hello world", "prompt": "Speak warmly"},
            "voice": {"languageCode": "en-US", "modelName": GEMINI_TTS, "name": "Charon"},
            "audioConfig": {"audioEncoding": "MP3", "speakingRate": 1.0}
        })
    );
    assert_eq!(
        (usage.input_uncached, usage.audio_out, usage.requests),
        (24, 25, 1),
        "the text and prompt at their UTF-8 bytes with the joining byte, 25 audio tokens a second"
    );
    assert!(usage.service.is_empty(), "no character unit");
}

#[tokio::test]
async fn gemini_tts_without_a_voice_speaks_kore_and_a_voice_object_keeps_its_language() {
    let upstream = Upstream::start(Reply::json(200, &synthesized(&one_second_mp3()))).await;
    let target = Target::vertex(&upstream.base(), GEMINI_TTS, &[]);
    speech(
        &target,
        speech_request(json!({"voice": null, "response_format": "mp3"})),
    )
    .await
    .unwrap();
    let voice = json!({"languageCode": "de-DE", "voiceName": "shimmer"});
    speech(
        &target,
        speech_request(json!({"voice": voice, "response_format": "mp3"})),
    )
    .await
    .unwrap();
    let seen = upstream.seen.lock().unwrap().clone();
    assert_eq!(
        seen[0].body["voice"],
        json!({"languageCode": "en-US", "modelName": GEMINI_TTS, "name": "Kore"})
    );
    assert_eq!(
        seen[1].body["voice"],
        json!({"languageCode": "de-DE", "modelName": GEMINI_TTS, "name": "Achernar"})
    );
}

#[tokio::test]
async fn gemini_tts_refuses_what_cloud_tts_cannot_serve_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &synthesized(&one_second_mp3()))).await;
    let target = Target::vertex(&upstream.base(), GEMINI_TTS, &[]);
    let long = "a".repeat(4001);
    for fields in [
        json!({"response_format": "wav"}),
        json!({"response_format": "flac"}),
        json!({"input": long}),
        json!({"instructions": long}),
        json!({"input": ""}),
        json!({"voice": "en-US-Studio-O"}),
        json!({"voice": {"name": "Kore", "multiSpeakerVoiceConfig": {}}}),
        json!({"voice": "Kore/../x"}),
        json!({"stream_format": "sse"}),
        json!({"speed": 5.0}),
        json!({"seed": 1}),
    ] {
        let error = speech(&target, speech_request(fields.clone()))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{fields}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn under_the_drop_policy_a_cloud_voice_becomes_kore_and_extra_voice_fields_are_left_out() {
    let upstream = Upstream::start(Reply::json(200, &synthesized(&one_second_mp3()))).await;
    let mut target = Target::vertex(&upstream.base(), GEMINI_TTS, &[]);
    target.row.params.unsupported_params = UnsupportedPolicy::Drop;
    let voice = json!({"name": "en-US-Studio-O", "multiSpeakerVoiceConfig": {}});
    speech(
        &target,
        speech_request(json!({"voice": voice, "response_format": "mp3"})),
    )
    .await
    .unwrap();
    assert_eq!(
        upstream.only_request().body["voice"],
        json!({"languageCode": "en-US", "modelName": GEMINI_TTS, "name": "Kore"})
    );
}

#[tokio::test]
async fn unmeasured_or_overlong_gemini_tts_audio_settles_at_bound_and_a_404_is_a_bad_request() {
    let at_bound = Usage {
        requests: 1,
        input_uncached: 11,
        audio_out: 16_375,
        ..Usage::estimated()
    };
    let upstream = Upstream::start(Reply::json(200, &synthesized(b"not audio"))).await;
    let target = Target::vertex(&upstream.base(), GEMINI_TTS, &[]);
    let (_, usage) = speech(&target, speech_request(json!({"response_format": "mp3"})))
        .await
        .unwrap();
    assert_eq!(
        usage, at_bound,
        "unmeasured audio settles at the longest audio, never at zero"
    );
    let mut overlong = b"ID3".to_vec();
    overlong.resize(4000 * 656, 0);
    let upstream = Upstream::start(Reply::json(200, &synthesized(&overlong))).await;
    let target = Target::vertex(&upstream.base(), GEMINI_TTS, &[]);
    let (_, usage) = speech(&target, speech_request(json!({"response_format": "mp3"})))
        .await
        .unwrap();
    assert_eq!(
        usage, at_bound,
        "audio longer than the bound settles at the reservation"
    );

    let missing = Upstream::start(Reply::json(
        404,
        &json!({"error": {"code": 404, "status": "NOT_FOUND"}}),
    ))
    .await;
    let target = Target::vertex(&missing.base(), GEMINI_TTS, &[]);
    let error = speech(&target, speech_request(json!({"response_format": "mp3"})))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.status, error.sent),
        (UpstreamErrorClass::BadRequest, Some(404), true)
    );
}

#[test]
fn gemini_tts_audio_tokens_follow_the_reference_measure_per_encoding() {
    let mut wave = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
    wave.extend_from_slice(&16u32.to_le_bytes());
    wave.extend_from_slice(&[1, 0, 1, 0]);
    wave.extend_from_slice(&24_000u32.to_le_bytes());
    wave.extend_from_slice(&48_000u32.to_le_bytes());
    wave.extend_from_slice(&[2, 0, 16, 0]);
    wave.extend_from_slice(b"data");
    wave.extend_from_slice(&72_000u32.to_le_bytes());
    wave.resize(wave.len() + 72_000, 0);
    assert_eq!(gemini_audio_tokens(&wave, "LINEAR16"), Some(38), "1.5 s");
    assert_eq!(gemini_audio_tokens(&[0; 24_000], "MULAW"), Some(25));
    assert_eq!(gemini_audio_tokens(&one_second_mp3(), "MP3"), Some(25));
    let mut opus = b"OggS".to_vec();
    opus.resize(28, 0);
    opus.extend_from_slice(b"OpusHead\x01\x02");
    opus.extend_from_slice(&312u16.to_le_bytes());
    opus.extend_from_slice(b"OggS\0\0");
    opus.extend_from_slice(&(48_000u64 * 2 + 312).to_le_bytes());
    opus.resize(opus.len() + 8, 0);
    assert_eq!(gemini_audio_tokens(&opus, "OGG_OPUS"), Some(50), "2 s");
    assert_eq!(gemini_audio_tokens(b"not audio", "MP3"), None);
    assert_eq!(gemini_audio_tokens(b"OggS", "OGG_OPUS"), None);
    assert_eq!(gemini_audio_tokens(&[0; 10], "LINEAR16"), None);
}

#[test]
fn the_gemini_tts_host_follows_the_vertex_location_and_a_location_without_one_is_refused() {
    let vertex = "https://us-central1-aiplatform.googleapis.com";
    let url = |location: &str| {
        let target = Target::vertex(vertex, GEMINI_TTS, &[("location", location)]);
        gemini_synthesize_url(&target.view()).map(|url| url.to_string())
    };
    assert_eq!(
        url("us-central1").unwrap(),
        "https://us-texttospeech.googleapis.com/v1/text:synthesize"
    );
    assert_eq!(
        url("europe-west4").unwrap(),
        "https://eu-texttospeech.googleapis.com/v1/text:synthesize"
    );
    assert_eq!(
        url("northamerica-northeast1").unwrap(),
        "https://northamerica-northeast1-texttospeech.googleapis.com/v1/text:synthesize"
    );
    assert_eq!(
        url("global").unwrap(),
        "https://texttospeech.googleapis.com/v1/text:synthesize"
    );
    let error = url("asia-northeast1").unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
    for allowed in [
        "https://us-texttospeech.googleapis.com",
        "https://eu-texttospeech.googleapis.com",
        "https://northamerica-northeast1-texttospeech.googleapis.com",
    ] {
        assert!(
            is_speech_endpoint(&Url::parse(allowed).unwrap()),
            "{allowed}"
        );
    }
    for denied in [
        "https://asia-texttospeech.googleapis.com",
        "https://us-central1-texttospeech.googleapis.com",
        "http://us-texttospeech.googleapis.com",
        "https://us-texttospeech.googleapis.com.attacker.net",
    ] {
        assert!(
            !is_speech_endpoint(&Url::parse(denied).unwrap()),
            "{denied}"
        );
    }
}

#[test]
fn the_gemini_tts_bound_is_the_input_bytes_and_the_longest_audio_and_unpriced_is_refused() {
    let target = Target::vertex("http://127.0.0.1:1", GEMINI_TTS, &[]);
    let body = || MediaBody::Speech(speech_request(json!({"response_format": "mp3"})));
    let bound = media_bound(&target, body(), &InlinePrices::real()).unwrap();
    assert_eq!(
        bound.amount.amount(),
        "0.1637555".parse::<rust_decimal::Decimal>().unwrap(),
        "11 input bytes as tokens at 5e-7 and 655 s of audio (16,375 tokens) at 1e-5"
    );
    let input_only = json!({
        "vertex_ai/gemini-2.5-flash-tts": {
            "litellm_provider": "vertex_ai", "mode": "audio_speech",
            "input_cost_per_token": 5e-7
        }
    });
    let unpriced = InlinePrices(Arc::new(
        parse_document(input_only.to_string().as_bytes()).unwrap(),
    ));
    let error = media_bound(&target, body(), &unpriced).unwrap_err();
    assert_eq!(error.reason, "price_missing");
    assert!(
        error.refused_under_every_scope(),
        "refused with or without a hard budget"
    );
}

#[test]
fn a_vertex_gemini_tts_model_declares_speech_only() {
    let target = Target::vertex("http://127.0.0.1:1", GEMINI_TTS, &[]);
    let native: Vec<Protocol> = VertexAdapter::new(deps())
        .capabilities(&target.view())
        .native
        .iter()
        .collect();
    assert_eq!(native, vec![Protocol::Speech]);
}

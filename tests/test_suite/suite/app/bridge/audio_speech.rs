//! The speech to chat bridge (design §7.5.4): `POST /v1/audio/speech` as a chat request for a
//! model that answers in audio. Each case writes the client request and the chat body it must
//! become independently of the bridge code.

use litellm_app::bridge::audio_speech::{ChatCaps, request};
use litellm_app::bridge::{BridgeError, Fidelity};
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_protocol::audio::SpeechRequest;
use serde_json::{Value, json};

use super::{MODEL, has, json, parse, unsupported};

fn caps(policy: UnsupportedPolicy) -> ChatCaps<'static> {
    ChatCaps {
        target_model: MODEL,
        unsupported: policy,
        audio_output: true,
    }
}

fn speech(extra: Value) -> SpeechRequest {
    let mut body = json!({ "model": "tts", "input": "Today is a wonderful day", "voice": "alloy" });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    parse(body)
}

#[test]
fn audio_speech_bridge_maps_fields_and_rejects_speed_and_unsupported_format() {
    let (chat, report) = request(&speech(json!({})), &caps(UnsupportedPolicy::Reject)).unwrap();
    let body = json(&chat);
    assert_eq!(
        body["model"], MODEL,
        "the chat deployment's model, not the speech alias"
    );
    assert_eq!(
        body["messages"],
        json!([{ "role": "user", "content": "Today is a wonderful day" }])
    );
    assert_eq!(body["modalities"], json!(["text", "audio"]));
    assert_eq!(body["audio"], json!({ "voice": "alloy", "format": "mp3" }));
    assert!(has(&report, "voice", Fidelity::Mapped));
    assert!(has(&report, "input", Fidelity::Mapped));
    assert!(
        !report
            .fields
            .iter()
            .any(|(name, _)| name == "response_format"),
        "the client sent none"
    );

    let formats = [
        ("wav", "wav", false),
        ("mp3", "mp3", false),
        ("pcm", "pcm16", true),
    ];
    for (sent, chat_name, renamed) in formats {
        let (chat, report) = request(
            &speech(json!({ "response_format": sent })),
            &caps(UnsupportedPolicy::Reject),
        )
        .unwrap();
        assert_eq!(json(&chat)["audio"]["format"], chat_name);
        assert_eq!(
            has(&report, "response_format", Fidelity::Mapped),
            renamed,
            "{sent}"
        );
    }

    let (chat, report) = request(
        &speech(json!({ "instructions": "Speak slowly." })),
        &caps(UnsupportedPolicy::Reject),
    )
    .unwrap();
    assert_eq!(
        json(&chat)["messages"],
        json!([
            { "role": "system", "content": "Speak slowly." },
            { "role": "user", "content": "Today is a wonderful day" },
        ])
    );
    assert!(has(&report, "instructions", Fidelity::Mapped));

    let reject =
        |extra: Value| request(&speech(extra), &caps(UnsupportedPolicy::Reject)).unwrap_err();
    assert_eq!(reject(json!({ "speed": 1.25 })), unsupported("speed"));
    for format in ["opus", "aac", "flac", "ogg"] {
        assert_eq!(
            reject(json!({ "response_format": format })),
            unsupported("response_format"),
            "{format}"
        );
    }
    assert_eq!(
        reject(json!({ "stream_format": "sse" })),
        unsupported("stream_format")
    );
    assert_eq!(
        reject(json!({ "voice": { "id": "voice_1" } })),
        unsupported("voice"),
        "a custom voice has no chat form"
    );
    assert_eq!(
        reject(json!({ "seed": 7 })),
        unsupported("seed"),
        "a field nothing names is not sent on in silence"
    );

    let no_audio = ChatCaps {
        audio_output: false,
        ..caps(UnsupportedPolicy::Reject)
    };
    assert_eq!(
        request(&speech(json!({})), &no_audio).unwrap_err(),
        unsupported("audio")
    );
}

#[test]
fn audio_speech_bridge_drop_policy_removes_what_it_cannot_carry_and_says_so() {
    let (chat, report) = request(
        &speech(json!({ "speed": 2.0, "stream_format": "sse", "seed": 7 })),
        &caps(UnsupportedPolicy::Drop),
    )
    .unwrap();
    let body = json(&chat);
    assert!(body.get("speed").is_none() && body.get("seed").is_none());
    assert_eq!(body["audio"], json!({ "voice": "alloy", "format": "mp3" }));
    for field in ["speed", "stream_format", "seed"] {
        assert!(has(&report, field, Fidelity::Unsupported), "{field}");
    }

    let invalid = request(
        &speech(json!({ "response_format": "flac" })),
        &caps(UnsupportedPolicy::Drop),
    );
    assert!(
        matches!(invalid, Err(BridgeError::Unsupported { .. })),
        "a format the model cannot produce is refused under every policy, dropping it would return another format"
    );
    let voice = request(
        &speech(json!({ "voice": 3 })),
        &caps(UnsupportedPolicy::Drop),
    );
    assert!(
        matches!(voice, Err(BridgeError::Unsupported { .. })),
        "a voice is required"
    );
}

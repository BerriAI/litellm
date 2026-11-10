//! `AudioProvider` on the OpenAI wire: transcriptions and translations (multipart), speech
//! (JSON). A streamed transcription ends with `transcript.text.done`, a streamed speech with
//! `speech.audio.done`; both carry the usage.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::{parse_json, refused, sent_failure};
use litellm_infra_providers_core::form::read_parts;
use litellm_ports::provider::{
    AudioProvider, Call, CallResult, Outcome, UnaryResult, Upload, UpstreamError, upstream_model_of,
};
use litellm_protocol::audio;
use serde::Deserialize;
use serde_json::Value;

use crate::families::{Ctx, MAX_UPLOAD_BYTES, OpenAiFamilies, Spec};
use crate::usage;
use litellm_infra_providers_core::events::Parsed;

const FILE_FIELD: [&str; 1] = ["file"];
const SSE: &str = "sse";
const TRANSCRIPT_DONE: &str = "transcript.text.done";
const SPEECH_DONE: &str = "speech.audio.done";
const ERROR: &str = "error";

fn transcript_event(data: &str) -> Result<Parsed<audio::TranscriptEvent>, UpstreamError> {
    let event: audio::TranscriptEvent = parse_json(data.as_bytes())?;
    if event.kind == ERROR {
        return Err(sent_failure(UpstreamErrorClass::Server));
    }
    let terminal =
        (event.kind == TRANSCRIPT_DONE).then(|| usage::transcription(event.usage.as_ref()));
    Ok(Parsed::Event {
        chunk: event,
        terminal,
    })
}

#[derive(Deserialize)]
struct SpeechHead {
    #[serde(rename = "type")]
    kind: String,
    usage: Option<Value>,
}

fn speech_event(data: &str) -> Result<Parsed<Bytes>, UpstreamError> {
    let head: SpeechHead = parse_json(data.as_bytes())?;
    if head.kind == ERROR {
        return Err(sent_failure(UpstreamErrorClass::Server));
    }
    let terminal = (head.kind == SPEECH_DONE).then(|| usage::speech(head.usage.as_ref()));
    Ok(Parsed::Event {
        chunk: Bytes::copy_from_slice(data.as_bytes()),
        terminal,
    })
}

impl AudioProvider for OpenAiFamilies {
    fn transcribe<'a>(
        &'a self,
        call: Call<'a, Upload<audio::TranscriptionRequest>>,
    ) -> CallResult<'a, audio::TranscriptionResponse, audio::TranscriptEvent> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let Upload { mut fields, files } = call.request;
            let parts = read_parts(files, &FILE_FIELD, MAX_UPLOAD_BYTES).await?;
            if parts.len() != 1 {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            fields.model = upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned();
            let streaming = fields.stream == Some(true);
            let spec = self.multipart(&["audio", "transcriptions"], &fields, &parts)?;
            if streaming {
                return Ok(Outcome::Stream(
                    self.sse(&ctx, spec, transcript_event).await?,
                ));
            }
            let response: audio::TranscriptionResponse = self.json(&ctx, spec).await?;
            let reported = usage::transcription(response.usage.as_ref());
            Ok(Outcome::Complete(response, reported))
        })
    }

    fn translate<'a>(
        &'a self,
        call: Call<'a, Upload<audio::TranslationRequest>>,
    ) -> UnaryResult<'a, audio::TranscriptionResponse> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let Upload { mut fields, files } = call.request;
            let parts = read_parts(files, &FILE_FIELD, MAX_UPLOAD_BYTES).await?;
            if parts.len() != 1 {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            fields.model = upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned();
            let spec = self.multipart(&["audio", "translations"], &fields, &parts)?;
            let response: audio::TranscriptionResponse = self.json(&ctx, spec).await?;
            let reported = usage::transcription(response.usage.as_ref());
            Ok((response, reported))
        })
    }

    fn speech<'a>(&'a self, call: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let mut request = call.request;
            request.model = upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned();
            let streaming = request.stream_format.as_deref() == Some(SSE);
            let spec = Spec::post(&["audio", "speech"])
                .json(&request)?
                .any_content();
            if streaming {
                return Ok(Outcome::Stream(self.sse(&ctx, spec, speech_event).await?));
            }
            let (_, audio) = self.bytes(&ctx, spec).await?;
            Ok(Outcome::Complete(audio, usage::requested()))
        })
    }
}

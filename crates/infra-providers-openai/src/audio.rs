//! `AudioProvider` on the OpenAI wire: transcriptions and translations (multipart), speech
//! (JSON). A streamed transcription ends with `transcript.text.done`, a streamed speech with
//! `speech.audio.done`; both carry the usage.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::refused;
use litellm_infra_providers_core::form::read_parts;
use litellm_ports::provider::{
    AudioProvider, Call, CallResult, Outcome, UnaryResult, Upload, upstream_model_of,
};
use litellm_protocol::audio;

use crate::families::{Ctx, MAX_UPLOAD_BYTES, OpenAiFamilies, Spec};
use crate::usage;
use litellm_infra_providers_core::services::wire;

const FILE_FIELD: [&str; 1] = ["file"];
const SSE: &str = "sse";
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
            let spec = self
                .multipart(&["audio", "transcriptions"], &fields, &parts)?
                .model_scoped();
            if streaming {
                return Ok(Outcome::Stream(
                    self.sse(&ctx, spec, wire::transcript_event).await?,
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
            let spec = self
                .multipart(&["audio", "translations"], &fields, &parts)?
                .model_scoped();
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
                .any_content()
                .model_scoped();
            if streaming {
                return Ok(Outcome::Stream(
                    self.sse(&ctx, spec, wire::speech_event).await?,
                ));
            }
            let (_, audio) = self.bytes(&ctx, spec).await?;
            Ok(Outcome::Complete(audio, usage::requested()))
        })
    }
}

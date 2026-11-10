//! The call-shape services a spec declares beyond the generative protocols (design §7.4.2): the
//! registry of compiled-in implementations and the ports a spec's declared services fill.

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{
    AudioProvider, Call, CallResult, ImageStreamEvent, ImagesProvider, ModerationsProvider,
    OcrProvider, RerankProvider, UnaryResult, Upload, UpstreamError,
};
use litellm_protocol::{audio, images, moderations, ocr, rerank};

use crate::adapter::CompatAdapter;
use crate::spec::SpecService;

/// A service implementation compiled in for an upstream whose wire format is not OpenAI shaped.
pub trait ServiceImpl: Send + Sync {
    fn service(&self) -> SpecService;
}

/// Compiled-in service implementations by the id a spec names in `[services.*] native`.
pub type ServiceRegistry = phf::Map<&'static str, &'static dyn ServiceImpl>;

impl CompatAdapter {
    fn unserved<'a, T: Send + 'a>(
        &self,
        service: SpecService,
    ) -> BoxFuture<'a, Result<T, UpstreamError>> {
        tracing::error!(
            spec = %self.spec().spec().id,
            service = service.name(),
            "compat_service_has_no_implementation"
        );
        Box::pin(std::future::ready(Err(refusal(UpstreamErrorClass::Server))))
    }
}

fn refusal(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

impl ImagesProvider for CompatAdapter {
    fn generate<'a>(
        &'a self,
        _: Call<'a, images::GenerateRequest>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        self.unserved(SpecService::ImagesGenerate)
    }

    fn edit<'a>(
        &'a self,
        _: Call<'a, Upload<images::EditRequest>>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        self.unserved(SpecService::ImagesEdit)
    }

    fn variation<'a>(
        &'a self,
        _: Call<'a, Upload<images::VariationRequest>>,
    ) -> UnaryResult<'a, images::Response> {
        self.unserved(SpecService::ImagesVariation)
    }
}

impl AudioProvider for CompatAdapter {
    fn transcribe<'a>(
        &'a self,
        _: Call<'a, Upload<audio::TranscriptionRequest>>,
    ) -> CallResult<'a, audio::TranscriptionResponse, audio::TranscriptEvent> {
        self.unserved(SpecService::AudioTranscription)
    }

    fn translate<'a>(
        &'a self,
        _: Call<'a, Upload<audio::TranslationRequest>>,
    ) -> UnaryResult<'a, audio::TranscriptionResponse> {
        Box::pin(std::future::ready(Err(refusal(
            UpstreamErrorClass::BadRequest,
        ))))
    }

    fn speech<'a>(&'a self, _: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes> {
        self.unserved(SpecService::AudioSpeech)
    }
}

impl ModerationsProvider for CompatAdapter {
    fn moderate<'a>(
        &'a self,
        _: Call<'a, moderations::Request>,
    ) -> UnaryResult<'a, moderations::Response> {
        self.unserved(SpecService::Moderations)
    }
}

impl RerankProvider for CompatAdapter {
    fn rerank<'a>(&'a self, _: Call<'a, rerank::Request>) -> UnaryResult<'a, rerank::Response> {
        self.unserved(SpecService::Rerank)
    }
}

impl OcrProvider for CompatAdapter {
    fn ocr<'a>(&'a self, _: Call<'a, ocr::Request>) -> UnaryResult<'a, ocr::Response> {
        self.unserved(SpecService::Ocr)
    }
}

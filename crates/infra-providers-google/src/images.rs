//! Vertex AI image generation (design §7.4.2 E-P5T22-2): Imagen through the publisher `predict`
//! method. A call is billed per image the response carries, at the model's flat per-image rate;
//! a prediction the safety filter withheld has no bytes and is not counted. Edits and variations
//! are refused.

use bytes::Bytes;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::media::image_unit;
use litellm_ports::provider::{
    Call, CallResult, ImageStreamEvent, ImagesProvider, Outcome, UnaryResult, Upload,
    UpstreamError, upstream_model_of,
};
use litellm_protocol::images;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::vertex::{Publisher, VertexAdapter, model_url, publisher_of};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, malformed, refused, sent_failure, set_names};

const MODEL_PREFIX: &str = "imagen-";
const B64_JSON: &str = "b64_json";
const MAX_SAMPLES: u32 = 4;
const ASPECT_RATIOS: [(u32, u32); 5] = [(1, 1), (3, 4), (4, 3), (16, 9), (9, 16)];
const SUPPORTED: [&str; 5] = ["model", "prompt", "n", "size", "response_format"];

pub(crate) fn serves(model: &str) -> bool {
    model.starts_with(MODEL_PREFIX)
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn aspect_ratio(size: &str) -> Result<String, UpstreamError> {
    let (width, height) = litellm_ports::media::pixels_of(size).ok_or_else(bad_request)?;
    let divisor = gcd(width, height);
    if divisor == 0 {
        return Err(bad_request());
    }
    let ratio = (width / divisor, height / divisor);
    ASPECT_RATIOS
        .contains(&ratio)
        .then(|| format!("{}:{}", ratio.0, ratio.1))
        .ok_or_else(bad_request)
}

#[derive(Deserialize)]
struct Wire {
    #[serde(default)]
    predictions: Vec<Prediction>,
}

#[derive(Deserialize)]
struct Prediction {
    #[serde(rename = "bytesBase64Encoded")]
    bytes: Option<String>,
    #[serde(rename = "raiFilteredReason")]
    filtered: Option<String>,
    prompt: Option<String>,
}

fn response(bytes: &[u8], created: u64) -> Result<(images::Response, Usage), UpstreamError> {
    let wire: Wire = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let withheld = wire.predictions.iter().any(|p| p.filtered.is_some());
    let data: Vec<images::ImageData> = wire
        .predictions
        .into_iter()
        .filter_map(|prediction| {
            let b64 = prediction.bytes.filter(|b64| !b64.is_empty())?;
            Some(images::ImageData {
                b64_json: Some(b64),
                url: None,
                revised_prompt: prediction.prompt,
                extra: litellm_protocol::Extra::default(),
            })
        })
        .collect();
    if data.is_empty() {
        return Err(if withheld {
            sent_failure(UpstreamErrorClass::ContentPolicy)
        } else {
            malformed()
        });
    }
    let count = u64::try_from(data.len()).unwrap_or(u64::MAX);
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Estimated,
        ..Usage::default()
    };
    usage
        .service
        .insert(image_unit(None, None), Quantity::from_u64(count));
    Ok((
        images::Response {
            created: Some(created),
            data,
            usage: None,
            extra: litellm_protocol::Extra::default(),
        },
        usage,
    ))
}

impl ImagesProvider for VertexAdapter {
    fn generate<'a>(
        &'a self,
        call: Call<'a, images::GenerateRequest>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(self.generate_call(call))
    }

    fn edit<'a>(
        &'a self,
        _: Call<'a, Upload<images::EditRequest>>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(std::future::ready(Err(bad_request())))
    }

    fn variation<'a>(
        &'a self,
        _: Call<'a, Upload<images::VariationRequest>>,
    ) -> UnaryResult<'a, images::Response> {
        Box::pin(std::future::ready(Err(bad_request())))
    }
}

impl VertexAdapter {
    async fn generate_call(
        &self,
        call: Call<'_, images::GenerateRequest>,
    ) -> Result<Outcome<images::Response, ImageStreamEvent>, UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        if !serves(&model) || publisher_of(d) != Publisher::Google {
            return Err(bad_request());
        }
        let attempt = Attempt::of(&call);
        let request = call.request;
        if request.stream == Some(true) {
            return Err(bad_request());
        }
        if request
            .response_format
            .as_deref()
            .is_some_and(|format| format != B64_JSON)
        {
            return Err(bad_request());
        }
        let present = set_names(
            &[
                ("n", request.n.is_some()),
                ("size", request.size.is_some()),
                ("quality", request.quality.is_some()),
                ("response_format", request.response_format.is_some()),
                ("output_format", request.output_format.is_some()),
                ("output_compression", request.output_compression.is_some()),
                ("stream", request.stream.is_some()),
                ("partial_images", request.partial_images.is_some()),
                ("moderation", request.moderation.is_some()),
                ("background", request.background.is_some()),
                ("style", request.style.is_some()),
                ("user", request.user.is_some()),
                ("safety_identifier", request.safety_identifier.is_some()),
            ],
            request.extra.keys(),
        );
        crate::check_params(&SUPPORTED, &present, d)?;
        let samples = request.n.unwrap_or(1);
        if samples == 0 || samples > MAX_SAMPLES {
            return Err(bad_request());
        }
        let mut parameters = serde_json::Map::new();
        parameters.insert("sampleCount".to_owned(), json!(samples));
        if let Some(size) = request.size.as_deref().filter(|size| *size != "auto") {
            parameters.insert("aspectRatio".to_owned(), Value::String(aspect_ratio(size)?));
        }
        let body = json!({
            "instances": [{"prompt": request.prompt}],
            "parameters": parameters
        });
        let url = model_url(d, "google", &model, "predict", None)?;
        let bytes = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(&attempt, &url, Bytes::from(bytes), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let created = u64::try_from(self.sender.deps.clock.now().as_second()).unwrap_or_default();
        let (response, usage) = response(&bytes, created)?;
        Ok(Outcome::Complete(response, usage))
    }
}

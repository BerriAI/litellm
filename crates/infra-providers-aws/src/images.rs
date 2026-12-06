//! Bedrock images (design §7.4.2 E-P5T21-2): Amazon Titan Image Generator and Nova Canvas through
//! `InvokeModel`. Generation is `TEXT_IMAGE`, an edit is `INPAINTING` of one image selected by a
//! `mask_prompt` field (OpenAI's alpha mask and Nova's black and white mask do not convert without
//! decoding the image, so a `mask` file part is refused), variations are refused. A call is billed
//! per image the response returns at the size and quality it was sent with, Bedrock's own defaults
//! (1024x1024, standard) when the request names none.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_providers_core::form::read_parts;
use litellm_ports::media::{image_unit, pixels_of};
use litellm_ports::provider::{
    Call, CallResult, ImageStreamEvent, ImagesProvider, Outcome, UnaryResult, Upload,
    UpstreamError, upstream_model_of,
};
use litellm_protocol::images;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::transport::{ACCEPT_JSON, Attempt};
use crate::{MAX_RESPONSE_BYTES, check_params, malformed, refused, sent_failure, set_names};

const ACTION: &str = "invoke";
const MODEL_PREFIXES: [&str; 2] = ["amazon.titan-image-generator", "amazon.nova-canvas"];
const SUPPORTED: [&str; 8] = [
    "model",
    "prompt",
    "n",
    "size",
    "quality",
    "response_format",
    "user",
    "stream",
];
pub(crate) const MASK_PROMPT: &str = "mask_prompt";
const IMAGE_FIELD: &str = "image";
const DEFAULT_SIZE: &str = "1024x1024";
const DEFAULT_QUALITY: &str = "standard";
const AUTO: &str = "auto";
const B64_JSON: &str = "b64_json";
/// A gateway-side memory guard for the image an edit reads whole, not an upstream limit.
const MAX_INPUT_IMAGE_BYTES: usize = 16 * 1024 * 1024;

pub(crate) fn serves(model: &str) -> bool {
    MODEL_PREFIXES
        .iter()
        .any(|prefix| model.starts_with(prefix))
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn size_of(size: Option<&str>) -> Result<Option<(u32, u32)>, UpstreamError> {
    match size {
        None | Some(AUTO) => Ok(None),
        Some(size) => pixels_of(size).map(Some).ok_or_else(bad_request),
    }
}

fn quality_of(quality: Option<&str>) -> Result<Option<&'static str>, UpstreamError> {
    match quality {
        None | Some(AUTO) => Ok(None),
        Some("standard") => Ok(Some("standard")),
        Some("premium" | "hd") => Ok(Some("premium")),
        Some(_) => Err(bad_request()),
    }
}

fn format_ok(format: Option<&str>) -> Result<(), UpstreamError> {
    match format {
        None | Some(B64_JSON) => Ok(()),
        Some(_) => Err(bad_request()),
    }
}

fn config(n: Option<u32>, size: Option<(u32, u32)>, quality: Option<&str>) -> Value {
    let mut config = Map::new();
    if let Some(n) = n {
        config.insert("numberOfImages".to_owned(), json!(n));
    }
    if let Some((width, height)) = size {
        config.insert("width".to_owned(), json!(width));
        config.insert("height".to_owned(), json!(height));
    }
    if let Some(quality) = quality {
        config.insert("quality".to_owned(), json!(quality));
    }
    Value::Object(config)
}

/// The billed tier of what a call returns: the size and quality it was sent with.
struct Tier {
    size: String,
    quality: String,
}

impl Tier {
    fn of(size: Option<(u32, u32)>, quality: Option<&str>, size_fixed_by_input: bool) -> Tier {
        let size = match (size, size_fixed_by_input) {
            (Some((width, height)), _) => format!("{width}x{height}"),
            (None, true) => AUTO.to_owned(),
            (None, false) => DEFAULT_SIZE.to_owned(),
        };
        Tier {
            size,
            quality: quality.unwrap_or(DEFAULT_QUALITY).to_owned(),
        }
    }
}

#[derive(Deserialize)]
struct Wire {
    images: Option<Vec<String>>,
    error: Option<String>,
}

fn response(
    bytes: &[u8],
    created: u64,
    tier: &Tier,
) -> Result<(images::Response, Usage), UpstreamError> {
    let wire: Wire = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let produced = match wire.images {
        Some(images) if !images.is_empty() => images,
        _ if wire.error.is_some() => {
            return Err(sent_failure(UpstreamErrorClass::ContentPolicy));
        }
        _ => return Err(malformed()),
    };
    let count = u64::try_from(produced.len()).unwrap_or(u64::MAX);
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Estimated,
        ..Usage::default()
    };
    usage.service.insert(
        image_unit(Some(&tier.size), Some(&tier.quality)),
        Quantity::from_u64(count),
    );
    let data = produced
        .into_iter()
        .map(|b64| images::ImageData {
            b64_json: Some(b64),
            url: None,
            revised_prompt: None,
            extra: litellm_protocol::Extra::default(),
        })
        .collect();
    let response = images::Response {
        created: Some(created),
        data,
        usage: None,
        extra: litellm_protocol::Extra::default(),
    };
    Ok((response, usage))
}

impl ImagesProvider for crate::BedrockAdapter {
    fn generate<'a>(
        &'a self,
        call: Call<'a, images::GenerateRequest>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(self.generate_call(call))
    }

    fn edit<'a>(
        &'a self,
        call: Call<'a, Upload<images::EditRequest>>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(self.edit_call(call))
    }

    fn variation<'a>(
        &'a self,
        _: Call<'a, Upload<images::VariationRequest>>,
    ) -> UnaryResult<'a, images::Response> {
        Box::pin(std::future::ready(Err(bad_request())))
    }
}

impl crate::BedrockAdapter {
    async fn invoke_images(
        &self,
        attempt: &Attempt<'_>,
        model: &str,
        body: &Value,
        tier: &Tier,
    ) -> Result<Outcome<images::Response, ImageStreamEvent>, UpstreamError> {
        let bytes = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self
            .outbound(attempt, model, ACTION, Bytes::from(bytes), ACCEPT_JSON)
            .await?;
        let bytes = self.exchange(out, attempt, MAX_RESPONSE_BYTES).await?;
        let created = u64::try_from(self.deps.clock.now().as_second()).unwrap_or_default();
        let (response, usage) = response(&bytes, created, tier)?;
        Ok(Outcome::Complete(response, usage))
    }

    async fn generate_call(
        &self,
        call: Call<'_, images::GenerateRequest>,
    ) -> Result<Outcome<images::Response, ImageStreamEvent>, UpstreamError> {
        let attempt = Attempt::of(&call);
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let request = call.request;
        if !serves(&model) || request.stream == Some(true) {
            return Err(bad_request());
        }
        format_ok(request.response_format.as_deref())?;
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
        check_params(&SUPPORTED, &present, d)?;
        let size = size_of(request.size.as_deref())?;
        let quality = quality_of(request.quality.as_deref())?;
        let body = json!({
            "taskType": "TEXT_IMAGE",
            "textToImageParams": {"text": request.prompt},
            "imageGenerationConfig": config(request.n, size, quality)
        });
        let tier = Tier::of(size, quality, false);
        self.invoke_images(&attempt, &model, &body, &tier).await
    }

    async fn edit_call(
        &self,
        call: Call<'_, Upload<images::EditRequest>>,
    ) -> Result<Outcome<images::Response, ImageStreamEvent>, UpstreamError> {
        let attempt = Attempt::of(&call);
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let Upload { fields, files } = call.request;
        if !serves(&model) || fields.stream == Some(true) {
            return Err(bad_request());
        }
        format_ok(fields.response_format.as_deref())?;
        let mask_prompt = fields
            .extra
            .get(MASK_PROMPT)
            .and_then(Value::as_str)
            .filter(|prompt| !prompt.is_empty())
            .ok_or_else(bad_request)?;
        let present = set_names(
            &[
                ("n", fields.n.is_some()),
                ("size", fields.size.is_some()),
                ("quality", fields.quality.is_some()),
                ("response_format", fields.response_format.is_some()),
                ("output_format", fields.output_format.is_some()),
                ("output_compression", fields.output_compression.is_some()),
                ("background", fields.background.is_some()),
                ("input_fidelity", fields.input_fidelity.is_some()),
                ("stream", fields.stream.is_some()),
                ("partial_images", fields.partial_images.is_some()),
                ("user", fields.user.is_some()),
                ("safety_identifier", fields.safety_identifier.is_some()),
            ],
            fields
                .extra
                .keys()
                .filter(|name| name.as_str() != MASK_PROMPT),
        );
        check_params(&SUPPORTED, &present, d)?;
        if size_of(fields.size.as_deref())?.is_some() {
            return Err(bad_request());
        }
        let quality = quality_of(fields.quality.as_deref())?;
        let parts = read_parts(files, &[IMAGE_FIELD], MAX_INPUT_IMAGE_BYTES).await?;
        let [image] = parts.as_slice() else {
            return Err(bad_request());
        };
        let body = json!({
            "taskType": "INPAINTING",
            "inPaintingParams": {
                "image": STANDARD.encode(&image.data),
                "maskPrompt": mask_prompt,
                "text": fields.prompt
            },
            "imageGenerationConfig": config(fields.n, None, quality)
        });
        let tier = Tier::of(None, quality, true);
        self.invoke_images(&attempt, &model, &body, &tier).await
    }
}

//! Vertex AI image generation and editing (design §7.4.2 E-P5T22-2): Imagen through the publisher
//! `predict` method. A call is billed per image the response carries, at the model's flat
//! per-image rate; a prediction the safety filter withheld has no bytes and is not counted.
//! An edit follows the reference `vertex_ai/image_edit/vertex_imagen_transformation.py`: every
//! uploaded image is a `REFERENCE_TYPE_RAW` reference and the optional mask a
//! `REFERENCE_TYPE_MASK` one (user-provided, dilation 0.03), edited in
//! `EDIT_MODE_INPAINT_INSERTION` with 50 base steps and guidance scale 7.5. Variations are
//! refused.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_providers_core::form::read_parts;
use litellm_ports::media::image_unit;
use litellm_ports::provider::{
    Call, CallResult, DeploymentView, ImageStreamEvent, ImagesProvider, Outcome, UnaryResult,
    Upload, UpstreamError, upstream_model_of,
};
use litellm_protocol::images;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::vertex::{Publisher, VertexAdapter, model_url, publisher_of};
use crate::{
    Attempt, JSON, MAX_RESPONSE_BYTES, check_params, malformed, refused, sent_failure, set_names,
};

const MODEL_PREFIX: &str = "imagen-";
const B64_JSON: &str = "b64_json";
const MAX_SAMPLES: u32 = 4;
const ASPECT_RATIOS: [(u32, u32); 5] = [(1, 1), (3, 4), (4, 3), (16, 9), (9, 16)];
const SUPPORTED: [&str; 5] = ["model", "prompt", "n", "size", "response_format"];
const EDIT_FIELDS: [&str; 3] = ["image", "image[]", "mask"];
const MASK_FIELD: &str = "mask";
/// Largest upload an edit reads: every image and the mask together.
const MAX_EDIT_UPLOAD_BYTES: usize = 16 * 1024 * 1024;
const EDIT_MODE: &str = "EDIT_MODE_INPAINT_INSERTION";
const EDIT_BASE_STEPS: u32 = 50;
const EDIT_GUIDANCE_SCALE: f64 = 7.5;
const MASK_DILATION: f64 = 0.03;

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

/// The sample count of `n`: 1 to 4.
fn samples(n: Option<u32>) -> Result<u32, UpstreamError> {
    let samples = n.unwrap_or(1);
    if samples == 0 || samples > MAX_SAMPLES {
        return Err(bad_request());
    }
    Ok(samples)
}

/// Only `b64_json` is answered: Imagen returns the bytes, never a URL.
fn b64_only(format: Option<&str>) -> Result<(), UpstreamError> {
    if format.is_some_and(|format| format != B64_JSON) {
        return Err(bad_request());
    }
    Ok(())
}

/// The `aspectRatio` parameter of `size`, if one other than `auto` is named.
fn put_aspect_ratio(
    parameters: &mut serde_json::Map<String, Value>,
    size: Option<&str>,
) -> Result<(), UpstreamError> {
    if let Some(size) = size.filter(|size| *size != "auto") {
        parameters.insert("aspectRatio".to_owned(), Value::String(aspect_ratio(size)?));
    }
    Ok(())
}

/// The reference images of an edit: each uploaded image as a raw reference, numbered from 1 in
/// upload order, then the mask, if one was uploaded. No image or more than one mask is refused.
fn reference_images(images: &[Bytes], mask: Option<&Bytes>) -> Result<Vec<Value>, UpstreamError> {
    if images.is_empty() {
        return Err(bad_request());
    }
    let mut references: Vec<Value> = images
        .iter()
        .zip(1u32..)
        .map(|(image, id)| {
            json!({
                "referenceType": "REFERENCE_TYPE_RAW",
                "referenceId": id,
                "referenceImage": {"bytesBase64Encoded": STANDARD.encode(image)}
            })
        })
        .collect();
    if let Some(mask) = mask {
        let id = references.len().saturating_add(1);
        references.push(json!({
            "referenceType": "REFERENCE_TYPE_MASK",
            "referenceId": id,
            "referenceImage": {"bytesBase64Encoded": STANDARD.encode(mask)},
            "maskImageConfig": {"maskMode": "MASK_MODE_USER_PROVIDED", "dilation": MASK_DILATION}
        }));
    }
    Ok(references)
}

impl VertexAdapter {
    /// The Imagen model of the deployment, which must be a Google publisher's model behind a
    /// pinned Google endpoint.
    fn imagen_model(&self, d: &DeploymentView<'_>) -> Result<String, UpstreamError> {
        self.pinned(d.base_url)?;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        if !serves(&model) || publisher_of(d) != Publisher::Google {
            return Err(bad_request());
        }
        Ok(model)
    }

    /// One `predict` call and the images it answered with.
    async fn predict(
        &self,
        attempt: &Attempt<'_>,
        model: &str,
        body: &Value,
    ) -> Result<Outcome<images::Response, ImageStreamEvent>, UpstreamError> {
        let url = model_url(attempt.deployment, "google", model, "predict", None)?;
        let bytes = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(attempt, &url, Bytes::from(bytes), JSON)?;
        let bytes = self
            .sender
            .exchange(out, attempt, MAX_RESPONSE_BYTES)
            .await?;
        let created = u64::try_from(self.sender.deps.clock.now().as_second()).unwrap_or_default();
        let (response, usage) = response(&bytes, created)?;
        Ok(Outcome::Complete(response, usage))
    }

    async fn generate_call(
        &self,
        call: Call<'_, images::GenerateRequest>,
    ) -> Result<Outcome<images::Response, ImageStreamEvent>, UpstreamError> {
        let d = call.deployment;
        let model = self.imagen_model(d)?;
        let attempt = Attempt::of(&call);
        let request = call.request;
        if request.stream == Some(true) {
            return Err(bad_request());
        }
        b64_only(request.response_format.as_deref())?;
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
        let mut parameters = serde_json::Map::new();
        parameters.insert("sampleCount".to_owned(), json!(samples(request.n)?));
        put_aspect_ratio(&mut parameters, request.size.as_deref())?;
        let body = json!({
            "instances": [{"prompt": request.prompt}],
            "parameters": parameters
        });
        self.predict(&attempt, &model, &body).await
    }

    async fn edit_call(
        &self,
        call: Call<'_, Upload<images::EditRequest>>,
    ) -> Result<Outcome<images::Response, ImageStreamEvent>, UpstreamError> {
        let d = call.deployment;
        let model = self.imagen_model(d)?;
        let attempt = Attempt::of(&call);
        let Upload { fields, files } = call.request;
        if fields.stream == Some(true) || fields.prompt.is_empty() {
            return Err(bad_request());
        }
        b64_only(fields.response_format.as_deref())?;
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
            fields.extra.keys(),
        );
        check_params(&SUPPORTED, &present, d)?;
        let mut parameters = serde_json::Map::new();
        parameters.insert("sampleCount".to_owned(), json!(samples(fields.n)?));
        parameters.insert("editMode".to_owned(), json!(EDIT_MODE));
        parameters.insert(
            "editConfig".to_owned(),
            json!({"baseSteps": EDIT_BASE_STEPS}),
        );
        put_aspect_ratio(&mut parameters, fields.size.as_deref())?;
        parameters.insert("guidanceScale".to_owned(), json!(EDIT_GUIDANCE_SCALE));
        let parts = read_parts(files, &EDIT_FIELDS, MAX_EDIT_UPLOAD_BYTES).await?;
        let (masks, images): (Vec<_>, Vec<_>) =
            parts.into_iter().partition(|part| part.field == MASK_FIELD);
        if masks.len() > 1 {
            return Err(bad_request());
        }
        let images: Vec<Bytes> = images.into_iter().map(|part| part.data).collect();
        let mask = masks.into_iter().next().map(|part| part.data);
        let references = reference_images(&images, mask.as_ref())?;
        let body = json!({
            "instances": [{"prompt": fields.prompt, "referenceImages": references}],
            "parameters": parameters
        });
        self.predict(&attempt, &model, &body).await
    }
}

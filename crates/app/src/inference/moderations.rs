//! `POST /v1/moderations` (design §8.18.3 A table): the endpoint over the native
//! `ModerationsProvider`. A moderation is priced in tokens that a catalog usually prices at zero,
//! and every call is still an operation with a request of its own.
//!
//! The input is an allow-list: text, or an image the request carries inline as a `data:` URL.
//! An image given by address would be fetched by the upstream with the gateway's account.

use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Outcome, Protocol, ProviderPorts};
use litellm_protocol::moderations::{Request, Response};
use serde_json::{Value, json, value::RawValue};

use super::embeddings::Never;
use super::media::{
    never_streams, no_output_cap, prepare_media, refuse_references, user_identities,
};
use super::{CallEndpoint, InferenceConfig, PipelineServices, Prepared};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;

/// The model that serves a moderation request that names none (the reference API's default).
pub const DEFAULT_MODERATION_MODEL: &str = "omni-moderation-latest";

/// What a moderation input holds: the text to count and how many inline images.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Inputs {
    pub text: String,
    pub images: u64,
}

fn refused(reason: &str) -> String {
    reason.to_owned()
}

fn is_data_url(url: &str) -> bool {
    url.trim_start().to_ascii_lowercase().starts_with("data:")
}

fn part(inputs: &mut Inputs, part: &Value) -> Result<(), String> {
    let object = part
        .as_object()
        .ok_or_else(|| refused("an input part must be an object"))?;
    let unknown = object
        .keys()
        .any(|key| !["type", "text", "image_url"].contains(&key.as_str()));
    if unknown {
        return Err(refused("an input part has a field that is not accepted"));
    }
    match object.get("type").and_then(Value::as_str) {
        Some("text") => {
            let text = object
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| refused("a text part has no text"))?;
            inputs.text.push_str(text);
            Ok(())
        }
        Some("image_url") => {
            let url = object
                .get("image_url")
                .and_then(|image| image.get("url"))
                .and_then(Value::as_str)
                .ok_or_else(|| refused("an image part has no url"))?;
            if !is_data_url(url) {
                return Err(refused("an image must be sent inline as a `data:` URL"));
            }
            inputs.images = inputs.images.saturating_add(1);
            Ok(())
        }
        _ => Err(refused("an input part is neither text nor an image")),
    }
}

/// The text and the inline images of a moderation input, or why it is not accepted.
pub fn inputs_of(input: &RawValue) -> Result<Inputs, String> {
    let value: Value =
        serde_json::from_str(input.get()).map_err(|_| refused("`input` cannot be read"))?;
    let mut inputs = Inputs::default();
    match &value {
        Value::String(text) => inputs.text.push_str(text),
        Value::Array(items) if !items.is_empty() => {
            for item in items {
                match item {
                    Value::String(text) => inputs.text.push_str(text),
                    other => part(&mut inputs, other)?,
                }
            }
        }
        _ => return Err(refused("`input` must be text or a non-empty list")),
    }
    Ok(inputs)
}

/// A call's usage always carries its request.
fn requested(usage: Usage) -> Usage {
    Usage {
        requests: usage.requests.max(1),
        ..usage
    }
}

pub struct ModerationsEndpoint;

impl CallEndpoint for ModerationsEndpoint {
    type Req = Request;
    type Resp = Response;
    type Chunk = Never;
    const PROTOCOL: Protocol = Protocol::Moderations;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;
    const STRICT_BODY: bool = true;

    no_output_cap!(Request);
    never_streams!(Request);

    fn unknown_keys(req: &Request) -> Vec<String> {
        super::extra_gate::top_level(&req.extra)
    }

    fn top_extra(req: &mut Request) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &Request) -> &str {
        req.model.as_deref().unwrap_or(DEFAULT_MODERATION_MODEL)
    }

    fn n(_: &Request) -> u32 {
        1
    }

    fn frozen_body(req: &Request) -> FrozenBody {
        FrozenBody::Media(MediaBody::Moderations(req.clone()))
    }

    fn identities(_: &Request) -> RequestIdentities {
        user_identities(None)
    }

    fn prefix_messages(_: &Request) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(req: &Request) -> String {
        inputs_of(&req.input)
            .map(|inputs| inputs.text)
            .unwrap_or_default()
    }

    fn check(req: &Request, _: &InferenceConfig) -> Result<(), String> {
        inputs_of(&req.input)?;
        refuse_references(req, &["input"])
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: Request,
    ) -> BoxFuture<'a, Result<Prepared<Request>, AppError>> {
        prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Moderations)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Request>,
    ) -> Option<CallResult<'a, Response, Never>> {
        ports.families.moderations.as_ref().map(|port| {
            let pending = port.moderate(call);
            let result: CallResult<'a, Response, Never> = Box::pin(async move {
                let (response, usage) = pending.await?;
                Ok(Outcome::Complete(response, requested(usage)))
            });
            result
        })
    }

    fn mock_response(
        _: &Request,
        model: &str,
        _: &MockControls,
        id: &str,
        _: u64,
    ) -> Result<Response, serde_json::Error> {
        serde_json::from_value(json!({
            "id": id,
            "model": model,
            "results": [{ "flagged": false, "categories": {}, "category_scores": {} }],
        }))
    }
}

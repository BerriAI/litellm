//! `ImagesProvider` on the OpenAI wire: generations (JSON), edits and variations (multipart). A
//! streamed image call answers with `partial_image` events and one `completed` event that carries
//! the usage.

use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::refused;
use litellm_infra_providers_core::form::read_parts;
use litellm_ports::provider::{
    Call, CallResult, ImageStreamEvent, ImagesProvider, Outcome, UnaryResult, Upload,
    UpstreamError, upstream_model_of,
};
use litellm_protocol::images;

use crate::families::{Ctx, MAX_UPLOAD_BYTES, OpenAiFamilies, Spec};
use crate::usage;
use litellm_infra_providers_core::services::wire;

const EDIT_FIELDS: [&str; 3] = ["image", "image[]", "mask"];
const VARIATION_FIELDS: [&str; 1] = ["image"];
impl OpenAiFamilies {
    async fn image_outcome(
        &self,
        ctx: &Ctx<'_>,
        spec: Spec,
        streaming: bool,
    ) -> Result<Outcome<images::Response, ImageStreamEvent>, UpstreamError> {
        if streaming {
            return Ok(Outcome::Stream(
                self.sse(ctx, spec, wire::image_event).await?,
            ));
        }
        let response: images::Response = self.json(ctx, spec).await?;
        let reported = usage::images(response.usage.as_ref());
        Ok(Outcome::Complete(response, reported))
    }
}

impl ImagesProvider for OpenAiFamilies {
    fn generate<'a>(
        &'a self,
        call: Call<'a, images::GenerateRequest>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let mut request = call.request;
            request.model = upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned();
            let streaming = request.stream == Some(true);
            let spec = Spec::post(&["images", "generations"])
                .json(&request)?
                .model_scoped();
            self.image_outcome(&ctx, spec, streaming).await
        })
    }

    fn edit<'a>(
        &'a self,
        call: Call<'a, Upload<images::EditRequest>>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let Upload { mut fields, files } = call.request;
            let parts = read_parts(files, &EDIT_FIELDS, MAX_UPLOAD_BYTES).await?;
            if parts.is_empty() {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            fields.model = upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned();
            let streaming = fields.stream == Some(true);
            let spec = self
                .multipart(&["images", "edits"], &fields, &parts)?
                .model_scoped();
            self.image_outcome(&ctx, spec, streaming).await
        })
    }

    fn variation<'a>(
        &'a self,
        call: Call<'a, Upload<images::VariationRequest>>,
    ) -> UnaryResult<'a, images::Response> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let Upload { mut fields, files } = call.request;
            let parts = read_parts(files, &VARIATION_FIELDS, MAX_UPLOAD_BYTES).await?;
            if parts.len() != 1 {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            if fields.model.is_some() {
                fields.model =
                    Some(upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned());
            }
            let spec = self.multipart(&["images", "variations"], &fields, &parts)?;
            let response: images::Response = self.json(&ctx, spec).await?;
            let reported = usage::images(response.usage.as_ref());
            Ok((response, reported))
        })
    }
}

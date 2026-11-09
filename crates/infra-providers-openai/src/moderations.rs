//! `ModerationsProvider` on the OpenAI wire: `POST /moderations`.

use litellm_ports::provider::{Call, ModerationsProvider, UnaryResult, upstream_model_of};
use litellm_protocol::moderations;

use crate::families::{Ctx, OpenAiFamilies, Spec};
use crate::usage::requested;

impl ModerationsProvider for OpenAiFamilies {
    fn moderate<'a>(
        &'a self,
        call: Call<'a, moderations::Request>,
    ) -> UnaryResult<'a, moderations::Response> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let mut request = call.request;
            if request.model.is_some() {
                request.model =
                    Some(upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned());
            }
            let response = self
                .json(&ctx, Spec::post(&["moderations"]).json(&request)?)
                .await?;
            Ok((response, requested()))
        })
    }
}

//! `DecisionsProvider` on the OpenAI wire: `POST /decisions` on OpenAI, `POST /openai/v1/decisions`
//! on Azure OpenAI's v1 surface. The deployment's own model name goes in the body.

use litellm_infra_providers_core::decisions::{Wire, answer, request_body};
use litellm_ports::decisions::{DecisionsCall, DecisionsCaps, DecisionsProvider, ImageLimits};
use litellm_ports::provider::{Call, DeploymentView, UnaryResult, upstream_model_of};

use crate::families::{Ctx, OpenAiFamilies, Spec};

/// A deployment parameter that says the deployment's model takes box questions; the catalog flag
/// that says so is not visible to an adapter without a price version.
const BOX_QUESTIONS_PARAM: &str = "box_questions";

impl DecisionsProvider for OpenAiFamilies {
    fn caps(&self, d: &DeploymentView<'_>) -> DecisionsCaps {
        DecisionsCaps {
            images: Some(ImageLimits::default()),
            assets: false,
            box_questions: d
                .provider_params
                .get(BOX_QUESTIONS_PARAM)
                .is_some_and(|value| value == "true"),
            audio: false,
            video: false,
            safety_identifier: true,
        }
    }

    fn decide<'a>(
        &'a self,
        call: Call<'a, DecisionsCall>,
    ) -> UnaryResult<'a, litellm_domain::decisions::ir::IrResponse> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let request = call.request.request;
            let model = upstream_model_of(ctx.d.row, ctx.d.captured_model);
            let body = request_body(Wire::OpenAi, &model, &request)?;
            let (_, bytes) = self
                .bytes(&ctx, Spec::post(&["decisions"]).json(&body)?)
                .await?;
            answer(Wire::OpenAi, &bytes, &request)
        })
    }
}

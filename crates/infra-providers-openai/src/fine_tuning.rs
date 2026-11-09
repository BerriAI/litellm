//! `FineTuningProvider` on the OpenAI wire: `POST /fine_tuning/jobs`, `GET` and `POST .../cancel`.

use litellm_ports::provider::{
    Call, CancelAck, DeploymentView, FineTuningProvider, JobPoll, ProviderFuture, ProviderJobRef,
    ResolvedCredentials, TrainingReport, upstream_model_of,
};
use litellm_protocol::fine_tuning;

use crate::families::{Ctx, OpenAiFamilies, Spec};
use crate::status;

const BASE: [&str; 2] = ["fine_tuning", "jobs"];
const NOT_STARTED: [&str; 2] = ["validating_files", "queued"];

impl FineTuningProvider for OpenAiFamilies {
    fn submit<'a>(
        &'a self,
        call: Call<'a, fine_tuning::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let mut request = call.request;
            request.model = upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned();
            let job: fine_tuning::FineTuningJob =
                self.json(&ctx, Spec::post(&BASE).json(&request)?).await?;
            Ok(ProviderJobRef::new(job.id))
        })
    }

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<fine_tuning::FineTuningJob>> {
        Box::pin(async move {
            self.poll(
                &Ctx::bare(d, c),
                &[BASE[0], BASE[1], job.expose()],
                status::fine_tuning,
            )
            .await
        })
    }

    fn cancel<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(async move {
            self.abort(
                &Ctx::bare(d, c),
                &[BASE[0], BASE[1], job.expose(), "cancel"],
            )
            .await
        })
    }

    fn finalize<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
        status: &'a fine_tuning::FineTuningJob,
    ) -> ProviderFuture<'a, TrainingReport> {
        Box::pin(async move {
            Ok(match status.trained_tokens.value() {
                Some(tokens) => TrainingReport::Tokens(*tokens),
                None if NOT_STARTED.contains(&status.status.as_str()) => TrainingReport::NotStarted,
                None => TrainingReport::Unreported,
            })
        })
    }
}

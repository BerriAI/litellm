//! `EvalsProvider` on the OpenAI wire: evals and their runs. A run is polled below its eval, so
//! its job reference carries both ids.

use litellm_domain::usage::Usage;
use litellm_infra_providers_core::exchange::malformed;
use litellm_ports::provider::{
    Call, CancelAck, Created, DeleteOutcome, DeploymentView, EvalsProvider, JobPoll, JobTerminal,
    ProviderFuture, ProviderJobRef, ProviderResourceRef, ResolvedCredentials,
};
use litellm_protocol::evals::{self, RunPhase};

use crate::families::{Ctx, OpenAiFamilies, Spec, created, nested_ref, split_ref};
use crate::usage::eval_run;

const EVALS: &str = "evals";
const RUNS: &str = "runs";
const CANCEL: &str = "cancel";

fn phase(run: evals::EvalRun) -> JobPoll<evals::EvalRun> {
    match run.status.phase() {
        RunPhase::Active | RunPhase::Unknown => JobPoll::Running(run),
        RunPhase::Completed => JobPoll::Terminal(run, JobTerminal::Completed),
        RunPhase::Failed => JobPoll::Terminal(run, JobTerminal::Failed),
        RunPhase::Canceled => JobPoll::Terminal(run, JobTerminal::Cancelled),
    }
}

impl EvalsProvider for OpenAiFamilies {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, evals::CreateRequest>,
    ) -> ProviderFuture<'a, Created<evals::Eval>> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let eval: evals::Eval = self
                .json(&ctx, Spec::post(&[EVALS]).json(&call.request)?)
                .await?;
            Ok(created(&eval.id.clone(), eval))
        })
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::Eval> {
        Box::pin(async move {
            self.json(&Ctx::bare(d, c), Spec::get(&[EVALS, eval.expose()]))
                .await
        })
    }

    fn update_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
        request: &'a evals::UpdateRequest,
    ) -> ProviderFuture<'a, evals::Eval> {
        Box::pin(async move {
            let spec = Spec::post(&[EVALS, eval.expose()]).json(request)?;
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    /// Python `transform_cancel_eval_request`: an empty `POST {base}/v1/evals/{id}/cancel`.
    fn cancel_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::Eval> {
        Box::pin(async move {
            self.json(
                &Ctx::bare(d, c),
                Spec::post(&[EVALS, eval.expose(), CANCEL]),
            )
            .await
        })
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move { self.remove(&Ctx::bare(d, c), &[EVALS, eval.expose()]).await })
    }

    fn submit_run<'a>(
        &'a self,
        eval: &'a ProviderResourceRef,
        call: Call<'a, evals::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let spec = Spec::post(&[EVALS, eval.expose(), RUNS]).json(&call.request)?;
            let run: evals::EvalRun = self.json(&ctx, spec).await?;
            Ok(nested_ref(eval.expose(), &run.id))
        })
    }

    fn poll_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<evals::EvalRun>> {
        Box::pin(async move {
            let (eval, run) = split_ref(job)?;
            self.poll(&Ctx::bare(d, c), &[EVALS, eval, RUNS, run], phase)
                .await
        })
    }

    fn cancel_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(async move {
            let (eval, run) = split_ref(job)?;
            self.abort(&Ctx::bare(d, c), &[EVALS, eval, RUNS, run])
                .await
        })
    }

    fn finalize_run<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
        status: &'a evals::EvalRun,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(async move {
            match status.per_model_usage.value() {
                Some(models) if !models.is_empty() => eval_run(models).ok_or_else(malformed),
                _ => Ok(Usage::default()),
            }
        })
    }

    fn get_run_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
        run: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::EvalRun> {
        Box::pin(async move {
            self.json(
                &Ctx::bare(d, c),
                Spec::get(&[EVALS, eval.expose(), RUNS, run.expose()]),
            )
            .await
        })
    }

    fn delete_run_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
        run: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.remove(
                &Ctx::bare(d, c),
                &[EVALS, eval.expose(), RUNS, run.expose()],
            )
            .await
        })
    }
}

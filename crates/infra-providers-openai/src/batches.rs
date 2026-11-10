//! `BatchesProvider` on the OpenAI wire: `POST /batches`, `GET /batches/{id}`, `POST
//! /batches/{id}/cancel`, and the output and error files read row by row to sum the usage.

use futures_util::StreamExt;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::deadline::stream_by;
use litellm_infra_providers_core::exchange::{malformed, sent_failure};
use litellm_infra_providers_core::stream::{Frame, ndjson_frames};
use litellm_ports::provider::{
    BatchesProvider, Call, CancelAck, DeploymentView, JobPoll, ProviderFuture, ProviderJobRef,
    ResolvedCredentials, UpstreamError,
};
use litellm_protocol::batches;
use serde::Deserialize;
use serde_json::Value;

use crate::families::{Ctx, OpenAiFamilies, Spec};
use crate::{status, usage};

const OK: u64 = 200;

#[derive(Deserialize)]
struct Row {
    response: Option<RowResponse>,
}

#[derive(Deserialize)]
struct RowResponse {
    status_code: Option<u64>,
    body: Option<Value>,
}

impl OpenAiFamilies {
    /// Adds the usage of the 2xx rows of one batch file.
    async fn sum_file(
        &self,
        ctx: &Ctx<'_>,
        file: &str,
        total: &mut Usage,
    ) -> Result<(), UpstreamError> {
        let (response, first_by) = self
            .open(ctx, Spec::get(&["files", file, "content"]).any_content())
            .await?;
        let lines = stream_by(
            ndjson_frames(response.into_stream()),
            first_by,
            ctx.timeouts.idle,
            |_| true,
        );
        let mut lines = std::pin::pin!(lines);
        while let Some(frame) = lines.next().await {
            let Frame::Line(line) = frame? else {
                return Err(malformed());
            };
            let row: Row = serde_json::from_str(&line).map_err(|_| malformed())?;
            let Some(response) = row.response else {
                continue;
            };
            if response.status_code != Some(OK) {
                continue;
            }
            let row_usage = response
                .body
                .as_ref()
                .and_then(|body| body.get("usage"))
                .unwrap_or(&Value::Null);
            usage::add_row(total, row_usage)
                .ok_or_else(|| sent_failure(UpstreamErrorClass::Server))?;
        }
        Ok(())
    }
}

impl BatchesProvider for OpenAiFamilies {
    fn submit<'a>(
        &'a self,
        call: Call<'a, batches::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let spec = Spec::post(&["batches"]).json(&call.request)?;
            let batch: batches::Batch = self.json(&ctx, spec).await?;
            Ok(ProviderJobRef::new(batch.id))
        })
    }

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<batches::Batch>> {
        Box::pin(async move {
            self.poll(&Ctx::bare(d, c), &["batches", job.expose()], status::batch)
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
            self.abort(&Ctx::bare(d, c), &["batches", job.expose(), "cancel"])
                .await
        })
    }

    fn finalize<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
        status: &'a batches::Batch,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(async move {
            let ctx = Ctx::bare(d, c);
            let mut total = usage::batch_total();
            for file in [&status.output_file_id, &status.error_file_id] {
                if let Some(file) = file.value() {
                    self.sum_file(&ctx, file, &mut total).await?;
                }
            }
            Ok(total)
        })
    }
}

//! `VideoProvider` on the OpenAI wire: `POST /videos` and its remix, edit and extension
//! variants, `GET /videos/{id}` and its content. The API has no cancel, so a cancel is refused.

use bytes::Bytes;
use futures_util::stream::BoxStream;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, VideoResolution};
use litellm_infra_providers_core::exchange::refused;
use litellm_ports::provider::{
    Call, CancelAck, DeploymentView, JobPoll, ProviderFuture, ProviderJobRef, ResolvedCredentials,
    UpstreamError, VideoProvider, VideoRequest, upstream_model_of,
};
use litellm_protocol::video;
use rust_decimal::Decimal;

use crate::families::{Ctx, OpenAiFamilies, Spec};
use crate::status;
use crate::usage::requested;

const VIDEOS: &str = "videos";
const UNSUPPORTED: u16 = 501;

/// The tier label of a `WIDTHxHEIGHT` size: its shorter side, as `720p`.
fn resolution(size: Option<&str>) -> VideoResolution {
    let label = size
        .and_then(|size| size.split_once('x'))
        .and_then(|(width, height)| Some(width.parse::<u32>().ok()?.min(height.parse().ok()?)))
        .map_or_else(|| "auto".to_owned(), |side| format!("{side}p"));
    VideoResolution::new(&label)
}

impl VideoProvider for OpenAiFamilies {
    fn submit<'a>(&'a self, call: Call<'a, VideoRequest>) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let spec = match call.request {
                VideoRequest::Create(mut request) => {
                    if request.model.is_some() {
                        request.model =
                            Some(upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned());
                    }
                    Spec::post(&[VIDEOS]).json(&request)?
                }
                VideoRequest::Remix { source, request } => {
                    Spec::post(&[VIDEOS, source.expose(), "remix"]).json(&request)?
                }
                VideoRequest::Edit {
                    source,
                    mut request,
                } => {
                    source.expose().clone_into(&mut request.video.id);
                    Spec::post(&[VIDEOS, "edits"]).json(&request)?
                }
                VideoRequest::Extend {
                    source,
                    mut request,
                } => {
                    source.expose().clone_into(&mut request.video.id);
                    Spec::post(&[VIDEOS, "extensions"]).json(&request)?
                }
            };
            let started: video::Video = self.json(&ctx, spec).await?;
            Ok(ProviderJobRef::new(started.id))
        })
    }

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<video::Video>> {
        Box::pin(async move {
            self.poll(&Ctx::bare(d, c), &[VIDEOS, job.expose()], status::video)
                .await
        })
    }

    fn cancel<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(std::future::ready(Err(UpstreamError {
            status: Some(UNSUPPORTED),
            ..refused(UpstreamErrorClass::BadRequest)
        })))
    }

    fn finalize<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
        status: &'a video::Video,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(async move {
            let mut usage = requested();
            let seconds = status
                .seconds
                .as_deref()
                .and_then(|seconds| seconds.parse::<Decimal>().ok())
                .and_then(|seconds| Quantity::new(seconds).ok());
            if let Some(seconds) = seconds {
                usage.service.insert(
                    ServiceUnit::VideoOutSeconds {
                        resolution: resolution(status.size.as_deref()),
                    },
                    seconds,
                );
            }
            Ok(usage)
        })
    }

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>> {
        Box::pin(async move {
            self.download(
                &Ctx::bare(d, c),
                Spec::get(&[VIDEOS, job.expose(), "content"]),
            )
            .await
        })
    }
}

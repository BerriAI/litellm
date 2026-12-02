//! `VideoProvider` on the OpenAI wire: `POST /videos` (JSON, or multipart with an
//! `input_reference`) and its remix, edit and extension variants, `POST /videos/characters`,
//! `GET /videos/{id}` and its content, `GET /videos/characters/{id}`. The API has no cancel, so a cancel is refused.

use bytes::Bytes;
use futures_util::stream::BoxStream;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::exchange::refused;
use litellm_infra_providers_core::form::FilePart;
use litellm_infra_providers_core::services::wire::video_usage;
use litellm_ports::media::StagedFile;
use litellm_ports::provider::{
    Call, CancelAck, DeploymentView, JobPoll, ProviderFuture, ProviderJobRef, ResolvedCredentials,
    UpstreamError, VideoProvider, VideoRequest, upstream_model_of,
};
use litellm_protocol::video;

use crate::families::{Ctx, OpenAiFamilies, Spec};
use crate::status;

const VIDEOS: &str = "videos";
const CHARACTERS: &str = "characters";
const NAME_FIELD: &str = "name";
const REFERENCE_FILE: &str = "input_reference";
const CLIP_FILE: &str = "video";
const UNSUPPORTED: u16 = 501;

/// The part an uploaded file travels as upstream, under the field name the endpoint takes and not
/// the one the client wrote.
fn part(field: &str, file: StagedFile) -> FilePart {
    FilePart {
        field: field.to_owned(),
        filename: file.filename,
        content_type: file.content_type,
        data: file.data,
    }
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
                VideoRequest::CreateFromReference {
                    mut request,
                    reference,
                } => {
                    if !request.extra.is_empty() {
                        return Err(refused(UpstreamErrorClass::BadRequest));
                    }
                    if request.model.is_some() {
                        request.model =
                            Some(upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned());
                    }
                    self.multipart(&[VIDEOS], &request, &[part(REFERENCE_FILE, reference)])?
                }
                VideoRequest::Character { name, clip } => {
                    let fields = serde_json::json!({ NAME_FIELD: name });
                    let spec =
                        self.multipart(&[VIDEOS, CHARACTERS], &fields, &[part(CLIP_FILE, clip)])?;
                    let made: video::Character = self.json(&ctx, spec).await?;
                    return Ok(ProviderJobRef::new(made.id));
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
        Box::pin(std::future::ready(Ok(video_usage(status))))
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

    fn character_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        character: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, video::Character> {
        Box::pin(async move {
            self.json(
                &Ctx::bare(d, c),
                Spec::get(&[VIDEOS, CHARACTERS, character.expose()]),
            )
            .await
        })
    }
}

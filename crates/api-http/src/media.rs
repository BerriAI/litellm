//! The media routes (design §8.18.3 A table): images, audio, moderations, rerank and OCR, each
//! under its `/v1` path, the bare one the reference gateway also serves, and for images and
//! audio the Azure deployment path.
//!
//! The JSON routes are ordinary call routes. The multipart routes authenticate the caller before
//! a byte of the body is read, read the upload under its route's limits into a staged request,
//! and hand the pipeline that request. The OCR route reads the document under its limit and has
//! the application make it inline before the pipeline sees it. The staging services are not part
//! of the pipeline services; the assembly attaches them with [`attach`].

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{Path, Request, State};
use axum::http::request::Parts;
use axum::response::Response;
use axum::routing::{MethodRouter, post};
use axum::{Extension, Router};
use futures_util::StreamExt;
use litellm_app::auth::{AuthError, Credentials, Principal, RequestContext};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::ocr::MAX_DOCUMENT_BYTES;
use litellm_app::inference::{
    CallEndpoint, CallPipeline, FetchScope, ImageEditEndpoint, ImageGenerationEndpoint,
    ImageVariationEndpoint, Inbound, MediaUploads, ModerationsEndpoint, OcrDocuments, OcrEndpoint,
    RerankEndpoint, SpeechEndpoint, TranscriptionEndpoint, TranslationEndpoint,
};
use litellm_app::uploads::{BodyError, BodyStream};
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::auth::credentials;
use crate::error::ErrorProtocol;
use crate::inference::{
    Entry, Http, StreamForm, alias_route, call_route, detached, fail, read_limited_body, success,
    traced,
};
use crate::ops::InFlightGuard;

const PROTOCOL: ErrorProtocol = ErrorProtocol::OpenAi;
const OCR_PATH: &str = "/v1/ocr";

/// Makes the staging services available to the multipart and OCR routes of `router`.
pub fn attach(router: Router, uploads: Arc<MediaUploads>, documents: Arc<OcrDocuments>) -> Router {
    router.layer(Extension(uploads)).layer(Extension(documents))
}

pub(crate) fn routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    let json = ["/v1/images/generations", "/images/generations"]
        .into_iter()
        .fold(Router::new(), |router, path| {
            router.route(
                path,
                call_route::<ImageGenerationEndpoint, A>(PROTOCOL, path),
            )
        });
    let speech = ["/v1/audio/speech", "/audio/speech"]
        .into_iter()
        .fold(json, |router, path| {
            router.route(path, call_route::<SpeechEndpoint, A>(PROTOCOL, path))
        });
    let moderations = ["/v1/moderations", "/moderations"]
        .into_iter()
        .fold(speech, |router, path| {
            router.route(path, call_route::<ModerationsEndpoint, A>(PROTOCOL, path))
        });
    let rerank = ["/v1/rerank", "/v2/rerank", "/rerank"]
        .into_iter()
        .fold(moderations, |router, path| {
            router.route(path, call_route::<RerankEndpoint, A>(PROTOCOL, path))
        });
    let uploads = [
        ("/v1/images/edits", Kind::ImageEdit),
        ("/images/edits", Kind::ImageEdit),
        ("/v1/images/variations", Kind::ImageVariation),
        ("/images/variations", Kind::ImageVariation),
        ("/v1/audio/transcriptions", Kind::Transcription),
        ("/audio/transcriptions", Kind::Transcription),
        ("/v1/audio/translations", Kind::Translation),
        ("/audio/translations", Kind::Translation),
    ]
    .into_iter()
    .fold(rerank, |router, (path, kind)| {
        router.route(path, upload_route::<A>(path, kind))
    });
    let aliases = [
        ("/openai/deployments/{model}/images/generations", None),
        (
            "/openai/deployments/{model}/images/edits",
            Some(Kind::ImageEdit),
        ),
        (
            "/openai/deployments/{model}/images/variations",
            Some(Kind::ImageVariation),
        ),
        (
            "/openai/deployments/{model}/audio/transcriptions",
            Some(Kind::Transcription),
        ),
        (
            "/openai/deployments/{model}/audio/translations",
            Some(Kind::Translation),
        ),
    ]
    .into_iter()
    .fold(uploads, |router, (path, kind)| match kind {
        Some(kind) => router.route(path, upload_alias::<A>(path, kind)),
        None => router.route(
            path,
            alias_route::<ImageGenerationEndpoint, A>(PROTOCOL, path),
        ),
    });
    aliases
        .route(
            "/openai/deployments/{model}/audio/speech",
            alias_route::<SpeechEndpoint, A>(PROTOCOL, "/openai/deployments/{model}/audio/speech"),
        )
        .route(OCR_PATH, ocr_route::<A>())
}

#[derive(Clone, Copy)]
enum Kind {
    ImageEdit,
    ImageVariation,
    Transcription,
    Translation,
}

fn upload_route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
    kind: Kind,
) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(uploads): Extension<Arc<MediaUploads>>,
              req: Request| serve_upload(http, uploads, req, pattern, kind, None),
    )
}

fn upload_alias<A: ApiAuthentication + 'static>(
    pattern: &'static str,
    kind: Kind,
) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(uploads): Extension<Arc<MediaUploads>>,
              Path(model): Path<String>,
              req: Request| serve_upload(http, uploads, req, pattern, kind, Some(model)),
    )
}

fn ocr_route<A: ApiAuthentication + 'static>() -> MethodRouter<Arc<Http<A>>> {
    post(
        |State(http): State<Arc<Http<A>>>,
         Extension(documents): Extension<Arc<OcrDocuments>>,
         req: Request| serve_ocr(http, documents, req),
    )
}

/// What the edge holds for a request that passed authentication before its body was read.
pub(crate) struct Admitted {
    scope: FetchScope,
    creds: Credentials,
    ctx: RequestContext,
    in_flight: InFlightGuard,
    cancel: CancellationToken,
    client_gone: DropGuard,
}

pub(crate) async fn admit<A: ApiAuthentication + 'static>(
    http: &Http<A>,
    parts: &Parts,
    pattern: &str,
) -> Result<Admitted, AppError> {
    admit_as(http, parts, pattern)
        .await
        .map(|(_, admitted)| admitted)
}

/// [`admit`] for a route that also needs the caller it authenticated.
pub(crate) async fn admit_as<A: ApiAuthentication + 'static>(
    http: &Http<A>,
    parts: &Parts,
    pattern: &str,
) -> Result<(Arc<Principal>, Admitted), AppError> {
    let in_flight = http.edge.drain.enter().ok_or(AppError::ShuttingDown)?;
    let creds = credentials(&parts.headers)?.ok_or(AppError::Auth(AuthError::Unauthenticated))?;
    let ctx = http.context(parts, pattern)?;
    let principal = http
        .svc
        .auth
        .authenticate_inference(Some(&creds), &ctx)
        .await?;
    let cancel = http.edge.shutdown.child_token();
    let client_gone = cancel.clone().drop_guard();
    let scope = FetchScope::Org(principal.org);
    let admitted = Admitted {
        scope,
        creds,
        ctx,
        in_flight,
        cancel,
        client_gone,
    };
    Ok((principal, admitted))
}

impl Admitted {
    /// Whose request this is, for what the gateway fetches for it: always the caller's organization.
    pub(crate) fn fetch_scope(&self) -> FetchScope {
        self.scope
    }

    /// The inbound request the pipeline takes, with the guards that outlive it.
    pub(crate) fn into_inbound(
        self,
        entry: &Entry,
        parts: &Parts,
        body: Bytes,
    ) -> (Inbound, InFlightGuard, DropGuard) {
        let inbound = Inbound {
            creds: Some(self.creds),
            ctx: self.ctx,
            headers: entry.forwarded_headers(&parts.headers),
            api_version: crate::inference::api_version(parts),
            body,
            request_id: entry.request_id(),
            trace: None,
            cancel: self.cancel,
        };
        (inbound, self.in_flight, self.client_gone)
    }
}

/// Runs the pipeline for `E` on the service's task tracker, apart from the request, and turns
/// its answer into a response.
pub(crate) async fn run<E: CallEndpoint, A: ApiAuthentication + 'static>(
    http: &Arc<Http<A>>,
    inbound: Inbound,
    staged: Option<E::Req>,
    in_flight: InFlightGuard,
    client_gone: DropGuard,
) -> Response {
    let pipeline = CallPipeline::<E, A>::new(Arc::clone(&http.svc));
    let drain = Arc::clone(&http.edge.drain);
    let finished = detached(&http.svc.tasks, async move {
        let result = match staged {
            Some(request) => pipeline.run_staged(inbound, request).await,
            None => pipeline.run(inbound).await,
        };
        drain.tally(result.as_ref().err());
        (result, in_flight)
    })
    .await;
    drop(client_gone.disarm());
    match finished {
        Ok((Ok(response), in_flight)) => {
            success::<E>(response, PROTOCOL, StreamForm::Sse, in_flight)
        }
        Ok((Err(error), _)) | Err(error) => fail(&error, PROTOCOL),
    }
}

async fn serve_upload<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    uploads: Arc<MediaUploads>,
    req: Request,
    pattern: &'static str,
    kind: Kind,
    path_model: Option<String>,
) -> Response {
    let (parts, body) = req.into_parts();
    traced(&http, &parts.headers, pattern, |entry| {
        upload(
            &http, uploads, entry, pattern, kind, path_model, &parts, body,
        )
    })
    .await
}

#[allow(clippy::too_many_arguments)]
async fn upload<A: ApiAuthentication + 'static>(
    http: &Arc<Http<A>>,
    uploads: Arc<MediaUploads>,
    entry: Arc<Entry>,
    pattern: &'static str,
    kind: Kind,
    path_model: Option<String>,
    parts: &Parts,
    body: Body,
) -> Response {
    let admitted = match admit(http, parts, pattern).await {
        Ok(admitted) => admitted,
        Err(error) => return fail(&error, PROTOCOL),
    };
    let stream: BodyStream = body
        .into_data_stream()
        .map(|chunk| chunk.map_err(|_| BodyError::Read))
        .boxed();
    let model = path_model.as_deref();
    let headers = &parts.headers;
    let (inbound, in_flight, client_gone) =
        admitted.into_inbound(&entry, parts, Bytes::from_static(b"{}"));
    match kind {
        Kind::ImageEdit => match uploads.image_edit(headers, stream, model).await {
            Ok(staged) => {
                run::<ImageEditEndpoint, A>(http, inbound, Some(staged), in_flight, client_gone)
                    .await
            }
            Err(error) => fail(&error, PROTOCOL),
        },
        Kind::ImageVariation => match uploads.image_variation(headers, stream, model).await {
            Ok(staged) => {
                run::<ImageVariationEndpoint, A>(
                    http,
                    inbound,
                    Some(staged),
                    in_flight,
                    client_gone,
                )
                .await
            }
            Err(error) => fail(&error, PROTOCOL),
        },
        Kind::Transcription => match uploads.transcription(headers, stream, model).await {
            Ok(staged) => {
                run::<TranscriptionEndpoint, A>(http, inbound, Some(staged), in_flight, client_gone)
                    .await
            }
            Err(error) => fail(&error, PROTOCOL),
        },
        Kind::Translation => match uploads.translation(headers, stream, model).await {
            Ok(staged) => {
                run::<TranslationEndpoint, A>(http, inbound, Some(staged), in_flight, client_gone)
                    .await
            }
            Err(error) => fail(&error, PROTOCOL),
        },
    }
}

async fn serve_ocr<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    documents: Arc<OcrDocuments>,
    req: Request,
) -> Response {
    let (parts, body) = req.into_parts();
    traced(&http, &parts.headers, OCR_PATH, |entry| {
        ocr(&http, documents, entry, &parts, body)
    })
    .await
}

/// The most an OCR request body may hold: the largest document in base64 and its envelope.
fn ocr_body_limit() -> usize {
    let encoded = MAX_DOCUMENT_BYTES.saturating_mul(4).div_ceil(3);
    usize::try_from(encoded.saturating_add(64 * 1024)).unwrap_or(usize::MAX)
}

async fn ocr<A: ApiAuthentication + 'static>(
    http: &Arc<Http<A>>,
    documents: Arc<OcrDocuments>,
    entry: Arc<Entry>,
    parts: &Parts,
    body: Body,
) -> Response {
    let admitted = match admit(http, parts, OCR_PATH).await {
        Ok(admitted) => admitted,
        Err(error) => return fail(&error, PROTOCOL),
    };
    let raw = match read_limited_body(http, &parts.headers, body, ocr_body_limit()).await {
        Ok(raw) => raw,
        Err(error) => return fail(&error, PROTOCOL),
    };
    let resolved = match documents.resolve(admitted.fetch_scope(), &raw).await {
        Ok(resolved) => resolved,
        Err(error) => return fail(&error, PROTOCOL),
    };
    let (inbound, in_flight, client_gone) = admitted.into_inbound(&entry, parts, resolved);
    run::<OcrEndpoint, A>(http, inbound, None, in_flight, client_gone).await
}

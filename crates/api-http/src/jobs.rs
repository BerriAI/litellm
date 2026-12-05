//! The batch routes (design §8.18.3 D): `POST` and `GET /v1/batches`, `GET /v1/batches/{id}` and
//! `POST /v1/batches/{id}/cancel`, under the `/v1` and bare prefixes. The batch service is not
//! part of the pipeline services. The assembly attaches it to the router with [`attach`].

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{MethodRouter, get, post};
use axum::{Extension, Router};
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use http::{HeaderMap, HeaderValue, StatusCode, header};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::{AssistantsRunCreate, InteractionsEndpoint};
use litellm_app::jobs::async_jobs::decode_body;
use litellm_app::jobs::batches::BatchesService;
use litellm_app::jobs::fine_tuning::FineTuningService;
use litellm_app::jobs::runs::{AssistantsRunsService, EvalRunsService, InteractionsService};
use litellm_app::jobs::video::VideoService;
use litellm_app::uploads::{BodyError, BodyStream};
use litellm_domain::ids::RequestId;
use litellm_protocol::{assistants, batches, interactions};
use serde::Serialize;

use crate::error::ErrorProtocol;
use crate::inference::{Http, detached, fail, read_managed_body, serve_call, traced};
use crate::ops::json_response;
use crate::resources::{PREFIXES, leaked};

const BARE: [&str; 2] = ["/v1/batches", "/batches"];
const ALIAS: &str = "/{provider}/v1/batches";

/// Whether `matched` is the pattern of a `/{provider}/v1/batches` alias route.
pub(crate) fn is_alias(matched: &str) -> bool {
    matched.starts_with(ALIAS)
}

/// Makes `batches` available to the batch routes of `router`.
pub fn attach(router: Router, batches: Arc<BatchesService>) -> Router {
    router.layer(Extension(batches))
}

#[derive(Clone, Copy)]
enum Op {
    Create,
    List,
    Get,
    Cancel,
}

pub(crate) fn routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    let bare = BARE.into_iter().fold(Router::new(), |router, base| {
        router
            .route(base, collection::<A>(base))
            .route(&format!("{base}/{{id}}"), item::<A>(base))
            .route(&format!("{base}/{{id}}/cancel"), cancel::<A>(base))
    });
    bare.route(ALIAS, collection_alias::<A>())
        .route(&format!("{ALIAS}/{{id}}"), item_alias::<A>())
        .route(&format!("{ALIAS}/{{id}}/cancel"), cancel_alias::<A>())
}

/// The batch a route names: the provider of a `/{provider}/v1/batches` alias and the batch id.
#[derive(Default)]
struct Named {
    provider: Option<String>,
    id: Option<String>,
}

fn collection<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(service): Extension<Arc<BatchesService>>,
              req: Request| handle(http, service, req, route, Op::Create, Named::default()),
    )
    .get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(service): Extension<Arc<BatchesService>>,
              req: Request| handle(http, service, req, route, Op::List, Named::default()),
    )
}

fn collection_alias<A: ApiAuthentication + 'static>() -> MethodRouter<Arc<Http<A>>> {
    post(
        |State(http): State<Arc<Http<A>>>,
         Extension(service): Extension<Arc<BatchesService>>,
         Path(provider): Path<String>,
         req: Request| {
            let named = Named {
                provider: Some(provider),
                id: None,
            };
            handle(http, service, req, ALIAS, Op::Create, named)
        },
    )
    .get(
        |State(http): State<Arc<Http<A>>>,
         Extension(service): Extension<Arc<BatchesService>>,
         Path(provider): Path<String>,
         req: Request| {
            let named = Named {
                provider: Some(provider),
                id: None,
            };
            handle(http, service, req, ALIAS, Op::List, named)
        },
    )
}

fn item<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(service): Extension<Arc<BatchesService>>,
              Path(id): Path<String>,
              req: Request| {
            let named = Named {
                provider: None,
                id: Some(id),
            };
            handle(http, service, req, route, Op::Get, named)
        },
    )
}

fn item_alias<A: ApiAuthentication + 'static>() -> MethodRouter<Arc<Http<A>>> {
    get(
        |State(http): State<Arc<Http<A>>>,
         Extension(service): Extension<Arc<BatchesService>>,
         Path((provider, id)): Path<(String, String)>,
         req: Request| {
            let named = Named {
                provider: Some(provider),
                id: Some(id),
            };
            handle(http, service, req, ALIAS, Op::Get, named)
        },
    )
}

fn cancel<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(service): Extension<Arc<BatchesService>>,
              Path(id): Path<String>,
              req: Request| {
            let named = Named {
                provider: None,
                id: Some(id),
            };
            handle(http, service, req, route, Op::Cancel, named)
        },
    )
}

fn cancel_alias<A: ApiAuthentication + 'static>() -> MethodRouter<Arc<Http<A>>> {
    post(
        |State(http): State<Arc<Http<A>>>,
         Extension(service): Extension<Arc<BatchesService>>,
         Path((provider, id)): Path<(String, String)>,
         req: Request| {
            let named = Named {
                provider: Some(provider),
                id: Some(id),
            };
            handle(http, service, req, ALIAS, Op::Cancel, named)
        },
    )
}

async fn handle<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    service: Arc<BatchesService>,
    req: Request,
    route: &'static str,
    op: Op,
    named: Named,
) -> Response {
    let (parts, body) = req.into_parts();
    traced(&http, &parts.headers, route, |_| async {
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let principal = match http.authenticate(&parts, route).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let request_id = RequestId::from_ulid(http.svc.ids.ulid());
        let raw = match op {
            Op::Create => match read_managed_body(&http, &parts.headers, body).await {
                Ok(bytes) => Some(bytes),
                Err(error) => return fail(&error, ErrorProtocol::OpenAi),
            },
            Op::List | Op::Get | Op::Cancel => None,
        };
        let query = parts.uri.query().map(str::to_owned);
        let drain = Arc::clone(&http.edge.drain);
        let finished = detached(&http.svc.tasks, async move {
            let result = run(op, &service, &principal, request_id, raw, named, query).await;
            drain.tally(result.as_ref().err());
            let _in_flight = in_flight;
            result
        })
        .await;
        match finished {
            Ok(Ok(value)) => json_response(StatusCode::OK, &value),
            Ok(Err(error)) | Err(error) => fail(&error, ErrorProtocol::OpenAi),
        }
    })
    .await
}

/// Runs `op`. Every batch is one the gateway manages, so a `/{provider}/v1/batches` alias creates,
/// reads and cancels exactly what the unprefixed route does (the input file or the batch id names
/// the deployment; the prefix never selects one), and its list is refused: a managed batch list
/// cannot be filtered by provider.
async fn run(
    op: Op,
    service: &BatchesService,
    principal: &Principal,
    request_id: RequestId,
    body: Option<bytes::Bytes>,
    named: Named,
    query: Option<String>,
) -> Result<serde_json::Value, AppError> {
    let id = named.id.unwrap_or_default();
    match op {
        Op::Create => {
            let request: batches::CreateRequest = decode_body(&body.unwrap_or_default())?;
            json(&service.create(principal, request_id, request).await?)
        }
        Op::List if named.provider.is_some() => Err(AppError::InvalidRequest {
            reason: "batches cannot be listed by provider; list them at /v1/batches".to_owned(),
        }),
        Op::List => {
            let (after, limit) = list_query(query.as_deref())?;
            json(&service.list(principal, after.as_deref(), limit).await?)
        }
        Op::Get => json(&service.get(principal, &id).await?),
        Op::Cancel => json(&service.cancel(principal, &id).await?),
    }
}

fn json<T: Serialize>(value: &T) -> Result<serde_json::Value, AppError> {
    serde_json::to_value(value).map_err(|_| AppError::Internal("response encoding"))
}

fn list_query(query: Option<&str>) -> Result<(Option<String>, Option<u32>), AppError> {
    let mut after = None;
    let mut limit = None;
    let pairs = query
        .unwrap_or_default()
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| pair.split_once('=').unwrap_or((pair, "")));
    for (name, value) in pairs {
        match name {
            "after" => after = Some(value.to_owned()),
            "limit" => {
                limit = Some(value.parse().map_err(|_| AppError::InvalidRequest {
                    reason: "limit must be a positive integer".to_owned(),
                })?);
            }
            _ => {}
        }
    }
    Ok((after, limit))
}

/// Makes the fine-tuning and video services available to their routes of `router`.
pub fn attach_services(
    router: Router,
    fine_tuning: Arc<FineTuningService>,
    video: Arc<VideoService>,
) -> Router {
    router.layer(Extension(fine_tuning)).layer(Extension(video))
}

#[derive(Clone, Copy)]
enum Want {
    Nothing,
    Json,
    Stream,
}

enum Input {
    Empty,
    Json(bytes::Bytes),
    Stream(BodyStream, HeaderMap),
}

enum Answer {
    Json(serde_json::Value),
    Bytes(BoxStream<'static, Result<bytes::Bytes, AppError>>),
    /// The frames of a server-sent event stream.
    Events(BoxStream<'static, bytes::Bytes>),
}

type Work = Box<
    dyn FnOnce(Arc<Principal>, RequestId, Input) -> BoxFuture<'static, Result<Answer, AppError>>
        + Send,
>;

async fn serve<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    req: Request,
    route: &'static str,
    want: Want,
    work: Work,
) -> Response {
    let (parts, body) = req.into_parts();
    traced(&http, &parts.headers, route, |_| async {
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let principal = match http.authenticate(&parts, route).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let request_id = RequestId::from_ulid(http.svc.ids.ulid());
        let input = match want {
            Want::Nothing => Input::Empty,
            Want::Json => match read_managed_body(&http, &parts.headers, body).await {
                Ok(bytes) => Input::Json(bytes),
                Err(error) => return fail(&error, ErrorProtocol::OpenAi),
            },
            Want::Stream => Input::Stream(
                body.into_data_stream()
                    .map(|chunk| chunk.map_err(|_| BodyError::Read))
                    .boxed(),
                parts.headers.clone(),
            ),
        };
        let drain = Arc::clone(&http.edge.drain);
        let finished = detached(&http.svc.tasks, async move {
            let result = work(principal, request_id, input).await;
            drain.tally(result.as_ref().err());
            let _in_flight = in_flight;
            result
        })
        .await;
        match finished {
            Ok(Ok(Answer::Json(value))) => json_response(StatusCode::OK, &value),
            Ok(Ok(Answer::Bytes(stream))) => {
                let mut response = Response::new(Body::from_stream(
                    stream.map(|chunk| chunk.map_err(std::io::Error::other)),
                ));
                response.headers_mut().insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("application/octet-stream"),
                );
                response
            }
            Ok(Ok(Answer::Events(frames))) => {
                let mut response = Response::new(Body::from_stream(
                    frames.map(Ok::<bytes::Bytes, std::convert::Infallible>),
                ));
                response.headers_mut().insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                );
                response
                    .headers_mut()
                    .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
                response
            }
            Ok(Err(error)) | Err(error) => fail(&error, ErrorProtocol::OpenAi),
        }
    })
    .await
}

fn answer<T: Serialize>(value: &T) -> Result<Answer, AppError> {
    json(value).map(Answer::Json)
}

fn json_input(input: Input) -> Result<bytes::Bytes, AppError> {
    match input {
        Input::Json(bytes) => Ok(bytes),
        Input::Empty | Input::Stream(..) => Err(AppError::UnsupportedMediaType),
    }
}

const FT: [&str; 2] = ["/v1/fine_tuning/jobs", "/fine_tuning/jobs"];
const VIDEOS: [&str; 2] = ["/v1/videos", "/videos"];

pub(crate) fn service_routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    let ft = FT.into_iter().fold(Router::new(), |router, base| {
        router
            .route(base, ft_collection::<A>(base))
            .route(&format!("{base}/{{id}}"), ft_item::<A>(base))
            .route(&format!("{base}/{{id}}/cancel"), ft_cancel::<A>(base))
    });
    VIDEOS.into_iter().fold(ft, |router, base| {
        router
            .route(base, video_collection::<A>(base))
            .route(&format!("{base}/edits"), video_edit::<A>(base))
            .route(&format!("{base}/extensions"), video_extend::<A>(base))
            .route(&format!("{base}/characters"), video_characters::<A>(base))
            .route(
                &format!("{base}/characters/{{id}}"),
                video_character::<A>(base),
            )
            .route(&format!("{base}/{{id}}"), video_item::<A>(base))
            .route(&format!("{base}/{{id}}/content"), video_content::<A>(base))
            .route(&format!("{base}/{{id}}/remix"), video_remix::<A>(base))
    })
}

fn ft_collection<A: ApiAuthentication + 'static>(
    route: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<FineTuningService>>,
              req: Request| {
            let work: Work = Box::new(move |p, id, input| {
                Box::pin(async move {
                    let request = decode_body(&json_input(input)?)?;
                    answer(&svc.create(&p, id, request).await?)
                })
            });
            serve(http, req, route, Want::Json, work)
        },
    )
    .get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<FineTuningService>>,
              req: Request| {
            let query = req.uri().query().map(str::to_owned);
            let work: Work = Box::new(move |p, _, _| {
                Box::pin(async move {
                    let (after, limit) = list_query(query.as_deref())?;
                    answer(&svc.list(&p, after.as_deref(), limit).await?)
                })
            });
            serve(http, req, route, Want::Nothing, work)
        },
    )
}

fn ft_item<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<FineTuningService>>,
              Path(id): Path<String>,
              req: Request| {
            let work: Work =
                Box::new(move |p, _, _| Box::pin(async move { answer(&svc.get(&p, &id).await?) }));
            serve(http, req, route, Want::Nothing, work)
        },
    )
}

fn ft_cancel<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<FineTuningService>>,
              Path(id): Path<String>,
              req: Request| {
            let work: Work = Box::new(move |p, _, _| {
                Box::pin(async move { answer(&svc.cancel(&p, &id).await?) })
            });
            serve(http, req, route, Want::Nothing, work)
        },
    )
}

fn is_multipart(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .to_ascii_lowercase()
                .starts_with("multipart/form-data")
        })
}

fn video_collection<A: ApiAuthentication + 'static>(
    route: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              req: Request| {
            let want = if is_multipart(req.headers()) {
                Want::Stream
            } else {
                Want::Json
            };
            let work: Work = Box::new(move |p, id, input| {
                Box::pin(async move {
                    let (request, reference) = match input {
                        Input::Stream(body, headers) => svc.form(&headers, body).await?,
                        other => (decode_body(&json_input(other)?)?, None),
                    };
                    answer(&svc.create(&p, id, request, reference).await?)
                })
            });
            serve(http, req, route, want, work)
        },
    )
    .get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              req: Request| {
            let query = req.uri().query().map(str::to_owned);
            let work: Work = Box::new(move |p, _, _| {
                Box::pin(async move {
                    let (after, limit) = list_query(query.as_deref())?;
                    answer(&svc.list(&p, after.as_deref(), limit).await?)
                })
            });
            serve(http, req, route, Want::Nothing, work)
        },
    )
}

fn video_characters<A: ApiAuthentication + 'static>(
    route: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              req: Request| {
            let work: Work = Box::new(move |p, id, input| {
                Box::pin(async move {
                    let Input::Stream(body, headers) = input else {
                        return Err(AppError::UnsupportedMediaType);
                    };
                    let upload = svc.character_form(&headers, body).await?;
                    answer(&svc.create_character(&p, id, upload).await?)
                })
            });
            serve(http, req, route, Want::Stream, work)
        },
    )
}

fn video_character<A: ApiAuthentication + 'static>(
    route: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              Path(id): Path<String>,
              req: Request| {
            let work: Work = Box::new(move |p, _, _| {
                Box::pin(async move { answer(&svc.character(&p, &id).await?) })
            });
            serve(http, req, route, Want::Nothing, work)
        },
    )
}

fn video_edit<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              req: Request| {
            let work: Work = Box::new(move |p, id, input| {
                Box::pin(async move {
                    let request = decode_body(&json_input(input)?)?;
                    answer(&svc.edit(&p, id, request).await?)
                })
            });
            serve(http, req, route, Want::Json, work)
        },
    )
}

fn video_extend<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              req: Request| {
            let work: Work = Box::new(move |p, id, input| {
                Box::pin(async move {
                    let request = decode_body(&json_input(input)?)?;
                    answer(&svc.extend(&p, id, request).await?)
                })
            });
            serve(http, req, route, Want::Json, work)
        },
    )
}

fn video_remix<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              Path(source): Path<String>,
              req: Request| {
            let work: Work = Box::new(move |p, id, input| {
                Box::pin(async move {
                    let request = decode_body(&json_input(input)?)?;
                    answer(&svc.remix(&p, id, &source, request).await?)
                })
            });
            serve(http, req, route, Want::Json, work)
        },
    )
}

fn video_item<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              Path(id): Path<String>,
              req: Request| {
            let work: Work =
                Box::new(move |p, _, _| Box::pin(async move { answer(&svc.get(&p, &id).await?) }));
            serve(http, req, route, Want::Nothing, work)
        },
    )
    .delete(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              Path(id): Path<String>,
              req: Request| {
            let work: Work = Box::new(move |p, _, _| {
                Box::pin(async move {
                    svc.delete(&p, &id).await?;
                    answer(&serde_json::json!({
                        "id": id, "object": "video.deleted", "deleted": true
                    }))
                })
            });
            serve(http, req, route, Want::Nothing, work)
        },
    )
}

fn video_content<A: ApiAuthentication + 'static>(
    route: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(svc): Extension<Arc<VideoService>>,
              Path(id): Path<String>,
              req: Request| {
            let work: Work = Box::new(move |p, _, _| {
                Box::pin(async move { Ok(Answer::Bytes(svc.content(&p, &id).await?)) })
            });
            serve(http, req, route, Want::Nothing, work)
        },
    )
}

/// Makes the eval run, assistants run and interactions services available to their routes of
/// `router`.
pub fn attach_runs(
    router: Router,
    evals: Arc<EvalRunsService>,
    assistants: Arc<AssistantsRunsService>,
    interactions: Arc<InteractionsService>,
) -> Router {
    router
        .layer(Extension(evals))
        .layer(Extension(assistants))
        .layer(Extension(interactions))
}

type RunFn<S> = fn(
    Arc<S>,
    Arc<Principal>,
    RequestId,
    Vec<String>,
    Input,
) -> BoxFuture<'static, Result<Answer, AppError>>;

type ItemState<A> = State<Arc<Http<A>>>;
type ItemService<S> = Extension<Arc<S>>;
type ItemParams = Path<Vec<String>>;

fn on_item<A: ApiAuthentication + 'static, S: Send + Sync + 'static>(
    route: &'static str,
    want: Want,
    run: RunFn<S>,
) -> impl Fn(ItemState<A>, ItemService<S>, ItemParams, Request) -> BoxFuture<'static, Response>
+ Clone
+ Send
+ 'static {
    move |State(http), Extension(svc), Path(params), req| {
        let work: Work =
            Box::new(move |principal, id, input| run(svc, principal, id, params, input));
        Box::pin(serve(http, req, route, want, work))
    }
}

const INTERACTIONS: &str = "/v1beta/interactions";
const INTERACTION_ITEM: &str = "/v1beta/interactions/{id}";
const INTERACTION_CANCEL: &str = "/v1beta/interactions/{id}/cancel";

pub(crate) fn run_routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    let prefixed = PREFIXES.into_iter().fold(Router::new(), |router, prefix| {
        router
            .merge(eval_run_routes::<A>(prefix))
            .merge(thread_run_routes::<A>(prefix))
    });
    prefixed
        .route(INTERACTIONS, post(interactions_create::<A>))
        .route(
            INTERACTION_ITEM,
            get(on_item::<A, InteractionsService>(
                INTERACTION_ITEM,
                Want::Nothing,
                |svc, p, _, ids, _| {
                    Box::pin(async move { answer(&svc.get(&p, first(&ids)?).await?) })
                },
            ))
            .delete(on_item::<A, InteractionsService>(
                INTERACTION_ITEM,
                Want::Nothing,
                |svc, p, _, ids, _| {
                    Box::pin(async move {
                        let id = first(&ids)?;
                        svc.delete(&p, id).await?;
                        answer(&serde_json::json!({
                            "id": id, "object": "interaction.deleted", "deleted": true
                        }))
                    })
                },
            )),
        )
        .route(
            INTERACTION_CANCEL,
            post(on_item::<A, InteractionsService>(
                INTERACTION_CANCEL,
                Want::Nothing,
                |svc, p, _, ids, _| {
                    Box::pin(async move { answer(&svc.cancel(&p, first(&ids)?).await?) })
                },
            )),
        )
}

fn first(ids: &[String]) -> Result<&str, AppError> {
    ids.first()
        .map(String::as_str)
        .ok_or(AppError::Internal("a route lost its path parameter"))
}

fn second(ids: &[String]) -> Result<&str, AppError> {
    ids.get(1)
        .map(String::as_str)
        .ok_or(AppError::Internal("a route lost its path parameter"))
}

fn eval_run_routes<A: ApiAuthentication + 'static>(prefix: &str) -> Router<Arc<Http<A>>> {
    let runs = leaked(prefix, "/evals/{id}/runs");
    let run = leaked(prefix, "/evals/{id}/runs/{run}");
    Router::new()
        .route(
            runs,
            post(on_item::<A, EvalRunsService>(
                runs,
                Want::Json,
                |svc, p, request_id, ids, input| {
                    Box::pin(async move {
                        let body = decode_body(&json_input(input)?)?;
                        answer(&svc.create(&p, request_id, first(&ids)?, body).await?)
                    })
                },
            )),
        )
        .route(
            run,
            post(on_item::<A, EvalRunsService>(
                run,
                Want::Nothing,
                |svc, p, _, ids, _| {
                    Box::pin(
                        async move { answer(&svc.cancel(&p, first(&ids)?, second(&ids)?).await?) },
                    )
                },
            )),
        )
}

/// `POST /v1/threads/{id}/runs`: a run the client watches (`stream=true`) is a call of the
/// pipeline, any other run a job. The caller is authenticated before the body is read.
fn runs_create<A: ApiAuthentication + 'static>(
    route: &'static str,
) -> impl Fn(
    ItemState<A>,
    ItemService<AssistantsRunsService>,
    ItemParams,
    Request,
) -> BoxFuture<'static, Response>
+ Clone
+ Send
+ 'static {
    move |State(http), Extension(svc), Path(ids), req| {
        Box::pin(async move {
            let (parts, body) = req.into_parts();
            traced(&http, &parts.headers, route, |entry| {
                start_run::<A>(&http, svc, entry, ids, route, &parts, body)
            })
            .await
        })
    }
}

async fn start_run<A: ApiAuthentication + 'static>(
    http: &Arc<Http<A>>,
    svc: Arc<AssistantsRunsService>,
    entry: Arc<crate::inference::Entry>,
    ids: Vec<String>,
    route: &'static str,
    parts: &http::request::Parts,
    body: Body,
) -> Response {
    let (principal, admitted) = match crate::media::admit_as(http, parts, route).await {
        Ok(admitted) => admitted,
        Err(error) => return fail(&error, ErrorProtocol::OpenAi),
    };
    let raw = match read_managed_body(http, &parts.headers, body).await {
        Ok(bytes) => bytes,
        Err(error) => return fail(&error, ErrorProtocol::OpenAi),
    };
    let request: assistants::CreateRunRequest = match decode_body(&raw) {
        Ok(request) => request,
        Err(error) => return fail(&error, ErrorProtocol::OpenAi),
    };
    let thread = match first(&ids) {
        Ok(thread) => thread.to_owned(),
        Err(error) => return fail(&error, ErrorProtocol::OpenAi),
    };
    let request_id = entry.request_id();
    let streamed = request.stream == Some(true);
    let (inbound, in_flight, client_gone) = admitted.into_inbound(&entry, parts, raw);
    if !streamed {
        drop(client_gone.disarm());
        let drain = Arc::clone(&http.edge.drain);
        let finished = detached(&http.svc.tasks, async move {
            let result =
                async { json(&svc.create(&principal, request_id, &thread, request).await?) }.await;
            drain.tally(result.as_ref().err());
            let _in_flight = in_flight;
            result
        })
        .await;
        return match finished {
            Ok(Ok(value)) => json_response(StatusCode::OK, &value),
            Ok(Err(error)) | Err(error) => fail(&error, ErrorProtocol::OpenAi),
        };
    }
    let start = match svc.stream_start(&principal, &thread, request).await {
        Ok(start) => start,
        Err(error) => return fail(&error, ErrorProtocol::OpenAi),
    };
    crate::media::run::<AssistantsRunCreate, A>(http, inbound, Some(start), in_flight, client_gone)
        .await
}

/// `POST /v1/threads/{id}/runs/{run}/submit_tool_outputs`: the answer to a run that stopped, plain
/// or (`stream=true`) with the stream of the run going on.
fn tool_outputs<A: ApiAuthentication + 'static>(
    route: &'static str,
) -> impl Fn(
    ItemState<A>,
    ItemService<AssistantsRunsService>,
    ItemParams,
    Request,
) -> BoxFuture<'static, Response>
+ Clone
+ Send
+ 'static {
    move |State(http), Extension(svc), Path(ids), req| {
        let tasks = http.svc.tasks.clone();
        let work: Work = Box::new(move |principal, _, input| {
            Box::pin(async move {
                let body: assistants::SubmitToolOutputsRequest = decode_body(&json_input(input)?)?;
                let (thread, run) = (first(&ids)?.to_owned(), second(&ids)?.to_owned());
                if body.stream != Some(true) {
                    return answer(
                        &svc.submit_tool_outputs(&principal, &thread, &run, body)
                            .await?,
                    );
                }
                let continued = svc
                    .submit_tool_outputs_stream(&principal, &thread, &run, body)
                    .await?;
                Ok(Answer::Events(svc.serve_continued(
                    &tasks,
                    principal,
                    (thread, run),
                    continued,
                )))
            })
        });
        Box::pin(serve(http, req, route, Want::Json, work))
    }
}

fn thread_run_routes<A: ApiAuthentication + 'static>(prefix: &str) -> Router<Arc<Http<A>>> {
    let runs = leaked(prefix, "/threads/{id}/runs");
    let run = leaked(prefix, "/threads/{id}/runs/{run}");
    let cancel = leaked(prefix, "/threads/{id}/runs/{run}/cancel");
    let outputs = leaked(prefix, "/threads/{id}/runs/{run}/submit_tool_outputs");
    Router::new()
        .route(runs, post(runs_create::<A>(runs)))
        .route(
            run,
            get(on_item::<A, AssistantsRunsService>(
                run,
                Want::Nothing,
                |svc, p, _, ids, _| {
                    Box::pin(
                        async move { answer(&svc.get(&p, first(&ids)?, second(&ids)?).await?) },
                    )
                },
            )),
        )
        .route(
            cancel,
            post(on_item::<A, AssistantsRunsService>(
                cancel,
                Want::Nothing,
                |svc, p, _, ids, _| {
                    Box::pin(
                        async move { answer(&svc.cancel(&p, first(&ids)?, second(&ids)?).await?) },
                    )
                },
            )),
        )
        .route(outputs, post(tool_outputs::<A>(outputs)))
}

#[derive(serde::Deserialize)]
struct Peek {
    background: Option<bool>,
}

async fn interactions_create<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    Extension(svc): Extension<Arc<InteractionsService>>,
    req: Request,
) -> Response {
    let (parts, body) = req.into_parts();
    traced(&http, &parts.headers, INTERACTIONS, |entry| async {
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::Google);
        };
        let principal = match http.authenticate(&parts, INTERACTIONS).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::Google),
        };
        let raw = match read_managed_body(&http, &parts.headers, body).await {
            Ok(bytes) => bytes,
            Err(error) => return fail(&error, ErrorProtocol::Google),
        };
        let background = match decode_body::<Peek>(&raw) {
            Ok(peek) => peek.background == Some(true),
            Err(error) => return fail(&error, ErrorProtocol::Google),
        };
        if !background {
            drop(in_flight);
            return serve_call::<InteractionsEndpoint, A>(
                &http,
                entry,
                ErrorProtocol::Google,
                INTERACTIONS,
                &parts,
                Body::from(raw),
            )
            .await;
        }
        let request_id = entry.request_id();
        let drain = Arc::clone(&http.edge.drain);
        let finished = detached(&http.svc.tasks, async move {
            let result = async {
                let request: interactions::CreateRequest = decode_body(&raw)?;
                json(&svc.create(&principal, request_id, request).await?)
            }
            .await;
            drain.tally(result.as_ref().err());
            let _in_flight = in_flight;
            result
        })
        .await;
        match finished {
            Ok(Ok(value)) => json_response(StatusCode::OK, &value),
            Ok(Err(error)) | Err(error) => fail(&error, ErrorProtocol::Google),
        }
    })
    .await
}

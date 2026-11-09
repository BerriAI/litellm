//! The Responses routes (design §8.15, §8.18.4): creation and continuation, the read side
//! (`GET`, `DELETE`, `input_items`), `compact` and `input_tokens`, each under the `/v1`, bare and
//! `/openai/v1` prefixes, and the background controls: `POST .../{id}/cancel` and the streamed read
//! `GET .../{id}?stream=true&starting_after=N`.

use std::convert::Infallible;
use std::future::Future;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{MethodRouter, get, post};
use bytes::Bytes;
use futures_util::StreamExt;
use http::{HeaderValue, StatusCode, header};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::ClientStream;
use litellm_app::inference::{CompactEndpoint, ResponsesEndpoint};
use litellm_app::responses::read::{ItemsQuery, Read, ResponsesRead};
use serde::Serialize;

use crate::error::{ErrorProtocol, ratelimit_headers};
use crate::inference::{Http, call_route, detached, fail, input_tokens_route, traced};

/// The resource route and its `input_items` route under each prefix.
const READ_ROUTES: [(&str, &str, &str); 3] = [
    (
        "/v1/responses/{id}",
        "/v1/responses/{id}/input_items",
        "/v1/responses/{id}/cancel",
    ),
    (
        "/responses/{id}",
        "/responses/{id}/input_items",
        "/responses/{id}/cancel",
    ),
    (
        "/openai/v1/responses/{id}",
        "/openai/v1/responses/{id}/input_items",
        "/openai/v1/responses/{id}/cancel",
    ),
];

pub(crate) fn routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    let base = Router::new()
        .route(
            "/v1/responses",
            call_route::<ResponsesEndpoint, A>(ErrorProtocol::OpenAi, "/v1/responses"),
        )
        .route(
            "/responses",
            call_route::<ResponsesEndpoint, A>(ErrorProtocol::OpenAi, "/responses"),
        )
        .route(
            "/openai/v1/responses",
            call_route::<ResponsesEndpoint, A>(ErrorProtocol::OpenAi, "/openai/v1/responses"),
        )
        .route(
            "/v1/responses/compact",
            call_route::<CompactEndpoint, A>(ErrorProtocol::OpenAi, "/v1/responses/compact"),
        )
        .route(
            "/responses/compact",
            call_route::<CompactEndpoint, A>(ErrorProtocol::OpenAi, "/responses/compact"),
        )
        .route(
            "/openai/v1/responses/compact",
            call_route::<CompactEndpoint, A>(ErrorProtocol::OpenAi, "/openai/v1/responses/compact"),
        )
        .route(
            "/v1/responses/input_tokens",
            input_tokens_route::<A>("/v1/responses/input_tokens"),
        )
        .route(
            "/responses/input_tokens",
            input_tokens_route::<A>("/responses/input_tokens"),
        )
        .route(
            "/openai/v1/responses/input_tokens",
            input_tokens_route::<A>("/openai/v1/responses/input_tokens"),
        );
    READ_ROUTES
        .into_iter()
        .fold(base, |router, (one, items, cancel)| {
            router
                .route(one, resource_route::<A>(one))
                .route(items, input_items_route::<A>(items))
                .route(cancel, cancel_route::<A>(cancel))
        })
}

/// The read options of `GET /responses/{id}`: whether to stream the events of a background response
/// and after which `sequence_number`.
struct FollowQuery {
    stream: bool,
    after: Option<u64>,
}

impl FollowQuery {
    fn parse(query: Option<&str>) -> Result<FollowQuery, AppError> {
        let mut parsed = FollowQuery {
            stream: false,
            after: None,
        };
        let pairs = query
            .unwrap_or_default()
            .split('&')
            .filter_map(|pair| pair.split_once('='));
        for (name, value) in pairs {
            match name {
                "stream" => parsed.stream = value == "true",
                "starting_after" => {
                    parsed.after = Some(value.parse().map_err(|_| AppError::InvalidRequest {
                        reason: "starting_after must be a non-negative integer".to_owned(),
                    })?);
                }
                _ => {}
            }
        }
        Ok(parsed)
    }
}

/// `GET` and `DELETE` of one stored Response; `GET` with `stream=true` follows a background one.
fn resource_route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| async move {
            let query = match FollowQuery::parse(req.uri().query()) {
                Ok(query) => query,
                Err(error) => return fail(&error, ErrorProtocol::OpenAi),
            };
            if query.stream {
                return read(
                    http,
                    req,
                    pattern,
                    streamed,
                    move |reader, principal| async move {
                        reader.follow(&principal, &id, query.after).await
                    },
                )
                .await;
            }
            read(
                http,
                req,
                pattern,
                answered,
                move |reader, principal| async move { reader.get(&principal, &id).await },
            )
            .await
        },
    )
    .delete(
        move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
            read(
                http,
                req,
                pattern,
                answered,
                move |reader, principal| async move { reader.delete(&principal, &id).await },
            )
        },
    )
}

fn input_items_route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| async move {
            let query = match ItemsQuery::parse(req.uri().query()) {
                Ok(query) => query,
                Err(error) => return fail(&error, ErrorProtocol::OpenAi),
            };
            read(
                http,
                req,
                pattern,
                answered,
                move |reader, principal| async move {
                    reader.input_items(&principal, &id, &query).await
                },
            )
            .await
        },
    )
}

/// `POST .../{id}/cancel`.
fn cancel_route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
            read(
                http,
                req,
                pattern,
                answered,
                move |reader, principal| async move { reader.cancel(&principal, &id).await },
            )
        },
    )
}

/// Authenticates the caller and runs `work` apart from the request, so a client that leaves
/// does not cancel a delete or abandon a rate-limit ticket half way.
async fn read<A, T, F, Fut>(
    http: Arc<Http<A>>,
    req: Request,
    route: &str,
    render: fn(Read<T>) -> Response,
    work: F,
) -> Response
where
    A: ApiAuthentication + 'static,
    T: Send + 'static,
    F: FnOnce(ResponsesRead<A>, Arc<Principal>) -> Fut + Send + 'static,
    Fut: Future<Output = Result<Read<T>, AppError>> + Send + 'static,
{
    let (parts, _) = req.into_parts();
    traced(&http, &parts.headers, route, |_| async {
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let principal = match http.authenticate(&parts, route).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let reader = ResponsesRead::new(Arc::clone(&http.svc));
        let drain = Arc::clone(&http.edge.drain);
        let finished = detached(&http.svc.tasks, async move {
            let result = work(reader, principal).await;
            drain.tally(result.as_ref().err());
            let _in_flight = in_flight;
            result
        })
        .await;
        match finished {
            Ok(Ok(answer)) => render(answer),
            Ok(Err(error)) | Err(error) => fail(&error, ErrorProtocol::OpenAi),
        }
    })
    .await
}

fn answered<T: Serialize>(answer: Read<T>) -> Response {
    let Ok(bytes) = serde_json::to_vec(&answer.body) else {
        return fail(
            &AppError::Internal("response encoding"),
            ErrorProtocol::OpenAi,
        );
    };
    let mut response = Response::new(Body::from(bytes));
    *response.status_mut() = StatusCode::OK;
    *response.headers_mut() = ratelimit_headers(&answer.ratelimit);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

/// The events of a background Response as an SSE body.
fn streamed(answer: Read<ClientStream>) -> Response {
    let mut response = Response::new(Body::from_stream(answer.body.map(Ok::<Bytes, Infallible>)));
    *response.status_mut() = StatusCode::OK;
    *response.headers_mut() = ratelimit_headers(&answer.ratelimit);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

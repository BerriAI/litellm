//! The files routes (design §8.18.3 C): `POST` and `GET /v1/files`, `GET` and `DELETE
//! /v1/files/{id}`, `GET /v1/files/{id}/content`, each under the `/v1`, bare and `/{provider}/v1`
//! prefixes. The upload body is handed to the application as a stream; nothing here reads it.
//!
//! The files service is not part of the pipeline services. The assembly attaches it to the
//! router with [`attach`].

use std::io;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{MethodRouter, get, post};
use axum::{Extension, Router};
use futures_util::StreamExt;
use http::{HeaderMap, HeaderValue, StatusCode, header};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::resources::files::{FileUpload, FilesService};
use litellm_app::uploads::{BodyError, BodyStream};
use serde::Serialize;
use serde_json::Value;

use crate::error::ErrorProtocol;
use crate::inference::{Http, detached, fail, traced};
use crate::ops::json_response;

const BARE: [&str; 2] = ["/v1/files", "/files"];
const ALIAS: &str = "/{provider}/v1/files";
const DEFAULT_LIST_LIMIT: u32 = 10_000;

/// Whether `matched` is the pattern of a `/{provider}/v1/files` alias route.
pub(crate) fn is_alias(matched: &str) -> bool {
    matched.starts_with(ALIAS)
}

/// Makes `files` available to the files routes of `router`.
pub fn attach(router: Router, files: Arc<FilesService>) -> Router {
    router.layer(Extension(files))
}

#[derive(Clone, Copy)]
enum Op {
    Upload,
    List,
    Get,
    Delete,
    Content,
}

pub(crate) fn routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    let bare = BARE.into_iter().fold(Router::new(), |router, base| {
        router
            .route(base, collection::<A>(base))
            .route(&format!("{base}/{{id}}"), item::<A>(base))
            .route(&format!("{base}/{{id}}/content"), content::<A>(base))
    });
    bare.route(ALIAS, collection_alias::<A>())
        .route(&format!("{ALIAS}/{{id}}"), item_alias::<A>())
        .route(&format!("{ALIAS}/{{id}}/content"), content_alias::<A>())
}

fn collection<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(files): Extension<Arc<FilesService>>,
              req: Request| handle(http, files, req, route, Op::Upload, None, None),
    )
    .get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(files): Extension<Arc<FilesService>>,
              req: Request| handle(http, files, req, route, Op::List, None, None),
    )
}

fn collection_alias<A: ApiAuthentication + 'static>() -> MethodRouter<Arc<Http<A>>> {
    post(
        |State(http): State<Arc<Http<A>>>,
         Extension(files): Extension<Arc<FilesService>>,
         Path(provider): Path<String>,
         req: Request| handle(http, files, req, ALIAS, Op::Upload, Some(provider), None),
    )
    .get(
        |State(http): State<Arc<Http<A>>>,
         Extension(files): Extension<Arc<FilesService>>,
         Path(provider): Path<String>,
         req: Request| handle(http, files, req, ALIAS, Op::List, Some(provider), None),
    )
}

fn item<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(files): Extension<Arc<FilesService>>,
              Path(id): Path<String>,
              req: Request| handle(http, files, req, route, Op::Get, None, Some(id)),
    )
    .delete(
        move |State(http): State<Arc<Http<A>>>,
              Extension(files): Extension<Arc<FilesService>>,
              Path(id): Path<String>,
              req: Request| handle(http, files, req, route, Op::Delete, None, Some(id)),
    )
}

fn item_alias<A: ApiAuthentication + 'static>() -> MethodRouter<Arc<Http<A>>> {
    get(
        |State(http): State<Arc<Http<A>>>,
         Extension(files): Extension<Arc<FilesService>>,
         Path((provider, id)): Path<(String, String)>,
         req: Request| handle(http, files, req, ALIAS, Op::Get, Some(provider), Some(id)),
    )
    .delete(
        |State(http): State<Arc<Http<A>>>,
         Extension(files): Extension<Arc<FilesService>>,
         Path((provider, id)): Path<(String, String)>,
         req: Request| {
            handle(
                http,
                files,
                req,
                ALIAS,
                Op::Delete,
                Some(provider),
                Some(id),
            )
        },
    )
}

fn content<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(files): Extension<Arc<FilesService>>,
              Path(id): Path<String>,
              req: Request| handle(http, files, req, route, Op::Content, None, Some(id)),
    )
}

fn content_alias<A: ApiAuthentication + 'static>() -> MethodRouter<Arc<Http<A>>> {
    get(
        |State(http): State<Arc<Http<A>>>,
         Extension(files): Extension<Arc<FilesService>>,
         Path((provider, id)): Path<(String, String)>,
         req: Request| {
            handle(
                http,
                files,
                req,
                ALIAS,
                Op::Content,
                Some(provider),
                Some(id),
            )
        },
    )
}

enum Answer {
    Json(Value),
    Bytes(futures_util::stream::BoxStream<'static, Result<bytes::Bytes, AppError>>),
}

async fn handle<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    files: Arc<FilesService>,
    req: Request,
    route: &'static str,
    op: Op,
    provider: Option<String>,
    id: Option<String>,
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
        let drain = Arc::clone(&http.edge.drain);
        let headers = parts.headers.clone();
        let query = parts.uri.query().map(str::to_owned);
        let finished = detached(&http.svc.tasks, async move {
            let result = run(op, &files, principal, &headers, body, provider, id, query).await;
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

#[allow(clippy::too_many_arguments)]
async fn run(
    op: Op,
    files: &FilesService,
    principal: Arc<Principal>,
    headers: &HeaderMap,
    body: Body,
    provider: Option<String>,
    id: Option<String>,
    query: Option<String>,
) -> Result<Answer, AppError> {
    let id = id.unwrap_or_default();
    match op {
        Op::Upload => {
            let stream: BodyStream = body
                .into_data_stream()
                .map(|chunk| chunk.map_err(|_| BodyError::Read))
                .boxed();
            let stored = files
                .upload(FileUpload {
                    principal,
                    headers,
                    body: stream,
                    provider: provider.as_deref(),
                    team_cap: None,
                })
                .await?;
            json(&stored)
        }
        Op::List => {
            let list = ListQuery::parse(query.as_deref())?;
            json(
                &files
                    .list(
                        &principal,
                        list.after.as_deref(),
                        list.limit,
                        list.purpose.as_deref(),
                    )
                    .await?,
            )
        }
        Op::Get => json(&files.get(&id, &principal).await?),
        Op::Delete => json(&files.delete(&id, &principal).await?),
        Op::Content => Ok(Answer::Bytes(files.content(&id, &principal).await?)),
    }
}

fn json<T: Serialize>(value: &T) -> Result<Answer, AppError> {
    serde_json::to_value(value)
        .map(Answer::Json)
        .map_err(|_| AppError::Internal("response encoding"))
}

fn render(answer: Answer) -> Response {
    match answer {
        Answer::Json(value) => json_response(StatusCode::OK, &value),
        Answer::Bytes(stream) => {
            let mut response = Response::new(Body::from_stream(
                stream.map(|chunk| chunk.map_err(io::Error::other)),
            ));
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            response
        }
    }
}

struct ListQuery {
    after: Option<String>,
    limit: u32,
    purpose: Option<String>,
}

impl ListQuery {
    fn parse(query: Option<&str>) -> Result<ListQuery, AppError> {
        let mut parsed = ListQuery {
            after: None,
            limit: DEFAULT_LIST_LIMIT,
            purpose: None,
        };
        let pairs = query
            .unwrap_or_default()
            .split('&')
            .filter(|pair| !pair.is_empty())
            .map(|pair| pair.split_once('=').unwrap_or((pair, "")));
        for (name, value) in pairs {
            match name {
                "after" => parsed.after = Some(value.to_owned()),
                "purpose" => parsed.purpose = Some(value.to_owned()),
                "limit" => {
                    parsed.limit = value.parse().map_err(|_| AppError::InvalidRequest {
                        reason: "limit must be a positive integer".to_owned(),
                    })?;
                }
                _ => {}
            }
        }
        Ok(parsed)
    }
}

//! The batch routes (design §8.18.3 D): `POST` and `GET /v1/batches`, `GET /v1/batches/{id}` and
//! `POST /v1/batches/{id}/cancel`, under the `/v1` and bare prefixes. The batch service is not
//! part of the pipeline services. The assembly attaches it to the router with [`attach`].

use std::sync::Arc;

use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{MethodRouter, get, post};
use axum::{Extension, Router};
use http::StatusCode;
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::jobs::batches::BatchesService;
use litellm_domain::ids::RequestId;
use litellm_protocol::batches;
use serde::Serialize;

use crate::error::ErrorProtocol;
use crate::inference::{Http, detached, fail, read_managed_body, traced};
use crate::ops::json_response;

const BARE: [&str; 2] = ["/v1/batches", "/batches"];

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
    BARE.into_iter().fold(Router::new(), |router, base| {
        router
            .route(base, collection::<A>(base))
            .route(&format!("{base}/{{id}}"), item::<A>(base))
            .route(&format!("{base}/{{id}}/cancel"), cancel::<A>(base))
    })
}

fn collection<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(service): Extension<Arc<BatchesService>>,
              req: Request| handle(http, service, req, route, Op::Create, None),
    )
    .get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(service): Extension<Arc<BatchesService>>,
              req: Request| handle(http, service, req, route, Op::List, None),
    )
}

fn item<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>,
              Extension(service): Extension<Arc<BatchesService>>,
              Path(id): Path<String>,
              req: Request| handle(http, service, req, route, Op::Get, Some(id)),
    )
}

fn cancel<A: ApiAuthentication + 'static>(route: &'static str) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(service): Extension<Arc<BatchesService>>,
              Path(id): Path<String>,
              req: Request| handle(http, service, req, route, Op::Cancel, Some(id)),
    )
}

async fn handle<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    service: Arc<BatchesService>,
    req: Request,
    route: &'static str,
    op: Op,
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
            let result = run(op, &service, &principal, request_id, raw, id, query).await;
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

async fn run(
    op: Op,
    service: &BatchesService,
    principal: &Principal,
    request_id: RequestId,
    body: Option<bytes::Bytes>,
    id: Option<String>,
    query: Option<String>,
) -> Result<serde_json::Value, AppError> {
    let id = id.unwrap_or_default();
    match op {
        Op::Create => {
            let request: batches::CreateRequest = serde_json::from_slice(&body.unwrap_or_default())
                .map_err(|_| AppError::InvalidRequest {
                    reason: "the request body is not a valid batch request".to_owned(),
                })?;
            json(&service.create(principal, request_id, request).await?)
        }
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

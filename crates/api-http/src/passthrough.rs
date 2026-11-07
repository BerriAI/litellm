//! The HTTP edge of the passthrough (design §8.18.9). A request whose path and method match a
//! registered endpoint is served by it before the router sees it, so that a registered path
//! inside a built-in wildcard prefix takes effect; every other request goes on to the router.
//! The service is attached to the router with [`attach`].

use std::io;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use axum::Extension;
use futures_util::StreamExt;
use http::{HeaderName, HeaderValue, StatusCode};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::passthrough::{
    Audience, Auth, Caller, Hit, PassthroughBody, PassthroughRequest, PassthroughResponse,
    PassthroughService,
};
use litellm_domain::ids::RequestId;
use litellm_domain::passthrough::route::HttpMethod;

use crate::error::{ErrorProtocol, ratelimit_headers};
use crate::inference::{Http, detached, fail, read_limited_body, traced};

const ROUTE_LABEL: &str = "passthrough";

/// Makes `service` serve the registered endpoints of `router`.
pub fn attach(router: Router, service: Arc<PassthroughService>) -> Router {
    router.layer(Extension(service))
}

fn headers_of(parts: &http::request::Parts) -> Vec<(String, String)> {
    parts
        .headers
        .iter()
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .collect()
}

fn render(response: PassthroughResponse, in_flight: crate::ops::InFlightGuard) -> Response {
    let Ok(status) = StatusCode::from_u16(response.status) else {
        return fail(
            &AppError::Internal("the upstream answered with an invalid status"),
            ErrorProtocol::OpenAi,
        );
    };
    let body = match response.body {
        PassthroughBody::Complete(bytes) => Body::from(bytes),
        PassthroughBody::Stream(stream) => Body::from_stream(stream.map(move |chunk| {
            let _held = &in_flight;
            chunk.map_err(io::Error::other)
        })),
    };
    let mut out = Response::new(body);
    *out.status_mut() = status;
    for (name, value) in &response.headers {
        if let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            out.headers_mut().append(name, value);
        }
    }
    if let Some(limits) = &response.ratelimit {
        out.headers_mut().extend(ratelimit_headers(limits));
    }
    out
}

pub(crate) async fn intercept<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(service) = req.extensions().get::<Arc<PassthroughService>>().cloned() else {
        return next.run(req).await;
    };
    let Ok(method) = req.method().as_str().parse::<HttpMethod>() else {
        return next.run(req).await;
    };
    let global = service
        .table()
        .lookup(method, req.uri().path(), Audience::Global);
    let open = match &global {
        Hit::Endpoint(target) => target.auth == Auth::None,
        Hit::Pass => false,
    };
    let may_need_caller = matches!(global, Hit::Endpoint(_))
        || service.table().org_candidate(method, req.uri().path());
    if !open && !may_need_caller {
        return next.run(req).await;
    }
    let (parts, body) = req.into_parts();
    let (principal, target) = if let (true, Hit::Endpoint(first)) = (open, global) {
        (None, first)
    } else {
        let principal = match http.authenticate(&parts, ROUTE_LABEL).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        match service
            .table()
            .lookup(method, parts.uri.path(), Audience::Org(principal.org))
        {
            Hit::Endpoint(target) => (Some(principal), target),
            Hit::Pass => return next.run(Request::from_parts(parts, body)).await,
        }
    };
    let principal = principal.filter(|_| target.auth == Auth::Required);
    traced(&http, &parts.headers, ROUTE_LABEL, |_| async {
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let context = match http.context(&parts, ROUTE_LABEL) {
            Ok(context) => context,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let raw = match read_limited_body(&http, &parts.headers, body, target.body_limit).await {
            Ok(raw) => raw,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let cancel = http.edge.shutdown.child_token();
        let client_gone = cancel.clone().drop_guard();
        let request = PassthroughRequest {
            method,
            path: parts.uri.path().to_owned(),
            query: parts.uri.query().map(str::to_owned),
            headers: headers_of(&parts),
            body: raw,
            request_id: RequestId::from_ulid(http.svc.ids.ulid()),
            cancel,
        };
        let drain = Arc::clone(&http.edge.drain);
        let finished = detached(&http.svc.tasks, async move {
            let caller = match &principal {
                Some(principal) => Caller::Keyed(principal),
                None => Caller::Anonymous(context.client_ip),
            };
            let result = service.call(caller, &target, request).await;
            drain.tally(result.as_ref().err());
            result
        })
        .await;
        drop(client_gone.disarm());
        match finished {
            Ok(Ok(response)) => render(response, in_flight),
            Ok(Err(error)) | Err(error) => fail(&error, ErrorProtocol::OpenAi),
        }
    })
    .await
}

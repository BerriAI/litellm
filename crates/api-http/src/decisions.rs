//! The decisions routes (design §8.23.3): `POST /v1/decisions` (the OpenAI Decisions form),
//! `/v1/systemone` (the SystemOne form) and `/v1/extraction`, each also under its bare path.
//! They are served as the OCR route is: the caller is authenticated before a byte of the body is
//! read, the body is read under the edge's limit, the application makes every image the body names
//! inline (or refuses the request) before the pipeline sees it, and the pipeline does the rest.
//! A client that sends a key authenticates all three; extraction is not left to administrators.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::request::Parts;
use axum::response::Response;
use axum::routing::{MethodRouter, post};
use axum::{Extension, Router};
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::decisions::{
    DecisionBodies, DecisionsEndpoint, DecisionsForm, ExtractionEndpoint, SystemOneEndpoint,
};

use crate::error::ErrorProtocol;
use crate::inference::{Entry, Http, fail, read_limited_body, traced};
use crate::media::{admit, run};

const PROTOCOL: ErrorProtocol = ErrorProtocol::OpenAi;

/// Makes the image inlining available to the routes of `router`.
pub fn attach(router: Router, bodies: Arc<DecisionBodies>) -> Router {
    router.layer(Extension(bodies))
}

#[derive(Clone, Copy)]
enum Kind {
    Decisions,
    SystemOne,
    Extraction,
}

pub(crate) fn routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    [
        ("/v1/decisions", Kind::Decisions),
        ("/decisions", Kind::Decisions),
        ("/v1/systemone", Kind::SystemOne),
        ("/systemone", Kind::SystemOne),
        ("/v1/extraction", Kind::Extraction),
        ("/extraction", Kind::Extraction),
    ]
    .into_iter()
    .fold(Router::new(), |router, (path, kind)| {
        router.route(path, route::<A>(path, kind))
    })
}

fn route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
    kind: Kind,
) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>,
              Extension(bodies): Extension<Arc<DecisionBodies>>,
              req: Request| serve(http, bodies, req, pattern, kind),
    )
}

async fn serve<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    bodies: Arc<DecisionBodies>,
    req: Request,
    pattern: &'static str,
    kind: Kind,
) -> Response {
    let (parts, body) = req.into_parts();
    traced(&http, &parts.headers, pattern, |entry| {
        handle(&http, bodies, entry, (pattern, kind), &parts, body)
    })
    .await
}

async fn handle<A: ApiAuthentication + 'static>(
    http: &Arc<Http<A>>,
    bodies: Arc<DecisionBodies>,
    entry: Arc<Entry>,
    (pattern, kind): (&'static str, Kind),
    parts: &Parts,
    body: Body,
) -> Response {
    let admitted = match admit(http, parts, pattern).await {
        Ok(admitted) => admitted,
        Err(error) => return fail(&error, PROTOCOL),
    };
    let raw = match read_limited_body(http, &parts.headers, body, http.edge.max_body_bytes).await {
        Ok(raw) => raw,
        Err(error) => return fail(&error, PROTOCOL),
    };
    let headers = entry.forwarded_headers(&parts.headers);
    let resolved = match kind {
        Kind::Decisions => {
            bodies
                .resolve_decisions(admitted.fetch_scope(), DecisionsForm::OpenAi, &raw)
                .await
        }
        Kind::SystemOne => {
            bodies
                .resolve_decisions(admitted.fetch_scope(), DecisionsForm::SystemOne, &raw)
                .await
        }
        Kind::Extraction => bodies.resolve_extraction(&headers, &raw),
    };
    let resolved = match resolved {
        Ok(resolved) => resolved,
        Err(error) => return fail(&error, PROTOCOL),
    };
    let (inbound, in_flight, client_gone) = admitted.into_inbound(&entry, parts, resolved);
    match kind {
        Kind::Decisions => {
            run::<DecisionsEndpoint, A>(http, inbound, None, in_flight, client_gone).await
        }
        Kind::SystemOne => {
            run::<SystemOneEndpoint, A>(http, inbound, None, in_flight, client_gone).await
        }
        Kind::Extraction => {
            run::<ExtractionEndpoint, A>(http, inbound, None, in_flight, client_gone).await
        }
    }
}

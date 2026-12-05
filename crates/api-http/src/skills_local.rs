//! Local skills over HTTP (design §8.23.4): `/v1/skills` served by the gateway when the request
//! selects `custom_llm_provider=litellm_proxy`, and the unauthenticated public discovery routes.
//!
//! The local routes are an interception layer in front of the router, like the passthrough: a
//! request without the selector, or naming another provider, goes on to the provider-placed
//! managed-resource routes untouched. The selector is read from the query string only: a
//! multipart field could not be read without consuming a body the managed route still needs.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Extension;
use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::middleware::Next;
use axum::response::Response;
use axum::routing::get;
use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use futures_util::stream;
use http::header::{CACHE_CONTROL, CONTENT_TYPE, RETRY_AFTER};
use http::{HeaderValue, StatusCode};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::skills::{
    BlobError, GateVerdict, SKILL_SEARCH_TOP_K_DEFAULT, SKILL_SEARCH_TOP_K_MAX, Skill, SkillEdge,
    SkillError, SkillUpload, SkillsGate,
};
use litellm_domain::ids::SkillId;
use litellm_domain::platform::limits::MAX_ZIP_BYTES;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::{Http, fail};
use crate::ops::json_response;
use crate::session::{form_pairs, only, retry_seconds};

const SELECTOR: &str = "custom_llm_provider";
const LOCAL_PROVIDER: &str = "litellm_proxy";
const PREFIXES: [&str; 3] = ["/openai/v1", "/v1", ""];
const ID_PREFIX: &str = "litellm_skill_";
const FIELD_MAX_BYTES: u64 = 64 * 1024;
const BODY_MARGIN: u64 = 1024 * 1024;
const PUBLIC_MAX_AGE: &str = "max-age=3600";
const WELL_KNOWN: &str = "/.well-known/skills";
/// The second public discovery path of the legacy gateway; it lists the same index.
const AGENT_SKILLS_INDEX: &str = "/.well-known/agent-skills/index.json";

/// Makes `edge` serve the local skill routes of `router`.
pub fn attach(router: Router, edge: Arc<dyn SkillEdge>) -> Router {
    router.layer(Extension(edge))
}

pub fn skill_id_text(id: SkillId) -> String {
    format!("{ID_PREFIX}{id}")
}

fn parse_skill_id(text: &str) -> Option<SkillId> {
    text.strip_prefix(ID_PREFIX)?.parse().ok()
}

enum Target {
    Collection,
    One(String),
    Archive(String),
    Visibility(String),
}

fn target_of(path: &str) -> Option<Target> {
    PREFIXES.iter().find_map(|prefix| {
        let rest = path.strip_prefix(prefix)?.strip_prefix("/skills")?;
        let parts: Vec<&str> = rest.split('/').skip(1).collect();
        match (rest.is_empty(), parts.as_slice()) {
            (true, _) => Some(Target::Collection),
            (false, [id]) if !id.is_empty() => Some(Target::One((*id).to_owned())),
            (false, [id, "archive"]) if !id.is_empty() => Some(Target::Archive((*id).to_owned())),
            (false, [id, "visibility"]) if !id.is_empty() => {
                Some(Target::Visibility((*id).to_owned()))
            }
            _ => None,
        }
    })
}

fn refusal(status: StatusCode, kind: &str, code: &str, message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": kind, "code": code}});
    private(json_response(status, &body))
}

fn private(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn not_found() -> Response {
    refusal(
        StatusCode::NOT_FOUND,
        "not_found_error",
        "not_found",
        "not found",
    )
}

fn bad_request(code: &str, message: &str) -> Response {
    refusal(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        code,
        message,
    )
}

fn skill_failure(error: &SkillError) -> Response {
    match error {
        SkillError::NotFound => not_found(),
        SkillError::Forbidden | SkillError::NoOwner => refusal(
            StatusCode::FORBIDDEN,
            "permission_error",
            "forbidden",
            "not permitted",
        ),
        SkillError::InvalidField => bad_request("invalid_field", &error.to_string()),
        SkillError::InvalidArchive(_) => bad_request("invalid_archive", &error.to_string()),
        SkillError::MissingContent => bad_request("missing_skill_content", &error.to_string()),
        SkillError::SearchNotConfigured => bad_request("search_not_configured", &error.to_string()),
        SkillError::TopKOutOfRange => bad_request("invalid_top_k", &error.to_string()),
        SkillError::TooLarge => refusal(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "skill_too_large",
            "the archive is larger than allowed",
        ),
        SkillError::OrgFull => refusal(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "skill_limit_reached",
            "the organization holds the most skills it may",
        ),
        SkillError::Duplicate => refusal(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "skill_name_taken",
            "a skill with this name already exists",
        ),
        SkillError::Budget(failure) => {
            fail(&AppError::Admission(failure.clone()), ErrorProtocol::OpenAi)
        }
        SkillError::SearchUnavailable | SkillError::Unavailable => refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "skills_unavailable",
            "skills are unavailable",
        ),
    }
}

fn skill_json(skill: &Skill, score: Option<f32>) -> Value {
    let mut item = json!({
        "id": skill_id_text(skill.id),
        "type": "skill",
        "name": skill.name,
        "display_title": skill.display_title,
        "description": skill.description,
        "instructions": skill.instructions,
        "visibility": if skill.public { "public" } else { "private" },
        "created_at": skill.created_at.to_string(),
        "archive": skill.archive.as_ref().map(|a| json!({"size": a.size, "sha256": a.sha256})),
    });
    if let (Some(score), Some(map)) = (score, item.as_object_mut()) {
        map.insert("search_score".to_owned(), json!(score));
    }
    item
}

struct Upload {
    name: Option<String>,
    display_title: Option<String>,
    description: Option<String>,
    instructions: Option<String>,
    file: Option<Bytes>,
}

enum UploadFailure {
    Malformed,
    TooLarge,
}

fn multipart_failure(error: &multer::Error) -> UploadFailure {
    match error {
        multer::Error::StreamSizeExceeded { .. } | multer::Error::FieldSizeExceeded { .. } => {
            UploadFailure::TooLarge
        }
        _ => UploadFailure::Malformed,
    }
}

async fn read_upload(parts: &http::request::Parts, body: Body) -> Result<Upload, UploadFailure> {
    let content_type = parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .ok_or(UploadFailure::Malformed)?;
    let boundary = multer::parse_boundary(content_type).map_err(|_| UploadFailure::Malformed)?;
    let limits = multer::SizeLimit::new()
        .whole_stream(MAX_ZIP_BYTES + BODY_MARGIN)
        .per_field(FIELD_MAX_BYTES)
        .for_field("file", MAX_ZIP_BYTES);
    let mut multipart = multer::Multipart::with_constraints(
        body.into_data_stream(),
        boundary,
        multer::Constraints::new().size_limit(limits),
    );
    let mut upload = Upload {
        name: None,
        display_title: None,
        description: None,
        instructions: None,
        file: None,
    };
    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|error| multipart_failure(&error))?
    {
        let Some(name) = field.name().map(str::to_owned) else {
            continue;
        };
        if name == "file" {
            let mut buf = BytesMut::new();
            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|error| multipart_failure(&error))?
            {
                buf.extend_from_slice(&chunk);
            }
            upload.file = Some(buf.freeze());
            continue;
        }
        let text = field
            .text()
            .await
            .map_err(|error| multipart_failure(&error))?;
        match name.as_str() {
            "name" => upload.name = Some(text),
            "display_title" => upload.display_title = Some(text),
            "description" => upload.description = Some(text),
            "instructions" => upload.instructions = Some(text),
            _ => {}
        }
    }
    Ok(upload)
}

fn parse_top_k(pairs: &[(String, String)]) -> Result<usize, Box<Response>> {
    match only(pairs, "top_k") {
        None => Ok(SKILL_SEARCH_TOP_K_DEFAULT),
        Some(text) => match text.parse::<usize>() {
            Ok(k) if (1..=SKILL_SEARCH_TOP_K_MAX).contains(&k) => Ok(k),
            _ => Err(Box::new(bad_request(
                "invalid_top_k",
                "`top_k` must be a number from 1 to 100",
            ))),
        },
    }
}

async fn serve_local<A: ApiAuthentication + 'static>(
    http: &Http<A>,
    edge: Arc<dyn SkillEdge>,
    parts: http::request::Parts,
    body: Body,
    target: Target,
    pairs: Vec<(String, String)>,
) -> Response {
    let principal = match http.authenticate(&parts, "/v1/skills").await {
        Ok(principal) => principal,
        Err(error) => return fail(&error, ErrorProtocol::OpenAi),
    };
    let method = parts.method.clone();
    match (target, method.as_str()) {
        (Target::Collection, "POST") => create(edge.as_ref(), &principal, &parts, body).await,
        (Target::Collection, "GET") => match only(&pairs, "query") {
            None => match edge.list(&principal).await {
                Ok(skills) => list_reply(&skills),
                Err(error) => skill_failure(&error),
            },
            Some("") => bad_request("invalid_query", "`query` must not be empty"),
            Some(query) => {
                let top = match parse_top_k(&pairs) {
                    Ok(top) => top,
                    Err(response) => return *response,
                };
                match edge.search(&principal, query, top).await {
                    Ok(hits) => {
                        let data: Vec<Value> = hits
                            .iter()
                            .map(|hit| skill_json(&hit.skill, hit.score))
                            .collect();
                        private(json_response(StatusCode::OK, &json!({"data": data})))
                    }
                    Err(error) => skill_failure(&error),
                }
            }
        },
        (Target::One(id), "GET") => {
            with_id(&id, |id| async move {
                match edge.get(&principal, id).await {
                    Ok(skill) => private(json_response(StatusCode::OK, &skill_json(&skill, None))),
                    Err(error) => skill_failure(&error),
                }
            })
            .await
        }
        (Target::One(id), "DELETE") => {
            with_id(&id, |id| async move {
                match edge.delete(&principal, id).await {
                    Ok(()) => private(json_response(
                        StatusCode::OK,
                        &json!({"id": skill_id_text(id), "type": "skill_deleted"}),
                    )),
                    Err(error) => skill_failure(&error),
                }
            })
            .await
        }
        (Target::Archive(id), "GET") => {
            with_id(&id, |id| {
                stream_archive(
                    Arc::clone(&edge),
                    Some(Arc::clone(&principal)),
                    id,
                    "no-store",
                )
            })
            .await
        }
        (Target::Visibility(id), "POST") => {
            visibility(edge.as_ref(), &principal, &id, &parts, body).await
        }
        _ => refusal(
            StatusCode::METHOD_NOT_ALLOWED,
            "invalid_request_error",
            "method_not_allowed",
            "the method is not allowed",
        ),
    }
}

async fn with_id<F, Fut>(raw: &str, work: F) -> Response
where
    F: FnOnce(SkillId) -> Fut,
    Fut: std::future::Future<Output = Response>,
{
    match parse_skill_id(raw) {
        Some(id) => work(id).await,
        None => not_found(),
    }
}

fn list_reply(skills: &[Skill]) -> Response {
    let data: Vec<Value> = skills.iter().map(|skill| skill_json(skill, None)).collect();
    private(json_response(StatusCode::OK, &json!({"data": data})))
}

async fn create(
    edge: &dyn SkillEdge,
    principal: &Principal,
    parts: &http::request::Parts,
    body: Body,
) -> Response {
    let upload = match read_upload(parts, body).await {
        Ok(upload) => upload,
        Err(UploadFailure::TooLarge) => return skill_failure(&SkillError::TooLarge),
        Err(UploadFailure::Malformed) => {
            return bad_request(
                "invalid_multipart",
                "the body is not a well-formed multipart/form-data upload",
            );
        }
    };
    let (Some(name), Some(file)) = (upload.name, upload.file) else {
        return bad_request(
            "missing_field",
            "`name` and `file` are required multipart fields",
        );
    };
    let request = SkillUpload {
        name,
        display_title: upload.display_title,
        description: upload.description,
        instructions: upload.instructions,
        body: stream::once(std::future::ready(Ok::<Bytes, BlobError>(file))).boxed(),
    };
    match edge.create(principal, request).await {
        Ok(skill) => private(json_response(StatusCode::OK, &skill_json(&skill, None))),
        Err(error) => skill_failure(&error),
    }
}

async fn visibility(
    edge: &dyn SkillEdge,
    principal: &Principal,
    raw: &str,
    parts: &http::request::Parts,
    body: Body,
) -> Response {
    let Some(id) = parse_skill_id(raw) else {
        return not_found();
    };
    let is_json = parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("application/json"));
    if !is_json {
        return bad_request("invalid_body", "the body must be application/json");
    }
    let Ok(bytes) = axum::body::to_bytes(body, 4096).await else {
        return bad_request("invalid_body", "the body is too large");
    };
    let public = match serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|value| {
            value
                .get("visibility")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .as_deref()
    {
        Some("public") => true,
        Some("private") => false,
        _ => {
            return bad_request(
                "invalid_visibility",
                "`visibility` must be `public` or `private`",
            );
        }
    };
    match edge.set_visibility(principal, id, public).await {
        Ok(()) => private(json_response(
            StatusCode::OK,
            &json!({"id": skill_id_text(id), "visibility": if public { "public" } else { "private" }}),
        )),
        Err(error) => skill_failure(&error),
    }
}

/// Opens an archive (a caller's own, or a listed public one) and streams it. The stream borrows
/// the service, so a task that owns the service pumps the chunks into a channel the body reads.
async fn stream_archive(
    edge: Arc<dyn SkillEdge>,
    caller: Option<Arc<Principal>>,
    id: SkillId,
    cache: &'static str,
) -> Response {
    let (ready, opened) = oneshot::channel();
    tokio::spawn(async move {
        let archive = match &caller {
            Some(principal) => edge.archive(principal, id).await,
            None => edge.public_archive(id).await,
        };
        match archive {
            Err(error) => {
                if ready.send(Err(error)).is_err() {
                    tracing::debug!(event = "skill_archive_request_dropped");
                }
            }
            Ok(mut chunks) => {
                let (sender, receiver) = mpsc::channel(4);
                if ready.send(Ok(receiver)).is_err() {
                    return;
                }
                while let Some(item) = chunks.next().await {
                    if sender.send(item).await.is_err() {
                        break;
                    }
                }
            }
        }
    });
    let receiver = match opened.await {
        Ok(Ok(receiver)) => receiver,
        Ok(Err(error)) => return skill_failure(&error),
        Err(_) => return skill_failure(&SkillError::Unavailable),
    };
    let chunks = stream::unfold(receiver, |mut receiver| async move {
        receiver.recv().await.map(|item| (item, receiver))
    });
    let body = Body::from_stream(chunks.map(|chunk| chunk.map_err(std::io::Error::other)));
    let mut response = Response::new(body);
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/zip"));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static(cache));
    response
}

/// The interception layer: serves a request that selects the local provider, passes every other
/// request on. `http` carries the authentication of the inference routes.
pub(crate) async fn intercept<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(edge) = req.extensions().get::<Arc<dyn SkillEdge>>().cloned() else {
        return next.run(req).await;
    };
    let Some(target) = target_of(req.uri().path()) else {
        return next.run(req).await;
    };
    let pairs = form_pairs(req.uri().query().unwrap_or("").as_bytes());
    if only(&pairs, SELECTOR) != Some(LOCAL_PROVIDER) {
        return next.run(req).await;
    }
    let Some(_in_flight) = http.edge.drain.enter() else {
        return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
    };
    let (parts, body) = req.into_parts();
    serve_local(&http, edge, parts, body, target, pairs).await
}

/// What the public discovery routes need.
pub struct PublicSkillsApi {
    pub edge: Arc<dyn SkillEdge>,
    pub gate: Arc<dyn SkillsGate>,
    pub trusted_proxies: TrustedProxies,
}

/// The unauthenticated `/.well-known/skills` routes: the index and the archives it lists, each
/// answer cacheable for an hour and every request counted per source IP.
pub fn public_router(api: PublicSkillsApi) -> Router {
    Router::new()
        .route(&format!("{WELL_KNOWN}/index.json"), get(public_index))
        .route(AGENT_SKILLS_INDEX, get(public_index))
        .route(&format!("{WELL_KNOWN}/{{file}}"), get(public_archive))
        .with_state(Arc::new(api))
}

fn public(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static(PUBLIC_MAX_AGE));
    response
}

async fn admitted(
    api: &PublicSkillsApi,
    parts: &http::request::Parts,
) -> Result<(), Box<Response>> {
    let Some(peer) = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
    else {
        return Err(Box::new(refusal(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "internal_error",
            "internal error",
        )));
    };
    let ctx = request_context(parts, peer, &api.trusted_proxies, WELL_KNOWN, &[], &[]);
    match api.gate.check(ctx.client_ip).await {
        GateVerdict::Admit => Ok(()),
        GateVerdict::Limited { retry_after } => {
            let mut response = refusal(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "rate_limited",
                "too many requests",
            );
            let wait = retry_after.map_or(60, retry_seconds);
            if let Ok(value) = HeaderValue::from_str(&wait.to_string()) {
                response.headers_mut().insert(RETRY_AFTER, value);
            }
            Err(Box::new(response))
        }
        GateVerdict::Unavailable => Err(Box::new(refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "skills_unavailable",
            "skills are unavailable",
        ))),
    }
}

async fn public_index(State(api): State<Arc<PublicSkillsApi>>, req: Request) -> Response {
    let (parts, _) = req.into_parts();
    if let Err(response) = admitted(&api, &parts).await {
        return *response;
    }
    let pairs = form_pairs(parts.uri.query().unwrap_or("").as_bytes());
    let org = only(&pairs, "org");
    match api.edge.public_index(org).await {
        Ok(skills) => {
            let items: Vec<Value> = skills
                .iter()
                .map(|skill| {
                    let id = skill_id_text(skill.id);
                    json!({
                        "id": id,
                        "name": skill.name,
                        "display_title": skill.display_title,
                        "description": skill.description,
                        "archive": format!("{WELL_KNOWN}/{id}.zip"),
                        "size": skill.archive.as_ref().map(|a| a.size),
                        "sha256": skill.archive.as_ref().map(|a| a.sha256.clone()),
                    })
                })
                .collect();
            public(json_response(StatusCode::OK, &json!({"skills": items})))
        }
        Err(error) => skill_failure(&error),
    }
}

async fn public_archive(
    State(api): State<Arc<PublicSkillsApi>>,
    Path(file): Path<String>,
    req: Request,
) -> Response {
    let (parts, _) = req.into_parts();
    if let Err(response) = admitted(&api, &parts).await {
        return *response;
    }
    let Some(id) = file.strip_suffix(".zip").and_then(parse_skill_id) else {
        return not_found();
    };
    stream_archive(Arc::clone(&api.edge), None, id, PUBLIC_MAX_AGE).await
}

//! The OpenAPI 3.1 document of the data plane (plan P10 Task 7; design §8.11): the routes clients
//! call with a gateway key. The routers build many of these paths from prefix lists and loops, so
//! the document is a table of families (`prefix` x `operation`) kept equal to the routers by the
//! route-coverage test; the helper below also documents the admin routes that carry no
//! `#[utoipa::path]` of their own.

use utoipa::openapi::header::Header;
use utoipa::openapi::path::{HttpMethod, OperationBuilder, ParameterBuilder, ParameterIn};
use utoipa::openapi::request_body::RequestBodyBuilder;
use utoipa::openapi::response::ResponseBuilder;
use utoipa::openapi::schema::{KnownFormat, ObjectBuilder, SchemaFormat, Type};
use utoipa::openapi::security::{Http, HttpAuthScheme, SecurityRequirement, SecurityScheme};
use utoipa::openapi::{
    Content, InfoBuilder, OpenApi, OpenApiBuilder, Ref, Required, tag::TagBuilder,
};

/// How the request body of a route is documented.
pub(crate) enum Body<'a> {
    /// A JSON object without further description: the route's body is not typed.
    Generic,
    /// The route takes no body.
    Absent,
    /// A JSON body of the component schema of this name.
    Schema(&'a str),
}

/// How the success reply of a route is documented.
pub(crate) enum Success<'a> {
    /// `200` without a described body: the route's reply is not typed.
    Generic,
    /// `204`.
    NoContent,
    /// `202` without a body.
    Accepted,
    /// `200` with a file of this media type.
    Raw { content_type: &'static str },
    /// A JSON reply of the component schema of this name, with this status.
    Json {
        status: &'static str,
        schema: &'a str,
    },
}

/// Whether a request header is needed by a route.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Need {
    No,
    Optional,
    Required,
}

/// The headers a route reads and writes: `Idempotency-Key` and `If-Match` of the request, `ETag`
/// of the reply.
#[derive(Clone, Copy)]
pub(crate) struct Headers {
    pub idempotency: Need,
    pub if_match: Need,
    pub etag: bool,
}

impl Headers {
    pub(crate) const NONE: Headers = Headers {
        idempotency: Need::No,
        if_match: Need::No,
        etag: false,
    };
}

/// One route of a document that is built from a table: `method` is `GET`, `POST`, `PUT`, `PATCH`
/// or `DELETE`; `path` uses the router's own `{name}` / `{*name}` segments.
pub(crate) struct RouteDoc<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub tag: &'a str,
    pub summary: &'a str,
    pub body: Body<'a>,
    pub success: Success<'a>,
    pub headers: Headers,
}

/// Prefixes that carry the same operations (`/v1/x`, `/x`, `/openai/v1/x`).
struct Family {
    tag: &'static str,
    prefixes: &'static [&'static str],
    /// `(method, path after the prefix)`.
    operations: &'static [(&'static str, &'static str)],
}

const OPENAI_PREFIXES: &[&str] = &["/v1", "", "/openai/v1"];

const FAMILIES: &[Family] = &[
    Family {
        tag: "inference",
        prefixes: &[""],
        operations: &[
            ("POST", "/v1/chat/completions"),
            ("POST", "/v1/completions"),
            ("POST", "/v1/messages"),
            ("POST", "/v1/messages/count_tokens"),
            ("POST", "/v1/embeddings"),
            ("POST", "/embeddings"),
            ("GET", "/v1/models"),
            ("GET", "/v1/models/{*id}"),
            ("POST", "/openai/deployments/{model}/chat/completions"),
            ("POST", "/openai/deployments/{model}/completions"),
            ("POST", "/openai/deployments/{model}/embeddings"),
            ("POST", "/engines/{model}/chat/completions"),
            ("POST", "/engines/{model}/completions"),
            ("POST", "/engines/{model}/embeddings"),
            ("POST", "/v1beta/models/{*spec}"),
            ("GET", "/utils/model_info"),
            ("GET", "/utils/supported_openai_params"),
            ("POST", "/utils/token_counter"),
            ("POST", "/utils/transform_request"),
            ("POST", "/api/event_logging/batch"),
            ("POST", "/harness/v1/chat/completions"),
            ("POST", "/harness/v1/completions"),
            ("POST", "/harness/v1/messages"),
            ("POST", "/harness/v1/messages/count_tokens"),
            ("POST", "/harness/v1/responses"),
            ("POST", "/harness/v1/embeddings"),
            ("GET", "/harness/v1/models"),
            ("GET", "/harness/v1/models/{*id}"),
        ],
    },
    Family {
        tag: "responses",
        prefixes: OPENAI_PREFIXES,
        operations: &[
            ("POST", "/responses"),
            ("POST", "/responses/compact"),
            ("POST", "/responses/input_tokens"),
            ("GET", "/responses/{id}"),
            ("DELETE", "/responses/{id}"),
            ("GET", "/responses/{id}/input_items"),
            ("POST", "/responses/{id}/cancel"),
        ],
    },
    Family {
        tag: "files",
        prefixes: &["/v1/files", "/files", "/{provider}/v1/files"],
        operations: &[
            ("POST", ""),
            ("GET", ""),
            ("GET", "/{id}"),
            ("DELETE", "/{id}"),
            ("GET", "/{id}/content"),
        ],
    },
    Family {
        tag: "batches",
        prefixes: &["/v1/batches", "/batches"],
        operations: &[
            ("POST", ""),
            ("GET", ""),
            ("GET", "/{id}"),
            ("POST", "/{id}/cancel"),
        ],
    },
    Family {
        tag: "fine_tuning",
        prefixes: &["/v1/fine_tuning/jobs", "/fine_tuning/jobs"],
        operations: &[
            ("POST", ""),
            ("GET", ""),
            ("GET", "/{id}"),
            ("POST", "/{id}/cancel"),
        ],
    },
    Family {
        tag: "videos",
        prefixes: &["/v1/videos", "/videos"],
        operations: &[
            ("POST", ""),
            ("GET", ""),
            ("POST", "/edits"),
            ("POST", "/extensions"),
            ("GET", "/{id}"),
            ("DELETE", "/{id}"),
            ("GET", "/{id}/content"),
            ("POST", "/{id}/remix"),
        ],
    },
    Family {
        tag: "interactions",
        prefixes: &["/v1beta/interactions"],
        operations: &[
            ("POST", ""),
            ("GET", "/{id}"),
            ("DELETE", "/{id}"),
            ("POST", "/{id}/cancel"),
        ],
    },
    Family {
        tag: "media",
        prefixes: &[""],
        operations: &[
            ("POST", "/v1/images/generations"),
            ("POST", "/images/generations"),
            ("POST", "/v1/images/edits"),
            ("POST", "/images/edits"),
            ("POST", "/v1/images/variations"),
            ("POST", "/images/variations"),
            ("POST", "/v1/audio/speech"),
            ("POST", "/audio/speech"),
            ("POST", "/v1/audio/transcriptions"),
            ("POST", "/audio/transcriptions"),
            ("POST", "/v1/audio/translations"),
            ("POST", "/audio/translations"),
            ("POST", "/v1/moderations"),
            ("POST", "/moderations"),
            ("POST", "/v1/rerank"),
            ("POST", "/v2/rerank"),
            ("POST", "/rerank"),
            ("POST", "/v1/ocr"),
            ("POST", "/openai/deployments/{model}/images/generations"),
            ("POST", "/openai/deployments/{model}/images/edits"),
            ("POST", "/openai/deployments/{model}/images/variations"),
            ("POST", "/openai/deployments/{model}/audio/speech"),
            ("POST", "/openai/deployments/{model}/audio/transcriptions"),
            ("POST", "/openai/deployments/{model}/audio/translations"),
        ],
    },
    Family {
        tag: "assistants",
        prefixes: OPENAI_PREFIXES,
        operations: &[
            ("POST", "/assistants"),
            ("GET", "/assistants"),
            ("GET", "/assistants/{id}"),
            ("POST", "/assistants/{id}"),
            ("DELETE", "/assistants/{id}"),
            ("POST", "/threads"),
            ("GET", "/threads/{id}"),
            ("POST", "/threads/{id}"),
            ("DELETE", "/threads/{id}"),
            ("POST", "/threads/{id}/messages"),
            ("GET", "/threads/{id}/messages"),
            ("GET", "/threads/{id}/messages/{message}"),
            ("POST", "/threads/{id}/messages/{message}"),
            ("DELETE", "/threads/{id}/messages/{message}"),
            ("POST", "/threads/{id}/runs"),
            ("GET", "/threads/{id}/runs/{run}"),
            ("POST", "/threads/{id}/runs/{run}/cancel"),
            ("POST", "/threads/{id}/runs/{run}/submit_tool_outputs"),
        ],
    },
    Family {
        tag: "containers",
        prefixes: OPENAI_PREFIXES,
        operations: &[
            ("POST", "/containers"),
            ("GET", "/containers"),
            ("GET", "/containers/{id}"),
            ("DELETE", "/containers/{id}"),
            ("POST", "/containers/{id}/files"),
            ("GET", "/containers/{id}/files"),
            ("GET", "/containers/{id}/files/{file}"),
            ("DELETE", "/containers/{id}/files/{file}"),
        ],
    },
    Family {
        tag: "evals",
        prefixes: OPENAI_PREFIXES,
        operations: &[
            ("POST", "/evals"),
            ("GET", "/evals"),
            ("GET", "/evals/{id}"),
            ("POST", "/evals/{id}"),
            ("DELETE", "/evals/{id}"),
            ("POST", "/evals/{id}/runs"),
            ("GET", "/evals/{id}/runs"),
            ("GET", "/evals/{id}/runs/{run}"),
            ("POST", "/evals/{id}/runs/{run}"),
            ("DELETE", "/evals/{id}/runs/{run}"),
        ],
    },
    Family {
        tag: "skills",
        prefixes: OPENAI_PREFIXES,
        operations: &[
            ("POST", "/skills"),
            ("GET", "/skills"),
            ("GET", "/skills/{id}"),
            ("DELETE", "/skills/{id}"),
            ("POST", "/skills/{id}/archive"),
            ("POST", "/skills/{id}/visibility"),
        ],
    },
    Family {
        tag: "skills",
        prefixes: &["/.well-known/skills"],
        operations: &[("GET", "/index.json"), ("GET", "/{file}")],
    },
    Family {
        tag: "vector_stores",
        prefixes: &[
            "/v1/vector_stores",
            "/vector_stores",
            "/openai/v1/vector_stores",
            "/v1/indexes",
            "/indexes",
            "/openai/v1/indexes",
        ],
        operations: &[
            ("POST", ""),
            ("GET", ""),
            ("GET", "/{id}"),
            ("POST", "/{id}"),
            ("DELETE", "/{id}"),
            ("POST", "/{id}/search"),
            ("POST", "/{id}/files"),
            ("GET", "/{id}/files"),
            ("GET", "/{id}/files/{file_id}"),
            ("DELETE", "/{id}/files/{file_id}"),
        ],
    },
    Family {
        tag: "search",
        prefixes: &["/v1", ""],
        operations: &[
            ("POST", "/search"),
            ("POST", "/search/{name}"),
            ("GET", "/search/tools"),
        ],
    },
    Family {
        tag: "decisions",
        prefixes: &["/v1", ""],
        operations: &[
            ("POST", "/decisions"),
            ("POST", "/systemone"),
            ("POST", "/extraction"),
        ],
    },
    Family {
        tag: "realtime",
        prefixes: &[""],
        operations: &[
            ("GET", "/v1/realtime"),
            ("GET", "/openai/v1/realtime"),
            ("GET", "/v1/live/sessions"),
            ("GET", "/openai/v1/live/sessions"),
            ("GET", "/vertex_ai/live"),
            ("GET", "/v1/responses"),
            ("POST", "/v1/realtime/client_secrets"),
            ("POST", "/openai/v1/realtime/client_secrets"),
            ("POST", "/v1/realtime/transcription_sessions"),
            ("POST", "/openai/v1/realtime/transcription_sessions"),
            ("POST", "/v1/realtime/calls"),
            ("POST", "/openai/v1/realtime/calls"),
        ],
    },
    Family {
        tag: "agents",
        prefixes: &[""],
        operations: &[
            ("GET", "/v1/agents"),
            ("GET", "/a2a/{agent}/.well-known/agent-card.json"),
            ("GET", "/a2a/{agent}/.well-known/agent.json"),
            ("POST", "/a2a/{agent}"),
            ("POST", "/a2a/{agent}/message/send"),
            ("POST", "/v1/a2a/{agent}/message/send"),
        ],
    },
    Family {
        tag: "memory",
        prefixes: &["/v1/memory"],
        operations: &[
            ("POST", ""),
            ("GET", ""),
            ("GET", "/{*key}"),
            ("PUT", "/{*key}"),
            ("DELETE", "/{*key}"),
        ],
    },
    Family {
        tag: "workflows",
        prefixes: &["/v1/workflows/runs"],
        operations: &[
            ("GET", ""),
            ("POST", ""),
            ("GET", "/{id}"),
            ("PATCH", "/{id}"),
            ("GET", "/{id}/events"),
            ("POST", "/{id}/events"),
            ("GET", "/{id}/messages"),
            ("POST", "/{id}/messages"),
        ],
    },
    Family {
        tag: "harness",
        prefixes: &["/v1/harness"],
        operations: &[
            ("POST", "/sessions"),
            ("GET", "/sessions/{id}"),
            ("DELETE", "/sessions/{id}"),
            ("POST", "/sessions/{id}/turns"),
            ("POST", "/sessions/{id}/approvals/{approval_id}"),
            ("POST", "/sessions/{id}/interrupt"),
            ("GET", "/sessions/{id}/files/{*path}"),
            ("GET", "/capabilities"),
        ],
    },
    Family {
        tag: "guardrails",
        prefixes: &[""],
        operations: &[("POST", "/v1/guardrails/{name}/apply")],
    },
    Family {
        tag: "sessions",
        prefixes: &[""],
        operations: &[("GET", "/v1/sessions/{session_id}/summary")],
    },
    Family {
        tag: "auth",
        prefixes: &["/auth/v1"],
        operations: &[
            ("GET", "/providers"),
            ("GET", "/oidc/callback"),
            ("GET", "/oidc/{provider_id}/login"),
            ("GET", "/oidc/debug/callback"),
            ("GET", "/saml/{provider_id}/login"),
            ("POST", "/saml/{provider_id}/acs"),
            ("GET", "/saml/{provider_id}/metadata"),
            ("POST", "/local/login"),
            ("POST", "/local/exchange"),
            ("POST", "/logout"),
        ],
    },
    Family {
        tag: "onboarding",
        prefixes: &["/onboarding"],
        operations: &[("GET", "/get_token"), ("POST", "/claim_token")],
    },
    Family {
        tag: "operations",
        prefixes: &[""],
        operations: &[
            ("GET", "/health/live"),
            ("GET", "/health/ready"),
            ("GET", "/health/backlog"),
            ("GET", "/health/drain"),
            ("GET", "/health/shared-status"),
            ("GET", "/metrics"),
        ],
    },
];

/// Every operation of the data plane, one `RouteDoc` per `(method, path)`.
fn data_plane_routes() -> Vec<(String, String, &'static str, String)> {
    let mut routes = Vec::new();
    for family in FAMILIES {
        for prefix in family.prefixes {
            for (method, suffix) in family.operations {
                let path = format!("{prefix}{suffix}");
                let summary = format!("{method} {path}");
                routes.push(((*method).to_owned(), path, family.tag, summary));
            }
        }
    }
    routes
}

fn http_method(name: &str) -> Option<HttpMethod> {
    match name {
        "GET" => Some(HttpMethod::Get),
        "POST" => Some(HttpMethod::Post),
        "PUT" => Some(HttpMethod::Put),
        "PATCH" => Some(HttpMethod::Patch),
        "DELETE" => Some(HttpMethod::Delete),
        _ => None,
    }
}

/// The document's spelling of a router path: `{*rest}` is a plain `{rest}` in OpenAPI.
pub fn document_path(path: &str) -> String {
    path.replace("{*", "{")
}

fn path_parameters(path: &str) -> Vec<String> {
    path.split('{')
        .skip(1)
        .filter_map(|rest| rest.split_once('}').map(|(name, _)| name.to_owned()))
        .collect()
}

fn operation_id(method: &str, path: &str) -> String {
    let slug: String = path
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let slug = slug
        .split('_')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>();
    format!("{}_{}", method.to_ascii_lowercase(), slug.join("_"))
}

/// Adds every route of `routes` that `api` does not document yet. A write method gets a JSON body
/// and every operation a default error reply: `error_schema` is the component the admin API's
/// errors are described by, and `None` leaves the error body to the route's own protocol.
pub(crate) fn document_routes<'a>(
    api: &mut OpenApi,
    routes: impl IntoIterator<Item = RouteDoc<'a>>,
    error_schema: Option<&str>,
) {
    for route in routes {
        let Some(method) = http_method(route.method) else {
            continue;
        };
        let path = document_path(route.path);
        if api
            .paths
            .get_path_operation(&path, method.clone())
            .is_some()
        {
            continue;
        }
        let (status, success) = success_reply(&route.success, route.headers.etag);
        let mut operation = OperationBuilder::new()
            .tag(route.tag)
            .summary(Some(route.summary))
            .operation_id(Some(operation_id(route.method, &path)))
            .response(status, success)
            .response("default", error_reply(error_schema));
        for name in path_parameters(&path) {
            operation = operation.parameter(
                ParameterBuilder::new()
                    .name(name)
                    .parameter_in(ParameterIn::Path)
                    .required(Required::True)
                    .schema(Some(ObjectBuilder::new().schema_type(Type::String))),
            );
        }
        for (name, need, description) in [
            (
                "Idempotency-Key",
                route.headers.idempotency,
                "1 to 255 visible ASCII bytes; a retry with the same key and body replays the first answer",
            ),
            (
                "If-Match",
                route.headers.if_match,
                "the version last read, as the number or quoted",
            ),
        ] {
            if need != Need::No {
                operation = operation.parameter(
                    ParameterBuilder::new()
                        .name(name)
                        .parameter_in(ParameterIn::Header)
                        .required(if need == Need::Required {
                            Required::True
                        } else {
                            Required::False
                        })
                        .description(Some(description))
                        .schema(Some(ObjectBuilder::new().schema_type(Type::String))),
                );
            }
        }
        let writes = matches!(
            method,
            HttpMethod::Post | HttpMethod::Put | HttpMethod::Patch
        );
        match route.body {
            Body::Generic if writes => {
                operation = operation.request_body(Some(
                    RequestBodyBuilder::new()
                        .content("application/json", Content::new(Some(ObjectBuilder::new())))
                        .build(),
                ));
            }
            Body::Schema(name) => {
                operation = operation.request_body(Some(
                    RequestBodyBuilder::new()
                        .required(Some(Required::True))
                        .content(
                            "application/json",
                            Content::new(Some(Ref::from_schema_name(name))),
                        )
                        .build(),
                ));
            }
            Body::Generic | Body::Absent => {}
        }
        api.paths
            .add_path_operation(&path, vec![method], operation.build());
    }
}

/// The status and description of a route's success reply.
fn success_reply(
    success: &Success<'_>,
    etag: bool,
) -> (&'static str, utoipa::openapi::response::Response) {
    let (status, mut response) = success_status(success);
    if etag {
        response.headers.insert(
            "ETag".to_owned(),
            Header::new(ObjectBuilder::new().schema_type(Type::String)).into(),
        );
    }
    (status, response)
}

fn success_status(success: &Success<'_>) -> (&'static str, utoipa::openapi::response::Response) {
    match success {
        Success::Generic => ("200", ResponseBuilder::new().description("Success").build()),
        Success::NoContent => (
            "204",
            ResponseBuilder::new().description("No Content").build(),
        ),
        Success::Accepted => (
            "202",
            ResponseBuilder::new().description("Accepted").build(),
        ),
        Success::Raw { content_type } => (
            "200",
            ResponseBuilder::new()
                .description("Success")
                .content(
                    *content_type,
                    Content::new(Some(
                        ObjectBuilder::new()
                            .schema_type(Type::String)
                            .format(Some(SchemaFormat::KnownFormat(KnownFormat::Binary))),
                    )),
                )
                .build(),
        ),
        Success::Json { status, schema } => {
            let description = if *status == "201" {
                "Created"
            } else {
                "Success"
            };
            (
                *status,
                ResponseBuilder::new()
                    .description(description)
                    .content(
                        "application/json",
                        Content::new(Some(Ref::from_schema_name(*schema))),
                    )
                    .build(),
            )
        }
    }
}

fn error_reply(error_schema: Option<&str>) -> utoipa::openapi::response::Response {
    let builder = ResponseBuilder::new().description("Error");
    match error_schema {
        Some(name) => builder
            .content(
                "application/json",
                Content::new(Some(Ref::from_schema_name(name))),
            )
            .build(),
        None => builder.build(),
    }
}

/// The data-plane document, as pretty JSON with a trailing newline (the committed file's form).
pub fn data_plane_document() -> Result<String, serde_json::Error> {
    let mut api = OpenApiBuilder::new()
        .info(
            InfoBuilder::new()
                .title("LiteLLM gateway data plane")
                .version("1")
                .description(Some(
                    "The routes called with a gateway key: inference, files, batches and the other \
                     OpenAI-, Anthropic- and Gemini-shaped resources, agents, health and metrics.",
                ))
                .build(),
        )
        .build();
    let mut tags: Vec<&'static str> = FAMILIES.iter().map(|family| family.tag).collect();
    tags.dedup();
    api.tags = Some(
        tags.iter()
            .map(|tag| TagBuilder::new().name(*tag).build())
            .collect(),
    );
    let routes = data_plane_routes();
    document_routes(
        &mut api,
        routes.iter().map(|(method, path, tag, summary)| RouteDoc {
            method,
            path,
            tag,
            summary,
            body: Body::Generic,
            success: Success::Generic,
            headers: Headers::NONE,
        }),
        None,
    );
    api.components
        .get_or_insert_with(Default::default)
        .add_security_scheme(
            "bearer",
            SecurityScheme::Http(Http::new(HttpAuthScheme::Bearer)),
        );
    api.security = Some(vec![SecurityRequirement::new(
        "bearer",
        Vec::<String>::new(),
    )]);
    let mut text = api.to_pretty_json()?;
    text.push('\n');
    Ok(text)
}

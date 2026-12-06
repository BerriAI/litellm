//! The OpenAPI 3.1 document of the data plane (plan P10 Task 7; design §8.11): the routes clients
//! call with a gateway key. The routers build many of these paths from prefix lists and loops, so
//! the document is a table of families (`prefix` x `operation`) kept equal to the routers by the
//! route-coverage test; the helper below also documents the admin routes that carry no
//! `#[utoipa::path]` of their own.

use utoipa::OpenApi as _;
use utoipa::openapi::header::Header;
use utoipa::openapi::path::{HttpMethod, OperationBuilder, ParameterBuilder, ParameterIn};
use utoipa::openapi::request_body::RequestBodyBuilder;
use utoipa::openapi::response::ResponseBuilder;
use utoipa::openapi::schema::{KnownFormat, ObjectBuilder, SchemaFormat, Type};
use utoipa::openapi::security::{Http, HttpAuthScheme, SecurityRequirement, SecurityScheme};
use utoipa::openapi::{Content, InfoBuilder, OpenApi, Ref, Required, tag::TagBuilder};

/// How the request body of a route is documented.
pub(crate) enum Body<'a> {
    /// A JSON object without further description: the route's body is not typed.
    Generic,
    /// The route takes no body.
    Absent,
    /// A JSON body of the component schema of this name.
    Schema(&'a str),
    /// An `application/x-www-form-urlencoded` body of the component schema of this name.
    Form(&'a str),
}

/// How the success reply of a route is documented.
pub(crate) enum Success<'a> {
    /// `200` without a described body: the route's reply is not typed.
    Generic,
    /// `204`.
    NoContent,
    /// `202` without a body.
    Accepted,
    /// `200` that answers nothing (the reply has no body by design).
    Empty,
    /// `200` with a file of this media type.
    Raw { content_type: &'static str },
    /// A JSON reply of the component schema of this name, with this status.
    Json {
        status: &'static str,
        schema: &'a str,
    },
    /// `200` whose body is a stream of server-sent events (`text/event-stream`).
    EventStream,
    /// `200` with the JSON of this component schema, or the same messages as server-sent events.
    JsonOrStream { schema: &'a str },
    /// `200` with an HTML page (`text/html`).
    Page,
    /// `303 See Other` to the `Location` header.
    Redirect,
}

/// Where a parameter of a route is read from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParamIn {
    Query,
    Header,
}

/// A query or header parameter of a route (path parameters are read from the path itself).
pub(crate) struct Param<'a> {
    pub name: &'a str,
    pub location: ParamIn,
    pub required: bool,
    pub description: &'a str,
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
    /// A second success reply of the route (`201` next to `200`, `202` next to a streamed `200`).
    pub also: Option<Success<'a>>,
    pub headers: Headers,
    /// The query and header parameters the handler reads besides the idempotency and version
    /// headers of `headers`.
    pub params: &'a [Param<'a>],
    /// The component schema of the error body of this route; `None` takes the document's.
    pub error: Option<&'a str>,
    /// The route needs no gateway credential.
    pub public: bool,
}

impl<'a> RouteDoc<'a> {
    /// A route without body, reply or parameters; the setters below describe the rest.
    pub(crate) fn new(method: &'a str, path: &'a str, tag: &'a str, summary: &'a str) -> Self {
        RouteDoc {
            method,
            path,
            tag,
            summary,
            body: Body::Absent,
            success: Success::Generic,
            also: None,
            headers: Headers::NONE,
            params: &[],
            error: None,
            public: false,
        }
    }

    pub(crate) fn body(mut self, body: Body<'a>) -> Self {
        self.body = body;
        self
    }

    pub(crate) fn success(mut self, success: Success<'a>) -> Self {
        self.success = success;
        self
    }

    pub(crate) fn also(mut self, also: Success<'a>) -> Self {
        self.also = Some(also);
        self
    }

    pub(crate) fn params(mut self, params: &'a [Param<'a>]) -> Self {
        self.params = params;
        self
    }

    pub(crate) fn error(mut self, error: &'a str) -> Self {
        self.error = Some(error);
        self
    }

    pub(crate) fn public(mut self) -> Self {
        self.public = true;
        self
    }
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
            ("POST", "/models/{*spec}"),
            ("GET", "/utils/model_info"),
            ("GET", "/v1/utils/supported_params"),
            ("POST", "/v1/utils/token_counter"),
            ("POST", "/v1/utils/tokenize"),
            ("POST", "/v1/utils/detokenize"),
            ("POST", "/v1/utils/cost"),
            ("POST", "/v1/utils/transform_request"),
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
        prefixes: &["/v1/batches", "/batches", "/{provider}/v1/batches"],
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
            ("POST", "/characters"),
            ("GET", "/characters/{id}"),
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
        tag: "gemini_agents",
        prefixes: &["/v1beta/agents"],
        operations: &[
            ("POST", ""),
            ("GET", ""),
            ("GET", "/{name}"),
            ("DELETE", "/{name}"),
            ("GET", "/{name}/versions"),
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
            ("POST", "/v1/rag/query"),
            ("POST", "/rag/query"),
            ("POST", "/v1/rag/ingest"),
            ("POST", "/rag/ingest"),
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
            ("POST", "/evals/{id}/cancel"),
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
        tag: "skills",
        prefixes: &["/.well-known/agent-skills"],
        operations: &[("GET", "/index.json")],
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
            ("POST", "/{id}/files/{file_id}"),
            ("DELETE", "/{id}/files/{file_id}"),
            ("GET", "/{id}/files/{file_id}/content"),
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
        tag: "claude-code-gateway",
        prefixes: &[""],
        operations: &[
            ("POST", "/claude_code_gateway/v1/traces"),
            ("POST", "/claude_code_gateway/v1/logs"),
            ("POST", "/claude_code_gateway/v1/metrics"),
            ("POST", "/claude_code_gateway/v1/messages"),
            ("POST", "/claude_code_gateway/v1/messages/count_tokens"),
            ("GET", "/claude_code_gateway/v1/models"),
            (
                "GET",
                "/claude_code_gateway/.well-known/oauth-authorization-server",
            ),
            ("POST", "/claude_code_gateway/oauth/device_authorization"),
            ("POST", "/claude_code_gateway/oauth/token"),
            ("POST", "/claude_code_gateway/oauth/revoke"),
        ],
    },
    Family {
        tag: "traces",
        prefixes: &["/v1/traces"],
        operations: &[
            ("GET", ""),
            ("POST", ""),
            ("GET", "/agents"),
            ("POST", "/query"),
            ("GET", "/query/help"),
            ("GET", "/{trace_id}"),
            ("GET", "/{trace_id}/spans/{span_id}"),
            ("GET", "/{trace_id}/spans/{span_id}/error"),
        ],
    },
    Family {
        tag: "traces",
        prefixes: &[""],
        operations: &[("POST", "/v1/traces"), ("POST", "/v1/logs")],
    },
    // The cloud provider passthrough routes (UD-28, user ruling 45 of 2026-12-05): served by the
    // provider route table behind the routers' fallback, so no `.route(...)` names them.
    Family {
        tag: "provider-passthrough",
        prefixes: &[
            "/azure",
            "/azure_ai",
            "/bedrock",
            "/mistral",
            "/nvidia_nim",
            "/openrouter",
            "/vllm",
            "/watsonx",
        ],
        operations: &[
            ("GET", "/{*path}"),
            ("POST", "/{*path}"),
            ("PUT", "/{*path}"),
            ("PATCH", "/{*path}"),
            ("DELETE", "/{*path}"),
        ],
    },
    Family {
        tag: "ui-plugins",
        prefixes: &["/plugin-proxy/{plugin}", "/plugin-proxy/{plugin}/{*path}"],
        operations: &[
            ("GET", ""),
            ("POST", ""),
            ("PUT", ""),
            ("PATCH", ""),
            ("DELETE", ""),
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
        tag: "compliance",
        prefixes: &["/compliance"],
        operations: &[("POST", "/eu-ai-act"), ("POST", "/gdpr")],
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
            ("GET", "/v1/openapi.json"),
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
    let tail = if path.len() > 1 && path.ends_with('/') {
        "_slash"
    } else {
        ""
    };
    format!("{}_{}{tail}", method.to_ascii_lowercase(), slug.join("_"))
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
            .response("default", error_reply(route.error.or(error_schema)));
        if let Some(also) = &route.also {
            let (status, reply) = success_reply(also, false);
            operation = operation.response(status, reply);
        }
        if route.public {
            operation = operation.securities(Some(Vec::<SecurityRequirement>::new()));
        }
        for param in route.params {
            operation = operation.parameter(
                ParameterBuilder::new()
                    .name(param.name)
                    .parameter_in(match param.location {
                        ParamIn::Query => ParameterIn::Query,
                        ParamIn::Header => ParameterIn::Header,
                    })
                    .required(if param.required {
                        Required::True
                    } else {
                        Required::False
                    })
                    .description(Some(param.description))
                    .schema(Some(ObjectBuilder::new().schema_type(Type::String))),
            );
        }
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
            Body::Schema(name) | Body::Form(name) => {
                let media = if matches!(route.body, Body::Form(_)) {
                    "application/x-www-form-urlencoded"
                } else {
                    "application/json"
                };
                operation = operation.request_body(Some(
                    RequestBodyBuilder::new()
                        .required(Some(Required::True))
                        .content(media, Content::new(Some(Ref::from_schema_name(name))))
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
        Success::Empty => ("200", ResponseBuilder::new().description("OK").build()),
        Success::EventStream => (
            "200",
            ResponseBuilder::new()
                .description("A stream of server-sent events")
                .content("text/event-stream", Content::new(Some(string_schema())))
                .build(),
        ),
        Success::JsonOrStream { schema } => (
            "200",
            ResponseBuilder::new()
                .description("The answer as JSON or as a stream of server-sent events")
                .content(
                    "application/json",
                    Content::new(Some(Ref::from_schema_name(*schema))),
                )
                .content("text/event-stream", Content::new(Some(string_schema())))
                .build(),
        ),
        Success::Page => (
            "200",
            ResponseBuilder::new()
                .description("An HTML page")
                .content("text/html", Content::new(Some(string_schema())))
                .build(),
        ),
        Success::Redirect => (
            "303",
            ResponseBuilder::new()
                .description("See Other")
                .header(
                    "Location",
                    Header::new(ObjectBuilder::new().schema_type(Type::String)),
                )
                .build(),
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

fn string_schema() -> ObjectBuilder {
    ObjectBuilder::new().schema_type(Type::String)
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

/// The component schemas the typed routes below name. The OAuth shapes live in `oauth`, the MCP
/// ones in `mcp`; the three tests of a server connection answer with the management API's shapes.
#[derive(utoipa::OpenApi)]
#[openapi(
    paths(
        crate::model_hub::catalog,
        crate::model_hub::info,
        crate::model_hub::v1_list,
        crate::model_hub::v1_facet,
        crate::model_hub::agent_hub,
        crate::public_catalog::providers,
        crate::public_catalog::provider_fields,
        crate::public_catalog::endpoints,
        crate::public_catalog::agent_fields,
        crate::public_catalog::blog_posts,
        crate::public_catalog::autorouter_presets,
        crate::public_catalog::scorer_defaults,
        crate::public_catalog::fuse_presets,
        crate::public_catalog::cost_map,
        crate::skill_hub::hub,
        crate::claude_code::catalog,
        crate::ui_plugins::list_public,
        crate::ui_plugins::auth_token,
        crate::ui_plugins::verify_token,
    ),
    components(schemas(
        crate::oauth::ActiveIntrospection,
        crate::oauth::AuthorizationServerDocument,
        crate::oauth::AuthorizationServerMetadata,
        crate::oauth::AuthorizeCompleteForm,
        crate::oauth::AuthorizeConnectForm,
        crate::oauth::ByokAuthorizationServerMetadata,
        crate::oauth::ByokAuthorizeForm,
        crate::oauth::CliAuthContract,
        crate::oauth::ClientMetadataDocument,
        crate::oauth::ClientRegistrationReply,
        crate::oauth::ClientRegistrationRequest,
        crate::oauth::DeviceAuthorizationForm,
        crate::oauth::DeviceAuthorizationReply,
        crate::oauth::DeviceDecisionForm,
        crate::oauth::InactiveIntrospection,
        crate::oauth::IntrospectionReply,
        crate::oauth::JsonWebKey,
        crate::oauth::JwksDocument,
        crate::oauth::OAuthErrorBody,
        crate::oauth::ProtectedResourceMetadata,
        crate::oauth::RsaJsonWebKey,
        crate::oauth::ServerJwksDocument,
        crate::oauth::TokenIntrospectionForm,
        crate::oauth::TokenReply,
        crate::oauth::TokenRequestForm,
        crate::oauth::TokenRevocationForm,
        crate::mcp::routes::JsonRpcBody,
        crate::mcp::routes::JsonRpcEnvelope,
        crate::mcp::routes::JsonRpcError,
        crate::mcp::routes::JsonRpcId,
        crate::mcp::routes::McpEnabledReply,
        crate::mcp::routes::McpRefusal,
        crate::mcp::rest::CallBody,
        crate::mcp::rest::McpRestErrorBody,
        crate::mcp::rest::McpRestErrorReply,
        crate::mcp::rest::McpRestFailure,
        crate::mcp::rest::McpRestToolList,
        crate::mcp::rest::McpToolResult,
        crate::mcp::public::McpHubItem,
        crate::mcp::public::McpHubReply,
        crate::mcp::public::McpRegistryDocument,
        crate::mcp::public::McpRegistryEntry,
        crate::mcp::public::McpRegistryRemote,
        crate::session::CodeReply,
        crate::admin::openapi::ErrorBody,
        crate::admin::openapi::ErrorEnvelope,
        crate::admin::mcp_server_ops::McpConnectionTestReply,
        crate::admin::mcp_server_ops::McpToolDefView,
        crate::admin::mcp_server_ops::McpToolListReply,
        crate::admin::mcp_server_ops::ProbeBody,
    ))
)]
struct DataPlaneSchemas;

const MCP_HEADERS: &[Param<'static>] = &[
    Param {
        name: "Mcp-Session-Id",
        location: ParamIn::Header,
        required: false,
        description: "the session an `initialize` opened; a request without one is answered \
                      without a session",
    },
    Param {
        name: "MCP-Protocol-Version",
        location: ParamIn::Header,
        required: false,
        description: "the protocol version the client speaks; one the gateway does not serve \
                      is refused with `400`",
    },
];

const SSE_MESSAGE_PARAMS: &[Param<'static>] = &[
    Param {
        name: "session_id",
        location: ParamIn::Query,
        required: true,
        description: "the session the stream named in its `endpoint` event",
    },
    Param {
        name: "MCP-Protocol-Version",
        location: ParamIn::Header,
        required: false,
        description: "the protocol version the client speaks",
    },
];

const SSE_OPEN_PARAMS: &[Param<'static>] = &[Param {
    name: "MCP-Protocol-Version",
    location: ParamIn::Header,
    required: false,
    description: "the protocol version the client speaks",
}];

const REST_LIST_PARAMS: &[Param<'static>] = &[Param {
    name: "cursor",
    location: ParamIn::Query,
    required: false,
    description: "the `nextCursor` of the previous page",
}];

const AUTHORIZE_PARAMS: &[Param<'static>] = &[
    Param {
        name: "response_type",
        location: ParamIn::Query,
        required: true,
        description: "`code`",
    },
    Param {
        name: "client_id",
        location: ParamIn::Query,
        required: true,
        description: "a registered client or the URL of a client metadata document",
    },
    Param {
        name: "redirect_uri",
        location: ParamIn::Query,
        required: false,
        description: "one of the client's registered redirect URIs",
    },
    Param {
        name: "state",
        location: ParamIn::Query,
        required: false,
        description: "returned unchanged to the redirect URI",
    },
    Param {
        name: "code_challenge",
        location: ParamIn::Query,
        required: false,
        description: "the PKCE challenge (RFC 7636); the request is refused without one",
    },
    Param {
        name: "code_challenge_method",
        location: ParamIn::Query,
        required: false,
        description: "`S256`, the only method served",
    },
    Param {
        name: "scope",
        location: ParamIn::Query,
        required: false,
        description: "the scopes asked for, separated by spaces",
    },
    Param {
        name: "resource",
        location: ParamIn::Query,
        required: false,
        description: "the MCP resource the token is for (RFC 8707)",
    },
];

const CALLBACK_PARAMS: &[Param<'static>] = &[
    Param {
        name: "state",
        location: ParamIn::Query,
        required: true,
        description: "the state the gateway sent to the upstream authorization server",
    },
    Param {
        name: "code",
        location: ParamIn::Query,
        required: false,
        description: "the authorization code; absent when the upstream refused",
    },
    Param {
        name: "error",
        location: ParamIn::Query,
        required: false,
        description: "the upstream's refusal",
    },
    Param {
        name: "iss",
        location: ParamIn::Query,
        required: false,
        description: "the upstream issuer (RFC 9207)",
    },
];

const DEVICE_PAGE_PARAMS: &[Param<'static>] = &[Param {
    name: "user_code",
    location: ParamIn::Query,
    required: false,
    description: "the code the device showed; the page asks for it when absent",
}];

const BYOK_PAGE_PARAMS: &[Param<'static>] = &[
    Param {
        name: "server_id",
        location: ParamIn::Query,
        required: true,
        description: "the server the user brings a key for",
    },
    Param {
        name: "client_id",
        location: ParamIn::Query,
        required: true,
        description: "the client that asks",
    },
    Param {
        name: "redirect_uri",
        location: ParamIn::Query,
        required: true,
        description: "where the browser returns with the one time code",
    },
    Param {
        name: "code_challenge",
        location: ParamIn::Query,
        required: true,
        description: "the PKCE challenge",
    },
    Param {
        name: "code_challenge_method",
        location: ParamIn::Query,
        required: true,
        description: "`S256`",
    },
    Param {
        name: "state",
        location: ParamIn::Query,
        required: false,
        description: "returned unchanged to the redirect URI",
    },
];

/// The paths that serve the streamable HTTP transport, each for another scope: the aggregate of
/// every server the caller may use, the proxy, one server (by name, in three spellings) and one
/// toolset.
const MCP_PATHS: &[&str] = &[
    "/mcp",
    "/mcp/",
    "/mcp/proxy",
    "/mcp/{server}",
    "/mcp/{server}/mcp",
    "/toolset/{name}/mcp",
    "/{server}/mcp",
];

/// The MCP routes: the streamable HTTP transport, the legacy HTTP+SSE transport, the REST face
/// of the tool surface and the public registry. The routers of `mcp` serve them; JSON-RPC bodies
/// stay a named envelope because the protocol service reads and writes them.
fn mcp_routes() -> Vec<RouteDoc<'static>> {
    let mut routes = Vec::new();
    for &path in MCP_PATHS {
        routes.push(
            RouteDoc::new("POST", path, "mcp", "Send MCP JSON-RPC messages")
                .body(Body::Schema("JsonRpcBody"))
                .success(Success::JsonOrStream {
                    schema: "JsonRpcBody",
                })
                .also(Success::Accepted)
                .params(MCP_HEADERS)
                .error("McpRefusal"),
        );
        routes.push(
            RouteDoc::new(
                "GET",
                path,
                "mcp",
                "Open the MCP server to client event stream",
            )
            .success(Success::EventStream)
            .params(MCP_HEADERS)
            .error("McpRefusal"),
        );
        routes.push(
            RouteDoc::new("DELETE", path, "mcp", "End an MCP session")
                .success(Success::Accepted)
                .params(MCP_HEADERS)
                .error("McpRefusal"),
        );
    }
    routes.push(
        RouteDoc::new(
            "GET",
            "/mcp/enabled",
            "mcp",
            "Whether the caller may use MCP",
        )
        .success(Success::Json {
            status: "200",
            schema: "McpEnabledReply",
        })
        .params(MCP_HEADERS)
        .error("McpRefusal"),
    );
    for path in ["/mcp/sse", "/mcp/sse/"] {
        routes.push(
            RouteDoc::new("GET", path, "mcp", "Open the legacy HTTP+SSE MCP stream")
                .success(Success::EventStream)
                .params(SSE_OPEN_PARAMS)
                .error("McpRefusal"),
        );
    }
    for path in ["/mcp/sse/messages", "/mcp/sse/messages/"] {
        routes.push(
            RouteDoc::new(
                "POST",
                path,
                "mcp",
                "Send a JSON-RPC message to a legacy MCP session",
            )
            .body(Body::Schema("JsonRpcBody"))
            .success(Success::Accepted)
            .params(SSE_MESSAGE_PARAMS)
            .error("McpRefusal"),
        );
    }
    routes.push(
        RouteDoc::new(
            "GET",
            "/mcp-rest/tools/list",
            "mcp-rest",
            "List the tools of the caller",
        )
        .success(Success::Json {
            status: "200",
            schema: "McpRestToolList",
        })
        .params(REST_LIST_PARAMS)
        .error("McpRestFailure"),
    );
    routes.push(
        RouteDoc::new("POST", "/mcp-rest/tools/call", "mcp-rest", "Call a tool")
            .body(Body::Schema("McpRestCallBody"))
            .success(Success::Json {
                status: "200",
                schema: "McpToolResult",
            })
            .error("McpRestFailure"),
    );
    routes.push(
        RouteDoc::new(
            "POST",
            "/mcp-rest/test/connection",
            "mcp-rest",
            "Test the connection to an upstream MCP server",
        )
        .body(Body::Schema("McpProbeBody"))
        .success(Success::Json {
            status: "200",
            schema: "McpConnectionTestReply",
        })
        .error("ErrorEnvelope"),
    );
    routes.push(
        RouteDoc::new(
            "POST",
            "/mcp-rest/test/tools/list",
            "mcp-rest",
            "List the tools of an upstream MCP server",
        )
        .body(Body::Schema("McpProbeBody"))
        .success(Success::Json {
            status: "200",
            schema: "McpToolListReply",
        })
        .error("ErrorEnvelope"),
    );
    for (path, summary) in [
        ("/registry.json", "The public MCP registry"),
        ("/public/mcp_hub", "The public MCP hub list"),
    ] {
        let schema = if path == "/registry.json" {
            "McpRegistryDocument"
        } else {
            "McpHubReply"
        };
        routes.push(
            RouteDoc::new("GET", path, "mcp-registry", summary)
                .success(Success::Json {
                    status: "200",
                    schema,
                })
                .public()
                .error("CodeReply"),
        );
    }
    routes
}

/// The OAuth routes of the gateway's authorization server: metadata, registration, the browser
/// steps, the token endpoints and the BYOK page flow. Forms are `application/x-www-form-urlencoded`
/// and failures of the JSON endpoints are RFC 6749 bodies; the pages answer HTML.
fn oauth_routes() -> Vec<RouteDoc<'static>> {
    let json = |schema: &'static str| Success::Json {
        status: "200",
        schema,
    };
    let mut routes = Vec::new();
    for path in [
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
    ] {
        routes.push(
            RouteDoc::new("GET", path, "oauth", "Authorization server metadata")
                .success(json("AuthorizationServerMetadata"))
                .public()
                .error("OAuthErrorBody"),
        );
    }
    routes.push(
        RouteDoc::new(
            "GET",
            "/.well-known/oauth-authorization-server/{*rest}",
            "oauth",
            "Authorization server metadata of one relayed server or of the BYOK flow",
        )
        .success(json("AuthorizationServerDocument"))
        .public()
        .error("OAuthErrorBody"),
    );
    for path in [
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource/{*rest}",
        "/v1/mcp/oauth/protected-resource",
    ] {
        routes.push(
            RouteDoc::new("GET", path, "oauth", "Protected resource metadata")
                .success(json("ProtectedResourceMetadata"))
                .public()
                .error("OAuthErrorBody"),
        );
    }
    routes.push(
        RouteDoc::new(
            "GET",
            "/.well-known/jwks.json",
            "oauth",
            "The token signing keys",
        )
        .success(json("JwksDocument"))
        .public()
        .error("OAuthErrorBody"),
    );
    routes.push(
        RouteDoc::new(
            "GET",
            "/.well-known/mcp-servers/{server_id}/jwks.json",
            "oauth",
            "The upstream signing keys of one active jwt_signer MCP server",
        )
        .success(json("ServerJwksDocument"))
        .public()
        .error("OAuthErrorBody"),
    );
    routes.push(
        RouteDoc::new(
            "GET",
            "/.well-known/litellm-cli-auth",
            "oauth",
            "The endpoints a command line client logs in with",
        )
        .success(json("CliAuthContract"))
        .public()
        .error("OAuthErrorBody"),
    );
    routes.push(
        RouteDoc::new(
            "GET",
            "/oauth/client-metadata.json",
            "oauth",
            "The client metadata document of the gateway",
        )
        .success(json("ClientMetadataDocument"))
        .public()
        .error("OAuthErrorBody"),
    );
    routes.push(
        RouteDoc::new(
            "POST",
            "/oauth/device_authorization",
            "oauth",
            "Start a device authorization",
        )
        .body(Body::Form("DeviceAuthorizationForm"))
        .success(json("DeviceAuthorizationReply"))
        .public()
        .error("OAuthErrorBody"),
    );
    for path in ["/register", "/{server}/register"] {
        routes.push(
            RouteDoc::new("POST", path, "oauth", "Register a client")
                .body(Body::Schema("ClientRegistrationRequest"))
                .success(Success::Json {
                    status: "201",
                    schema: "ClientRegistrationReply",
                })
                .public()
                .error("OAuthErrorBody"),
        );
    }
    for path in [
        "/authorize",
        "/authorize/mcp-session",
        "/{server}/authorize",
    ] {
        routes.push(
            RouteDoc::new("GET", path, "oauth", "Start an authorization code flow")
                .success(Success::Redirect)
                .also(Success::Page)
                .params(AUTHORIZE_PARAMS)
                .public(),
        );
    }
    routes.push(
        RouteDoc::new(
            "GET",
            "/authorize/flow",
            "oauth",
            "The page that connects servers",
        )
        .success(Success::Page)
        .public(),
    );
    routes.push(
        RouteDoc::new(
            "POST",
            "/authorize/connect",
            "oauth",
            "Connect a server to the authorization in progress",
        )
        .body(Body::Form("AuthorizeConnectForm"))
        .success(Success::Redirect)
        .also(Success::Page)
        .public(),
    );
    routes.push(
        RouteDoc::new(
            "POST",
            "/authorize/complete",
            "oauth",
            "Complete the authorization",
        )
        .body(Body::Form("AuthorizeCompleteForm"))
        .success(Success::Redirect)
        .also(Success::Page)
        .public(),
    );
    routes.push(
        RouteDoc::new(
            "GET",
            "/authorize/device",
            "oauth",
            "The device verification page",
        )
        .success(Success::Page)
        .also(Success::Redirect)
        .params(DEVICE_PAGE_PARAMS)
        .public(),
    );
    routes.push(
        RouteDoc::new(
            "POST",
            "/authorize/device",
            "oauth",
            "Approve or deny a device",
        )
        .body(Body::Form("DeviceDecisionForm"))
        .success(Success::Page)
        .public(),
    );
    routes.push(
        RouteDoc::new(
            "GET",
            "/callback",
            "oauth",
            "The return of an upstream authorization",
        )
        .success(Success::Redirect)
        .also(Success::Page)
        .params(CALLBACK_PARAMS)
        .public(),
    );
    for path in ["/token", "/{server}/token", "/v1/mcp/oauth/token"] {
        routes.push(
            RouteDoc::new("POST", path, "oauth", "Exchange a grant for tokens")
                .body(Body::Form("TokenRequestForm"))
                .success(json("TokenReply"))
                .public()
                .error("OAuthErrorBody"),
        );
    }
    routes.push(
        RouteDoc::new("POST", "/revoke", "oauth", "Revoke a token")
            .body(Body::Form("TokenRevocationForm"))
            .success(Success::Empty)
            .public()
            .error("OAuthErrorBody"),
    );
    routes.push(
        RouteDoc::new("POST", "/introspect", "oauth", "Introspect a token")
            .body(Body::Form("TokenIntrospectionForm"))
            .success(json("IntrospectionReply"))
            .error("OAuthErrorBody"),
    );
    routes.push(
        RouteDoc::new(
            "GET",
            "/v1/mcp/oauth/authorize",
            "oauth",
            "The page where a user types their own key",
        )
        .success(Success::Page)
        .also(Success::Redirect)
        .params(BYOK_PAGE_PARAMS)
        .public(),
    );
    routes.push(
        RouteDoc::new(
            "POST",
            "/v1/mcp/oauth/authorize",
            "oauth",
            "Park the user's own key and return the one time code",
        )
        .body(Body::Form("ByokAuthorizeForm"))
        .success(Success::Redirect)
        .also(Success::Page)
        .public(),
    );
    routes
}

/// The data-plane document, as pretty JSON with a trailing newline (the committed file's form).
pub fn data_plane_document() -> Result<String, serde_json::Error> {
    let mut api = DataPlaneSchemas::openapi();
    api.info = InfoBuilder::new()
        .title("LiteLLM gateway data plane")
        .version("1")
        .description(Some(
            "The routes called with a gateway key: inference, files, batches and the other \
             OpenAI-, Anthropic- and Gemini-shaped resources, agents, MCP, health and metrics; \
             and the public OAuth authorization server and registry routes.",
        ))
        .build();
    let mut tags: Vec<&'static str> = FAMILIES.iter().map(|family| family.tag).collect();
    tags.dedup();
    let mut tag_list: Vec<utoipa::openapi::tag::Tag> = tags
        .iter()
        .map(|tag| TagBuilder::new().name(*tag).build())
        .collect();
    for (name, description) in [
        (
            "mcp",
            "Downstream MCP over HTTP: the streamable transport on the aggregate, proxy, server \
             and toolset paths, and the legacy HTTP+SSE transport.",
        ),
        ("mcp-rest", "The REST face of the MCP tool surface."),
        (
            "console",
            "The console's public catalogs and the Claude Code marketplace; no gateway key.",
        ),
        ("mcp-registry", "The public MCP registry; no credential."),
        (
            "oauth",
            "The authorization server of the gateway: no gateway key, limited per client address.",
        ),
    ] {
        tag_list.push(
            TagBuilder::new()
                .name(name)
                .description(Some(description))
                .build(),
        );
    }
    api.tags = Some(tag_list);
    let typed: Vec<RouteDoc<'static>> = mcp_routes().into_iter().chain(oauth_routes()).collect();
    document_routes(&mut api, typed, None);
    let routes = data_plane_routes();
    document_routes(
        &mut api,
        routes.iter().map(|(method, path, tag, summary)| {
            RouteDoc::new(method, path, tag, summary)
                .body(Body::Generic)
                .success(Success::Generic)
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

//! The managed resource routes (design §8.18.3 C), each under the `/v1`, bare and `/openai/v1`
//! prefixes. This file holds the routes of assistants, threads, messages, containers, evals and
//! skills; a route row of another family is added to [`routes`] beside them.

use std::future::Future;
use std::sync::Arc;

use axum::Extension;
use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::{HeaderValue, StatusCode, header};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::resources::misc::{ListQuery, MiscResources, placement_model};
use litellm_app::resources::vector_store_api::VectorStoreResources;
use litellm_app::resources::vector_stores::FileCopier;
use litellm_app::responses::read::Read;
use litellm_protocol::gemini_agents::{self, VersionsPage};
use litellm_protocol::{assistants, containers, evals};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::error::{ErrorProtocol, ratelimit_headers};
use crate::inference::{Http, detached, fail, read_managed_body, traced};

pub(crate) const PREFIXES: [&str; 3] = ["/v1", "", "/openai/v1"];
const MODEL_HEADER: &str = "x-litellm-model";
const MAX_SCHEMA_REASON: usize = 200;

/// What a body-less route is parsed as.
type Empty = ();

/// The model a placement is asked for: header, then query, then body.
struct Placement {
    header: Option<String>,
    query_model: Option<String>,
    body_model: Option<String>,
    query: Option<String>,
}

impl Placement {
    fn of(req: &Request) -> Placement {
        let query = req.uri().query().map(str::to_owned);
        let header = req
            .headers()
            .get(MODEL_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let query_model = query.as_deref().and_then(|text| {
            text.split('&')
                .filter_map(|pair| pair.split_once('='))
                .find(|(name, _)| *name == "model")
                .map(|(_, value)| value.to_owned())
        });
        Placement {
            header,
            query_model,
            body_model: None,
            query,
        }
    }

    fn model(&self) -> Result<&str, AppError> {
        placement_model(
            self.header.as_deref(),
            self.query_model.as_deref(),
            self.body_model.as_deref(),
        )
        .ok_or_else(|| AppError::InvalidRequest {
            reason: "the model that places the resource is missing".to_owned(),
        })
    }

    fn list(&self) -> Result<ListQuery, AppError> {
        ListQuery::parse(self.query.as_deref())
    }
}

/// Makes `copier` available to the vector store routes of `router`, which copy a file onto the
/// deployment of a store that does not hold it.
pub fn attach_file_copier(router: Router, copier: Arc<dyn FileCopier>) -> Router {
    router.layer(Extension(copier))
}

pub(crate) fn routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    PREFIXES
        .into_iter()
        .fold(Router::new(), |router, prefix| {
            router
                .merge(assistants_routes::<A>(prefix))
                .merge(threads_routes::<A>(prefix))
                .merge(containers_routes::<A>(prefix))
                .merge(evals_routes::<A>(prefix))
                .merge(skills_routes::<A>(prefix))
                .merge(vector_stores_routes::<A>(prefix))
        })
        .merge(gemini_agents_routes::<A>())
}

pub(crate) fn leaked(prefix: &str, path: &str) -> &'static str {
    Box::leak(format!("{prefix}{path}").into_boxed_str())
}

fn assistants_routes<A: ApiAuthentication + 'static>(prefix: &str) -> Router<Arc<Http<A>>> {
    let collection = leaked(prefix, "/assistants");
    let one = leaked(prefix, "/assistants/{id}");
    Router::new()
        .route(
            collection,
            post(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve(
                    http,
                    req,
                    collection,
                    |misc, p, body: assistants::CreateAssistantRequest, _| async move {
                        misc.create_assistant(&p, body).await
                    },
                )
            })
            .get(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve(http, req, collection, |misc, p, _: Empty, at| async move {
                    misc.list_assistants(&p, &at.list()?).await
                })
            }),
        )
        .route(
            one,
            get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.get_assistant(&p, &id).await
                    })
                },
            )
            .post(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(
                        http,
                        req,
                        one,
                        move |misc, p, body: assistants::UpdateAssistantRequest, _| async move {
                            misc.update_assistant(&p, &id, body).await
                        },
                    )
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.delete_assistant(&p, &id).await
                    })
                },
            ),
        )
}

fn threads_routes<A: ApiAuthentication + 'static>(prefix: &str) -> Router<Arc<Http<A>>> {
    let collection = leaked(prefix, "/threads");
    let one = leaked(prefix, "/threads/{id}");
    let messages = leaked(prefix, "/threads/{id}/messages");
    let message = leaked(prefix, "/threads/{id}/messages/{message}");
    Router::new()
        .route(
            collection,
            post(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve_placed(
                    http,
                    req,
                    collection,
                    |misc, p, body: assistants::CreateThreadRequest, at| async move {
                        misc.create_thread(&p, at.model()?, body).await
                    },
                )
            }),
        )
        .route(
            one,
            get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.get_thread(&p, &id).await
                    })
                },
            )
            .post(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(
                        http,
                        req,
                        one,
                        move |misc, p, body: assistants::UpdateThreadRequest, _| async move {
                            misc.update_thread(&p, &id, body).await
                        },
                    )
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.delete_thread(&p, &id).await
                    })
                },
            ),
        )
        .route(
            messages,
            post(
                move |State(http): State<Arc<Http<A>>>,
                      Path(thread): Path<String>,
                      req: Request| {
                    serve(
                        http,
                        req,
                        messages,
                        move |misc, p, body: assistants::CreateMessageRequest, _| async move {
                            misc.create_message(&p, &thread, body).await
                        },
                    )
                },
            )
            .get(
                move |State(http): State<Arc<Http<A>>>,
                      Path(thread): Path<String>,
                      req: Request| {
                    serve(
                        http,
                        req,
                        messages,
                        move |misc, p, _: Empty, at| async move {
                            misc.list_messages(&p, &thread, &at.list()?).await
                        },
                    )
                },
            ),
        )
        .route(
            message,
            get(
                move |State(http): State<Arc<Http<A>>>,
                      Path((thread, id)): Path<(String, String)>,
                      req: Request| {
                    serve(http, req, message, move |misc, p, _: Empty, _| async move {
                        misc.get_message(&p, &thread, &id).await
                    })
                },
            )
            .post(
                move |State(http): State<Arc<Http<A>>>,
                      Path((thread, id)): Path<(String, String)>,
                      req: Request| {
                    serve(
                        http,
                        req,
                        message,
                        move |misc, p, body: assistants::UpdateMessageRequest, _| async move {
                            misc.update_message(&p, &thread, &id, body).await
                        },
                    )
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>,
                      Path((thread, id)): Path<(String, String)>,
                      req: Request| {
                    serve(http, req, message, move |misc, p, _: Empty, _| async move {
                        misc.delete_message(&p, &thread, &id).await
                    })
                },
            ),
        )
}

fn containers_routes<A: ApiAuthentication + 'static>(prefix: &str) -> Router<Arc<Http<A>>> {
    let collection = leaked(prefix, "/containers");
    let one = leaked(prefix, "/containers/{id}");
    let files = leaked(prefix, "/containers/{id}/files");
    let file = leaked(prefix, "/containers/{id}/files/{file}");
    Router::new()
        .route(
            collection,
            post(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve_placed(
                    http,
                    req,
                    collection,
                    |misc, p, body: containers::CreateRequest, at| async move {
                        misc.create_container(&p, at.model()?, body).await
                    },
                )
            })
            .get(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve(http, req, collection, |misc, p, _: Empty, at| async move {
                    misc.list_containers(&p, &at.list()?).await
                })
            }),
        )
        .route(
            one,
            get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.get_container(&p, &id).await
                    })
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.delete_container(&p, &id).await
                    })
                },
            ),
        )
        .route(
            files,
            post(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(
                        http,
                        req,
                        files,
                        move |misc, p, body: containers::CreateFileRequest, _| async move {
                            misc.create_container_file(&p, &id, body, Vec::new()).await
                        },
                    )
                },
            )
            .get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, files, move |misc, p, _: Empty, at| async move {
                        misc.list_container_files(&p, &id, &at.list()?).await
                    })
                },
            ),
        )
        .route(
            file,
            get(
                move |State(http): State<Arc<Http<A>>>,
                      Path((id, member)): Path<(String, String)>,
                      req: Request| {
                    serve(http, req, file, move |misc, p, _: Empty, _| async move {
                        misc.get_container_file(&p, &id, &member).await
                    })
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>,
                      Path((id, member)): Path<(String, String)>,
                      req: Request| {
                    serve(http, req, file, move |misc, p, _: Empty, _| async move {
                        misc.delete_container_file(&p, &id, &member).await
                    })
                },
            ),
        )
}

fn evals_routes<A: ApiAuthentication + 'static>(prefix: &str) -> Router<Arc<Http<A>>> {
    let collection = leaked(prefix, "/evals");
    let one = leaked(prefix, "/evals/{id}");
    let cancel = leaked(prefix, "/evals/{id}/cancel");
    let runs = leaked(prefix, "/evals/{id}/runs");
    let run = leaked(prefix, "/evals/{id}/runs/{run}");
    Router::new()
        .route(
            collection,
            post(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve_placed(
                    http,
                    req,
                    collection,
                    |misc, p, body: evals::CreateRequest, at| async move {
                        misc.create_eval(&p, at.model()?, body).await
                    },
                )
            })
            .get(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve(http, req, collection, |misc, p, _: Empty, at| async move {
                    misc.list_evals(&p, &at.list()?).await
                })
            }),
        )
        .route(
            one,
            get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.get_eval(&p, &id).await
                    })
                },
            )
            .post(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(
                        http,
                        req,
                        one,
                        move |misc, p, body: evals::UpdateRequest, _| async move {
                            misc.update_eval(&p, &id, body).await
                        },
                    )
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.delete_eval(&p, &id).await
                    })
                },
            ),
        )
        .route(
            cancel,
            post(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, cancel, move |misc, p, _: Empty, _| async move {
                        misc.cancel_eval(&p, &id).await
                    })
                },
            ),
        )
        .route(
            runs,
            get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, runs, move |misc, p, _: Empty, at| async move {
                        misc.list_eval_runs(&p, &id, &at.list()?).await
                    })
                },
            ),
        )
        .route(
            run,
            get(
                move |State(http): State<Arc<Http<A>>>,
                      Path((id, member)): Path<(String, String)>,
                      req: Request| {
                    serve(http, req, run, move |misc, p, _: Empty, _| async move {
                        misc.get_eval_run(&p, &id, &member).await
                    })
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>,
                      Path((id, member)): Path<(String, String)>,
                      req: Request| {
                    serve(http, req, run, move |misc, p, _: Empty, _| async move {
                        misc.delete_eval_run(&p, &id, &member).await
                    })
                },
            ),
        )
}

fn skills_routes<A: ApiAuthentication + 'static>(prefix: &str) -> Router<Arc<Http<A>>> {
    let collection = leaked(prefix, "/skills");
    let one = leaked(prefix, "/skills/{id}");
    Router::new()
        .route(
            collection,
            get(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve(http, req, collection, |misc, p, _: Empty, at| async move {
                    misc.list_skills(&p, &at.list()?).await
                })
            }),
        )
        .route(
            one,
            get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.get_skill(&p, &id).await
                    })
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve(http, req, one, move |misc, p, _: Empty, _| async move {
                        misc.delete_skill(&p, &id).await
                    })
                },
            ),
        )
}

const GEMINI_AGENTS: &str = "/v1beta/agents";
const GEMINI_AGENT: &str = "/v1beta/agents/{name}";
const GEMINI_AGENT_VERSIONS: &str = "/v1beta/agents/{name}/versions";

/// The paging of a Gemini listing: `page_size` and `page_token`, percent-decoded.
fn gemini_page(query: Option<&str>) -> Result<VersionsPage, AppError> {
    let mut page = VersionsPage::default();
    for (name, value) in url::form_urlencoded::parse(query.unwrap_or_default().as_bytes()) {
        match &*name {
            "page_size" | "pageSize" => {
                page.page_size = Some(value.parse().map_err(|_| AppError::InvalidRequest {
                    reason: "page_size must be a positive integer".to_owned(),
                })?);
            }
            "page_token" | "pageToken" => page.page_token = Some(value.into_owned()),
            _ => {}
        }
    }
    Ok(page)
}

/// Gemini managed agents (design §8.18, `P/google_endpoints/agents_endpoints.py`): agents the
/// caller owns, placed like any resource without a model of its own, with Google's error dialect.
fn gemini_agents_routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    Router::new()
        .route(
            GEMINI_AGENTS,
            post(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve_with(
                    http,
                    req,
                    GEMINI_AGENTS,
                    true,
                    ErrorProtocol::Google,
                    |misc, p, body: gemini_agents::CreateRequest, at| async move {
                        misc.create_gemini_agent(&p, at.model()?, body).await
                    },
                )
            })
            .get(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve_with(
                    http,
                    req,
                    GEMINI_AGENTS,
                    false,
                    ErrorProtocol::Google,
                    |misc, p, _: Empty, at| async move {
                        let page = gemini_page(at.query.as_deref())?;
                        misc.list_gemini_agents(&p, page.page_size, page.page_token)
                            .await
                    },
                )
            }),
        )
        .route(
            GEMINI_AGENT,
            get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve_with(
                        http,
                        req,
                        GEMINI_AGENT,
                        false,
                        ErrorProtocol::Google,
                        move |misc, p, _: Empty, _| async move {
                            misc.get_gemini_agent(&p, &id).await
                        },
                    )
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve_with(
                        http,
                        req,
                        GEMINI_AGENT,
                        false,
                        ErrorProtocol::Google,
                        move |misc, p, _: Empty, _| async move {
                            misc.delete_gemini_agent(&p, &id).await
                        },
                    )
                },
            ),
        )
        .route(
            GEMINI_AGENT_VERSIONS,
            get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve_with(
                        http,
                        req,
                        GEMINI_AGENT_VERSIONS,
                        false,
                        ErrorProtocol::Google,
                        move |misc, p, _: Empty, at| async move {
                            let page = gemini_page(at.query.as_deref())?;
                            misc.gemini_agent_versions(&p, &id, page).await
                        },
                    )
                },
            ),
        )
}

async fn serve<A, B, F, Fut>(
    http: Arc<Http<A>>,
    req: Request,
    route: &'static str,
    work: F,
) -> Response
where
    A: ApiAuthentication + 'static,
    B: DeserializeOwned + Send + 'static,
    F: FnOnce(MiscResources<A>, Arc<Principal>, B, Placement) -> Fut + Send + 'static,
    Fut: Future<Output = Result<Read<Value>, AppError>> + Send + 'static,
{
    serve_with(http, req, route, false, ErrorProtocol::OpenAi, work).await
}

/// As [`serve`], for a resource that has no model of its own: a `model` field of the body places
/// it (after the header and the query) and is not part of the resource.
async fn serve_placed<A, B, F, Fut>(
    http: Arc<Http<A>>,
    req: Request,
    route: &'static str,
    work: F,
) -> Response
where
    A: ApiAuthentication + 'static,
    B: DeserializeOwned + Send + 'static,
    F: FnOnce(MiscResources<A>, Arc<Principal>, B, Placement) -> Fut + Send + 'static,
    Fut: Future<Output = Result<Read<Value>, AppError>> + Send + 'static,
{
    serve_with(http, req, route, true, ErrorProtocol::OpenAi, work).await
}

/// Authenticates the caller before the body is read, parses the body under the endpoint's
/// schema and runs `work` apart from the request, so a client that leaves does not cancel a
/// write half way.
async fn serve_with<A, B, F, Fut>(
    http: Arc<Http<A>>,
    req: Request,
    route: &'static str,
    placed_by_body: bool,
    protocol: ErrorProtocol,
    work: F,
) -> Response
where
    A: ApiAuthentication + 'static,
    B: DeserializeOwned + Send + 'static,
    F: FnOnce(MiscResources<A>, Arc<Principal>, B, Placement) -> Fut + Send + 'static,
    Fut: Future<Output = Result<Read<Value>, AppError>> + Send + 'static,
{
    let mut at = Placement::of(&req);
    let (parts, body) = req.into_parts();
    traced(&http, &parts.headers, route, |_| async {
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, protocol);
        };
        let principal = match http.authenticate(&parts, route).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, protocol),
        };
        let raw = match read_managed_body(&http, &parts.headers, body).await {
            Ok(raw) => raw,
            Err(error) => return fail(&error, protocol),
        };
        let taken = placed_by_body.then_some(&mut at.body_model);
        let parsed = match parse::<B>(&raw, taken) {
            Ok(parsed) => parsed,
            Err(error) => return fail(&error, protocol),
        };
        let misc = MiscResources::over(Arc::clone(&http.svc));
        let drain = Arc::clone(&http.edge.drain);
        let finished = detached(&http.svc.tasks, async move {
            let result = work(misc, principal, parsed, at).await;
            drain.tally(result.as_ref().err());
            let _in_flight = in_flight;
            result
        })
        .await;
        match finished {
            Ok(Ok(answer)) => answered(answer, protocol),
            Ok(Err(error)) | Err(error) => fail(&error, protocol),
        }
    })
    .await
}

fn parse<B: DeserializeOwned>(
    raw: &[u8],
    model: Option<&mut Option<String>>,
) -> Result<B, AppError> {
    let text = if raw.is_empty() {
        b"null".as_slice()
    } else {
        raw
    };
    let schema = |error: serde_json::Error| AppError::InvalidRequest {
        reason: error.to_string().chars().take(MAX_SCHEMA_REASON).collect(),
    };
    let Some(model) = model else {
        return serde_json::from_slice(text).map_err(schema);
    };
    let mut value: Value = serde_json::from_slice(text).map_err(schema)?;
    if let Some(Value::String(named)) = value.as_object_mut().and_then(|map| map.remove("model")) {
        *model = Some(named);
    }
    serde_json::from_value(value).map_err(schema)
}

fn answered(answer: Read<Value>, protocol: ErrorProtocol) -> Response {
    let Ok(bytes) = serde_json::to_vec(&answer.body) else {
        return fail(&AppError::Internal("response encoding"), protocol);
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

/// As [`serve`], over the vector store use cases.
async fn serve_vector_stores<A, B, F, Fut>(
    http: Arc<Http<A>>,
    req: Request,
    route: &'static str,
    work: F,
) -> Response
where
    A: ApiAuthentication + 'static,
    B: DeserializeOwned + Send + 'static,
    F: FnOnce(VectorStoreResources<A>, Arc<Principal>, B, Placement) -> Fut + Send + 'static,
    Fut: Future<Output = Result<Read<Value>, AppError>> + Send + 'static,
{
    let svc = Arc::clone(&http.svc);
    let copier = req.extensions().get::<Arc<dyn FileCopier>>().cloned();
    serve(http, req, route, move |_, p, body, at| {
        work(VectorStoreResources::over(svc, copier), p, body, at)
    })
    .await
}

/// As [`serve_placed`], over the vector store use cases.
async fn serve_vector_stores_placed<A, B, F, Fut>(
    http: Arc<Http<A>>,
    req: Request,
    route: &'static str,
    work: F,
) -> Response
where
    A: ApiAuthentication + 'static,
    B: DeserializeOwned + Send + 'static,
    F: FnOnce(VectorStoreResources<A>, Arc<Principal>, B, Placement) -> Fut + Send + 'static,
    Fut: Future<Output = Result<Read<Value>, AppError>> + Send + 'static,
{
    let svc = Arc::clone(&http.svc);
    let copier = req.extensions().get::<Arc<dyn FileCopier>>().cloned();
    serve_placed(http, req, route, move |_, p, body, at| {
        work(VectorStoreResources::over(svc, copier), p, body, at)
    })
    .await
}

/// Vector stores under `/vector_stores` and the `/indexes` alias, with their files and search.
fn vector_stores_routes<A: ApiAuthentication + 'static>(prefix: &str) -> Router<Arc<Http<A>>> {
    ["/vector_stores", "/indexes"]
        .into_iter()
        .fold(Router::new(), |router, base| {
            router.merge(vector_stores_family::<A>(prefix, base))
        })
}

fn vector_stores_family<A: ApiAuthentication + 'static>(
    prefix: &str,
    base: &str,
) -> Router<Arc<Http<A>>> {
    let collection = leaked(prefix, base);
    let one = leaked(prefix, &format!("{base}/{{id}}"));
    let search = leaked(prefix, &format!("{base}/{{id}}/search"));
    let files = leaked(prefix, &format!("{base}/{{id}}/files"));
    let file = leaked(prefix, &format!("{base}/{{id}}/files/{{file}}"));
    let content = leaked(prefix, &format!("{base}/{{id}}/files/{{file}}/content"));
    Router::new()
        .route(
            collection,
            post(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve_vector_stores_placed(
                    http,
                    req,
                    collection,
                    |vs, p, body: litellm_protocol::vector_stores::CreateRequest, at| async move {
                        vs.create(&p, at.model()?, body).await
                    },
                )
            })
            .get(move |State(http): State<Arc<Http<A>>>, req: Request| {
                serve_vector_stores(http, req, collection, |vs, p, _: Empty, at| async move {
                    vs.list(&p, &at.list()?).await
                })
            }),
        )
        .route(
            one,
            get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve_vector_stores(http, req, one, move |vs, p, _: Empty, _| async move {
                        vs.get(&p, &id).await
                    })
                },
            )
            .post(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve_vector_stores(
                        http,
                        req,
                        one,
                        move |vs, p, body: litellm_protocol::vector_stores::UpdateRequest, _| async move {
                            vs.update(&p, &id, body).await
                        },
                    )
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve_vector_stores(http, req, one, move |vs, p, _: Empty, _| async move {
                        vs.delete(&p, &id).await
                    })
                },
            ),
        )
        .route(
            search,
            post(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve_vector_stores(
                        http,
                        req,
                        search,
                        move |vs, p, body: litellm_protocol::vector_stores::SearchRequest, _| async move {
                            vs.search(&p, &id, body).await
                        },
                    )
                },
            ),
        )
        .route(
            files,
            post(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve_vector_stores(
                        http,
                        req,
                        files,
                        move |vs, p, body: litellm_protocol::vector_stores::CreateFileRequest, _| async move {
                            vs.attach(&p, &id, body).await
                        },
                    )
                },
            )
            .get(
                move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
                    serve_vector_stores(http, req, files, move |vs, p, _: Empty, at| async move {
                        vs.list_files(&p, &id, &at.list()?).await
                    })
                },
            ),
        )
        .route(
            file,
            get(
                move |State(http): State<Arc<Http<A>>>,
                      Path((id, file_id)): Path<(String, String)>,
                      req: Request| {
                    serve_vector_stores(http, req, file, move |vs, p, _: Empty, _| async move {
                        vs.get_file(&p, &id, &file_id).await
                    })
                },
            )
            .post(
                move |State(http): State<Arc<Http<A>>>,
                      Path((id, file_id)): Path<(String, String)>,
                      req: Request| {
                    serve_vector_stores(
                        http,
                        req,
                        file,
                        move |vs, p, body: litellm_protocol::vector_stores::UpdateFileRequest, _| async move {
                            vs.update_file(&p, &id, &file_id, body).await
                        },
                    )
                },
            )
            .delete(
                move |State(http): State<Arc<Http<A>>>,
                      Path((id, file_id)): Path<(String, String)>,
                      req: Request| {
                    serve_vector_stores(http, req, file, move |vs, p, _: Empty, _| async move {
                        vs.delete_file(&p, &id, &file_id).await
                    })
                },
            ),
        )
        .route(
            content,
            get(
                move |State(http): State<Arc<Http<A>>>,
                      Path((id, file_id)): Path<(String, String)>,
                      req: Request| async move {
                    let disposition = download_disposition(&file_id);
                    let answer =
                        serve_vector_stores(http, req, content, move |vs, p, _: Empty, _| async move {
                            vs.file_content(&p, &id, &file_id).await
                        })
                        .await;
                    with_download_headers(answer, disposition)
                },
            ),
        )
}

/// `Content-Disposition` of a file content answer, as the reference's `safe_download_headers`:
/// an attachment named after the file id without quotes, backslashes or line breaks.
fn download_disposition(file_id: &str) -> Option<HeaderValue> {
    let name: String = file_id
        .chars()
        .filter(|c| !matches!(c, '"' | '\\' | '\r' | '\n'))
        .collect();
    let name = match name.trim() {
        "" => "download",
        trimmed => trimmed,
    };
    HeaderValue::from_str(&format!("attachment; filename=\"{name}\"")).ok()
}

/// A successful file content answer carries the download headers of the reference
/// (`Content-Disposition`, `X-Content-Type-Options: nosniff`); a refusal is left as it is.
fn with_download_headers(mut answer: Response, disposition: Option<HeaderValue>) -> Response {
    if answer.status() != StatusCode::OK {
        return answer;
    }
    let headers = answer.headers_mut();
    if let Some(disposition) = disposition {
        headers.insert(header::CONTENT_DISPOSITION, disposition);
    }
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    answer
}

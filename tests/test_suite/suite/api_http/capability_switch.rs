//! The endpoint family switch: which paths belong to which family, and that the gate refuses a
//! switched-off family before the handler runs while every other path is served.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use axum::routing::{any, post};
use litellm_api_http::capability_switch::{EndpointFamily, family_of, gate};
use litellm_api_http::data_plane_openapi::data_plane_document;
use tower::ServiceExt;

#[test]
fn every_path_form_of_a_family_maps_to_it_and_other_paths_to_none() {
    use EndpointFamily::*;
    let cases = [
        ("/v1/chat/completions", Some(Chat)),
        ("/chat/completions", Some(Chat)),
        ("/openai/deployments/gpt/chat/completions", Some(Chat)),
        ("/engines/gpt/chat/completions", Some(Chat)),
        ("/openai/v1/chat/completions", Some(Chat)),
        ("/v1/completions", Some(Completions)),
        ("/engines/gpt/completions", Some(Completions)),
        ("/v1/messages", Some(Messages)),
        ("/v1/messages/count_tokens", Some(Messages)),
        ("/v1/embeddings", Some(Embeddings)),
        ("/embeddings", Some(Embeddings)),
        ("/openai/deployments/e/embeddings", Some(Embeddings)),
        ("/v1/responses", Some(Responses)),
        ("/responses/resp_1", Some(Responses)),
        ("/v1/realtime", Some(Realtime)),
        ("/v1/files/file_1/content", Some(Files)),
        ("/v1/batches", Some(Batches)),
        ("/v1/fine_tuning/jobs", Some(FineTuning)),
        ("/v1/images/generations", Some(Images)),
        ("/v1/audio/speech", Some(Audio)),
        ("/v1/videos", Some(Videos)),
        ("/v1/moderations", Some(Moderations)),
        ("/v1/rerank", Some(Rerank)),
        ("/v2/rerank", Some(Rerank)),
        ("/v1/ocr", Some(Ocr)),
        ("/v1/assistants", Some(Assistants)),
        ("/threads/t_1/messages", Some(Assistants)),
        ("/v1/search/web", Some(Search)),
        ("/v1/vector_stores/vs_1/search", Some(VectorStores)),
        ("/openai/v1/indexes", Some(VectorStores)),
        ("/containers/c_1/files", Some(Containers)),
        ("/v1/evals/e_1/runs", Some(Evals)),
        ("/v1/skills/s_1/archive", Some(Skills)),
        ("/.well-known/skills/index.json", Some(Skills)),
        ("/.well-known/agent-skills/index.json", Some(Skills)),
        ("/v1beta/models/gemini:generateContent", Some(Gemini)),
        ("/models/gemini:countTokens", Some(Gemini)),
        ("/models/gemini:streamGenerateContent", Some(Gemini)),
        ("/v1beta/interactions/i_1", Some(Gemini)),
        ("/v1beta/agents/agent_1/versions", Some(Gemini)),
        ("/a2a/agent_1/message/send", Some(A2a)),
        ("/v1/a2a/agent_1/message/send", Some(A2a)),
        ("/v1/agents", Some(A2a)),
        ("/v1/live/sessions", Some(Realtime)),
        ("/vertex_ai/live", Some(Realtime)),
        ("/anthropic/v1/files/file_1", Some(Files)),
        ("/openai/v1/batches/batch_1/cancel", Some(Batches)),
        ("/azure/v1/batches", Some(Batches)),
        ("/harness/v1/chat/completions", Some(Chat)),
        ("/harness/v1/models", None),
        (
            "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/m:predict",
            None,
        ),
        ("/anthropic/v1/messages", None),
        ("/pt/echo/hello", None),
        ("/v1/models", None),
        ("/models", None),
        ("/v1/models/gpt", None),
        ("/health/ready", None),
        ("/admin/v1/keys", None),
        ("/v1/utils/token_counter", None),
        ("/", None),
        ("", None),
    ];
    for (path, family) in cases {
        assert_eq!(family_of(path), family, "{path}");
    }
}

#[test]
fn configuration_names_are_the_closed_set_and_round_trip() {
    let all: BTreeSet<EndpointFamily> = serde_json::from_str(
        r#"["chat","completions","messages","embeddings","responses","realtime","files","batches",
            "fine_tuning","images","audio","videos","moderations","rerank","ocr","assistants","search",
            "vector_stores","containers","evals","skills","gemini","a2a","passthrough"]"#,
    )
    .unwrap();
    assert_eq!(all, BTreeSet::from(EndpointFamily::ALL));
    assert_eq!(all.len(), 24);
    for family in &all {
        let quoted = format!("\"{}\"", family.name());
        assert_eq!(
            serde_json::from_str::<EndpointFamily>(&quoted).unwrap(),
            *family
        );
    }
    assert!(serde_json::from_str::<EndpointFamily>("\"chats\"").is_err());
}

async fn call(app: &Router, path: &str) -> (StatusCode, String) {
    let reply = app
        .clone()
        .oneshot(Request::post(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = reply.status();
    let body = to_bytes(reply.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

async fn served(reached: Arc<AtomicUsize>) -> &'static str {
    reached.fetch_add(1, Ordering::SeqCst);
    "served"
}

#[tokio::test]
async fn a_switched_off_family_is_refused_before_its_handler_and_the_rest_is_served() {
    let reached = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route(
            "/v1/embeddings",
            post({
                let reached = Arc::clone(&reached);
                move || served(reached)
            }),
        )
        .route(
            "/v1/chat/completions",
            post({
                let reached = Arc::clone(&reached);
                move || served(reached)
            }),
        )
        .layer(axum::middleware::from_fn_with_state(
            Arc::new(BTreeSet::from([EndpointFamily::Embeddings])),
            gate,
        ));
    let (status, body) = call(&app, "/v1/embeddings").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["error"]["code"], "capability_disabled");
    assert_eq!(reached.load(Ordering::SeqCst), 0, "the handler ran");
    let (status, body) = call(&app, "/v1/chat/completions").await;
    assert_eq!((status, body.as_str()), (StatusCode::OK, "served"));
    assert_eq!(reached.load(Ordering::SeqCst), 1);
}

/// Every operation of the served data-plane table (`data_plane_document`, which the
/// route-coverage test of `api_http::openapi_doc` keeps equal to the routers): the path as the
/// router spells it and the tag of its operation.
fn served_table() -> Vec<(String, String)> {
    let doc: serde_json::Value = serde_json::from_str(&data_plane_document().unwrap()).unwrap();
    let mut table = Vec::new();
    for (path, item) in doc["paths"].as_object().unwrap() {
        for operation in item.as_object().unwrap().values() {
            let tag = operation["tags"][0].as_str().unwrap_or_default();
            table.push((path.clone(), tag.to_owned()));
        }
    }
    assert!(
        table.len() > 200,
        "the table has {} operations",
        table.len()
    );
    table
}

/// A request path for a table path: every `{parameter}` becomes a plain segment.
fn concrete(path: &str) -> String {
    path.split('/')
        .map(|segment| {
            if segment.starts_with('{') {
                "x"
            } else {
                segment
            }
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Tags of the table whose routes are not endpoint families. Each is a surface the design's list
/// of switchable capabilities (design line 7292) does not name; a route that is in neither this
/// list nor a family fails `every_route_of_the_served_table_belongs_to_a_family_or_is_listed`.
const NOT_FAMILIES: &[(&str, &str)] = &[
    (
        "oauth",
        "identity: switching it off would lock every client out",
    ),
    (
        "auth",
        "identity: switching it off would lock the console out",
    ),
    ("onboarding", "identity: the first-run token claim"),
    (
        "operations",
        "health and metrics: an orchestrator needs them to judge the instance",
    ),
    ("mcp", "no switch ruled (register open item)"),
    ("mcp-rest", "no switch ruled (register open item)"),
    ("mcp-registry", "own switch: mcp.public_registry.enabled"),
    ("decisions", "no switch ruled (register open item)"),
    ("memory", "no switch ruled (register open item)"),
    ("traces", "no switch ruled (register open item)"),
    ("workflows", "no switch ruled (register open item)"),
    ("harness", "no switch ruled (register open item)"),
    ("guardrails", "own switch: [guardrails] enabled"),
    ("sessions", "no switch ruled (register open item)"),
    (
        "claude-code-gateway",
        "no switch ruled (register open item)",
    ),
    ("compliance", "no switch ruled (register open item)"),
    (
        "provider-passthrough",
        "the passthrough family, refused by `passthrough::intercept` through `is_off`: the \
         provider prefix is not a family segment",
    ),
    (
        "ui-plugins",
        "browser plugin surface of the console: no switch ruled (register open item)",
    ),
    (
        "console",
        "public metadata the console and the model hub read: no switch ruled (register open item)",
    ),
];

/// The routes of the `inference` and `media` tags that are not endpoint families: the model list,
/// the utility routes, the client event log and the RAG routes (no switch ruled, register open
/// item).
const NOT_FAMILY_PATHS: &[&str] = &[
    "/v1/models",
    "/utils/",
    "/v1/utils/",
    "/api/event_logging/",
    "/harness/v1/models",
    "/rag/",
    "/v1/rag/",
];

#[test]
fn every_route_of_the_served_table_belongs_to_a_family_or_is_listed() {
    let table = served_table();
    let mut unclassified = Vec::new();
    let mut seen_tags = BTreeSet::new();
    let mut families = BTreeSet::new();
    for (path, tag) in &table {
        seen_tags.insert(tag.as_str());
        match family_of(path) {
            Some(family) => {
                assert!(
                    NOT_FAMILIES.iter().all(|(listed, _)| listed != tag),
                    "{path} maps to {family:?} but its tag {tag} is listed as not a family"
                );
                families.insert(family);
            }
            None if NOT_FAMILIES.iter().any(|(listed, _)| listed == tag) => {}
            None if matches!(tag.as_str(), "inference" | "media")
                && NOT_FAMILY_PATHS
                    .iter()
                    .any(|prefix| path.starts_with(prefix)) => {}
            None => unclassified.push(format!("{path} (tag {tag})")),
        }
    }
    assert!(
        unclassified.is_empty(),
        "routes of no family and not listed as exempt: {unclassified:#?}"
    );
    for (tag, _) in NOT_FAMILIES {
        assert!(seen_tags.contains(tag), "the exempt tag {tag} has no route");
    }
    for family in EndpointFamily::ALL {
        // Registered passthrough endpoints are operator data: no path of the table names them.
        if family != EndpointFamily::Passthrough {
            assert!(
                families.contains(&family),
                "no route of the table is {family:?}"
            );
        }
    }
}

/// A gate with only `family` switched off in front of a handler that answers every path: the
/// refused paths must be exactly those of the table the `expected` predicate (written from the
/// table's tags, not from `family_of`) names, and every other path must be served.
async fn refuses_exactly(family: EndpointFamily, expected: impl Fn(&str, &str) -> bool) {
    let reached = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route(
            "/{*rest}",
            any({
                let reached = Arc::clone(&reached);
                move || served(reached)
            }),
        )
        .layer(axum::middleware::from_fn_with_state(
            Arc::new(BTreeSet::from([family])),
            gate,
        ));
    let mut refused = 0usize;
    for (path, tag) in served_table() {
        let before = reached.load(Ordering::SeqCst);
        let (status, body) = call(&app, &concrete(&path)).await;
        if expected(&path, &tag) {
            refused += 1;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}: {body}");
            let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!(parsed["error"]["code"], "capability_disabled", "{path}");
            assert_eq!(
                reached.load(Ordering::SeqCst),
                before,
                "{path} reached its handler"
            );
        } else {
            assert_eq!(
                (status, body.as_str()),
                (StatusCode::OK, "served"),
                "{path} was refused by the {family:?} switch"
            );
            assert_eq!(reached.load(Ordering::SeqCst), before + 1, "{path}");
        }
    }
    assert!(refused > 0, "the table has no route of {family:?}");
}

#[tokio::test]
async fn switching_vector_stores_off_refuses_every_vector_store_and_index_route() {
    refuses_exactly(EndpointFamily::VectorStores, |_, tag| {
        tag == "vector_stores"
    })
    .await;
}

#[tokio::test]
async fn switching_containers_off_refuses_every_container_route() {
    refuses_exactly(EndpointFamily::Containers, |_, tag| tag == "containers").await;
}

#[tokio::test]
async fn switching_evals_off_refuses_every_eval_route() {
    refuses_exactly(EndpointFamily::Evals, |_, tag| tag == "evals").await;
}

#[tokio::test]
async fn switching_skills_off_refuses_the_skill_routes_and_the_well_known_index() {
    refuses_exactly(EndpointFamily::Skills, |_, tag| tag == "skills").await;
}

#[tokio::test]
async fn switching_gemini_native_off_refuses_the_v1beta_and_unprefixed_model_routes() {
    refuses_exactly(EndpointFamily::Gemini, |path, _| {
        path.starts_with("/v1beta/") || path.starts_with("/models/")
    })
    .await;
}

#[tokio::test]
async fn switching_a2a_off_refuses_the_agent_card_the_message_routes_and_the_agent_list() {
    refuses_exactly(EndpointFamily::A2a, |_, tag| tag == "agents").await;
}

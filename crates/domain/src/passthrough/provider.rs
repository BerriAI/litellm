//! The built-in provider passthrough routes (design §8.18.9, UD-28): a closed table of the
//! provider handlers the gateway serves under `/{provider}/{path}`, the methods each serves and the
//! request headers each declares as part of its protocol.

use super::headers::ProviderHeaderDecl;
use super::route::{HttpMethod, PassthroughRoute, RouteError};
use super::usage::Handler;

const ALL_METHODS: [HttpMethod; 5] = HttpMethod::DEFAULT;
const GET_POST: [HttpMethod; 2] = [HttpMethod::Get, HttpMethod::Post];
const POST: [HttpMethod; 1] = [HttpMethod::Post];

/// The path prefixes a handler is served under; empty for a handler whose legacy routes are
/// WebSocket only.
pub fn prefixes(handler: Handler) -> &'static [&'static str] {
    match handler {
        Handler::Anthropic => &["/anthropic"],
        Handler::Assembly => &["/assemblyai", "/eu.assemblyai"],
        Handler::AzureSpeech => &["/azure_speech"],
        Handler::Bespoke => &["/bespoke"],
        Handler::Cohere => &["/cohere"],
        Handler::ComprehendMedical => &["/comprehendmedical"],
        Handler::Cursor => &["/cursor"],
        Handler::DeepgramListen | Handler::VertexAiLive => &[],
        Handler::EuJev => &["/eu_jev"],
        Handler::FalAi => &["/fal_ai"],
        Handler::Gemini => &["/gemini"],
        Handler::Laya => &["/laya"],
        Handler::Openai => &["/openai"],
        Handler::Tinyfish => &["/tinyfish"],
        Handler::Transcribe => &["/transcribe"],
        Handler::Vertex => &["/vertex_ai", "/vertex-ai"],
    }
}

/// The one path below its prefix a handler serves; `None` for a handler that serves everything
/// below the prefix.
pub fn exact_path(handler: Handler) -> Option<&'static str> {
    match handler {
        Handler::Bespoke | Handler::EuJev | Handler::Laya => Some("/v1/systemone"),
        _ => None,
    }
}

pub fn methods(handler: Handler) -> &'static [HttpMethod] {
    match handler {
        Handler::Bespoke | Handler::EuJev | Handler::Laya => &POST,
        Handler::Tinyfish => &GET_POST,
        _ => &ALL_METHODS,
    }
}

/// The request headers the provider's own protocol needs beyond the content headers. Credentials,
/// billing-project and routing headers are never among them.
pub fn headers(handler: Handler) -> ProviderHeaderDecl {
    match handler {
        Handler::Anthropic => {
            ProviderHeaderDecl::new(&["anthropic-version", "anthropic-beta"], &[])
        }
        Handler::Openai => ProviderHeaderDecl::new(&["openai-beta"], &[]),
        Handler::Gemini => ProviderHeaderDecl::new(&[], &["x-goog-upload-"]),
        Handler::AzureSpeech => ProviderHeaderDecl::new(&["x-microsoft-outputformat"], &[]),
        Handler::Transcribe | Handler::ComprehendMedical => {
            ProviderHeaderDecl::new(&["x-amz-target"], &[])
        }
        Handler::Assembly
        | Handler::Bespoke
        | Handler::Cohere
        | Handler::Cursor
        | Handler::DeepgramListen
        | Handler::EuJev
        | Handler::FalAi
        | Handler::Laya
        | Handler::Tinyfish
        | Handler::VertexAiLive
        | Handler::Vertex => ProviderHeaderDecl::default(),
    }
}

/// The built-in wildcard route of every prefix, for the route table.
pub fn routes() -> Result<Vec<PassthroughRoute>, RouteError> {
    Handler::ALL
        .into_iter()
        .flat_map(|handler| {
            prefixes(handler)
                .iter()
                .map(move |prefix| match exact_path(handler) {
                    Some(exact) => PassthroughRoute::builtin(
                        &format!("{prefix}{exact}"),
                        methods(handler),
                        false,
                    ),
                    None => PassthroughRoute::builtin(prefix, methods(handler), true),
                })
        })
        .collect()
}

/// The handler and prefix a request path belongs to: the prefix must be followed by `/` and
/// something below it.
pub fn route_of(path: &str) -> Option<(Handler, &'static str)> {
    Handler::ALL.into_iter().find_map(|handler| {
        prefixes(handler)
            .iter()
            .find(|prefix| {
                path.strip_prefix(**prefix)
                    .is_some_and(|rest| match exact_path(handler) {
                        Some(exact) => rest == exact,
                        None => rest.len() > 1 && rest.starts_with('/'),
                    })
            })
            .map(|prefix| (handler, *prefix))
    })
}

/// The handler a route prefix belongs to.
pub fn handler_of_prefix(prefix: &str) -> Option<Handler> {
    Handler::ALL
        .into_iter()
        .find(|handler| prefixes(*handler).contains(&prefix))
}

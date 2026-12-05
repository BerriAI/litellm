//! The built-in provider passthrough routes (design §8.18.9, UD-28): a closed table of the
//! provider handlers the gateway serves under `/{provider}/{path}`, the methods each serves and the
//! request headers each declares as part of its protocol.

use std::collections::BTreeSet;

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
        Handler::Azure => &["/azure"],
        Handler::AzureAi => &["/azure_ai"],
        Handler::Bedrock => &["/bedrock"],
        Handler::Mistral => &["/mistral"],
        Handler::NvidiaNim => &["/nvidia_nim"],
        Handler::Openrouter => &["/openrouter"],
        Handler::Vllm => &["/vllm"],
        Handler::Watsonx => &["/watsonx"],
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
/// billing-project and routing headers are never among them. The cloud provider routes declare
/// none: their `api-key`, `authorization` and `x-amz-*` headers are the gateway's own (a client
/// `x-amz-*` header would be signed under the deployment's identity).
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
        | Handler::Vertex
        | Handler::Azure
        | Handler::AzureAi
        | Handler::Bedrock
        | Handler::Mistral
        | Handler::NvidiaNim
        | Handler::Openrouter
        | Handler::Vllm
        | Handler::Watsonx => ProviderHeaderDecl::default(),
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

/// The `api-version` an Azure deployment that names none calls with.
pub const AZURE_DEFAULT_API_VERSION: &str = "2025-02-01-preview";
/// Deployment parameter of Azure and watsonx: the API version the call is made with.
pub const PARAM_API_VERSION: &str = "api_version";
/// The `version` a watsonx deployment that names none calls with.
pub const WATSONX_DEFAULT_API_VERSION: &str = "2024-03-13";
/// Deployment parameter of watsonx: the watsonx.ai project the call is made in.
pub const PARAM_PROJECT_ID: &str = "project_id";
/// Deployment parameter of watsonx: the deployment space the call is made in, used when no project
/// is named.
pub const PARAM_SPACE_ID: &str = "space_id";
/// Deployment parameter of AWS: the signing region.
pub const PARAM_REGION: &str = "region";
/// The query parameter that carries an Azure call's API version.
pub const AZURE_API_VERSION_QUERY: &str = "api-version";
/// The query parameter that carries a watsonx call's API version.
pub const WATSONX_VERSION_QUERY: &str = "version";

/// The `api-version` an Azure call uses (design A.3.13.4): the deployment's own when the client
/// names none, the client's when the deployment lists it in `client_api_versions`; `None` when the
/// client names one the deployment does not list.
pub fn chosen_api_version<'a>(
    deployment: &'a str,
    requested: Option<&'a str>,
    allowed: &BTreeSet<String>,
) -> Option<&'a str> {
    match requested {
        None => Some(deployment),
        Some(version) if allowed.contains(version) => Some(version),
        Some(_) => None,
    }
}

/// The actions of the Bedrock runtime model routes (`/model/{modelId}/{action}`, the legacy
/// `BEDROCK_ENDPOINT_ACTIONS`).
const BEDROCK_ACTIONS: [&str; 6] = [
    "invoke",
    "invoke-with-response-stream",
    "converse",
    "converse-stream",
    "count_tokens",
    "count-tokens",
];

/// The name of the Azure deployment an Azure path addresses: the segment after a bounded
/// `openai/deployments/` (the legacy `AZURE_DEPLOYMENT_SEGMENT`).
pub fn azure_deployment(path: &str) -> Option<String> {
    let segments: Vec<&str> = path.split('/').collect();
    azure_deployment_at(&segments)
        .and_then(|at| segments.get(at))
        .map(|name| (*name).to_owned())
}

/// The index of the deployment segment: the non-empty one after the first `openai/deployments/`.
fn azure_deployment_at(segments: &[&str]) -> Option<usize> {
    segments
        .windows(3)
        .position(|w| w.first() == Some(&"openai") && w.get(1) == Some(&"deployments"))
        .map(|at| at + 2)
        .filter(|at| segments.get(*at).is_some_and(|name| !name.is_empty()))
}

/// The Azure path with the deployment segment [`azure_deployment`] reads replaced by `name`.
pub fn azure_path_with(path: &str, name: &str) -> Option<String> {
    let mut segments: Vec<&str> = path.split('/').collect();
    let at = azure_deployment_at(&segments)?;
    *segments.get_mut(at)? = name;
    Some(segments.join("/"))
}

/// Whether `name` can be an Azure deployment path segment: ASCII letters, digits, `-`, `_` and
/// `.`.
pub fn valid_azure_deployment(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// The range of segments of a Bedrock runtime path that hold the model: those between `model`
/// and the action. A path without both is not a model route.
fn bedrock_model_span(segments: &[&str]) -> Option<(usize, usize)> {
    let start = segments.iter().position(|s| *s == "model")? + 1;
    let end = start
        + segments
            .get(start..)?
            .iter()
            .position(|s| BEDROCK_ACTIONS.contains(s))?;
    (end > start).then_some((start, end))
}

/// The model a Bedrock runtime path names (`/model/{modelId}/{action}`, the legacy
/// `extract_model_from_bedrock_endpoint`): the segments between `model` and the action,
/// percent-decoded and joined by `/` (an ARN with a `/` is one encoded segment or several plain
/// ones). An empty segment, a decoded control character and a path without an action name no
/// model.
pub fn bedrock_model(path: &str) -> Option<String> {
    let segments: Vec<&str> = path.split('/').collect();
    let (start, end) = bedrock_model_span(&segments)?;
    let decoded: Option<Vec<String>> = segments
        .get(start..end)?
        .iter()
        .map(|segment| {
            crate::identity::session::percent_decode(segment)
                .filter(|s| !s.is_empty() && !s.chars().any(char::is_control))
        })
        .collect();
    Some(decoded?.join("/"))
}

/// The Bedrock runtime path with the model segments replaced by `model` as one segment, every
/// byte outside the unreserved set percent-encoded (as the AWS SDK encodes a model id or ARN).
pub fn bedrock_path_with(path: &str, model: &str) -> Option<String> {
    let segments: Vec<&str> = path.split('/').collect();
    let (start, end) = bedrock_model_span(&segments)?;
    let encoded: String = model
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                char::from(byte).to_string()
            }
            other => format!("%{other:02X}"),
        })
        .collect();
    let head = segments.get(..start)?.join("/");
    let tail = segments.get(end..)?.join("/");
    Some(format!("{head}/{encoded}/{tail}"))
}

/// Whether `region` can be a signing region: `^[a-z0-9-]{1,32}$`.
pub fn valid_region(region: &str) -> bool {
    (1..=32).contains(&region.len())
        && region
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// The region of an official Bedrock runtime host, `bedrock-runtime[-fips].{region}.amazonaws.com`
/// (or `.com.cn`); `None` for any other host.
pub fn bedrock_host_region(host: &str) -> Option<&str> {
    let mut labels = host.split('.');
    let service = labels.next()?;
    if !["bedrock-runtime", "bedrock-runtime-fips"].contains(&service) {
        return None;
    }
    let region = labels.next().filter(|region| valid_region(region))?;
    match labels.collect::<Vec<_>>().as_slice() {
        ["amazonaws", "com"] | ["amazonaws", "com", "cn"] => Some(region),
        _ => None,
    }
}

/// The NVIDIA NIM model group a path names: its first segment below the prefix
/// (`/nvidia_nim/{model_group}/v1/infer`, the legacy `nvidia_nim_model_group_in_path`). A group is
/// one segment: a name with a `/` cannot be addressed.
pub fn nvidia_nim_group(path: &str) -> Option<String> {
    let rest = prefixes(Handler::NvidiaNim)
        .iter()
        .find_map(|prefix| path.strip_prefix(prefix))
        .unwrap_or(path);
    let mut segments = rest.strip_prefix('/').unwrap_or(rest).split('/');
    let group = segments.next().filter(|group| !group.is_empty())?;
    segments.next()?;
    Some(group.to_owned())
}

/// Whether a handler is one of the cloud provider routes (user ruling 45 of 2026-12-05): its
/// deployment's credential is resolved by the deployment provider's own rules (an Azure AD token,
/// SigV4, an IBM IAM token or the provider's key format), the model the request names is replaced
/// by the deployment's upstream model, and a request the catalog cannot price is refused.
pub fn takes_deployment_credential(handler: Handler) -> bool {
    matches!(
        handler,
        Handler::Azure
            | Handler::AzureAi
            | Handler::Bedrock
            | Handler::Mistral
            | Handler::NvidiaNim
            | Handler::Openrouter
            | Handler::Vllm
            | Handler::Watsonx
    )
}

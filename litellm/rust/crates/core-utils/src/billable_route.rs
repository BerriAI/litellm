//! `classify_billable_request`: which requests count toward the gateway request totals
//! (`LiteLLM_DailyGatewayRequests`), and the route each one counts under. The proxy's
//! `BillableRequestMetricsMiddleware` and the gateway's request volume middleware both classify
//! through here, so the two sides of a gateway in front of Python cannot drift.
//!
//! The route is taken from a closed list rather than the raw path, so the tables stay bounded.
//! Billing is a deliberate lower bound on SpendLogs rows: when this list and the proxy's routes
//! disagree, a request goes uncounted, never counted twice.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, strum::IntoStaticStr)]
pub enum Category {
    #[strum(serialize = "llm")]
    Llm,
    #[strum(serialize = "mcp")]
    Mcp,
    #[strum(serialize = "a2a")]
    A2a,
}

/// The POST inference surface that writes a SpendLogs row on success, matched by suffix. A longer
/// suffix comes before a shorter one it ends with, e.g. `/chat/completions` before `/completions`.
const LLM_ROUTE_SUFFIXES: [&str; 20] = [
    "/chat/completions",
    "/completions",
    "/embeddings",
    "/responses",
    "/rerank",
    "/moderations",
    "/images/generations",
    "/images/edits",
    "/images/variations",
    "/audio/transcriptions",
    "/audio/translations",
    "/audio/speech",
    "/videos",
    // `/v1/videos/{id}/remix`.
    "/remix",
    "/ocr",
    // `/v1/search` and `/v1/vector_stores/{id}/search`.
    "/search",
    "/rag/query",
    "/rag/ingest",
    // Gemini-native `/v1beta/models/{model}:generateContent`.
    ":generateContent",
    ":streamGenerateContent",
];

/// Exact paths only: a suffix match would also catch resources that share the ending, e.g. the
/// OpenAI Assistants route `/v1/threads/{id}/messages`, which writes no SpendLogs row.
const LLM_ROUTE_EXACT: [&str; 7] = [
    "/v1/messages",
    // Google Interactions create; `/{id}` reads and `/cancel` do not match.
    "/interactions",
    "/v1/interactions",
    "/v1beta/interactions",
    // AWS-SDK-shaped pass-through: the operation rides in the `X-Amz-Target` header.
    "/comprehendmedical",
    "/transcribe",
    "/eu_jev/v1/systemone",
];

/// Counts only an index search, `/opensearch/{index}/_search`, never document writes or lookups.
const OPENSEARCH: &str = "/opensearch";
const TOKEN_COUNT_SEGMENTS: [&str; 2] = ["count_tokens", "count-tokens"];
const TOKEN_COUNT_ACTION: &str = "countTokens";
const RESPONSES_INPUT_TOKENS: &str = "/responses/input_tokens";

/// `LiteLLMRoutes.mapped_pass_through_routes` without `/langfuse`, which forwards observability
/// traffic rather than inference, and `/opensearch`, which counts only an index search. A path
/// below one of these counts under the prefix unless it calls a management API. The proxy's tests
/// check this list against the enum.
pub const PASSTHROUGH_PREFIXES: [&str; 30] = [
    "/backend-api/codex",
    "/bedrock",
    "/comprehendmedical",
    "/azure_speech",
    "/transcribe",
    "/vertex-ai",
    "/vertex_ai",
    "/cohere",
    "/cursor",
    "/cursor-cli",
    "/gemini",
    "/anthropic",
    "/azure",
    "/azure_ai",
    "/openai",
    "/openai_passthrough",
    "/assemblyai",
    "/eu.assemblyai",
    "/tinyfish",
    "/vllm",
    "/mistral",
    "/laya",
    "/bespoke",
    "/openrouter",
    "/milvus",
    "/gigachat",
    "/watsonx",
    "/nvidia_nim",
    "/deepgram",
    "/fal_ai",
];

/// The management APIs of the providers behind the pass-through prefixes (batches, files, vector
/// stores and other hosted search indexes, fine-tuning and training jobs, context caches, and
/// skills), each matched from a resource position. Like `/v1/files`, `/v1/batches`,
/// `/v1/fine_tuning/jobs`, and `/v1/vector_stores`, they manage work rather than run it, so they
/// never count.
const MANAGEMENT_APIS: [&[&str]; 24] = [
    &["files"],
    &["uploads"],
    // AssemblyAI's audio upload, `/v2/upload`.
    &["upload"],
    &["batches"],
    // `fine_tuning/alpha/graders/run` can call a model, so only jobs and checkpoints are listed.
    &["fine_tuning", "jobs"],
    &["fine_tuning", "checkpoints"],
    &["vector_stores"],
    &["containers"],
    &["messages", "batches"],
    &["skills"],
    &["batch", "jobs"],
    &["libraries"],
    &["cachedContents"],
    &["fileSearchStores"],
    &["datasets"],
    &["embed-jobs"],
    &["finetuning"],
    &["batchPredictionJobs"],
    &["tuningJobs"],
    &["customJobs"],
    &["hyperparameterTuningJobs"],
    &["ragCorpora"],
    &["fine_tunings"],
    &["deployment_jobs"],
];
/// A provider API's resources sit right below its version (`v1`, `v1beta`, `v3.2`), Azure's
/// `openai`, or Gemini's OpenAI-compatible `v1beta/openai`, or right below the first Vertex
/// `projects/{project}/locations/{location}`. Matching only there keeps a model, deployment,
/// project, or location the caller names (`/watsonx/ml/v1/deployments/files/text/generation`) from
/// reading as a resource, and the Vertex pass-through replaces the project and location ids, so
/// neither may move where the resource sits.
const OPENAI_ROOT: &str = "openai";
const VERTEX_PROJECTS: &str = "projects";
const VERTEX_LOCATIONS: &str = "locations";
/// These pass-throughs fill in the root when the path has none (OpenAI adds `/v1`, Vertex adds
/// `v1/projects/{project}/locations/{location}`), so `/openai_passthrough/files` is `/v1/files` and
/// `/vertex_ai/cachedContents` a cache create upstream.
const PREFIXES_THAT_FILL_IN_THE_ROOT: [&str; 4] =
    ["/openai", "/openai_passthrough", "/vertex_ai", "/vertex-ai"];
/// The Bedrock pass-through reaches only the runtime and agent runtime APIs, where a model alias
/// (`model/{alias}/converse`) may hold any segment, so only a batch job create or stop, which it
/// answers with a 400 before AWS, reads as a management call there.
const BEDROCK: &str = "/bedrock";
const BEDROCK_BATCH_JOB: &str = "model-invocation-job";
const BEDROCK_BATCH_JOB_STOP: &str = "stop";
/// Gemini's batch creates, `models/{model}:batchGenerateContent` and `:asyncBatchEmbedContent`.
const GEMINI_BATCH_METHODS: [&str; 2] = ["batchGenerateContent", "asyncBatchEmbedContent"];
/// `/openai_passthrough/{endpoint:path}` is registered ahead of `/{provider}/v1/files` and
/// `/{provider}/v1/batches`, so its file and batch calls are pass-through calls, read like any other.
const PASSTHROUGH_AHEAD_OF_PROVIDER_SCOPED_ROUTES: &str = "openai_passthrough";
const NATIVE_BATCH_CANCEL_PREFIX: &str = "v1/batches/";
const NATIVE_BATCH_CANCEL_SUFFIX: &str = "/cancel";

const MCP_MANAGEMENT_PREFIX: &str = "/v1/mcp";
/// The REST wrapper's tool call executes a tool and logs like the `/mcp` transport; its list and
/// test siblings do not count.
const MCP_REST_TOOL_CALL: &str = "/mcp-rest/tools/call";
/// Only `message/send` on a path counts: the bare `/a2a/{agent_id}` route carries its JSON-RPC
/// method in the body, where task RPCs that write no SpendLogs row ride too.
const A2A_INVOKE_SUFFIX: &str = "/message/send";
const A2A_TRANSPORT_PREFIXES: [&str; 2] = ["/v1/a2a/", "/a2a/"];

/// `path` past `prefix` and the slash after it.
fn below<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
    path.strip_prefix(prefix)?.strip_prefix('/')
}

fn is_segment(text: &str) -> bool {
    !text.is_empty() && !text.contains('/')
}

/// `/(?:toolset/)?[^/]+/mcp` matched whole.
fn is_dynamic_mcp_transport(path: &str) -> bool {
    path.strip_prefix('/')
        .and_then(|path| path.strip_suffix("/mcp"))
        .is_some_and(|server| {
            is_segment(server) || server.strip_prefix("toolset/").is_some_and(is_segment)
        })
}

/// Matched on the raw path like the router does, so a trailing slash or a deeper path still
/// reaches the provider's pass-through route or the `/mcp` mount.
fn is_native_provider_scoped_file_or_batch_route(path: &str) -> bool {
    path.strip_prefix('/')
        .and_then(|path| path.split_once('/'))
        .is_some_and(|(provider, route)| {
            !provider.is_empty()
                && provider != PASSTHROUGH_AHEAD_OF_PROVIDER_SCOPED_ROUTES
                && (route == "v1/files"
                    || route == "v1/batches"
                    || route
                        .strip_prefix(NATIVE_BATCH_CANCEL_PREFIX)
                        .and_then(|batch| batch.strip_suffix(NATIVE_BATCH_CANCEL_SUFFIX))
                        .is_some())
        })
}

fn is_plain_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~')
}

/// A pass-through decodes escapes, cuts at a `?` or `#`, resolves dot segments, and may read a first
/// segment with a `:`, or a leading `//`, as part of a URL before it forwards, so only a path made
/// of plain characters, with a `:` only in a last segment that is not also the first (Vertex and
/// Gemini methods), is read as a management call. Any other path may reach somewhere other than it
/// reads, and counts.
fn plain_parts(below_prefix: &str) -> Option<Vec<&str>> {
    let parts: Vec<&str> = below_prefix.split('/').collect();
    let (last, leading) = parts.split_last()?;
    let first = parts.first()?;
    let plain = !first.is_empty()
        && !first.contains(':')
        && leading.iter().all(|part| part.chars().all(is_plain_char))
        && last.chars().all(|c| c == ':' || is_plain_char(c))
        && !parts.iter().any(|part| matches!(*part, "." | ".."));
    plain.then(|| parts.into_iter().filter(|part| !part.is_empty()).collect())
}

/// `v1`, `v2`, `v3.2`, `v1beta`, `v1beta1`, `v1alpha`.
fn is_api_version(part: &str) -> bool {
    part.strip_prefix('v').is_some_and(|rest| {
        let number_end = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(rest.len());
        let (number, stage) = rest.split_at(number_end);
        let stage_number = stage
            .strip_prefix("alpha")
            .or_else(|| stage.strip_prefix("beta"))
            .unwrap_or(stage);
        number.starts_with(|c: char| c.is_ascii_digit())
            && stage_number.chars().all(|c| c.is_ascii_digit())
    })
}

fn vertex_resource_position(parts: &[&str]) -> Option<usize> {
    let projects = parts
        .iter()
        .take(2)
        .position(|part| *part == VERTEX_PROJECTS)?;
    (parts.get(projects + 2) == Some(&VERTEX_LOCATIONS)).then_some(projects + 4)
}

/// The root is read only at the start of the path (`v1/files`, `openai/v1/files`,
/// `upload/v1beta/files`, `v1beta/openai/files`, `ml/v4/deployment_jobs`), so a model or
/// deployment alias deeper in it (`models/openai/batches:rawPredict`) never reads as one.
fn is_resource_position(
    parts: &[&str],
    index: usize,
    fills_the_root: bool,
    vertex_resource: Option<usize>,
) -> bool {
    let below_a_leading_root = match index {
        1 => is_api_version(parts[0]) || parts[0] == OPENAI_ROOT,
        2 => is_api_version(parts[1]) || (is_api_version(parts[0]) && parts[1] == OPENAI_ROOT),
        _ => false,
    };
    (index == 0 && fills_the_root) || below_a_leading_root || vertex_resource == Some(index)
}

fn starts_with_api(parts: &[&str], api: &[&str]) -> bool {
    parts.len() >= api.len()
        && api
            .iter()
            .zip(parts)
            .all(|(resource, part)| part.split(':').next() == Some(*resource))
}

fn calls_a_bedrock_batch_job(below_prefix: &str) -> bool {
    plain_parts(below_prefix).is_some_and(|parts| match parts.as_slice() {
        [job] => *job == BEDROCK_BATCH_JOB,
        [job, _, stop] => *job == BEDROCK_BATCH_JOB && *stop == BEDROCK_BATCH_JOB_STOP,
        _ => false,
    })
}

fn calls_a_management_api(prefix: &str, below_prefix: &str) -> bool {
    match prefix {
        BEDROCK => calls_a_bedrock_batch_job(below_prefix),
        _ => names_a_management_api(prefix, below_prefix),
    }
}

fn names_a_management_api(prefix: &str, below_prefix: &str) -> bool {
    let Some(parts) = plain_parts(below_prefix) else {
        return false;
    };
    let fills_the_root = PREFIXES_THAT_FILL_IN_THE_ROOT.contains(&prefix);
    let vertex_resource = vertex_resource_position(&parts);
    let names_an_api = (0..parts.len())
        .filter(|&index| is_resource_position(&parts, index, fills_the_root, vertex_resource))
        .any(|index| {
            MANAGEMENT_APIS
                .iter()
                .any(|api| starts_with_api(&parts[index..], api))
        });
    let calls_a_gemini_batch_method = parts
        .last()
        .and_then(|part| part.split_once(':'))
        .is_some_and(|(_, method)| GEMINI_BATCH_METHODS.contains(&method));
    names_an_api || calls_a_gemini_batch_method
}

fn mcp_route(path: &str) -> Option<&'static str> {
    if path == MCP_MANAGEMENT_PREFIX || below(path, MCP_MANAGEMENT_PREFIX).is_some() {
        return None;
    }
    (path == "/mcp"
        || below(path, "/mcp").is_some()
        || path == MCP_REST_TOOL_CALL
        || is_dynamic_mcp_transport(path))
    .then_some("/mcp")
}

fn a2a_route(path: &str) -> Option<&'static str> {
    (path.ends_with(A2A_INVOKE_SUFFIX)
        && A2A_TRANSPORT_PREFIXES
            .iter()
            .any(|prefix| path.starts_with(prefix)))
    .then_some("/a2a")
}

/// A token count runs no inference, so a path ending in `count-tokens`, `count_tokens`,
/// `:countTokens` or `/responses/input_tokens` never counts, as `/v1/messages/count_tokens` never did.
fn is_token_count(path: &str) -> bool {
    let segment = path.rsplit('/').next().unwrap_or(path);
    let (operation, action) = segment.split_once(':').unwrap_or((segment, ""));
    TOKEN_COUNT_SEGMENTS.contains(&operation)
        || action == TOKEN_COUNT_ACTION
        || path.ends_with(RESPONSES_INPUT_TOKENS)
}

fn llm_route(path: &str) -> Option<&'static str> {
    if let Some(rest) = below(path, OPENSEARCH) {
        let index_search = rest.strip_suffix("/_search").is_some_and(is_segment);
        return index_search.then_some(OPENSEARCH);
    }
    if is_token_count(path) {
        return None;
    }
    LLM_ROUTE_EXACT
        .into_iter()
        .find(|route| path == *route)
        .or_else(|| {
            LLM_ROUTE_SUFFIXES
                .into_iter()
                .find(|suffix| path.ends_with(suffix))
        })
        .or_else(|| {
            PASSTHROUGH_PREFIXES.into_iter().find(|prefix| {
                below(path, prefix).is_some_and(|rest| !calls_a_management_api(prefix, rest))
            })
        })
}

/// The category and the route a request to `path` with `method` counts under, or `None` when it
/// does not count. MCP and A2A count on any method, an inference route only on `POST`: non-POST
/// calls that log (pass-through reads) never count, so any drift is an undercount.
pub fn classify(path: &str, method: &str) -> Option<(Category, &'static str)> {
    let is_post = method.eq_ignore_ascii_case("POST");
    if is_post && is_native_provider_scoped_file_or_batch_route(path) {
        return None;
    }
    let path = match path.trim_end_matches('/') {
        "" => "/",
        trimmed => trimmed,
    };
    if let Some(route) = mcp_route(path) {
        return Some((Category::Mcp, route));
    }
    if let Some(route) = a2a_route(path) {
        return Some((Category::A2a, route));
    }
    if !is_post {
        return None;
    }
    llm_route(path).map(|route| (Category::Llm, route))
}

/// The pass-through prefix a `POST` to `path` counts nothing under only because its path reads as
/// a management call there. A pass-through that relays to a router model group the path names
/// swaps or drops the group's segments before it forwards, so a caller that knows the groups can
/// still count such a call under this prefix.
pub fn management_call_prefix(path: &str, method: &str) -> Option<&'static str> {
    if !method.eq_ignore_ascii_case("POST")
        || is_native_provider_scoped_file_or_batch_route(path)
        || classify(path, method).is_some()
    {
        return None;
    }
    let path = path.trim_end_matches('/');
    PASSTHROUGH_PREFIXES
        .into_iter()
        .find(|prefix| below(path, prefix).is_some_and(|rest| calls_a_management_api(prefix, rest)))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::messages("/v1/messages", Some((Category::Llm, "/v1/messages")))]
    #[case::messages_trailing_slash("/v1/messages/", Some((Category::Llm, "/v1/messages")))]
    #[case::ocr("/v1/ocr", Some((Category::Llm, "/ocr")))]
    #[case::bare_ocr("/ocr", Some((Category::Llm, "/ocr")))]
    #[case::chat_before_completions("/v1/chat/completions", Some((Category::Llm, "/chat/completions")))]
    #[case::completions("/v1/completions", Some((Category::Llm, "/completions")))]
    #[case::gemini_native(
        "/v1beta/models/gemini-pro:generateContent",
        Some((Category::Llm, ":generateContent"))
    )]
    #[case::vector_store_search("/v1/vector_stores/vs_1/search", Some((Category::Llm, "/search")))]
    #[case::assistants_messages_do_not_count("/v1/threads/thread_1/messages", None)]
    #[case::interactions("/v1beta/interactions", Some((Category::Llm, "/v1beta/interactions")))]
    #[case::interaction_read_does_not_count("/v1beta/interactions/abc", None)]
    #[case::gemini_v1_interactions("/v1/interactions", Some((Category::Llm, "/v1/interactions")))]
    #[case::gemini_v1_generate(
        "/v1/models/gemini-pro:generateContent",
        Some((Category::Llm, ":generateContent"))
    )]
    #[case::comprehend_medical("/comprehendmedical", Some((Category::Llm, "/comprehendmedical")))]
    #[case::eu_jev_decision("/eu_jev/v1/systemone", Some((Category::Llm, "/eu_jev/v1/systemone")))]
    #[case::eu_jev_below_decision("/eu_jev/v1/systemone/extra", None)]
    #[case::bedrock_passthrough(
        "/bedrock/model/claude/invoke",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::bare_passthrough_prefix("/bedrock", None)]
    #[case::bedrock_count_tokens("/bedrock/model/claude/count-tokens", None)]
    #[case::bedrock_count_tokens_underscore("/bedrock/model/claude/count_tokens", None)]
    #[case::anthropic_passthrough_count_tokens("/anthropic/v1/messages/count_tokens", None)]
    #[case::vertex_passthrough_count_tokens(
        "/vertex_ai/v1/projects/p/locations/us-central1/publishers/google/models/gemini-pro:countTokens",
        None
    )]
    #[case::gemini_native_count_tokens("/v1beta/models/gemini-pro:countTokens", None)]
    #[case::messages_count_tokens("/v1/messages/count_tokens", None)]
    #[case::openai_prefix_input_tokens("/openai/v1/responses/input_tokens", None)]
    #[case::openrouter_passthrough_input_tokens("/openrouter/v1/responses/input_tokens", None)]
    #[case::responses_still_count("/openai/v1/responses", Some((Category::Llm, "/responses")))]
    #[case::bedrock_model_named_like_a_count(
        "/bedrock/model/count-tokens-model/invoke",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::provider_scoped_file_upload("/azure/v1/files", None)]
    #[case::provider_scoped_batch_create("/azure/v1/batches", None)]
    #[case::provider_scoped_batch_cancel("/openai/v1/batches/batch_abc/cancel", None)]
    #[case::passthrough_batch_create_with_trailing_slash("/openai/v1/batches/", None)]
    #[case::passthrough_below_provider_scoped_files("/anthropic/v1/files/file_abc", None)]
    #[case::passthrough_below_provider_scoped_cancel(
        "/azure/v1/batches/batch_abc/cancel/extra",
        None
    )]
    #[case::mcp_scoped_file_upload("/mcp/v1/files", None)]
    #[case::mcp_scoped_batch_create("/mcp/v1/batches", None)]
    #[case::mcp_scoped_batch_cancel("/mcp/v1/batches/batch_abc/cancel", None)]
    #[case::mcp_below_scoped_files("/mcp/v1/files/", Some((Category::Mcp, "/mcp")))]
    #[case::openai_passthrough_batch_create("/openai_passthrough/v1/batches", None)]
    #[case::openai_passthrough_file_upload("/openai_passthrough/v1/files", None)]
    #[case::openai_passthrough_upload_part("/openai_passthrough/v1/uploads/upload_abc/parts", None)]
    #[case::azure_file_upload("/azure/openai/files", None)]
    #[case::azure_batch_create("/azure/openai/batches", None)]
    #[case::azure_batch_cancel("/azure/openai/batches/batch_abc/cancel", None)]
    #[case::azure_v1_file_upload("/azure/openai/v1/files", None)]
    #[case::azure_ai_file_upload("/azure_ai/openai/files", None)]
    #[case::anthropic_batch_create("/anthropic/v1/messages/batches", None)]
    #[case::anthropic_batch_cancel("/anthropic/v1/messages/batches/msgbatch_abc/cancel", None)]
    #[case::vertex_batch_create(
        "/vertex_ai/v1/projects/p/locations/us-central1/batchPredictionJobs",
        None
    )]
    #[case::vertex_batch_cancel(
        "/vertex_ai/v1/projects/p/locations/us-central1/batchPredictionJobs/123:cancel",
        None
    )]
    #[case::gemini_batch_create(
        "/gemini/v1beta/models/gemini-3.8-flash:batchGenerateContent",
        None
    )]
    #[case::gemini_embedding_batch_create(
        "/gemini/v1beta/models/gemini-embedding-001:asyncBatchEmbedContent",
        None
    )]
    #[case::gemini_batch_cancel("/gemini/v1beta/batches/batch_abc:cancel", None)]
    #[case::gemini_file_upload("/gemini/upload/v1beta/files", None)]
    #[case::mistral_batch_create("/mistral/v1/batch/jobs", None)]
    #[case::mistral_batch_cancel("/mistral/v1/batch/jobs/job_abc/cancel", None)]
    #[case::cohere_dataset_upload("/cohere/v1/datasets", None)]
    #[case::cohere_embed_job_create("/cohere/v1/embed-jobs", None)]
    #[case::cohere_embed_job_cancel("/cohere/v1/embed-jobs/job_abc/cancel", None)]
    #[case::openai_passthrough_vector_store_file_batch(
        "/openai_passthrough/v1/vector_stores/vs_abc/file_batches",
        None
    )]
    #[case::openai_passthrough_fine_tuning_create("/openai_passthrough/v1/fine_tuning/jobs", None)]
    #[case::azure_fine_tuning_cancel("/azure/openai/fine_tuning/jobs/ftjob_abc/cancel", None)]
    #[case::mistral_fine_tuning_create("/mistral/v1/fine_tuning/jobs", None)]
    #[case::cohere_fine_tuning_create("/cohere/v1/finetuning/finetuned-models", None)]
    #[case::vertex_tuning_create("/vertex_ai/v1/projects/p/locations/us-central1/tuningJobs", None)]
    #[case::vertex_tuning_cancel(
        "/vertex_ai/v1/projects/p/locations/us-central1/tuningJobs/123:cancel",
        None
    )]
    #[case::inference_through_a_dot_segment_below_a_file_api(
        "/anthropic/v1/files/../messages",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::inference_through_a_current_dir_segment(
        "/cohere/v1/datasets/./../../v2/chat",
        Some((Category::Llm, "/cohere"))
    )]
    #[case::inference_with_an_encoded_query_mark_before_a_file_api(
        "/anthropic/v1/messages?/files",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::inference_with_an_encoded_fragment_mark_before_a_batch_api(
        "/anthropic/v1/messages#/batches",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::inference_in_a_vertex_project_named_like_a_resource(
        "/vertex_ai/v1/projects/datasets/locations/us-central1/publishers/google/models/text-embedding-005:predict",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::inference_in_a_vertex_location_named_like_a_resource(
        "/vertex_ai/v1/projects/p/locations/files/publishers/google/models/text-embedding-005:predict",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::inference_in_a_vertex_project_named_locations(
        "/vertex_ai/v1/projects/locations/locations/cachedContents/publishers/google/models/text-embedding-005:predict",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::inference_in_a_versionless_vertex_project_named_locations(
        "/vertex_ai/projects/locations/locations/files/publishers/google/models/text-embedding-005:predict",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::cache_create_in_a_vertex_project_named_projects(
        "/vertex_ai/v1/projects/projects/locations/locations/cachedContents",
        None
    )]
    #[case::vertex_dataset_create("/vertex_ai/v1/projects/p/locations/us-central1/datasets", None)]
    #[case::assemblyai_audio_upload("/assemblyai/v2/upload", None)]
    #[case::assemblyai_eu_audio_upload("/eu.assemblyai/v2/upload", None)]
    #[case::batch_api_through_a_dot_segment_counts(
        "/anthropic/v1/messages/../files",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::batch_api_through_a_current_dir_segment_counts(
        "/azure/openai/./batches",
        Some((Category::Llm, "/azure"))
    )]
    #[case::bedrock_model_alias_named_like_a_file_api(
        "/bedrock/model/files/converse",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::bedrock_model_alias_with_a_dataset_segment(
        "/bedrock/model/team/datasets/claude/converse-stream",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::watsonx_deployment_named_like_a_file_api(
        "/watsonx/ml/v1/deployments/files/text/generation",
        Some((Category::Llm, "/watsonx"))
    )]
    #[case::nvidia_nim_model_group_named_like_a_file_api(
        "/nvidia_nim/files/v1/infer",
        Some((Category::Llm, "/nvidia_nim"))
    )]
    #[case::gemini_openai_compatible_file_upload("/gemini/v1beta/openai/files", None)]
    #[case::gemini_openai_compatible_batch_create("/gemini/v1beta/openai/batches", None)]
    #[case::gemini_openai_compatible_batch_cancel(
        "/gemini/v1beta/openai/batches/batch_abc/cancel",
        None
    )]
    #[case::gemini_openai_compatible_inference(
        "/gemini/v1beta/openai/responses",
        Some((Category::Llm, "/responses"))
    )]
    #[case::openai_below_a_model_is_no_root(
        "/gemini/v1beta/models/openai/files",
        Some((Category::Llm, "/gemini"))
    )]
    #[case::vertex_endpoint_named_like_a_resource(
        "/vertex_ai/v1/projects/p/locations/us-central1/endpoints/datasets:rawPredict",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::gemini_file_search_upload(
        "/gemini/upload/v1beta/fileSearchStores/store_abc:uploadToFileSearchStore",
        None
    )]
    #[case::gemini_file_search_import("/gemini/v1beta/fileSearchStores/store_abc:importFile", None)]
    #[case::vertex_rag_import(
        "/vertex_ai/v1/projects/p/locations/us-central1/ragCorpora/c/ragFiles:import",
        None
    )]
    #[case::vertex_rag_retrieval_still_counts(
        "/vertex_ai/v1/projects/p/locations/us-central1:retrieveContexts",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::openai_container_create("/openai_passthrough/v1/containers", None)]
    #[case::openai_container_file_upload("/openai/v1/containers/cntr_abc/files", None)]
    #[case::mistral_library_document_upload("/mistral/v1/libraries/lib_abc/documents", None)]
    #[case::openai_fine_tuning_checkpoint_permission(
        "/openai_passthrough/v1/fine_tuning/checkpoints/ckpt_abc/permissions",
        None
    )]
    #[case::openai_grader_run_still_counts(
        "/azure/openai/v1/fine_tuning/alpha/graders/run",
        Some((Category::Llm, "/azure"))
    )]
    #[case::openai_passthrough_versionless_file_upload("/openai_passthrough/files", None)]
    #[case::openai_passthrough_versionless_batch_create("/openai_passthrough/batches", None)]
    #[case::openai_passthrough_versionless_batch_cancel(
        "/openai_passthrough/batches/batch_abc/cancel",
        None
    )]
    #[case::openai_passthrough_versionless_upload("/openai_passthrough/uploads", None)]
    #[case::openai_passthrough_versionless_fine_tuning(
        "/openai_passthrough/fine_tuning/jobs",
        None
    )]
    #[case::openai_versionless_file_upload("/openai/files", None)]
    #[case::openai_passthrough_versionless_inference(
        "/openai_passthrough/responses/compact",
        Some((Category::Llm, "/openai_passthrough"))
    )]
    #[case::vector_store_create("/openai_passthrough/v1/vector_stores", None)]
    #[case::vector_store_search_still_counts(
        "/openai_passthrough/v1/vector_stores/vs_abc/search",
        Some((Category::Llm, "/search"))
    )]
    #[case::anthropic_skill_upload("/anthropic/v1/skills", None)]
    #[case::gemini_cache_create("/gemini/v1beta/cachedContents", None)]
    #[case::vertex_cache_create(
        "/vertex_ai/v1/projects/p/locations/us-central1/cachedContents",
        None
    )]
    #[case::vertex_custom_job("/vertex_ai/v1/projects/p/locations/us-central1/customJobs", None)]
    #[case::vertex_hyperparameter_tuning(
        "/vertex_ai/v1/projects/p/locations/us-central1/hyperparameterTuningJobs",
        None
    )]
    #[case::vertex_shorthand_cache_create("/vertex_ai/cachedContents", None)]
    #[case::vertex_shorthand_batch_create("/vertex_ai/batchPredictionJobs", None)]
    #[case::vertex_shorthand_tuning_create("/vertex-ai/tuningJobs", None)]
    #[case::vertex_shorthand_inference_still_counts(
        "/vertex_ai/publishers/google/models/text-embedding-005:predict",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::vertex_model_alias_with_a_root_and_a_resource(
        "/vertex_ai/v1/projects/p/locations/us-central1/publishers/google/models/openai/batches:rawPredict",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::watsonx_fine_tuning("/watsonx/ml/v1/fine_tunings", None)]
    #[case::watsonx_batch_deployment_job("/watsonx/ml/v4/deployment_jobs", None)]
    #[case::azure_speech_dataset_upload("/azure_speech/speechtotext/v3.2/datasets", None)]
    #[case::azure_speech_transcription_still_counts(
        "/azure_speech/speechtotext/v3.2/transcriptions",
        Some((Category::Llm, "/azure_speech"))
    )]
    #[case::bedrock_model_alias_with_openai_and_a_resource(
        "/bedrock/model/openai/datasets/converse",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::bedrock_model_alias_with_a_version_and_a_resource(
        "/bedrock/model/v2/skills/invoke",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::bedrock_batch_job_create("/bedrock/model-invocation-job", None)]
    #[case::bedrock_batch_job_stop("/bedrock/model-invocation-job/job_abc/stop", None)]
    #[case::bedrock_model_below_a_batch_job_counts(
        "/bedrock/model-invocation-job/model/claude/converse",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::bedrock_profile_below_a_batch_job_counts(
        "/bedrock/model-invocation-job/application-inference-profile/converse",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::bedrock_batch_job_through_a_dot_segment_counts(
        "/bedrock/model-invocation-job/../model/claude/converse",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::inference_through_an_encoded_dot_segment(
        "/anthropic/v1/files/%2E%2E/messages",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::inference_through_an_encoded_slash(
        "/anthropic/v1/files/..%2Fmessages",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::inference_through_a_twice_encoded_dot_segment(
        "/anthropic/v1/files/%252E%252E/messages",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::file_api_with_an_encoded_resource_name_counts(
        "/anthropic/v1/%66iles",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::inference_through_an_openai_passthrough_cancel_shape(
        "/openai_passthrough/v1/batches/b/../../responses?/cancel",
        Some((Category::Llm, "/openai_passthrough"))
    )]
    #[case::openai_passthrough_batch_cancel_with_a_plain_id(
        "/openai_passthrough/v1/batches/batch_abc/cancel",
        None
    )]
    #[case::inference_after_a_scheme_like_first_segment(
        "/openai_passthrough/files:responses/compact",
        Some((Category::Llm, "/openai_passthrough"))
    )]
    #[case::vertex_inference_after_a_scheme_like_first_segment(
        "/vertex_ai/cachedContents:publishers/google/models/text-embedding-005:predict",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::inference_after_a_host_like_leading_double_slash(
        "/openai_passthrough//files/responses/compact",
        Some((Category::Llm, "/openai_passthrough"))
    )]
    #[case::gemini_batch_cancel_keeps_its_method_colon(
        "/gemini/v1beta/batches/batch_abc:cancel",
        None
    )]
    #[case::inference_after_a_one_segment_scheme_shape(
        "/openai_passthrough/files:responses",
        Some((Category::Llm, "/openai_passthrough"))
    )]
    #[case::management_path_with_a_char_outside_the_plain_set_counts(
        "/openai_passthrough/v1/files;x",
        Some((Category::Llm, "/openai_passthrough"))
    )]
    #[case::model_alias_named_batch(
        "/bedrock/model/team/batch/claude/converse",
        Some((Category::Llm, "/bedrock"))
    )]
    #[case::batch_not_followed_by_jobs("/watsonx/ml/v1/deployments/batch/text/generation", Some((Category::Llm, "/watsonx")))]
    #[case::gemini_sync_batch_embeddings(
        "/gemini/v1beta/models/gemini-embedding-001:batchEmbedContents",
        Some((Category::Llm, "/gemini"))
    )]
    #[case::vertex_predict(
        "/vertex_ai/v1/projects/p/locations/us-central1/publishers/google/models/text-embedding-005:predict",
        Some((Category::Llm, "/vertex_ai"))
    )]
    #[case::cohere_chat("/cohere/v2/chat", Some((Category::Llm, "/cohere")))]
    #[case::inference_suffix_below_a_resource_named_like_a_file_api(
        "/azure/openai/deployments/files/chat/completions",
        Some((Category::Llm, "/chat/completions"))
    )]
    #[case::passthrough_below_v1(
        "/anthropic/v1/messages",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::passthrough_sharing_the_batches_prefix(
        "/azure/v1/batchesx",
        Some((Category::Llm, "/azure"))
    )]
    #[case::langfuse_does_not_count("/langfuse/api/public/ingestion", None)]
    #[case::opensearch_index_search("/opensearch/logs/_search", Some((Category::Llm, "/opensearch")))]
    #[case::opensearch_document_write("/opensearch/logs/_doc", None)]
    #[case::opensearch_deep_search("/opensearch/logs/extra/_search", None)]
    #[case::management("/key/generate", None)]
    #[case::root("/", None)]
    fn a_post_counts_only_on_an_inference_route(
        #[case] path: &str,
        #[case] expected: Option<(Category, &'static str)>,
    ) {
        assert_eq!(classify(path, "POST"), expected);
    }

    #[rstest]
    #[case::mcp("/mcp", Some((Category::Mcp, "/mcp")))]
    #[case::mcp_below("/mcp/tools/list", Some((Category::Mcp, "/mcp")))]
    #[case::mcp_rest_tool_call("/mcp-rest/tools/call", Some((Category::Mcp, "/mcp")))]
    #[case::mcp_rest_tool_list("/mcp-rest/tools/list", None)]
    #[case::dynamic_server("/github/mcp", Some((Category::Mcp, "/mcp")))]
    #[case::toolset("/toolset/dev/mcp", Some((Category::Mcp, "/mcp")))]
    #[case::server_named_toolset("/toolset/mcp", Some((Category::Mcp, "/mcp")))]
    #[case::too_deep("/a/b/c/mcp", None)]
    #[case::management("/v1/mcp/server", None)]
    #[case::a2a("/a2a/agent-1/message/send", Some((Category::A2a, "/a2a")))]
    #[case::a2a_v1("/v1/a2a/agent-1/message/send", Some((Category::A2a, "/a2a")))]
    #[case::bare_a2a("/a2a/agent-1", None)]
    #[case::inference_on_get("/v1/messages", None)]
    #[case::eu_jev_on_get("/eu_jev/v1/systemone", None)]
    fn mcp_and_a2a_count_on_any_method(
        #[case] path: &str,
        #[case] expected: Option<(Category, &'static str)>,
    ) {
        assert_eq!(classify(path, "GET"), expected);
    }

    #[rstest]
    #[case::azure_file_upload("/azure/openai/files", "POST", Some("/azure"))]
    #[case::trailing_slash("/azure/openai/files/", "POST", Some("/azure"))]
    #[case::nvidia_nim_model_group_named_like_a_versioned_file_api(
        "/nvidia_nim/v1/files/v1/infer",
        "POST",
        Some("/nvidia_nim")
    )]
    #[case::vllm_model_group_named_like_a_versioned_file_api(
        "/vllm/v1/files/v1/infer",
        "POST",
        Some("/vllm")
    )]
    #[case::gigachat_model_group_named_like_a_versioned_file_api(
        "/gigachat/v1/files/v1/infer",
        "POST",
        Some("/gigachat")
    )]
    #[case::bedrock_batch_job("/bedrock/model-invocation-job", "POST", Some("/bedrock"))]
    #[case::counted_inference("/azure/openai/deployments/x/chat/completions", "POST", None)]
    #[case::counted_through_a_dot_segment("/anthropic/v1/files/../messages", "POST", None)]
    #[case::served_by_the_native_file_route("/azure/v1/files", "POST", None)]
    #[case::native_file_route("/v1/files", "POST", None)]
    #[case::not_a_pass_through("/key/generate", "POST", None)]
    #[case::read("/azure/openai/files", "GET", None)]
    fn a_management_call_names_the_pass_through_prefix_it_skipped(
        #[case] path: &str,
        #[case] method: &str,
        #[case] expected: Option<&'static str>,
    ) {
        assert_eq!(management_call_prefix(path, method), expected);
    }

    #[rstest]
    fn a_delete_on_a_native_file_route_path_reaches_mcp() {
        assert_eq!(
            classify("/mcp/v1/files", "DELETE"),
            Some((Category::Mcp, "/mcp"))
        );
    }

    #[rstest]
    fn the_method_is_matched_case_insensitively() {
        assert_eq!(
            classify("/v1/messages", "post"),
            Some((Category::Llm, "/v1/messages"))
        );
    }
}

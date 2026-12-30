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
/// below one of these counts under the prefix. The proxy's tests check this list against the enum.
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

/// `/openai_passthrough/{endpoint:path}` is registered ahead of `/{provider}/v1/files` and
/// `/{provider}/v1/batches`, so its file and batch calls stay pass-through calls.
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
            PASSTHROUGH_PREFIXES
                .into_iter()
                .find(|prefix| below(path, prefix).is_some())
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
    #[case::passthrough_with_trailing_slash(
        "/openai/v1/batches/",
        Some((Category::Llm, "/openai"))
    )]
    #[case::passthrough_below_provider_scoped_files(
        "/anthropic/v1/files/file_abc",
        Some((Category::Llm, "/anthropic"))
    )]
    #[case::passthrough_below_provider_scoped_cancel(
        "/azure/v1/batches/batch_abc/cancel/extra",
        Some((Category::Llm, "/azure"))
    )]
    #[case::mcp_scoped_file_upload("/mcp/v1/files", None)]
    #[case::mcp_scoped_batch_create("/mcp/v1/batches", None)]
    #[case::mcp_scoped_batch_cancel("/mcp/v1/batches/batch_abc/cancel", None)]
    #[case::mcp_below_scoped_files("/mcp/v1/files/", Some((Category::Mcp, "/mcp")))]
    #[case::openai_passthrough_batch_create(
        "/openai_passthrough/v1/batches",
        Some((Category::Llm, "/openai_passthrough"))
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

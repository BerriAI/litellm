//! The check table of design Appendix A.4.1: each SDK function row of the design table, keyed by
//! the first function name of the row, is either replaced by gateway endpoints (`METHOD /path`)
//! or marked not applicable with the design's own reason text. The tests compare these tables
//! with the design document, so adding or dropping a design row fails them.

/// Rows with a replacement. An empty endpoint list means the gateway itself is the replacement
/// (data plane endpoint families of Appendix A.2, routing, caching, budgets, extension points).
pub const SDK_REPLACEMENTS: &[(&str, &[&str])] = &[
    ("completion", &[]),
    (
        "acount_tokens",
        &[
            "POST /v1/messages/count_tokens",
            "POST /v1/utils/token_counter",
        ],
    ),
    (
        "encode",
        &["POST /v1/utils/tokenize", "POST /v1/utils/detokenize"],
    ),
    ("completion_cost", &["POST /v1/utils/cost"]),
    ("get_model_info", &["GET /v1/models/{id}?expand=model_info"]),
    ("supports_*", &["GET /v1/models/{id}?expand=model_info"]),
    (
        "get_supported_openai_params",
        &["GET /v1/utils/supported_params"],
    ),
    ("get_optional_params", &["POST /v1/utils/transform_request"]),
    ("get_valid_models", &["GET /v1/models"]),
    (
        "register_model",
        &[
            "GET /admin/v1/price-overrides",
            "GET /admin/v1/catalog-versions",
        ],
    ),
    ("register_prompt_template", &[]),
    (
        "validate_environment",
        &[
            "POST /admin/v1/deployments/{id}/test-connection",
            "POST /admin/v1/deployments:test-connection",
        ],
    ),
    (
        "health_check",
        &["POST /admin/v1/deployments/{id}/test-connection"],
    ),
    ("completion_with_retries", &[]),
    ("batch_completion", &[]),
    ("mock_completion", &[]),
    ("Router", &[]),
    ("Cache", &[]),
    ("BudgetManager", &[]),
    ("CustomLLM", &[]),
];

/// Rows the design marks "not applicable", with the reason text of the design row.
pub const SDK_NOT_APPLICABLE: &[(&str, &str)] = &[
    (
        "create_pretrained_tokenizer",
        "网关按模型自行选择 tokenizer（`infra-tokenizer`），不存在客户端持有 tokenizer 对象的场景",
    ),
    (
        "stream_chunk_builder",
        "客户端侧的流聚合工具；需要完整结果的客户端使用非流式请求，或使用官方 SDK 的流聚合",
    ),
    (
        "trim_messages",
        "客户端侧的上下文裁剪工具；可用 `/v1/utils/token_counter` 自行实现。网关侧的上下文压缩由压缩插件提供（§8.23）",
    ),
    (
        "validate_and_fix_openai_messages",
        "非公开契约，由网关内部实现",
    ),
];

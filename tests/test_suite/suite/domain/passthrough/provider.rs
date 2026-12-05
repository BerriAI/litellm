use std::collections::BTreeSet;

use litellm_domain::passthrough::headers::request_headers;
use litellm_domain::passthrough::provider::{
    azure_deployment, azure_path_with, bedrock_host_region, bedrock_model, bedrock_path_with,
    chosen_api_version, handler_of_prefix, headers, methods, nvidia_nim_group, prefixes, route_of,
    routes, takes_deployment_credential, valid_azure_deployment, valid_region,
};
use litellm_domain::passthrough::route::{HttpMethod, PassthroughRoute, builtin_winner};
use litellm_domain::passthrough::usage::{Exchange, Handler, parser};

fn inbound(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(n, v)| ((*n).to_owned(), (*v).to_owned()))
        .collect()
}

fn forwarded(handler: Handler, sent: &[(&str, &str)]) -> Vec<String> {
    request_headers(&inbound(sent), &headers(handler), &BTreeSet::new(), &[], 0)
        .forwarded
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

fn named(
    method: HttpMethod,
    path: &str,
    body: &str,
    sent: &[(String, String)],
) -> Option<(Handler, Option<String>)> {
    let (handler, _) = route_of(path)?;
    let ex = Exchange {
        method,
        path,
        query: None,
        request_headers: sent,
        request_body: body.as_bytes(),
        request_truncated: false,
        status: 0,
    };
    Some((handler, parser(handler).request_model(&ex)))
}

#[test]
fn prefixes_map_to_exactly_one_handler_and_cover_the_legacy_routes() {
    let table = [
        ("/anthropic/v1/messages", Handler::Anthropic),
        ("/assemblyai/v2/transcript", Handler::Assembly),
        ("/eu.assemblyai/v2/transcript", Handler::Assembly),
        ("/azure_speech/cognitiveservices/v1", Handler::AzureSpeech),
        ("/bespoke/v1/systemone", Handler::Bespoke),
        ("/cohere/v2/chat", Handler::Cohere),
        (
            "/comprehendmedical/DetectEntitiesV2",
            Handler::ComprehendMedical,
        ),
        ("/cursor/v0/agents", Handler::Cursor),
        ("/eu_jev/v1/systemone", Handler::EuJev),
        ("/fal_ai/fal-ai/flux", Handler::FalAi),
        ("/gemini/v1beta/models/m:generateContent", Handler::Gemini),
        ("/laya/v1/systemone", Handler::Laya),
        ("/openai/v1/models", Handler::Openai),
        ("/tinyfish/v1/run", Handler::Tinyfish),
        ("/transcribe/StartTranscriptionJob", Handler::Transcribe),
        ("/vertex_ai/v1/projects/p", Handler::Vertex),
        ("/vertex-ai/v1/projects/p", Handler::Vertex),
        (
            "/azure/openai/deployments/d/chat/completions",
            Handler::Azure,
        ),
        ("/azure_ai/models/chat/completions", Handler::AzureAi),
        ("/bedrock/model/m/converse", Handler::Bedrock),
        ("/mistral/v1/chat/completions", Handler::Mistral),
        ("/nvidia_nim/group/v1/infer", Handler::NvidiaNim),
        ("/openrouter/v1/chat/completions", Handler::Openrouter),
        ("/vllm/v1/chat/completions", Handler::Vllm),
        ("/watsonx/ml/v1/text/chat", Handler::Watsonx),
    ];
    for (path, handler) in table {
        assert_eq!(route_of(path).map(|(h, _)| h), Some(handler), "{path}");
    }
}

#[test]
fn a_path_is_a_provider_route_only_at_a_segment_boundary_below_the_prefix() {
    for path in [
        "/openai",
        "/openai/",
        "/openaix/v1/models",
        "/openai.example/v1",
        "/mystery/v1/models",
        "/",
        "/v1/openai/models",
        "/OpenAI/v1/models",
    ] {
        assert_eq!(route_of(path), None, "{path}");
    }
}

#[test]
fn websocket_only_handlers_have_no_http_prefix_and_no_prefix_shadows_another() {
    assert!(prefixes(Handler::DeepgramListen).is_empty());
    assert!(prefixes(Handler::VertexAiLive).is_empty());
    let all: Vec<&str> = Handler::ALL
        .into_iter()
        .flat_map(prefixes)
        .copied()
        .collect();
    for a in &all {
        for b in &all {
            if a != b {
                assert!(
                    !b.starts_with(&format!("{a}/")),
                    "{a} would take the routes of {b}"
                );
            }
        }
        assert_eq!(
            handler_of_prefix(a).map(|h| prefixes(h).contains(a)),
            Some(true)
        );
    }
    assert_eq!(handler_of_prefix("/openai/v1"), None);
}

#[test]
fn provider_routes_are_built_in_wildcards_with_the_handlers_methods() {
    let all = routes().unwrap();
    assert_eq!(
        all.len(),
        Handler::ALL.into_iter().flat_map(prefixes).count()
    );
    for route in &all {
        assert!(route.builtin, "{}", route.path);
        assert_eq!(
            route.include_subpath,
            !route.path.ends_with("/v1/systemone"),
            "{}",
            route.path
        );
    }
    let tinyfish = all.iter().find(|r| r.path == "/tinyfish").unwrap();
    assert_eq!(
        tinyfish.methods.iter().copied().collect::<Vec<_>>(),
        methods(Handler::Tinyfish)
    );
    assert!(!tinyfish.matches(HttpMethod::Put, "/tinyfish/x"));
    assert!(tinyfish.matches(HttpMethod::Post, "/tinyfish/x"));
    let openai = all.iter().find(|r| r.path == "/openai").unwrap();
    assert!(openai.matches(HttpMethod::Patch, "/openai/v1/x"));
}

#[test]
fn a_route_the_gateway_serves_itself_wins_over_the_provider_wildcard() {
    let mut table = routes().unwrap();
    table.push(PassthroughRoute::builtin("/vertex_ai/live", &HttpMethod::DEFAULT, false).unwrap());
    let winner = |path: &str| {
        builtin_winner(&table, HttpMethod::Post, path).map(|r| (r.path.clone(), r.include_subpath))
    };
    assert_eq!(
        winner("/vertex_ai/live"),
        Some(("/vertex_ai/live".to_owned(), false))
    );
    assert_eq!(
        winner("/vertex_ai/v1/projects/p"),
        Some(("/vertex_ai".to_owned(), true))
    );
    assert_eq!(winner("/v1/chat/completions"), None);
}

#[test]
fn only_declared_protocol_headers_cross_and_never_a_credential_or_billing_header() {
    let hostile = [
        ("authorization", "Bearer client"),
        ("x-api-key", "client"),
        ("x-goog-api-key", "client"),
        ("api-key", "client"),
        ("ocp-apim-subscription-key", "client"),
        ("anthropic-api-key", "client"),
        ("x-goog-user-project", "someone-elses-project"),
        ("openai-organization", "org-other"),
        ("openai-project", "proj-other"),
        ("cookie", "sid=1"),
        ("x-forwarded-for", "1.2.3.4"),
        ("host", "evil.example"),
    ];
    for handler in Handler::ALL {
        assert_eq!(
            forwarded(handler, &hostile),
            Vec::<String>::new(),
            "{}",
            handler.name()
        );
    }
}

#[test]
fn each_provider_forwards_the_headers_its_protocol_needs() {
    assert_eq!(
        forwarded(
            Handler::Anthropic,
            &[
                ("anthropic-version", "2023-06-01"),
                ("anthropic-beta", "tools-2024"),
                ("openai-beta", "assistants=v2"),
            ]
        ),
        ["anthropic-version", "anthropic-beta"]
    );
    assert_eq!(
        forwarded(
            Handler::Openai,
            &[("openai-beta", "assistants=v2"), ("anthropic-version", "x")]
        ),
        ["openai-beta"]
    );
    assert_eq!(
        forwarded(
            Handler::Gemini,
            &[
                ("x-goog-upload-protocol", "resumable"),
                ("x-goog-upload-command", "start"),
                ("x-goog-user-project", "p"),
            ]
        ),
        ["x-goog-upload-protocol", "x-goog-upload-command"]
    );
    assert_eq!(
        forwarded(
            Handler::AzureSpeech,
            &[("x-microsoft-outputformat", "riff-24khz-16bit-mono-pcm")]
        ),
        ["x-microsoft-outputformat"]
    );
    for handler in [Handler::Transcribe, Handler::ComprehendMedical] {
        assert_eq!(
            forwarded(
                handler,
                &[("x-amz-target", "Transcribe.Start"), ("x-amz-date", "d")]
            ),
            ["x-amz-target"],
            "{}",
            handler.name()
        );
    }
}

#[test]
fn the_model_comes_from_the_body_or_the_path_and_only_where_the_handler_reads_one() {
    let none = inbound(&[]);
    assert_eq!(
        named(
            HttpMethod::Post,
            "/openai/v1/chat/completions",
            r#"{"model":"gpt-x"}"#,
            &none
        ),
        Some((Handler::Openai, Some("gpt-x".to_owned())))
    );
    assert_eq!(
        named(
            HttpMethod::Post,
            "/anthropic/v1/messages",
            r#"{"model":"claude-x"}"#,
            &none
        ),
        Some((Handler::Anthropic, Some("claude-x".to_owned())))
    );
    assert_eq!(
        named(
            HttpMethod::Post,
            "/cohere/v2/chat",
            r#"{"model":"command-x"}"#,
            &none
        ),
        Some((Handler::Cohere, Some("command-x".to_owned())))
    );
    assert_eq!(
        named(
            HttpMethod::Post,
            "/gemini/v1beta/models/gemini-x:generateContent",
            "{}",
            &none
        ),
        Some((Handler::Gemini, Some("gemini-x".to_owned())))
    );
    assert_eq!(
        named(
            HttpMethod::Post,
            "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/gemini-y:streamGenerateContent",
            "{}",
            &none
        ),
        Some((Handler::Vertex, Some("gemini-y".to_owned())))
    );
}

#[test]
fn an_unreadable_or_empty_model_is_no_model() {
    let none = inbound(&[]);
    for body in [
        "",
        "{}",
        "not json",
        r#"{"model":""}"#,
        r#"{"model":7}"#,
        r#"{"model":null}"#,
        "[]",
    ] {
        for path in ["/openai/v1/x", "/anthropic/v1/messages", "/cohere/v2/chat"] {
            assert_eq!(
                named(HttpMethod::Post, path, body, &none).map(|(_, model)| model),
                Some(None),
                "{path} {body}"
            );
        }
    }
    assert_eq!(
        named(
            HttpMethod::Post,
            "/gemini/v1beta/models/:generateContent",
            "{}",
            &none
        )
        .map(|(_, model)| model),
        Some(None)
    );
    assert_eq!(
        named(HttpMethod::Get, "/gemini/v1beta/files", "{}", &none).map(|(_, model)| model),
        Some(None)
    );
    for (path, body) in [
        ("/assemblyai/v2/transcript", r#"{"model":"m"}"#),
        ("/azure_speech/cognitiveservices/v1", r#"{"model":"m"}"#),
        ("/comprehendmedical/DetectEntitiesV2", r#"{"model":"m"}"#),
        ("/cursor/v0/agents", r#"{"model":"m"}"#),
        ("/fal_ai/fal-ai/flux", r#"{"model":"m"}"#),
        ("/tinyfish/v1/run", r#"{"model":"m"}"#),
        ("/transcribe/Start", r#"{"model":"m"}"#),
    ] {
        assert_eq!(
            named(HttpMethod::Post, path, body, &none).map(|(_, model)| model),
            Some(None),
            "{path}"
        );
    }
}

#[test]
fn three_systemone_passthrough_routes_are_registered_and_use_the_passthrough_header_policy() {
    let sent = [
        ("authorization", "Bearer client"),
        ("x-api-key", "client"),
        ("anthropic-version", "2023-06-01"),
        ("openai-beta", "assistants=v2"),
    ];
    let table = routes().unwrap();
    for (prefix, handler) in [
        ("/bespoke", Handler::Bespoke),
        ("/eu_jev", Handler::EuJev),
        ("/laya", Handler::Laya),
    ] {
        let path = format!("{prefix}/v1/systemone");
        let route = table.iter().find(|route| route.path == path).unwrap();
        assert!(route.builtin && !route.include_subpath, "{path}");
        assert!(route.matches(HttpMethod::Post, &path));
        for method in [HttpMethod::Get, HttpMethod::Put, HttpMethod::Delete] {
            assert!(!route.matches(method, &path), "{path} {method:?}");
        }
        assert_eq!(route_of(&path), Some((handler, prefix)));
        for other in [
            format!("{path}/extra"),
            format!("{prefix}/v1/decisions"),
            format!("{prefix}/v1/models"),
            format!("{prefix}/"),
        ] {
            assert_eq!(route_of(&other), None, "{other}");
        }
        assert_eq!(methods(handler), [HttpMethod::Post]);
        assert_eq!(
            forwarded(handler, &sent),
            Vec::<String>::new(),
            "{path}: only the headers the provider's own protocol declares cross, and these declare none"
        );
    }
}

#[test]
fn cloud_routes_read_the_model_where_their_provider_names_it() {
    let none = inbound(&[]);
    let cases = [
        (
            "/azure/openai/deployments/my-group/chat/completions",
            r#"{"model":"ignored"}"#,
            Handler::Azure,
            Some("my-group"),
        ),
        (
            "/azure/openai/responses",
            r#"{"model":"az-group"}"#,
            Handler::Azure,
            Some("az-group"),
        ),
        (
            "/azure_ai/models/chat/completions",
            r#"{"model":"ai-group"}"#,
            Handler::AzureAi,
            Some("ai-group"),
        ),
        (
            "/bedrock/model/claude%2Dgroup/converse",
            "{}",
            Handler::Bedrock,
            Some("claude-group"),
        ),
        (
            "/bedrock/model/arn:aws:bedrock:us-east-1:1:inference-profile/x/converse",
            "{}",
            Handler::Bedrock,
            Some("arn:aws:bedrock:us-east-1:1:inference-profile/x"),
        ),
        (
            "/bedrock/model/m/unknown-action",
            "{}",
            Handler::Bedrock,
            None,
        ),
        (
            "/mistral/v1/chat/completions",
            r#"{"model":"mi-group"}"#,
            Handler::Mistral,
            Some("mi-group"),
        ),
        (
            "/nvidia_nim/nim-group/v1/infer",
            r#"{"model":"not-this"}"#,
            Handler::NvidiaNim,
            Some("nim-group"),
        ),
        ("/nvidia_nim/nim-group", "{}", Handler::NvidiaNim, None),
        (
            "/openrouter/v1/chat/completions",
            r#"{"model":"or-group"}"#,
            Handler::Openrouter,
            Some("or-group"),
        ),
        (
            "/vllm/v1/chat/completions",
            r#"{"model":"vl-group"}"#,
            Handler::Vllm,
            Some("vl-group"),
        ),
        (
            "/watsonx/ml/v1/text/chat",
            r#"{"model_id":"wx-group","model":"not-this"}"#,
            Handler::Watsonx,
            Some("wx-group"),
        ),
    ];
    for (path, body, handler, model) in cases {
        assert_eq!(
            named(HttpMethod::Post, path, body, &none),
            Some((handler, model.map(str::to_owned))),
            "{path}"
        );
    }
}

#[test]
fn azure_deployment_segment_is_read_and_replaced_only_after_openai_deployments() {
    let path = "/azure/openai/deployments/group/chat/completions";
    assert_eq!(azure_deployment(path).as_deref(), Some("group"));
    assert_eq!(
        azure_path_with(path, "gpt-4o").as_deref(),
        Some("/azure/openai/deployments/gpt-4o/chat/completions")
    );
    for path in [
        "/azure/openai/deployments//chat",
        "/azure/openai/deployments",
        "/azure/deployments/group/chat",
    ] {
        assert_eq!(azure_deployment(path), None, "{path}");
        assert_eq!(azure_path_with(path, "x"), None, "{path}");
    }
    assert!(valid_azure_deployment("gpt-4o_mini.2024"));
    for name in ["", "a/b", "a b", "a?b", "a%2Fb", "../x"] {
        assert!(!valid_azure_deployment(name), "{name}");
    }
}

#[test]
fn bedrock_model_path_round_trips_as_one_encoded_segment() {
    let path = "/bedrock/model/group/converse";
    let model = "arn:aws:bedrock:us-east-1:123:inference-profile/us.anthropic.claude";
    let rewritten = bedrock_path_with(path, model).unwrap();
    assert_eq!(
        rewritten,
        "/bedrock/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123%3Ainference-profile%2Fus.anthropic.claude/converse"
    );
    assert_eq!(
        bedrock_model(&rewritten).as_deref(),
        Some(model),
        "the upstream path reads back as the deployment's model"
    );
    assert_eq!(
        bedrock_path_with("/bedrock/model/a/b/invoke", "m").as_deref(),
        Some("/bedrock/model/m/invoke"),
        "the whole model span is replaced"
    );
    assert_eq!(bedrock_path_with("/bedrock/agents/x/invoke", "m"), None);
    for bad in ["/bedrock/model/%0a/converse", "/bedrock/model/%zz/converse"] {
        assert_eq!(bedrock_model(bad), None, "{bad}");
    }
}

#[test]
fn only_an_official_bedrock_runtime_host_has_a_region() {
    for (host, region) in [
        ("bedrock-runtime.us-east-1.amazonaws.com", Some("us-east-1")),
        (
            "bedrock-runtime-fips.us-gov-west-1.amazonaws.com",
            Some("us-gov-west-1"),
        ),
        (
            "bedrock-runtime.cn-north-1.amazonaws.com.cn",
            Some("cn-north-1"),
        ),
        ("bedrock-runtime.us-east-1.amazonaws.com.evil.example", None),
        ("bedrock-agent-runtime.us-east-1.amazonaws.com", None),
        ("bedrock-runtime.US-EAST-1.amazonaws.com", None),
        ("evil.example", None),
    ] {
        assert_eq!(bedrock_host_region(host), region, "{host}");
    }
    assert!(valid_region("eu-central-1"));
    for region in ["", "US-EAST-1", "us_east_1", &"a".repeat(33)] {
        assert!(!valid_region(region), "{region}");
    }
}

#[test]
fn nvidia_nim_group_is_one_segment_followed_by_a_path() {
    assert_eq!(
        nvidia_nim_group("/nvidia_nim/g/v1/infer").as_deref(),
        Some("g")
    );
    for path in ["/nvidia_nim/g", "/nvidia_nim/", "/nvidia_nim//v1/infer"] {
        assert_eq!(nvidia_nim_group(path), None, "{path}");
    }
}

#[test]
fn a_client_api_version_is_used_only_when_the_deployment_lists_it() {
    let allowed: BTreeSet<String> = ["2024-06-01".to_owned()].into();
    assert_eq!(
        chosen_api_version("2024-10-21", None, &allowed),
        Some("2024-10-21")
    );
    assert_eq!(
        chosen_api_version("2024-10-21", Some("2024-06-01"), &allowed),
        Some("2024-06-01")
    );
    assert_eq!(
        chosen_api_version("2024-10-21", Some("2099-01-01"), &allowed),
        None
    );
    assert_eq!(
        chosen_api_version("2024-10-21", Some("2024-10-21"), &BTreeSet::new()),
        None,
        "even the deployment's own version is refused when the client may choose none"
    );
}

#[test]
fn exactly_the_cloud_routes_take_the_deployment_credential_and_declare_no_header() {
    let cloud = [
        Handler::Azure,
        Handler::AzureAi,
        Handler::Bedrock,
        Handler::Mistral,
        Handler::NvidiaNim,
        Handler::Openrouter,
        Handler::Vllm,
        Handler::Watsonx,
    ];
    for handler in Handler::ALL {
        assert_eq!(
            takes_deployment_credential(handler),
            cloud.contains(&handler),
            "{}",
            handler.name()
        );
    }
    let sent = [
        ("authorization", "Bearer client"),
        ("api-key", "client"),
        ("x-amz-security-token", "client"),
        ("x-amz-date", "20200101T000000Z"),
        ("x-amz-content-sha256", "UNSIGNED-PAYLOAD"),
        ("x-goog-user-project", "p"),
        ("content-type", "application/json"),
    ];
    for handler in cloud {
        let crossed = forwarded(handler, &sent);
        assert!(
            crossed.iter().all(|name| name == "content-type"),
            "{}: {crossed:?}",
            handler.name()
        );
    }
}

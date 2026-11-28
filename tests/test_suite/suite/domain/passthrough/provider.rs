use std::collections::BTreeSet;

use litellm_domain::passthrough::headers::request_headers;
use litellm_domain::passthrough::provider::{
    handler_of_prefix, headers, methods, prefixes, route_of, routes,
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

//! Usage parsers of the passthrough (plan P4 Task 25, design §8.18.9).
//!
//! The legacy handlers read in `litellm/proxy/pass_through_endpoints/llm_provider_handlers/`
//! (`anthropic_`, `assembly_`, `azure_speech_`, `cohere_`, `comprehend_medical_`, `cursor_`,
//! `deepgram_listen_`, `fal_ai_`, `gemini_`, `openai_`, `tinyfish_`, `transcribe_`,
//! `vertex_ai_live_`, `vertex_` `passthrough_logging_handler.py`) fix which routes are billed
//! and which fields are read. The response fixtures below are "doc example from memory, not
//! verified against source, not recorded": shapes written from the author's knowledge of the
//! provider documentation page named at each fixture, which was not re-read on the writing date
//! (2026-11-07; the cloud provider fixtures of user ruling 45 on 2026-12-05). They are on the
//! to-verify list of live register section 11. Recorded bytes
//! replace or confirm them when credentials arrive.

use litellm_domain::money::Quantity;
use litellm_domain::passthrough::route::HttpMethod::{self, Delete, Get, Post};
use litellm_domain::passthrough::usage::{
    BatchCreated, Exchange, Facts, Handler, JsonPathError, JsonUsageSpec, MAX_FRAME_BYTES,
    ParseResult, Pricing, SseFrames, SseUsage, Unparsed, parser,
};
use litellm_domain::usage::{ImageQuality, ImageSize, ServiceUnit, Usage, UsageSource};
use rust_decimal::Decimal;
use serde_json::json;

fn headers(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(n, v)| ((*n).to_owned(), (*v).to_owned()))
        .collect()
}

struct Fixture {
    handler: Handler,
    method: HttpMethod,
    path: &'static str,
    query: Option<&'static str>,
    headers: &'static [(&'static str, &'static str)],
    request: &'static str,
    response: &'static str,
    source: &'static str,
    body_driven: bool,
}

impl Fixture {
    fn parse(&self) -> ParseResult {
        self.parse_body(self.response.as_bytes())
    }

    fn parse_body(&self, body: &[u8]) -> ParseResult {
        let sent = headers(self.headers);
        let ex = self.exchange(&sent, 200);
        parser(self.handler).parse(&ex, body)
    }

    fn exchange<'a>(&'a self, sent: &'a [(String, String)], status: u16) -> Exchange<'a> {
        Exchange {
            method: self.method,
            path: self.path,
            query: self.query,
            request_headers: sent,
            request_body: self.request.as_bytes(),
            request_truncated: false,
            status,
        }
    }

    fn applies(&self) -> bool {
        let sent = headers(self.headers);
        parser(self.handler).applies(&self.exchange(&sent, 200))
    }
}

fn fixtures() -> Vec<Fixture> {
    vec![
        Fixture {
            handler: Handler::Anthropic,
            method: Post,
            path: "/v1/messages",
            query: None,
            headers: &[],
            request: r#"{"model":"claude-sonnet-4-20250514","max_tokens":1024,"messages":[{"role":"user","content":"Hello"}]}"#,
            response: r#"{"id":"msg_01XFDUDYJgAACzvnptvVoYEL","type":"message","role":"assistant","content":[{"type":"text","text":"Hello!"}],"model":"claude-sonnet-4-20250514","stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":2095,"output_tokens":503,"cache_creation_input_tokens":2051,"cache_read_input_tokens":2051}}"#,
            source: "https://docs.anthropic.com/en/api/messages",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Assembly,
            method: Post,
            path: "/v2/transcript",
            query: None,
            headers: &[],
            request: r#"{"audio_url":"https://example.com/audio.mp3","speech_model":"best"}"#,
            response: r#"{"id":"5551722-f677-13e1-6f4a-e5ba71c2f3ab","status":"completed","speech_model":"best","audio_url":"https://example.com/audio.mp3","text":"Hello","audio_duration":281,"language_code":"en_us"}"#,
            source: "https://www.assemblyai.com/docs/api-reference/transcripts/get",
            body_driven: true,
        },
        Fixture {
            handler: Handler::AzureSpeech,
            method: Post,
            path: "/speech/recognition/conversation/cognitiveservices/v1",
            query: Some("language=en-US"),
            headers: &[],
            request: "",
            response: r#"{"RecognitionStatus":"Success","DisplayText":"Remind me to buy 5 pencils.","Offset":700000,"Duration":13000000}"#,
            source: "https://learn.microsoft.com/en-us/azure/ai-services/speech-service/rest-speech-to-text-short",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Bespoke,
            method: Post,
            path: "/v1/systemone",
            query: None,
            headers: &[],
            request: r#"{"model":"nimble-latest","state":"s","questions":{"q":{"type":"noul"}}}"#,
            response: r#"{"model":"nimble-latest","answers":{"q":{"type":"noul","noul":0.5}},"usage":{"input_tokens":12,"output_tokens":3}}"#,
            source: "litellm/llms/base_llm/decisions/transformation.py",
            body_driven: true,
        },
        Fixture {
            handler: Handler::EuJev,
            method: Post,
            path: "/v1/systemone",
            query: None,
            headers: &[],
            request: r#"{"model":"any-model","state":"s","questions":{"q":{"type":"noul"}}}"#,
            response: r#"{"model":"any-model","answers":{"q":{"type":"noul","noul":0.5}},"usage":{"input_tokens":12,"output_tokens":3}}"#,
            source: "litellm/llms/base_llm/decisions/transformation.py",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Laya,
            method: Post,
            path: "/v1/systemone",
            query: None,
            headers: &[],
            request: r#"{"model":"english","state":"s","questions":{"q":{"type":"noul"}}}"#,
            response: r#"{"model":"english","answers":{"q":{"type":"noul","noul":0.5}},"usage":{"input_tokens":12,"output_tokens":3}}"#,
            source: "litellm/llms/base_llm/decisions/transformation.py",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Cohere,
            method: Post,
            path: "/v2/chat",
            query: None,
            headers: &[],
            request: r#"{"model":"command-r-plus-08-2024","messages":[{"role":"user","content":"hello"}]}"#,
            response: r#"{"id":"c14c80c3-18eb-4519-9460-6c92edd8cfb4","finish_reason":"COMPLETE","message":{"role":"assistant","content":[{"type":"text","text":"Hi"}]},"usage":{"billed_units":{"input_tokens":9,"output_tokens":415},"tokens":{"input_tokens":69,"output_tokens":415}}}"#,
            source: "https://docs.cohere.com/reference/chat",
            body_driven: true,
        },
        Fixture {
            handler: Handler::ComprehendMedical,
            method: Post,
            path: "/",
            query: None,
            headers: &[(
                "X-Amz-Target",
                "ComprehendMedical_20181030.DetectEntitiesV2",
            )],
            request: r#"{"Text":"cerazette 75 mcg daily"}"#,
            response: r#"{"Entities":[],"UnmappedAttributes":[],"PaginationToken":null}"#,
            source: "https://docs.aws.amazon.com/comprehend-medical/latest/api/API_DetectEntitiesV2.html",
            body_driven: false,
        },
        Fixture {
            handler: Handler::Cursor,
            method: Get,
            path: "/v0/agents/bc_abc123",
            query: None,
            headers: &[],
            request: "",
            response: r#"{"id":"bc_abc123","name":"Add README Documentation","status":"FINISHED"}"#,
            source: "https://docs.cursor.com/en/background-agent/api/agent-status",
            body_driven: false,
        },
        Fixture {
            handler: Handler::DeepgramListen,
            method: Post,
            path: "/v1/listen",
            query: Some("model=nova-2&smart_format=true"),
            headers: &[],
            request: "",
            response: r#"{"metadata":{"request_id":"a847f427-4ad5-4d67-9b95-db801e58251c","created":"2024-05-12T18:57:13.426Z","duration":25.5,"channels":2,"models":["30089e05-99d1-4376-b32e-c263170674af"]},"results":{"channels":[]}}"#,
            source: "https://developers.deepgram.com/reference/speech-to-text-api/listen",
            body_driven: true,
        },
        Fixture {
            handler: Handler::FalAi,
            method: Post,
            path: "/fal-ai/flux/dev",
            query: None,
            headers: &[],
            request: r#"{"prompt":"a cat","num_images":2}"#,
            response: r#"{"status":"IN_QUEUE","request_id":"80e732af-660e-45cd-bd63-580e4f2a94cc","response_url":"https://queue.fal.run/fal-ai/flux/requests/80e732af-660e-45cd-bd63-580e4f2a94cc"}"#,
            source: "https://docs.fal.ai/model-endpoints/queue",
            body_driven: false,
        },
        Fixture {
            handler: Handler::Gemini,
            method: Post,
            path: "/v1beta/models/gemini-2.0-flash:generateContent",
            query: None,
            headers: &[],
            request: r#"{"contents":[{"parts":[{"text":"Hi"}]}]}"#,
            response: r#"{"candidates":[{"content":{"parts":[{"text":"Hello"}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":23,"totalTokenCount":34,"promptTokensDetails":[{"modality":"TEXT","tokenCount":11}],"candidatesTokensDetails":[{"modality":"TEXT","tokenCount":23}]},"modelVersion":"gemini-2.0-flash"}"#,
            source: "https://ai.google.dev/api/generate-content",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Openai,
            method: Post,
            path: "/v1/chat/completions",
            query: None,
            headers: &[],
            request: r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#,
            response: r#"{"id":"chatcmpl-B9MHDbslfkBeAs8l4bebGdFOJ6PeG","object":"chat.completion","created":1741570283,"model":"gpt-4o-2024-08-06","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1117,"completion_tokens":46,"total_tokens":1163,"prompt_tokens_details":{"cached_tokens":100,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":6,"audio_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0}}}"#,
            source: "https://platform.openai.com/docs/api-reference/chat/object",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Azure,
            method: Post,
            path: "/openai/deployments/gpt-4o/chat/completions",
            query: Some("api-version=2024-10-21"),
            headers: &[],
            request: r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            response: r#"{"id":"chatcmpl-az1","object":"chat.completion","created":1741570283,"model":"gpt-4o-2024-08-06","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}"#,
            source: "https://learn.microsoft.com/en-us/azure/ai-services/openai/reference",
            body_driven: true,
        },
        Fixture {
            handler: Handler::AzureAi,
            method: Post,
            path: "/models/chat/completions",
            query: Some("api-version=2024-05-01-preview"),
            headers: &[],
            request: r#"{"model":"mistral-large","messages":[{"role":"user","content":"hi"}]}"#,
            response: r#"{"id":"chatcmpl-ai1","object":"chat.completion","created":1741570283,"model":"mistral-large","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}"#,
            source: "https://learn.microsoft.com/en-us/azure/ai-foundry/model-inference/reference/reference-model-inference-chat-completions",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Bedrock,
            method: Post,
            path: "/model/anthropic.claude-3-5-sonnet-20240620-v1%3A0/converse",
            query: None,
            headers: &[],
            request: r#"{"messages":[{"role":"user","content":[{"text":"hi"}]}],"inferenceConfig":{"maxTokens":64}}"#,
            response: r#"{"output":{"message":{"role":"assistant","content":[{"text":"Hello"}]}},"stopReason":"end_turn","usage":{"inputTokens":30,"outputTokens":7,"totalTokens":37},"metrics":{"latencyMs":420}}"#,
            source: "https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Mistral,
            method: Post,
            path: "/v1/chat/completions",
            query: None,
            headers: &[],
            request: r#"{"model":"mistral-large-latest","messages":[{"role":"user","content":"hi"}]}"#,
            response: r#"{"id":"cmpl-m1","object":"chat.completion","created":1741570283,"model":"mistral-large-latest","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":4,"total_tokens":16}}"#,
            source: "https://docs.mistral.ai/api/#tag/chat/operation/chat_completion_v1_chat_completions_post",
            body_driven: true,
        },
        Fixture {
            handler: Handler::NvidiaNim,
            method: Post,
            path: "/v1/chat/completions",
            query: None,
            headers: &[],
            request: r#"{"model":"meta/llama-3.1-8b-instruct","messages":[{"role":"user","content":"hi"}]}"#,
            response: r#"{"id":"chat-n1","object":"chat.completion","created":1741570283,"model":"meta/llama-3.1-8b-instruct","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":11,"completion_tokens":3,"total_tokens":14}}"#,
            source: "https://docs.api.nvidia.com/nim/reference/meta-llama-3_1-8b-infer",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Openrouter,
            method: Post,
            path: "/api/v1/chat/completions",
            query: None,
            headers: &[],
            request: r#"{"model":"openai/gpt-4o","messages":[{"role":"user","content":"hi"}]}"#,
            response: r#"{"id":"gen-o1","object":"chat.completion","created":1741570283,"model":"openai/gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}"#,
            source: "https://openrouter.ai/docs/api-reference/chat-completion",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Vllm,
            method: Post,
            path: "/v1/chat/completions",
            query: None,
            headers: &[],
            request: r#"{"model":"meta-llama/Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"hi"}]}"#,
            response: r#"{"id":"chatcmpl-v1","object":"chat.completion","created":1741570283,"model":"meta-llama/Llama-3.1-8B-Instruct","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":2,"total_tokens":11}}"#,
            source: "https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Watsonx,
            method: Post,
            path: "/ml/v1/text/generation",
            query: Some("version=2024-03-13"),
            headers: &[],
            request: r#"{"model_id":"ibm/granite-3-8b-instruct","input":"hi","project_id":"p"}"#,
            response: r#"{"model_id":"ibm/granite-3-8b-instruct","created_at":"2024-05-01T10:00:00.000Z","results":[{"generated_text":"Hello","generated_token_count":5,"input_token_count":2,"stop_reason":"eos_token"}]}"#,
            source: "https://cloud.ibm.com/apidocs/watsonx-ai#text-generation",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Tinyfish,
            method: Post,
            path: "/v1/automation/run",
            query: None,
            headers: &[],
            request: r#"{"url":"https://example.com","goal":"find the price"}"#,
            response: r#"{"run_id":"run_123","status":"COMPLETED","num_of_steps":7,"result":{"price":"9.99"},"error":null}"#,
            source: "https://docs.tinyfish.ai/",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Transcribe,
            method: Post,
            path: "/",
            query: None,
            headers: &[("X-Amz-Target", "Transcribe.StartTranscriptionJob")],
            request: r#"{"TranscriptionJobName":"job1","Media":{"MediaFileUri":"s3://bucket/a.mp3"},"LanguageCode":"en-US"}"#,
            response: r#"{"TranscriptionJob":{"TranscriptionJobName":"job1","TranscriptionJobStatus":"IN_PROGRESS"}}"#,
            source: "https://docs.aws.amazon.com/transcribe/latest/APIReference/API_StartTranscriptionJob.html",
            body_driven: false,
        },
        Fixture {
            handler: Handler::VertexAiLive,
            method: Get,
            path: "/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
            query: None,
            headers: &[],
            request: r#"{"setup":{"model":"projects/p/locations/us-central1/publishers/google/models/gemini-live-2.5-flash"}}"#,
            response: "",
            source: "https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-live",
            body_driven: true,
        },
        Fixture {
            handler: Handler::Vertex,
            method: Post,
            path: "/v1/projects/p/locations/us-central1/publishers/google/models/gemini-2.0-flash:generateContent",
            query: None,
            headers: &[],
            request: r#"{"contents":[{"role":"user","parts":[{"text":"Hi"}]}]}"#,
            response: r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"Hello"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":23,"totalTokenCount":34},"modelVersion":"gemini-2.0-flash"}"#,
            source: "https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference",
            body_driven: true,
        },
    ]
}

fn fixture(handler: Handler) -> Fixture {
    fixtures()
        .into_iter()
        .find(|f| f.handler == handler)
        .unwrap_or_else(|| panic!("no fixture for {}", handler.name()))
}

fn facts(result: ParseResult) -> Facts {
    match result {
        ParseResult::Authoritative(facts) | ParseResult::Derived(facts) => facts,
        ParseResult::Unparseable(reason) => panic!("unparsed: {}", reason.name()),
    }
}

fn unparsed(result: ParseResult) -> Unparsed {
    match result {
        ParseResult::Unparseable(reason) => reason,
        other => panic!("parsed: {other:?}"),
    }
}

fn secs(value: &str) -> Quantity {
    Quantity::new(value.parse().unwrap()).unwrap()
}

fn seconds_of(usage: &Usage) -> Quantity {
    *usage.service.get(&ServiceUnit::AudioInSeconds).unwrap()
}

fn stream(handler: Handler, ex: &Exchange<'_>, frames: &[&str]) -> ParseResult {
    let frames: Vec<&[u8]> = frames.iter().map(|f| f.as_bytes()).collect();
    parser(handler).aggregate_stream(ex, &frames)
}

fn post<'a>(path: &'a str, request: &'a str, sent: &'a [(String, String)]) -> Exchange<'a> {
    Exchange {
        method: Post,
        path,
        query: None,
        request_headers: sent,
        request_body: request.as_bytes(),
        request_truncated: false,
        status: 200,
    }
}

#[test]
fn every_handler_has_a_documented_fixture_with_its_source() {
    let covered: Vec<Handler> = fixtures().iter().map(|f| f.handler).collect();
    for handler in Handler::ALL {
        assert!(covered.contains(&handler), "{}", handler.name());
    }
    assert_eq!(covered.len(), Handler::ALL.len());
    for fixture in fixtures() {
        assert!(
            fixture.source.starts_with("https://") || fixture.source.starts_with("litellm/llms/"),
            "{}",
            fixture.handler.name()
        );
        assert!(fixture.applies(), "{}", fixture.handler.name());
    }
}

#[test]
fn unknown_shapes_are_unparsed_never_zero() {
    let junk: [&[u8]; 8] = [
        b"",
        b"null",
        b"[]",
        b"{}",
        b"true",
        b"not json at all",
        br#"{"usage":"many"}"#,
        br#"{"usage":{"unexpected":1},"status":"completed","type":"message"}"#,
    ];
    for fixture in fixtures().iter().filter(|f| f.body_driven) {
        if fixture.handler == Handler::VertexAiLive {
            continue;
        }
        assert!(fixture.applies(), "{}", fixture.handler.name());
        for body in junk {
            let result = fixture.parse_body(body);
            assert!(
                matches!(result, ParseResult::Unparseable(_)),
                "{} accepted {:?} as {result:?}",
                fixture.handler.name(),
                String::from_utf8_lossy(body)
            );
        }
    }
}

#[test]
fn oversized_bodies_are_not_buffered_for_parsing() {
    let big = vec![b' '; 8 * 1024 * 1024 + 1];
    for fixture in fixtures().iter().filter(|f| f.body_driven) {
        if fixture.handler == Handler::VertexAiLive {
            continue;
        }
        assert_eq!(
            unparsed(fixture.parse_body(&big)),
            Unparsed::TooLarge,
            "{}",
            fixture.handler.name()
        );
    }
}

#[test]
fn usage_parser_anthropic_extracts_tokens_or_units() {
    let f = fixture(Handler::Anthropic);
    let parsed = facts(f.parse());
    assert_eq!(parsed.model.as_deref(), Some("claude-sonnet-4-20250514"));
    assert_eq!(parsed.pricing, Pricing::Catalog);
    let u = parsed.usage;
    assert_eq!(
        (
            u.input_uncached,
            u.cache_read,
            u.cache_write_5m,
            u.output_text
        ),
        (2095, 2051, 2051, 503)
    );
    assert_eq!(u.usage_source, UsageSource::Upstream);
    assert!(matches!(f.parse(), ParseResult::Authoritative(_)));

    let sent = headers(&[]);
    let ex = post("/v1/messages", "", &sent);
    let frames = [
        r#"{"type":"message_start","message":{"id":"msg_1nZdL29xx5MUA1yADyHTEsnR8uuvGzszyY","type":"message","role":"assistant","content":[],"model":"claude-opus-4-20250514","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":25,"output_tokens":1}}}"#,
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#,
        r#"{"type":"content_block_stop","index":0}"#,
        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":15}}"#,
        r#"{"type":"message_stop"}"#,
    ];
    let streamed = facts(stream(Handler::Anthropic, &ex, &frames));
    assert_eq!(streamed.model.as_deref(), Some("claude-opus-4-20250514"));
    assert_eq!(
        (streamed.usage.input_uncached, streamed.usage.output_text),
        (25, 15)
    );

    let cut = stream(Handler::Anthropic, &ex, &frames[..3]);
    assert_eq!(unparsed(cut), Unparsed::Incomplete);
    let mut live = parser(Handler::Anthropic).stream(&ex);
    for frame in &frames[..3] {
        live.frame(frame.as_bytes());
    }
    let partial = live.partial().unwrap();
    assert_eq!((partial.input_uncached, partial.output_text), (25, 1));

    let failed = [
        frames[0],
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
    ];
    assert_eq!(
        unparsed(stream(Handler::Anthropic, &ex, &failed)),
        Unparsed::UpstreamFailed
    );
    let error_body = br#"{"type":"error","error":{"type":"invalid_request_error","message":"x"}}"#;
    assert_eq!(
        unparsed(parser(Handler::Anthropic).parse(&ex, error_body)),
        Unparsed::UpstreamFailed
    );
}

#[test]
fn usage_parser_assembly_extracts_tokens_or_units() {
    let f = fixture(Handler::Assembly);
    let parsed = facts(f.parse());
    assert_eq!(parsed.model.as_deref(), Some("best"));
    assert_eq!(seconds_of(&parsed.usage), secs("281"));
    let queued = br#"{"id":"1","status":"queued","speech_model":"best","audio_duration":null}"#;
    assert_eq!(unparsed(f.parse_body(queued)), Unparsed::Pending);
    let error = br#"{"id":"1","status":"error","error":"download failed"}"#;
    assert_eq!(unparsed(f.parse_body(error)), Unparsed::UpstreamFailed);
    let zero = br#"{"id":"1","status":"completed","audio_duration":0}"#;
    assert_eq!(unparsed(f.parse_body(zero)), Unparsed::UsageAbsent);
}

#[test]
fn usage_parser_azure_speech_extracts_tokens_or_units() {
    let short = fixture(Handler::AzureSpeech);
    let parsed = facts(short.parse());
    assert_eq!(parsed.model.as_deref(), Some("azure/speech/azure-stt"));
    assert_eq!(seconds_of(&parsed.usage), secs("1.37"));

    let sent = headers(&[]);
    let fast = Exchange {
        method: Post,
        path: "/speechtotext/transcriptions:transcribe",
        query: Some("api-version=2024-11-15"),
        request_headers: &sent,
        request_body: b"",
        request_truncated: false,
        status: 200,
    };
    let body =
        br#"{"durationMilliseconds":2710,"combinedPhrases":[{"text":"Hello"}],"phrases":[]}"#;
    let parsed = facts(parser(Handler::AzureSpeech).parse(&fast, body));
    assert_eq!(seconds_of(&parsed.usage), secs("2.71"));

    let batch = Exchange {
        path: "/speechtotext/transcriptions",
        ..fast
    };
    assert!(
        !parser(Handler::AzureSpeech).applies(&batch),
        "a batch transcription is billed when it finishes, not when it is created"
    );
    let no_match = br#"{"RecognitionStatus":"NoMatch","Offset":0,"Duration":0}"#;
    assert_eq!(unparsed(short.parse_body(no_match)), Unparsed::UsageAbsent);
}

#[test]
fn usage_parser_cohere_extracts_tokens_or_units() {
    let f = fixture(Handler::Cohere);
    let parsed = facts(f.parse());
    assert_eq!(parsed.model.as_deref(), Some("command-r-plus-08-2024"));
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (9, 415)
    );

    let v1 = br#"{"text":"Hi","meta":{"api_version":{"version":"1"},"billed_units":{"input_tokens":4,"output_tokens":22},"tokens":{"input_tokens":50,"output_tokens":22}}}"#;
    let parsed = facts(f.parse_body(v1));
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (4, 22)
    );

    let sent = headers(&[]);
    let embed = post(
        "/v2/embed",
        r#"{"model":"embed-v4.0","texts":["hello"]}"#,
        &sent,
    );
    let body = br#"{"id":"1","embeddings":{"float":[[0.1]]},"texts":["hello"],"meta":{"api_version":{"version":"2"},"billed_units":{"input_tokens":1}}}"#;
    let parsed = facts(parser(Handler::Cohere).parse(&embed, body));
    assert_eq!(parsed.model.as_deref(), Some("embed-v4.0"));
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (1, 0)
    );

    let chat = post("/v2/chat", "{}", &sent);
    let v2_stream = [
        r#"{"type":"message-start","id":"1","delta":{"message":{"role":"assistant"}}}"#,
        r#"{"type":"content-delta","index":0,"delta":{"message":{"content":{"text":"Hi"}}}}"#,
        r#"{"type":"message-end","id":"1","delta":{"finish_reason":"COMPLETE","usage":{"billed_units":{"input_tokens":9,"output_tokens":415},"tokens":{"input_tokens":69,"output_tokens":415}}}}"#,
    ];
    let parsed = facts(stream(Handler::Cohere, &chat, &v2_stream));
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (9, 415)
    );
    let v1_stream = [
        r#"{"event_type":"text-generation","text":"Hi"}"#,
        r#"{"event_type":"stream-end","finish_reason":"COMPLETE","response":{"text":"Hi","meta":{"billed_units":{"input_tokens":4,"output_tokens":22}}}}"#,
    ];
    let parsed = facts(stream(Handler::Cohere, &chat, &v1_stream));
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (4, 22)
    );
    assert_eq!(
        unparsed(stream(Handler::Cohere, &chat, &v2_stream[..2])),
        Unparsed::UsageAbsent
    );
    assert!(!parser(Handler::Cohere).applies(&post("/v2/rerank", "{}", &sent)));
}

#[test]
fn usage_parser_comprehend_medical_extracts_tokens_or_units() {
    let f = fixture(Handler::ComprehendMedical);
    assert!(f.applies());
    let result = f.parse();
    assert!(matches!(result, ParseResult::Derived(_)), "{result:?}");
    let parsed = facts(result);
    assert_eq!(
        parsed.model.as_deref(),
        Some("comprehendmedical/DetectEntitiesV2")
    );
    assert_eq!(
        parsed.pricing,
        Pricing::Unrated {
            unit: "comprehend_medical_unit".to_owned(),
            quantity: Decimal::ONE
        }
    );

    let text = "é".repeat(250);
    let request = json!({ "Text": text }).to_string();
    let sent = headers(&[("x-amz-target", "ComprehendMedical_20181030.InferRxNorm")]);
    let ex = post("/", &request, &sent);
    let parsed = facts(parser(Handler::ComprehendMedical).parse(&ex, b"{}"));
    assert_eq!(
        parsed.pricing,
        Pricing::Unrated {
            unit: "comprehend_medical_unit".to_owned(),
            quantity: Decimal::from(3)
        },
        "billed per started 100 characters, counted as characters and not bytes"
    );
    let empty = post("/", r#"{"Text":""}"#, &sent);
    let parsed = facts(parser(Handler::ComprehendMedical).parse(&empty, b"{}"));
    assert!(
        matches!(parsed.pricing, Pricing::Unrated { quantity, .. } if quantity == Decimal::ONE)
    );

    let other = headers(&[(
        "x-amz-target",
        "ComprehendMedical_20181030.DescribeEntitiesDetectionV2Job",
    )]);
    assert!(!parser(Handler::ComprehendMedical).applies(&post("/", &request, &other)));
    let comprehend = headers(&[("x-amz-target", "Comprehend_20171127.DetectEntities")]);
    assert!(!parser(Handler::ComprehendMedical).applies(&post("/", &request, &comprehend)));
    let no_text = post("/", "{}", &sent);
    assert_eq!(
        unparsed(parser(Handler::ComprehendMedical).parse(&no_text, b"{}")),
        Unparsed::UsageAbsent
    );
}

#[test]
fn usage_parser_cursor_extracts_tokens_or_units() {
    let f = fixture(Handler::Cursor);
    let parsed = facts(f.parse());
    assert_eq!(parsed.pricing, Pricing::Free);
    assert_eq!(parsed.model.as_deref(), Some("cursor:agent:status"));
    let sent = headers(&[]);
    let cases = [
        (Post, "/v0/agents", "cursor:agent:create"),
        (Get, "/v0/agents", "cursor:agent:list"),
        (Post, "/v0/agents/bc_1/followup", "cursor:agent:followup"),
        (Delete, "/v0/agents/bc_1", "cursor:agent:delete"),
        (
            Get,
            "/v0/agents/bc_1/conversation",
            "cursor:agent:conversation",
        ),
        (Get, "/v0/models", "cursor:models:list"),
        (Get, "/v0/unknown/", "cursor:get:/v0/unknown"),
    ];
    for (method, path, operation) in cases {
        let ex = Exchange {
            method,
            path,
            query: None,
            request_headers: &sent,
            request_body: b"",
            request_truncated: false,
            status: 200,
        };
        assert!(parser(Handler::Cursor).applies(&ex));
        let parsed = facts(parser(Handler::Cursor).parse(&ex, b"{}"));
        assert_eq!(parsed.model.as_deref(), Some(operation), "{path}");
    }
}

#[test]
fn usage_parser_deepgram_listen_extracts_tokens_or_units() {
    let f = fixture(Handler::DeepgramListen);
    let parsed = facts(f.parse());
    assert_eq!(parsed.model.as_deref(), Some("nova-2"));
    assert_eq!(
        seconds_of(&parsed.usage),
        secs("51"),
        "25.5 seconds on 2 channels"
    );
    let mono = br#"{"metadata":{"duration":3.25}}"#;
    assert_eq!(seconds_of(&facts(f.parse_body(mono)).usage), secs("3.25"));

    let sent = headers(&[]);
    let ex = Exchange {
        method: Get,
        path: "/v1/listen",
        query: Some("model=nova-3&channels=1"),
        request_headers: &sent,
        request_body: b"",
        request_truncated: false,
        status: 101,
    };
    let frames = [
        r#"{"type":"Results","start":0.0,"duration":1.5,"channel_index":[0,1],"is_final":true}"#,
        r#"{"type":"Results","start":1.5,"duration":1.25,"channel_index":[0,1],"is_final":true}"#,
    ];
    let by_results = facts(stream(Handler::DeepgramListen, &ex, &frames));
    assert_eq!(by_results.model.as_deref(), Some("nova-3"));
    assert_eq!(seconds_of(&by_results.usage), secs("2.75"));
    let with_metadata = [
        frames[0],
        frames[1],
        r#"{"type":"Metadata","request_id":"1","duration":3.25,"channels":2}"#,
    ];
    let by_metadata = facts(stream(Handler::DeepgramListen, &ex, &with_metadata));
    assert_eq!(seconds_of(&by_metadata.usage), secs("6.5"));
    assert_eq!(
        unparsed(stream(
            Handler::DeepgramListen,
            &ex,
            &[r#"{"type":"SpeechStarted"}"#]
        )),
        Unparsed::UsageAbsent
    );
}

#[test]
fn usage_parser_fal_ai_extracts_tokens_or_units() {
    let f = fixture(Handler::FalAi);
    let result = f.parse();
    assert!(matches!(result, ParseResult::Derived(_)), "{result:?}");
    let parsed = facts(result);
    assert_eq!(parsed.model.as_deref(), Some("fal-ai/flux/dev"));
    assert_eq!(parsed.usage.usage_source, UsageSource::Estimated);
    let unit = ServiceUnit::ImageCount {
        size: ImageSize::new("auto"),
        quality: ImageQuality::new("auto"),
    };
    assert_eq!(
        parsed.usage.service.get(&unit),
        Some(&Quantity::from_u64(2))
    );

    let sent = headers(&[]);
    let default = post("/fal-ai/flux/dev", r#"{"prompt":"a cat"}"#, &sent);
    let parsed = facts(parser(Handler::FalAi).parse(&default, b"{}"));
    assert_eq!(
        parsed.usage.service.get(&unit),
        Some(&Quantity::from_u64(1))
    );
    let huge = post("/fal-ai/flux/dev", r#"{"num_images":4000000000}"#, &sent);
    assert_eq!(
        unparsed(parser(Handler::FalAi).parse(&huge, b"{}")),
        Unparsed::UsageInvalid
    );
    let result_fetch = Exchange {
        path: "/fal-ai/flux/requests/80e7/status",
        ..default
    };
    assert!(
        !parser(Handler::FalAi).applies(&result_fetch),
        "a polled result is not billed again"
    );
}

#[test]
fn usage_parser_gemini_extracts_tokens_or_units() {
    let f = fixture(Handler::Gemini);
    let parsed = facts(f.parse());
    assert_eq!(parsed.model.as_deref(), Some("gemini-2.0-flash"));
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (11, 23)
    );

    let modal = br#"{"usageMetadata":{"promptTokenCount":11,"cachedContentTokenCount":0,"candidatesTokenCount":23,"thoughtsTokenCount":7,"promptTokensDetails":[{"modality":"AUDIO","tokenCount":6},{"modality":"TEXT","tokenCount":5}],"candidatesTokensDetails":[{"modality":"AUDIO","tokenCount":3},{"modality":"TEXT","tokenCount":20}]}}"#;
    let u = facts(f.parse_body(modal)).usage;
    assert_eq!(
        (
            u.input_uncached,
            u.audio_in,
            u.output_text,
            u.audio_out,
            u.output_reasoning
        ),
        (5, 6, 20, 3, 7),
        "audio tokens are billed as audio, not as text"
    );

    let array = br#"[{"candidates":[],"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":5}},{"candidates":[],"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":23}}]"#;
    let u = facts(f.parse_body(array)).usage;
    assert_eq!((u.input_uncached, u.output_text), (11, 23));

    let sent = headers(&[]);
    let ex = post(
        "/v1beta/models/gemini-2.0-flash:streamGenerateContent",
        "{}",
        &sent,
    );
    let frames = [
        r#"{"candidates":[{"content":{"parts":[{"text":"Hel"}]}}],"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":5}}"#,
        r#"{"candidates":[{"content":{"parts":[{"text":"lo"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":23,"totalTokenCount":34}}"#,
    ];
    let streamed = facts(stream(Handler::Gemini, &ex, &frames));
    assert_eq!(streamed.model.as_deref(), Some("gemini-2.0-flash"));
    assert_eq!(
        (streamed.usage.input_uncached, streamed.usage.output_text),
        (11, 23)
    );
    assert_eq!(
        unparsed(stream(Handler::Gemini, &ex, &[r#"{"candidates":[]}"#])),
        Unparsed::UsageAbsent
    );

    let embed = post(
        "/v1beta/models/text-embedding-004:embedContent",
        "{}",
        &sent,
    );
    assert_eq!(
        unparsed(parser(Handler::Gemini).parse(&embed, br#"{"embedding":{"values":[0.1]}}"#)),
        Unparsed::UsageAbsent,
        "a response without a count is not billed as zero"
    );
    let video = post(
        "/v1beta/models/veo-3.0-generate-001:predictLongRunning",
        "{}",
        &sent,
    );
    assert_eq!(
        unparsed(parser(Handler::Gemini).parse(&video, br#"{"name":"models/veo/operations/x"}"#)),
        Unparsed::Pending
    );
    let raw = post("/v1beta/models/x:rawPredict", "{}", &sent);
    assert!(!parser(Handler::Gemini).applies(&raw));
}

#[test]
fn usage_parser_openai_extracts_tokens_or_units() {
    let f = fixture(Handler::Openai);
    let parsed = facts(f.parse());
    assert_eq!(parsed.model.as_deref(), Some("gpt-4o-2024-08-06"));
    let u = parsed.usage;
    assert_eq!(
        (
            u.input_uncached,
            u.cache_read,
            u.output_text,
            u.output_reasoning
        ),
        (1017, 100, 40, 6)
    );

    let sent = headers(&[]);
    let chat = post("/v1/chat/completions", r#"{"model":"gpt-4o-mini"}"#, &sent);
    let frames = [
        r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"Hi"}}],"usage":null}"#,
        r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[],"usage":{"prompt_tokens":9,"completion_tokens":12,"total_tokens":21}}"#,
        "[DONE]",
    ];
    let streamed = facts(stream(Handler::Openai, &chat, &frames));
    assert_eq!(streamed.model.as_deref(), Some("gpt-4o-mini"));
    assert_eq!(
        (streamed.usage.input_uncached, streamed.usage.output_text),
        (9, 12)
    );
    assert_eq!(
        unparsed(stream(Handler::Openai, &chat, &[frames[0], "[DONE]"])),
        Unparsed::UsageAbsent,
        "a stream the client did not ask usage of is billed at the bound"
    );

    let embeddings = post("/v1/embeddings", "{}", &sent);
    let body = br#"{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"model":"text-embedding-3-small","usage":{"prompt_tokens":8,"total_tokens":8}}"#;
    let u = facts(parser(Handler::Openai).parse(&embeddings, body)).usage;
    assert_eq!((u.input_uncached, u.output_text), (8, 0));

    let responses = post("/v1/responses", "{}", &sent);
    let body = br#"{"id":"resp_67cc","object":"response","status":"completed","model":"gpt-4o-2024-08-06","output":[],"usage":{"input_tokens":36,"input_tokens_details":{"cached_tokens":0},"output_tokens":87,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":123}}"#;
    let u = facts(parser(Handler::Openai).parse(&responses, body)).usage;
    assert_eq!((u.input_uncached, u.output_text), (36, 87));
    let background =
        br#"{"id":"resp_1","object":"response","status":"queued","model":"o3","usage":null}"#;
    assert_eq!(
        unparsed(parser(Handler::Openai).parse(&responses, background)),
        Unparsed::Pending
    );
    let events = [
        r#"{"type":"response.created","response":{"status":"in_progress","usage":null}}"#,
        r#"{"type":"response.completed","response":{"status":"completed","model":"gpt-4o-2024-08-06","usage":{"input_tokens":36,"output_tokens":87,"input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":0},"total_tokens":123}}}"#,
    ];
    let u = facts(stream(Handler::Openai, &responses, &events)).usage;
    assert_eq!((u.input_uncached, u.output_text), (36, 87));
    let failed = [r#"{"type":"response.failed","response":{"status":"failed"}}"#];
    assert_eq!(
        unparsed(stream(Handler::Openai, &responses, &failed)),
        Unparsed::UpstreamFailed
    );

    let images = post("/v1/images/generations", "{}", &sent);
    let tokens = br#"{"created":1,"data":[{"b64_json":"AA"}],"usage":{"total_tokens":100,"input_tokens":50,"output_tokens":50,"input_tokens_details":{"text_tokens":10,"image_tokens":40}}}"#;
    let u = facts(parser(Handler::Openai).parse(&images, tokens)).usage;
    assert_eq!((u.input_uncached, u.image_in, u.image_out), (10, 40, 50));
    let request = r#"{"model":"dall-e-3","prompt":"x","size":"1024x1792","quality":"hd"}"#;
    let counted = post("/v1/images/generations", request, &sent);
    let body = br#"{"created":1,"data":[{"url":"https://x/1.png"},{"url":"https://x/2.png"}]}"#;
    let parsed = facts(parser(Handler::Openai).parse(&counted, body));
    assert_eq!(parsed.model.as_deref(), Some("dall-e-3"));
    let unit = ServiceUnit::ImageCount {
        size: ImageSize::new("1024x1792"),
        quality: ImageQuality::new("hd"),
    };
    assert_eq!(
        parsed.usage.service.get(&unit),
        Some(&Quantity::from_u64(2))
    );
    let none = br#"{"created":1,"data":[]}"#;
    assert_eq!(
        unparsed(parser(Handler::Openai).parse(&counted, none)),
        Unparsed::UsageAbsent
    );
}

#[test]
fn openai_billed_routes_are_the_creating_calls_only() {
    let sent = headers(&[]);
    let openai = parser(Handler::Openai);
    let billed = [
        (Post, "/v1/chat/completions"),
        (Post, "/openai/deployments/gpt-4o/chat/completions"),
        (Post, "/v1/embeddings"),
        (Post, "/v1/responses"),
        (Post, "/v1/images/generations"),
        (Post, "/v1/images/edits"),
    ];
    let unbilled = [
        (Get, "/v1/responses/resp_1"),
        (Delete, "/v1/responses/resp_1"),
        (Post, "/v1/responses/resp_1/cancel"),
        (Post, "/v1/responses/input_tokens"),
        (Get, "/v1/responses/resp_1/input_items"),
        (Get, "/v1/models"),
        (Post, "/v1/files"),
    ];
    for (method, path) in billed {
        let ex = Exchange {
            method,
            path,
            query: None,
            request_headers: &sent,
            request_body: b"",
            request_truncated: false,
            status: 200,
        };
        assert!(openai.applies(&ex), "{path}");
    }
    for (method, path) in unbilled {
        let ex = Exchange {
            method,
            path,
            query: None,
            request_headers: &sent,
            request_body: b"",
            request_truncated: false,
            status: 200,
        };
        assert!(!openai.applies(&ex), "{path}");
    }
}

#[test]
fn usage_parser_tinyfish_extracts_tokens_or_units() {
    let f = fixture(Handler::Tinyfish);
    let parsed = facts(f.parse());
    assert_eq!(
        parsed.pricing,
        Pricing::Unrated {
            unit: "tinyfish_step".to_owned(),
            quantity: Decimal::from(7)
        }
    );
    let failed = br#"{"run_id":"run_1","status":"FAILED","num_of_steps":3}"#;
    assert_eq!(
        facts(f.parse_body(failed)).pricing,
        Pricing::Free,
        "only completed runs are invoiced"
    );
    let running = br#"{"run_id":"run_1","status":"RUNNING"}"#;
    assert_eq!(unparsed(f.parse_body(running)), Unparsed::UnknownShape);
    let no_steps = br#"{"run_id":"run_1","status":"COMPLETED"}"#;
    assert_eq!(unparsed(f.parse_body(no_steps)), Unparsed::UsageAbsent);

    let sent = headers(&[]);
    let submit = post("/v1/automation/run-async", "{}", &sent);
    assert_eq!(
        unparsed(parser(Handler::Tinyfish).parse(&submit, br#"{"run_id":"run_1"}"#)),
        Unparsed::Pending
    );
    let poll = Exchange {
        method: Get,
        path: "/v1/runs/run_1",
        ..submit
    };
    assert!(!parser(Handler::Tinyfish).applies(&poll));
}

#[test]
fn usage_parser_transcribe_extracts_tokens_or_units() {
    let f = fixture(Handler::Transcribe);
    assert!(f.applies());
    assert_eq!(unparsed(f.parse()), Unparsed::Pending);
    for operation in [
        "GetTranscriptionJob",
        "ListTranscriptionJobs",
        "DeleteTranscriptionJob",
    ] {
        let target = format!("Transcribe.{operation}");
        let sent = headers(&[("X-Amz-Target", target.as_str())]);
        assert!(
            !parser(Handler::Transcribe).applies(&post("/", "{}", &sent)),
            "{operation}"
        );
    }
    let sent = headers(&[]);
    assert!(!parser(Handler::Transcribe).applies(&post("/", "{}", &sent)));
}

#[test]
fn usage_parser_vertex_ai_live_extracts_tokens_or_units() {
    let f = fixture(Handler::VertexAiLive);
    assert!(f.applies());
    let sent = headers(&[]);
    let ex = f.exchange(&sent, 101);
    let frames = [
        r#"{"setupComplete":{}}"#,
        r#"{"serverContent":{"modelTurn":{"parts":[{"text":"Hi"}]}}}"#,
        r#"{"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":4,"totalTokenCount":14,"promptTokensDetails":[{"modality":"AUDIO","tokenCount":6},{"modality":"TEXT","tokenCount":4}]}}"#,
        r#"{"serverContent":{"turnComplete":true}}"#,
        r#"{"usageMetadata":{"promptTokenCount":20,"responseTokenCount":8,"totalTokenCount":28}}"#,
    ];
    let parsed = facts(stream(Handler::VertexAiLive, &ex, &frames));
    assert_eq!(parsed.model.as_deref(), Some("gemini-live-2.5-flash"));
    let u = parsed.usage;
    assert_eq!(
        (u.input_uncached, u.audio_in, u.output_text),
        (24, 6, 12),
        "every turn is billed, and a turn's audio input is billed as audio"
    );
    assert_eq!(parsed.pricing, Pricing::Catalog);
    assert_eq!(
        unparsed(stream(Handler::VertexAiLive, &ex, &frames[..2])),
        Unparsed::UsageAbsent
    );
    let mut live = parser(Handler::VertexAiLive).stream(&ex);
    for frame in &frames[..3] {
        live.frame(frame.as_bytes());
    }
    assert_eq!(live.partial().unwrap().input_uncached, 4);
    let broken = [frames[2], r#"{"usageMetadata":{"totalTokenCount":3}}"#];
    assert_eq!(
        unparsed(stream(Handler::VertexAiLive, &ex, &broken)),
        Unparsed::UsageInvalid,
        "a turn that cannot be read does not leave the other turns' sum standing"
    );
}

#[test]
fn usage_parser_vertex_extracts_tokens_or_units() {
    let f = fixture(Handler::Vertex);
    let parsed = facts(f.parse());
    assert_eq!(parsed.model.as_deref(), Some("gemini-2.0-flash"));
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (11, 23)
    );

    let sent = headers(&[]);
    let predict = post(
        "/v1/projects/p/locations/us-central1/publishers/google/models/text-embedding-005:predict",
        "{}",
        &sent,
    );
    let body = br#"{"predictions":[{"embeddings":{"statistics":{"truncated":false,"token_count":6},"values":[0.1]}},{"embeddings":{"statistics":{"truncated":false,"token_count":4},"values":[0.2]}}]}"#;
    let parsed = facts(parser(Handler::Vertex).parse(&predict, body));
    assert_eq!(parsed.model.as_deref(), Some("text-embedding-005"));
    assert_eq!(parsed.usage.input_uncached, 10);

    let imagen = post(
        "/v1/projects/p/locations/us-central1/publishers/google/models/imagen-3.0-generate-002:predict",
        "{}",
        &sent,
    );
    let body = br#"{"predictions":[{"bytesBase64Encoded":"AA","mimeType":"image/png"},{"bytesBase64Encoded":"BB","mimeType":"image/png"}]}"#;
    let parsed = facts(parser(Handler::Vertex).parse(&imagen, body));
    let unit = ServiceUnit::ImageCount {
        size: ImageSize::new("1024x1024"),
        quality: ImageQuality::new("standard"),
    };
    assert_eq!(
        parsed.usage.service.get(&unit),
        Some(&Quantity::from_u64(2))
    );
    let lyria = post(
        "/v1/projects/p/locations/us-central1/publishers/google/models/lyria-002:predict",
        "{}",
        &sent,
    );
    let audio = br#"{"predictions":[{"audioContent":"AA"}]}"#;
    let parsed = facts(parser(Handler::Vertex).parse(&lyria, audio));
    assert_eq!(
        parsed.pricing,
        Pricing::Unrated {
            unit: "audio_prediction".to_owned(),
            quantity: Decimal::ONE
        }
    );
    assert_eq!(
        unparsed(parser(Handler::Vertex).parse(&predict, br#"{"predictions":[{"x":1}]}"#)),
        Unparsed::UnknownShape
    );

    let claude = post(
        "/v1/projects/p/locations/us-east5/publishers/anthropic/models/claude-3-5-sonnet-v2@20241022:rawPredict",
        "{}",
        &sent,
    );
    let message = br#"{"id":"msg_vrtx_1","type":"message","role":"assistant","model":"claude-3-5-sonnet-v2@20241022","content":[],"usage":{"input_tokens":12,"output_tokens":34}}"#;
    let parsed = facts(parser(Handler::Vertex).parse(&claude, message));
    assert_eq!(
        parsed.model.as_deref(),
        Some("claude-3-5-sonnet-v2@20241022")
    );
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (12, 34)
    );
    let llama = br#"{"id":"1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}"#;
    let u = facts(parser(Handler::Vertex).parse(&claude, llama)).usage;
    assert_eq!((u.input_uncached, u.output_text), (10, 20));
    let raw_stream = post(
        "/v1/projects/p/locations/us-east5/publishers/anthropic/models/claude-3-5-sonnet-v2@20241022:streamRawPredict",
        "{}",
        &sent,
    );
    let frames = [
        r#"{"type":"message_start","message":{"model":"claude-3-5-sonnet-v2@20241022","usage":{"input_tokens":12,"output_tokens":1}}}"#,
        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":34}}"#,
    ];
    let u = facts(stream(Handler::Vertex, &raw_stream, &frames)).usage;
    assert_eq!((u.input_uncached, u.output_text), (12, 34));

    let search = post(
        "/v1/projects/p/locations/global/collections/default_collection/engines/e/servingConfigs/default_search:search",
        "{}",
        &sent,
    );
    let parsed = facts(parser(Handler::Vertex).parse(&search, br#"{"results":[]}"#));
    assert_eq!(parsed.model.as_deref(), Some("search_api"));
    assert_eq!(
        parsed
            .usage
            .service
            .get(&ServiceUnit::SearchQueries { tier: None }),
        Some(&Quantity::from_u64(1))
    );
    let video = post(
        "/v1/projects/p/locations/us-central1/publishers/google/models/veo-3.0-generate-001:predictLongRunning",
        "{}",
        &sent,
    );
    assert_eq!(
        unparsed(parser(Handler::Vertex).parse(&video, br#"{"name":"op"}"#)),
        Unparsed::Pending
    );
}

#[test]
fn provider_batch_is_announced_by_the_creation_response_only() {
    let sent = headers(&[]);
    let anthropic = parser(Handler::Anthropic);
    let request = r#"{"requests":[{"custom_id":"a","params":{"model":"claude-3-5-haiku-20241022","max_tokens":10,"messages":[]}}]}"#;
    let created = br#"{"id":"msgbatch_013Zva2CMHLNnXjNJJKqJ2EF","type":"message_batch","processing_status":"in_progress"}"#;
    let ex = post("/v1/messages/batches", request, &sent);
    assert!(anthropic.batch_route(&ex));
    assert_eq!(
        anthropic.batch(&ex, created),
        Some(BatchCreated {
            provider_ref: "msgbatch_013Zva2CMHLNnXjNJJKqJ2EF".to_owned(),
            model: Some("claude-3-5-haiku-20241022".to_owned()),
        })
    );

    let other_routes = [
        (Post, "/v1/messages/batches/msgbatch_other/cancel"),
        (Get, "/v1/messages/batches/msgbatch_other"),
        (Get, "/v1/messages/batches"),
        (Post, "/v1/messages"),
        (Delete, "/v1/messages/batches/msgbatch_other"),
    ];
    for (method, path) in other_routes {
        let ex = Exchange { method, path, ..ex };
        assert!(!anthropic.batch_route(&ex), "{path}");
        assert_eq!(anthropic.batch(&ex, created), None, "{path}");
    }
    let failed = Exchange { status: 400, ..ex };
    assert_eq!(anthropic.batch(&failed, created), None);
    let long_id = format!("msgbatch_{}", "a".repeat(200));
    for id in [
        "",
        "batch_1",
        "msgbatch_a/b",
        "msgbatch_../x",
        "msgbatch_a b",
        long_id.as_str(),
    ] {
        let body = json!({ "id": id }).to_string();
        assert_eq!(anthropic.batch(&ex, body.as_bytes()), None, "{id}");
    }

    let vertex = parser(Handler::Vertex);
    let path = "/v1/projects/p/locations/us-central1/batchPredictionJobs";
    let ex = post(path, "{}", &sent);
    let body = br#"{"name":"projects/123/locations/us-central1/batchPredictionJobs/4567","displayName":"x","model":"publishers/google/models/gemini-2.0-flash","state":"JOB_STATE_PENDING"}"#;
    assert!(vertex.batch_route(&ex));
    assert_eq!(
        vertex.batch(&ex, body),
        Some(BatchCreated {
            provider_ref: "4567".to_owned(),
            model: Some("publishers/google/models/gemini-2.0-flash".to_owned()),
        })
    );
    let cancel = Exchange {
        path: "/v1/projects/p/locations/us-central1/batchPredictionJobs/4567:cancel",
        ..ex
    };
    assert!(!vertex.batch_route(&cancel));
    assert_eq!(vertex.batch(&cancel, body), None);
    let traversal = br#"{"name":"projects/1/locations/l/batchPredictionJobs/../../x"}"#;
    assert_eq!(vertex.batch(&ex, traversal), None);

    for handler in Handler::ALL {
        if matches!(handler, Handler::Anthropic | Handler::Vertex) {
            continue;
        }
        let ex = post("/v1/messages/batches", request, &sent);
        assert!(!parser(handler).batch_route(&ex), "{}", handler.name());
        assert_eq!(
            parser(handler).batch(&ex, created),
            None,
            "{}",
            handler.name()
        );
    }
}

#[test]
fn jsonpath_extractor_reads_configured_fields_and_rejects_deep_expressions() {
    let spec = JsonUsageSpec::from_value(&json!({
        "cost": "$.usage.cost",
        "input_tokens": "$.usage.input",
        "output_tokens": "$.usage.items[1].out",
        "model": "$.model",
    }))
    .unwrap();
    let body =
        br#"{"model":"m-1","usage":{"cost":0.0125,"input":120,"items":[{"out":1},{"out":45}]}}"#;
    let ParseResult::Authoritative(parsed) = spec.parse(body) else {
        panic!("not parsed");
    };
    assert_eq!(parsed.reported_cost, Some("0.0125".parse().unwrap()));
    assert_eq!(parsed.model.as_deref(), Some("m-1"));
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (120, 45)
    );

    let as_text = br#"{"usage":{"cost":"0.5"}}"#;
    let cost_only = JsonUsageSpec::from_value(&json!({"cost": "$.usage.cost"})).unwrap();
    assert_eq!(
        facts(cost_only.parse(as_text)).reported_cost,
        Some("0.5".parse().unwrap())
    );

    for hostile in [
        br#"{"usage":{"cost":-3}}"#.as_slice(),
        br#"{"usage":{"cost":"lots"}}"#,
        br#"{"usage":{"cost":[1,2]}}"#,
        br#"{"other":1}"#,
        b"{}",
    ] {
        assert_eq!(
            unparsed(cost_only.parse(hostile)),
            Unparsed::UsageAbsent,
            "{}",
            String::from_utf8_lossy(hostile)
        );
    }
    assert_eq!(unparsed(cost_only.parse(b"nope")), Unparsed::NotJson);

    let rejected = [
        "$.items[*].cost",
        "$..cost",
        "$.items[?(@.price > 1)].cost",
        "$.items[0:2]",
        "$['a','b']",
        "$.a.b.c.d.e.f.g.h.i",
        "$",
        "usage.cost",
        "",
        "$.usage.cost()",
        "$.usage['cost']",
        "$.items[99999999]",
    ];
    for expr in rejected {
        let error = JsonUsageSpec::from_value(&json!({ "cost": expr })).unwrap_err();
        assert!(
            matches!(error, JsonPathError::NotPlain(_)),
            "{expr}: {error:?}"
        );
    }
    let long = format!("$.{}", "a".repeat(200));
    assert!(matches!(
        JsonUsageSpec::from_value(&json!({ "cost": long })),
        Err(JsonPathError::NotPlain(_))
    ));
    let eight = "$.a.b.c.d.e.f.g.h";
    assert!(JsonUsageSpec::from_value(&json!({ "cost": eight })).is_ok());
    assert_eq!(
        JsonUsageSpec::from_value(&json!({"price": "$.cost"})).unwrap_err(),
        JsonPathError::UnknownField("price".to_owned())
    );
    assert_eq!(
        JsonUsageSpec::from_value(&json!({"cost": 5})).unwrap_err(),
        JsonPathError::NotAString("cost".to_owned())
    );
    assert_eq!(
        JsonUsageSpec::from_value(&json!(["$.cost"])).unwrap_err(),
        JsonPathError::NotAnObject
    );
    assert_eq!(
        JsonUsageSpec::from_value(&json!({"model": "$.model"})).unwrap_err(),
        JsonPathError::Empty
    );
    assert_eq!(
        JsonUsageSpec::from_value(&json!({})).unwrap_err(),
        JsonPathError::Empty
    );
}

#[test]
fn event_frames_split_across_chunks_and_line_endings() {
    let mut seen: Vec<String> = Vec::new();
    let mut frames = SseFrames::new();
    let text = "event: a\ndata: {\"n\":1}\n\n: comment\r\ndata: {\"n\":2}\r\n\r\ndata: first\ndata: second\n\ndata:tight\n\ndata: tail";
    for piece in text.as_bytes().chunks(3) {
        frames.push(piece, |data| {
            seen.push(String::from_utf8_lossy(data).into_owned())
        });
    }
    assert_eq!(
        seen,
        vec!["{\"n\":1}", "{\"n\":2}", "first\nsecond", "tight"]
    );
    frames.finish(|data| seen.push(String::from_utf8_lossy(data).into_owned()));
    assert_eq!(seen.last().map(String::as_str), Some("tail"));
    assert!(!frames.lossy());
}

#[test]
fn an_event_too_large_to_keep_makes_the_stream_unparsed() {
    let sent = headers(&[]);
    let ex = post("/v1/chat/completions", "{}", &sent);
    let mut usage = SseUsage::new(parser(Handler::Openai).stream(&ex));
    usage.push(br#"data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#);
    usage.push(b"\n\n");
    let blob = vec![b'x'; MAX_FRAME_BYTES + 1];
    usage.push(b"data: ");
    usage.push(&blob);
    usage.push(b"\n\n");
    assert_eq!(
        unparsed(usage.finish()),
        Unparsed::TooLarge,
        "the usage seen before an unreadable event is not trusted on its own"
    );
}

fn exchange_of<'a>(
    path: &'a str,
    query: Option<&'a str>,
    request: &'a str,
    truncated: bool,
    sent: &'a [(String, String)],
) -> Exchange<'a> {
    Exchange {
        method: Post,
        path,
        query,
        request_headers: sent,
        request_body: request.as_bytes(),
        request_truncated: truncated,
        status: 200,
    }
}

#[test]
fn request_derived_usage_is_unparsed_when_the_request_was_not_kept_or_not_numeric() {
    let sent = headers(&[("x-amz-target", "ComprehendMedical_20181030.DetectPHI")]);
    let fal = parser(Handler::FalAi);
    let cases = [
        (
            r#"{"num_images":2}"#,
            true,
            Some(Unparsed::RequestUnreadable),
        ),
        (r#"{"num_images":"2"}"#, false, Some(Unparsed::UsageInvalid)),
        (r#"{"num_images":1.5}"#, false, Some(Unparsed::UsageInvalid)),
        (r#"{"num_images":-1}"#, false, Some(Unparsed::UsageInvalid)),
        (
            r#"{"num_images":null}"#,
            false,
            Some(Unparsed::UsageInvalid),
        ),
        ("not json", false, Some(Unparsed::RequestUnreadable)),
        ("", false, Some(Unparsed::RequestUnreadable)),
        (r#"{"prompt":"x"}"#, false, None),
        (r#"{"num_images":3}"#, false, None),
    ];
    for (request, truncated, expected) in cases {
        let ex = exchange_of("/fal-ai/flux/dev", None, request, truncated, &sent);
        match (fal.parse(&ex, b"{}"), expected) {
            (ParseResult::Unparseable(reason), Some(want)) => assert_eq!(reason, want, "{request}"),
            (ParseResult::Derived(_), None) => {}
            (other, want) => panic!("{request} truncated={truncated}: {other:?} vs {want:?}"),
        }
    }
    let comprehend = exchange_of("/", None, r#"{"Text":"abc"}"#, true, &sent);
    assert_eq!(
        unparsed(parser(Handler::ComprehendMedical).parse(&comprehend, b"{}")),
        Unparsed::RequestUnreadable
    );
    let images = exchange_of(
        "/v1/images/generations",
        None,
        r#"{"size":"1024x1792","quality":"hd"}"#,
        true,
        &sent,
    );
    let body = br#"{"created":1,"data":[{"url":"https://x/1.png"}]}"#;
    assert_eq!(
        unparsed(parser(Handler::Openai).parse(&images, body)),
        Unparsed::RequestUnreadable,
        "a size and quality that were not kept are not defaulted"
    );
}

#[test]
fn pricing_query_parameters_that_are_repeated_empty_or_unreadable_are_unparsed() {
    let sent = headers(&[]);
    let deepgram = parser(Handler::DeepgramListen);
    let body = br#"{"metadata":{"duration":2.0,"channels":1}}"#;
    let ok = [
        ("model=nova-2", "nova-2"),
        ("MODEL=nova-2", "nova-2"),
        ("mod%65l=nova-2", "nova-2"),
        ("model=nova%2D3&smart_format=true", "nova-3"),
    ];
    for (query, model) in ok {
        let ex = exchange_of("/v1/listen", Some(query), "", false, &sent);
        let parsed = facts(deepgram.parse(&ex, body));
        assert_eq!(parsed.model.as_deref(), Some(model), "{query}");
    }
    let ambiguous = [
        "model=nova-2&model=nova-3",
        "model=nova-2&Model=nova-3",
        "model=nova-2&mod%65l=nova-3",
        "model=nova-2&model=nova-2",
        "model=",
        "model",
        "channels=2&channels=1&model=a",
        "channels=&model=a",
        "channels=two&model=a",
    ];
    for query in ambiguous {
        let ex = exchange_of("/v1/listen", Some(query), "", false, &sent);
        assert_eq!(
            unparsed(deepgram.parse(&ex, body)),
            Unparsed::AmbiguousQuery,
            "{query}"
        );
        let streamed = deepgram.aggregate_stream(
            &ex,
            &[br#"{"type":"Metadata","duration":3.0,"channels":1}"#.as_slice()],
        );
        assert_eq!(
            unparsed(streamed),
            Unparsed::AmbiguousQuery,
            "{query} (stream)"
        );
    }
    let none = exchange_of("/v1/listen", None, "", false, &sent);
    assert_eq!(facts(deepgram.parse(&none, body)).model, None);
}

fn limits_of(body: &str) -> Option<litellm_domain::passthrough::usage::RequestLimits> {
    let sent = headers(&[]);
    parser(Handler::Anthropic).request_limits(&post("/v1/messages", body, &sent))
}

#[test]
fn anthropic_request_names_the_model_and_output_cap_it_can_cost() {
    let limits = limits_of(
        r#"{"model":"claude-sonnet-4-20250514","max_tokens":1024,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .expect("a plain request is bounded by its own fields");
    assert_eq!(limits.model, "claude-sonnet-4-20250514");
    assert_eq!(limits.max_output_tokens, 1024);
}

#[test]
fn anthropic_request_that_changes_the_price_or_runs_tools_has_no_derived_bound() {
    let unbounded = [
        r#"{"model":"m","max_tokens":10,"cache_control":{"type":"ephemeral"}}"#,
        r#"{"model":"m","max_tokens":10,"service_tier":"auto"}"#,
        r#"{"model":"m","max_tokens":10,"inference_geo":"us"}"#,
        r#"{"model":"m","max_tokens":10,"speed":"fast"}"#,
        r#"{"model":"m","max_tokens":10,"tools":[{"type":"web_search_20250305","name":"web_search"}]}"#,
        r#"{"model":"m","messages":[]}"#,
        r#"{"model":"m","max_tokens":0}"#,
        r#"{"model":"","max_tokens":10}"#,
        r#"{"max_tokens":10}"#,
        "not json",
    ];
    for body in unbounded {
        assert_eq!(limits_of(body), None, "{body}");
    }
    let custom_tool = r#"{"model":"m","max_tokens":10,"tools":[{"type":"custom","name":"t"}]}"#;
    assert!(limits_of(custom_tool).is_some());
}

#[test]
fn only_the_anthropic_messages_route_has_a_derived_bound() {
    let sent = headers(&[]);
    let body = r#"{"model":"m","max_tokens":10}"#;
    let anthropic = parser(Handler::Anthropic);
    assert_eq!(
        anthropic.request_limits(&post("/v1/models", body, &sent)),
        None
    );
    assert_eq!(
        parser(Handler::Vertex).request_limits(&post("/v1/messages", body, &sent)),
        None
    );
}

fn systemone_exchange<'a>(
    sent: &'a [(String, String)],
    request: &'a str,
    status: u16,
) -> Exchange<'a> {
    Exchange {
        method: Post,
        path: "/v1/systemone",
        query: None,
        request_headers: sent,
        request_body: request.as_bytes(),
        request_truncated: false,
        status,
    }
}

#[test]
fn a_systemone_response_is_billed_by_the_usage_it_reports_for_the_model_the_request_names() {
    let request = r#"{"model":"nimble-latest","state":"s","questions":{}}"#;
    let response = json!({
        "model": "served-as",
        "answers": {},
        "usage": { "input_tokens": 100, "output_tokens": 40, "cached_tokens": 30, "cache_write_tokens": 5 },
    })
    .to_string();
    let sent = headers(&[]);
    for handler in [Handler::Bespoke, Handler::EuJev, Handler::Laya] {
        let ex = systemone_exchange(&sent, request, 200);
        let parser = parser(handler);
        assert!(parser.applies(&ex), "{}", handler.name());
        assert_eq!(parser.request_model(&ex).as_deref(), Some("nimble-latest"));
        let ParseResult::Authoritative(facts) = parser.parse(&ex, response.as_bytes()) else {
            panic!("{}: the reported usage is authoritative", handler.name());
        };
        assert_eq!(facts.model.as_deref(), Some("nimble-latest"));
        assert_eq!(
            (
                facts.usage.input_uncached,
                facts.usage.cache_read,
                facts.usage.cache_write_5m,
                facts.usage.output_text,
                facts.usage.requests,
            ),
            (70, 30, 5, 40, 1)
        );
        assert_eq!(facts.usage.usage_source, UsageSource::Upstream);
    }
}

#[test]
fn a_systemone_response_without_usable_usage_is_never_billed_at_zero() {
    let request = r#"{"model":"m","state":"s","questions":{}}"#;
    let sent = headers(&[]);
    let parser = parser(Handler::Laya);
    let ok = systemone_exchange(&sent, request, 200);
    let no_usage = json!({ "model": "m", "answers": {} }).to_string();
    assert_eq!(
        parser.parse(&ok, no_usage.as_bytes()),
        ParseResult::Unparseable(Unparsed::UsageAbsent)
    );
    assert_eq!(
        parser.parse(&ok, b"not json"),
        ParseResult::Unparseable(Unparsed::NotJson)
    );
    assert_eq!(
        parser.parse(&ok, br#"{"nope":1}"#),
        ParseResult::Unparseable(Unparsed::UnknownShape)
    );
    let failed = systemone_exchange(&sent, request, 502);
    assert_eq!(
        parser.parse(&failed, no_usage.as_bytes()),
        ParseResult::Unparseable(Unparsed::UpstreamFailed)
    );
    let elsewhere = Exchange {
        path: "/v1/models",
        ..ok
    };
    assert!(!parser.applies(&elsewhere));
}

#[test]
fn usage_parser_openai_shaped_cloud_handlers_read_the_openai_usage_and_model() {
    for (handler, model, tokens) in [
        (Handler::Azure, "gpt-4o-2024-08-06", (20, 5)),
        (Handler::AzureAi, "mistral-large", (20, 5)),
        (Handler::Mistral, "mistral-large-latest", (12, 4)),
        (Handler::NvidiaNim, "meta/llama-3.1-8b-instruct", (11, 3)),
        (Handler::Openrouter, "openai/gpt-4o", (10, 2)),
        (Handler::Vllm, "meta-llama/Llama-3.1-8B-Instruct", (9, 2)),
    ] {
        let parsed = facts(fixture(handler).parse());
        assert_eq!(parsed.model.as_deref(), Some(model), "{}", handler.name());
        assert_eq!(parsed.pricing, Pricing::Catalog, "{}", handler.name());
        assert_eq!(
            (parsed.usage.input_uncached, parsed.usage.output_text),
            tokens,
            "{}",
            handler.name()
        );
    }
    let sent = headers(&[]);
    let models = Exchange {
        method: Get,
        ..post("/openai/deployments/gpt-4o/models", "", &sent)
    };
    assert!(!parser(Handler::Azure).applies(&models));
}

#[test]
fn usage_parser_bedrock_extracts_tokens_or_units() {
    let f = fixture(Handler::Bedrock);
    let parsed = facts(f.parse());
    assert_eq!(
        parsed.model.as_deref(),
        Some("anthropic.claude-3-5-sonnet-20240620-v1:0")
    );
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (30, 7)
    );

    let sent = headers(&[]);
    let invoke = post(
        "/model/anthropic.claude-3-haiku-20240307-v1:0/invoke",
        r#"{"anthropic_version":"bedrock-2023-05-31","max_tokens":64,"messages":[]}"#,
        &sent,
    );
    let body = br#"{"id":"msg_bdrk_1","type":"message","role":"assistant","content":[{"type":"text","text":"Hi"}],"model":"claude-3-haiku-20240307","stop_reason":"end_turn","usage":{"input_tokens":14,"output_tokens":6}}"#;
    let invoked = facts(parser(Handler::Bedrock).parse(&invoke, body));
    assert_eq!(
        invoked.model.as_deref(),
        Some("anthropic.claude-3-haiku-20240307-v1:0"),
        "the model is the one the path names"
    );
    assert_eq!(
        (invoked.usage.input_uncached, invoked.usage.output_text),
        (14, 6)
    );

    let count = post("/model/m/count-tokens", "{}", &sent);
    let counted = facts(parser(Handler::Bedrock).parse(&count, br#"{"inputTokens":12}"#));
    assert_eq!(counted.pricing, Pricing::Free);

    let streamed = post("/model/m/converse-stream", "{}", &sent);
    assert!(parser(Handler::Bedrock).applies(&streamed));
    assert_eq!(
        unparsed(parser(Handler::Bedrock).parse(&streamed, b"\x00\x00binary")),
        Unparsed::UnknownShape,
        "an event stream settles at the declared bound"
    );

    for (path, method) in [
        ("/model/m/converse", Get),
        ("/agents/a/agentAliases/b/sessions/s/text", Post),
        ("/model//converse", Post),
        ("/model/%0A/converse", Post),
    ] {
        let ex = Exchange {
            method,
            ..post(path, "{}", &sent)
        };
        assert!(!parser(Handler::Bedrock).applies(&ex), "{path}");
    }

    let limits = parser(Handler::Bedrock)
        .request_limits(&post(f.path, f.request, &sent))
        .expect("a Converse request with maxTokens is bounded");
    assert_eq!(
        (limits.model.as_str(), limits.max_output_tokens),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", 64)
    );
    for request in [
        r#"{"messages":[],"inferenceConfig":{"maxTokens":64},"system":[{"cachePoint":{"type":"default"}}]}"#,
        r#"{"messages":[],"inferenceConfig":{"maxTokens":64},"guardrailConfig":{}}"#,
        r#"{"messages":[]}"#,
    ] {
        assert!(
            parser(Handler::Bedrock)
                .request_limits(&post(f.path, request, &sent))
                .is_none(),
            "{request}"
        );
    }
}

#[test]
fn usage_parser_watsonx_extracts_tokens_or_units() {
    let parsed = facts(fixture(Handler::Watsonx).parse());
    assert_eq!(parsed.model.as_deref(), Some("ibm/granite-3-8b-instruct"));
    assert_eq!(
        (parsed.usage.input_uncached, parsed.usage.output_text),
        (2, 5)
    );

    let sent = headers(&[]);
    let request = r#"{"model_id":"ibm/granite-3-8b-instruct"}"#;
    let parse =
        |path: &str, body: &[u8]| parser(Handler::Watsonx).parse(&post(path, request, &sent), body);
    let chat = facts(parse(
        "/ml/v1/text/chat",
        br#"{"model_id":"ibm/granite-3-8b-instruct","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}"#,
    ));
    assert_eq!((chat.usage.input_uncached, chat.usage.output_text), (7, 3));
    let embedded = facts(parse(
        "/ml/v1/text/embeddings",
        br#"{"model_id":"ibm/slate-30m-english-rtrvr","results":[{"embedding":[0.1]}],"input_token_count":4}"#,
    ));
    assert_eq!(
        (embedded.model.as_deref(), embedded.usage.input_uncached),
        (Some("ibm/slate-30m-english-rtrvr"), 4)
    );
    let tokenized = facts(parse(
        "/ml/v1/text/tokenization",
        br#"{"model_id":"m","result":{"token_count":3}}"#,
    ));
    assert_eq!(tokenized.pricing, Pricing::Free);
    assert_eq!(
        unparsed(parse(
            "/ml/v1/text/generation",
            br#"{"errors":[{"code":"invalid_input"}],"trace":"t"}"#
        )),
        Unparsed::UpstreamFailed
    );

    let generation = post("/ml/v1/text/generation_stream", request, &sent);
    let streamed = facts(stream(
        Handler::Watsonx,
        &generation,
        &[
            r#"{"model_id":"ibm/granite-3-8b-instruct","results":[{"generated_text":"He","generated_token_count":1,"input_token_count":2}]}"#,
            r#"{"model_id":"ibm/granite-3-8b-instruct","results":[{"generated_text":"llo","generated_token_count":5,"input_token_count":2}]}"#,
        ],
    ));
    assert_eq!(
        (streamed.usage.input_uncached, streamed.usage.output_text),
        (2, 5)
    );
    let chat_stream = post("/ml/v1/text/chat_stream", request, &sent);
    let streamed = facts(stream(
        Handler::Watsonx,
        &chat_stream,
        &[
            r#"{"model_id":"m","choices":[{"delta":{"content":"Hi"}}]}"#,
            r#"{"model_id":"m","choices":[],"usage":{"prompt_tokens":6,"completion_tokens":2,"total_tokens":8}}"#,
        ],
    ));
    assert_eq!(
        (streamed.usage.input_uncached, streamed.usage.output_text),
        (6, 2)
    );
    assert_eq!(
        unparsed(stream(
            Handler::Watsonx,
            &chat_stream,
            &[r#"{"model_id":"m","choices":[{"delta":{"content":"Hi"}}]}"#]
        )),
        Unparsed::UsageAbsent
    );
}

#[test]
fn jsonpath_reads_cost_only_when_the_cost_field_is_configured() {
    let spec = |value| JsonUsageSpec::from_value(&value).unwrap();
    assert!(spec(json!({"cost": "$.cost"})).reads_cost());
    assert!(spec(json!({"cost": "$.cost", "input_tokens": "$.in"})).reads_cost());
    assert!(!spec(json!({"input_tokens": "$.in", "model": "$.model"})).reads_cost());
}

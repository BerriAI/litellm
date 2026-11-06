//! Payloads follow the official API references, read 2026-11-06. OpenAI images, audio and
//! moderations: the examples of the official OpenAPI description (github.com/openai/openai-openapi,
//! `master`, the source of platform.openai.com/docs/api-reference). Rerank: the v1 example of
//! docs.cohere.com/v1/reference/rerank. OCR: the example of docs.mistral.ai/api/endpoint/ocr
//! (the page abridges the page list, so `pages` carries the documented fields of one page).
//! Gemini countTokens, generateContent and Interactions: the REST references at
//! aistudio.google.com/api-reference (tokens/count-tokens, generate-content, interactions-api),
//! which print field lists and a countTokens request but no full response body, so the
//! generateContent response is built from the documented field names.

use super::{assert_round_trip, parse};
use litellm_protocol::{
    audio, generate_content, images, interactions, moderations, ocr, rerank, utils,
};
use serde_json::json;

#[test]
fn images_generate_request_keeps_unknown_fields_in_extra() {
    let wire = json!({
        "model": "gpt-image-2.5-flare",
        "prompt": "A cute baby sea otter",
        "n": 1,
        "size": "1024x1024",
        "frame_count": 12
    });
    let request: images::GenerateRequest = parse(wire.clone());
    assert_eq!(request.n, Some(1));
    assert_eq!(request.extra["frame_count"], 12);
    assert_eq!(request.extra.len(), 1);
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn images_size_auto_and_quality_default_parse() {
    let minimal: images::GenerateRequest = parse(json!({
        "model": "gpt-image-2.5-flare", "prompt": "A cute baby sea otter", "size": "auto"
    }));
    assert_eq!(minimal.size.as_deref(), Some("auto"));
    assert_eq!(minimal.quality, None);
    assert!(
        serde_json::to_value(&minimal)
            .unwrap()
            .get("quality")
            .is_none()
    );

    let explicit = json!({
        "model": "gpt-image-2.5-flare", "prompt": "A cute baby sea otter",
        "size": "auto", "quality": "auto", "stream": true, "partial_images": 2
    });
    assert_round_trip::<images::GenerateRequest>(explicit);
}

#[test]
fn images_response_and_stream_events_round_trip() {
    assert_round_trip::<images::Response>(json!({
        "created": 1713833628,
        "data": [{"b64_json": "..."}],
        "usage": {
            "total_tokens": 100, "input_tokens": 50, "output_tokens": 50,
            "input_tokens_details": {"text_tokens": 10, "image_tokens": 40}
        }
    }));
    assert_round_trip::<images::PartialImageEvent>(json!({
        "type": "image_generation.partial_image", "b64_json": "...", "partial_image_index": 0
    }));
    let completed: images::CompletedEvent = parse(json!({
        "type": "image_generation.completed", "b64_json": "...",
        "usage": {"total_tokens": 100, "input_tokens": 50, "output_tokens": 50,
            "input_tokens_details": {"text_tokens": 10, "image_tokens": 40}}
    }));
    let usage = completed.usage.value().unwrap();
    assert_eq!(usage.total_tokens, Some(100));
    assert_eq!(
        usage.input_tokens_details.as_ref().unwrap().image_tokens,
        Some(40)
    );
}

#[test]
fn images_edit_and_variation_requests_hold_text_fields_only() {
    assert_round_trip::<images::VariationRequest>(json!({"n": 2, "size": "1024x1024"}));
    assert_round_trip::<images::EditRequest>(json!({
        "model": "gpt-image-2.5-flare", "prompt": "Add a hat", "input_fidelity": "high"
    }));
}

#[test]
fn audio_speech_stream_format_sse_parses() {
    let wire = json!({
        "model": "gpt-4o-mini-tts",
        "input": "The quick brown fox jumped over the lazy dog.",
        "voice": "alloy",
        "stream_format": "sse"
    });
    let request: audio::SpeechRequest = parse(wire.clone());
    assert_eq!(request.stream_format.as_deref(), Some("sse"));
    assert_eq!(request.voice, "alloy");
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn audio_transcription_usage_tokens_and_duration_round_trip() {
    let tokens: audio::TranscriptionResponse = parse(json!({
        "text": "Imagine the wildest idea",
        "usage": {"type": "tokens", "input_tokens": 14,
            "input_token_details": {"text_tokens": 0, "audio_tokens": 14},
            "output_tokens": 45, "total_tokens": 59}
    }));
    let usage = tokens.usage.as_ref().unwrap();
    assert_eq!(usage.kind.as_deref(), Some("tokens"));
    assert_eq!(
        usage.input_token_details.as_ref().unwrap().audio_tokens,
        Some(14)
    );

    let duration = json!({
        "task": "transcribe", "language": "english", "duration": 0.5, "text": "Hello.",
        "words": [{"word": "Hello", "start": 0.0, "end": 0.5}],
        "usage": {"type": "duration", "seconds": 1.0}
    });
    assert_round_trip::<audio::TranscriptionResponse>(duration);
}

#[test]
fn audio_transcript_events_round_trip() {
    assert_round_trip::<audio::TranscriptEvent>(json!({
        "type": "transcript.text.delta", "delta": " see",
        "logprobs": [{"token": " see", "logprob": -3.1281633e-7, "bytes": [32, 115, 101, 101]}]
    }));
    let done: audio::TranscriptEvent = parse(json!({
        "type": "transcript.text.done", "text": "I see skies of blue",
        "usage": {"type": "tokens", "input_tokens": 14,
            "input_token_details": {"text_tokens": 10, "audio_tokens": 4},
            "output_tokens": 31, "total_tokens": 45}
    }));
    assert_eq!(done.usage.unwrap().total_tokens, Some(45));
}

#[test]
fn audio_transcription_request_text_fields_parse() {
    assert_round_trip::<audio::TranscriptionRequest>(json!({
        "model": "gpt-4o-transcribe-diarize", "response_format": "diarized_json",
        "chunking_strategy": "auto", "known_speaker_names": ["agent"],
        "known_speaker_references": ["data:audio/wav;base64,AAA..."]
    }));
    assert_round_trip::<audio::TranslationRequest>(json!({"model": "whisper-1"}));
}

#[test]
fn moderations_request_and_response_round_trip() {
    assert_round_trip::<moderations::Request>(json!({
        "model": "omni-moderation-latest",
        "input": [
            {"type": "text", "text": "...text to classify goes here..."},
            {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}
        ]
    }));
    assert_round_trip::<moderations::Response>(json!({
        "id": "modr-0d9740456c391e43c445bf0f010940c7",
        "model": "omni-moderation-latest",
        "results": [{
            "flagged": true,
            "categories": {"harassment": true, "sexual": false, "violence": true},
            "category_scores": {"harassment": 0.8189693396524255,
                "sexual": 1.573112165348997e-6, "violence": 0.9999992735124786},
            "category_applied_input_types": {"harassment": ["text"], "sexual": ["text", "image"]}
        }]
    }));
}

#[test]
fn rerank_billed_units_search_units_round_trips() {
    let wire = json!({
        "results": [
            {"index": 3, "relevance_score": 0.999071},
            {"index": 4, "relevance_score": 0.7867867},
            {"index": 0, "relevance_score": 0.32713068}
        ],
        "id": "8bc745a3-7871-4597-822e-18c95d5df48c",
        "meta": {"api_version": {"version": "1"}, "billed_units": {"search_units": 1}}
    });
    let response: rerank::Response = parse(wire.clone());
    let billed = response
        .meta
        .as_ref()
        .unwrap()
        .billed_units
        .as_ref()
        .unwrap();
    assert_eq!(billed.search_units, Some(1));
    assert_eq!(serde_json::to_value(&response).unwrap(), wire);
}

#[test]
fn rerank_request_takes_strings_and_text_objects() {
    assert_round_trip::<rerank::Request>(json!({
        "model": "rerank-v4.0-pro", "query": "What is the capital of the United States?",
        "documents": [
            {"text": "Carson City is the capital city of the American state of Nevada."},
            "The Commonwealth of the Northern Mariana Islands is a group of islands."
        ],
        "top_n": 3
    }));
    assert_round_trip::<rerank::Response>(json!({
        "results": [{"index": 2, "relevance_score": 0.8428898,
            "relevant_spans": [{"start": 0, "end": 139, "score": 0.9997249}]}],
        "id": "9f75d94c-5047-4f9f-ad14-4a42ef5d3ff3",
        "meta": {"api_version": {"version": "2"}, "billed_units": {"input_tokens": 192}}
    }));
}

#[test]
fn ocr_usage_pages_processed_round_trips() {
    let wire = json!({
        "pages": [{"index": 1, "markdown": "...", "images": [],
            "dimensions": {"dpi": 200, "height": 2200, "width": 1700}}],
        "model": "mistral-ocr-2503-completion",
        "usage_info": {"pages_processed": 29, "doc_size_bytes": null}
    });
    let response: ocr::Response = parse(wire.clone());
    assert_eq!(response.usage_info.as_ref().unwrap().pages_processed, 29);
    assert_eq!(serde_json::to_value(&response).unwrap(), wire);

    assert_round_trip::<ocr::Request>(json!({
        "model": "mistral-ocr-latest",
        "document": {"type": "document_url", "document_url": "https://arxiv.org/pdf/2201.04234"},
        "pages": [0, 1]
    }));
}

#[test]
fn interactions_background_flag_round_trips() {
    let wire =
        json!({"model": "gemini-2.5-flash", "input": "Summarize the report", "background": true});
    let request: interactions::CreateRequest = parse(wire.clone());
    assert_eq!(request.background, Some(true));
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn interactions_stream_events_keep_their_event_type() {
    let event: interactions::StreamEvent = parse(json!({
        "event_type": "interaction.status_update",
        "interaction_id": "v1_ChdTMjQ0YWJ5TUF1TzcxZThQdjRpcnFRcxIXUzI0NGFieU1BdU83MWU4UHY0aXJxUXM",
        "status": "in_progress"
    }));
    assert_eq!(event.kind, "interaction.status_update");
    assert_eq!(event.status.as_deref(), Some("in_progress"));
    assert_round_trip::<interactions::StreamEvent>(json!({
        "event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "Hi"},
        "total_usage": {"total_tokens": 79}
    }));
    let completed: interactions::Interaction = parse(json!({
        "id": "v1_abc", "object": "interaction", "status": "completed", "model": "gemini-2.5-flash",
        "usage": {"total_input_tokens": 10, "total_output_tokens": 20, "total_thought_tokens": 5,
            "total_cached_tokens": 0, "total_tool_use_tokens": 0, "total_tokens": 35}
    }));
    assert_eq!(completed.usage.unwrap().total_thought_tokens, Some(5));
}

#[test]
fn generate_content_candidates_parts_round_trip() {
    let wire = json!({
        "candidates": [{
            "content": {"parts": [{"text": "The Gemini API generates content."}], "role": "model"},
            "finishReason": "STOP", "index": 0, "tokenCount": 18
        }],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 18, "totalTokenCount": 27,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 9}]},
        "modelVersion": "gemini-2.5-flash", "responseId": "example-response-id-123"
    });
    let chunk: generate_content::Chunk = parse(wire.clone());
    let part = &chunk.candidates.as_ref().unwrap()[0]
        .content
        .as_ref()
        .unwrap()
        .parts
        .as_ref()
        .unwrap()[0];
    assert_eq!(
        part.text.as_deref(),
        Some("The Gemini API generates content.")
    );
    assert_eq!(serde_json::to_value(&chunk).unwrap(), wire);
}

#[test]
fn generate_content_count_tokens_round_trip() {
    assert_round_trip::<generate_content::CountTokensRequest>(json!({
        "contents": [{"parts": [{"text": "The quick brown fox jumps over the lazy dog."}]}]
    }));
    assert_round_trip::<generate_content::CountTokensRequest>(json!({
        "generateContentRequest": {"model": "models/gemini-2.5-flash",
            "contents": [{"parts": [{"text": "hi"}]}]}
    }));
    let response: generate_content::CountTokensResponse = parse(json!({
        "totalTokens": 10, "cachedContentTokenCount": 0,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}]
    }));
    assert_eq!(response.total_tokens, 10);
    assert_eq!(response.prompt_tokens_details.unwrap()[0].token_count, 10);
}

#[test]
fn utils_types_round_trip() {
    let counted: utils::TokenCounterResponse =
        parse(json!({"tokens": 12, "method": "estimated", "tokenizer": "o200k_base"}));
    assert_eq!(counted.method, utils::CountMethod::Estimated);
    assert_round_trip::<utils::TokenCounterRequest>(json!({
        "model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]
    }));
    assert_round_trip::<utils::TransformRequest>(json!({
        "model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]
    }));
    assert_round_trip::<utils::SupportedParams>(json!({
        "model": "gpt-4o", "intersection": ["temperature"], "union": ["temperature", "seed"],
        "unsupported_params": "drop"
    }));
    assert_round_trip::<utils::ModelInfo>(json!({
        "mode": "chat", "max_input_tokens": 128000, "capabilities": {"supports_vision": true}
    }));
}

#[test]
fn unknown_response_fields_survive_a_round_trip() {
    assert_round_trip::<images::Response>(json!({
        "created": 1, "data": [{"b64_json": "x", "future_field": 1}], "future_top": {"a": [1]}
    }));
    assert_round_trip::<moderations::Response>(json!({
        "id": "m", "model": "x", "results": [], "future_top": true
    }));
    assert_round_trip::<rerank::Response>(json!({
        "results": [{"index": 0, "relevance_score": 0.5, "future_field": "a"}],
        "meta": {"billed_units": {"search_units": 1, "future_unit": 2}, "future_meta": 3}
    }));
    assert_round_trip::<ocr::Response>(json!({
        "pages": [{"index": 0, "markdown": "m", "future_field": 1}],
        "usage_info": {"pages_processed": 1, "future_usage": 2}, "document_annotation": "a"
    }));
    assert_round_trip::<audio::TranscriptionResponse>(json!({
        "text": "t", "usage": {"type": "tokens", "future_usage": 1}, "future_top": 2
    }));
    assert_round_trip::<generate_content::CountTokensResponse>(json!({
        "totalTokens": 1, "futureField": {"a": 1}
    }));
}

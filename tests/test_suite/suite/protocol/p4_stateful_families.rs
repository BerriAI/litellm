//! Payloads are the examples of the official OpenAPI description of the OpenAI API
//! (github.com/openai/openai-openapi, `master`, the source of platform.openai.com/docs/api-reference),
//! read 2026-11-06: responses, compact, input_items, realtime `response.done` and input
//! transcription, files, batches, fine-tuning jobs, vector stores, assistants, threads, messages,
//! runs, containers, evals, videos. The skill payload is the Create Skill response example of
//! platform.claude.com/docs/en/api/skills/create. Long text values and fields the gateway does
//! not read are abridged.

use super::{assert_round_trip, parse};
use litellm_protocol::{
    Page, assistants, batches, containers, evals, files, fine_tuning, realtime, responses, skills,
    vector_stores, video,
};
use serde_json::{Value, json};

fn response_wire(status: &str) -> Value {
    json!({
        "id": "resp_67ccd2bed1ec8190b14f964abc0542670bb6a6b452d3795b",
        "object": "response",
        "created_at": 1741476542,
        "status": status,
        "completed_at": null,
        "error": null,
        "incomplete_details": null,
        "instructions": null,
        "max_output_tokens": null,
        "model": "gpt-6-astra",
        "output": [{
            "type": "message",
            "id": "msg_67ccd2bf17f0819081ff3bb2cf6508e60bb6a6b452d3795b",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "In a peaceful grove", "annotations": [], "logprobs": []}]
        }],
        "parallel_tool_calls": true,
        "previous_response_id": null,
        "reasoning": {"effort": null, "summary": null},
        "store": true,
        "usage": {
            "input_tokens": 36,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 87,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 123
        },
        "user": null,
        "metadata": {}
    })
}

#[test]
fn responses_status_serializes_queued_and_cancelled() {
    for (literal, expected) in [
        ("queued", responses::Status::Queued),
        ("in_progress", responses::Status::InProgress),
        ("cancelled", responses::Status::Cancelled),
        ("completed", responses::Status::Completed),
    ] {
        let wire = response_wire(literal);
        let response: responses::Response = parse(wire.clone());
        assert_eq!(response.status, Some(expected));
        assert_eq!(serde_json::to_value(&response).unwrap(), wire);
    }
}

#[test]
fn responses_status_keeps_a_literal_it_does_not_name() {
    let wire = response_wire("a_state_added_later");
    let response: responses::Response = parse(wire.clone());
    assert_eq!(
        response.status,
        Some(responses::Status::Other("a_state_added_later".to_owned()))
    );
    assert_eq!(serde_json::to_value(&response).unwrap(), wire);
}

#[test]
fn responses_request_background_and_store_round_trip() {
    let wire = json!({
        "model": "gpt-6-astra", "input": "Tell me a three sentence bedtime story about a unicorn.",
        "background": true, "store": true, "previous_response_id": "resp_123",
        "conversation": "conv_123"
    });
    let request: responses::Request = parse(wire.clone());
    assert_eq!(request.background, Some(true));
    assert_eq!(request.store, Some(true));
    assert_eq!(request.previous_response_id.as_deref(), Some("resp_123"));
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn responses_compact_and_input_helpers_round_trip() {
    assert_round_trip::<responses::CompactResponse>(json!({
        "id": "resp_001", "object": "response.compaction", "created_at": 1764967971,
        "output": [
            {"id": "msg_000", "type": "message", "status": "completed", "role": "user",
                "content": [{"type": "input_text", "text": "Create a simple landing page for a dog petting cafe."}]},
            {"id": "cmp_001", "type": "compaction", "encrypted_content": "gAAAAABpM0Yj-...="}
        ],
        "usage": {"input_tokens": 139, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 438, "output_tokens_details": {"reasoning_tokens": 64}, "total_tokens": 577}
    }));
    assert_round_trip::<responses::CompactRequest>(json!({
        "model": "gpt-6-astra", "previous_response_id": "resp_001", "instructions": "Keep the code"
    }));
    assert_round_trip::<responses::InputTokensRequest>(json!({
        "model": "gpt-6-astra", "input": "Tell me a story", "truncation": "disabled"
    }));
    assert_round_trip::<responses::InputTokensResponse>(json!({
        "object": "response.input_tokens", "input_tokens": 11
    }));
}

#[test]
fn responses_input_items_page_round_trips_with_items() {
    let wire = json!({
        "object": "list",
        "data": [{"id": "msg_abc123", "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "Tell me a three sentence bedtime story about a unicorn."}]}],
        "first_id": "msg_abc123", "last_id": "msg_abc123", "has_more": false
    });
    let page: responses::InputItemsPage = parse(wire.clone());
    assert_eq!(page.data.len(), 1);
    assert_eq!(serde_json::to_value(&page).unwrap(), wire);

    let empty =
        json!({"object": "list", "data": [], "first_id": null, "last_id": null, "has_more": false});
    assert_round_trip::<responses::InputItemsPage>(empty);
}

#[test]
fn responses_error_and_incomplete_details_parse() {
    assert_round_trip::<responses::ResponseError>(json!({
        "code": "gateway_execution_lost", "message": "the executor was lost"
    }));
    assert_round_trip::<responses::IncompleteDetails>(json!({"reason": "max_output_tokens"}));
}

fn response_done_wire() -> Value {
    json!({
        "type": "response.done",
        "event_id": "event_CCXHxcMy86rrKhBLDdqCh",
        "response": {
            "object": "realtime.response",
            "id": "resp_CCXHw0UJld10EzIUXQCNh",
            "status": "completed",
            "status_details": null,
            "output": [{"id": "item_CCXHwGjjDUfOXbiySlK7i", "type": "message", "status": "completed",
                "role": "assistant", "content": [{"type": "output_audio",
                    "transcript": "Loud and clear! I can hear you perfectly."}]}],
            "conversation_id": "conv_CCXHsurMKcaVxIZvaCI5m",
            "output_modalities": ["audio"],
            "max_output_tokens": "inf",
            "usage": {
                "total_tokens": 253, "input_tokens": 132, "output_tokens": 121,
                "input_token_details": {
                    "text_tokens": 119, "audio_tokens": 13, "image_tokens": 0, "cached_tokens": 64,
                    "cached_tokens_details": {"text_tokens": 64, "audio_tokens": 0, "image_tokens": 0}
                },
                "output_token_details": {"text_tokens": 30, "audio_tokens": 91}
            },
            "metadata": null
        }
    })
}

#[test]
fn realtime_response_done_usage_text_audio_cached_parse() {
    let wire = response_done_wire();
    let event: realtime::ServerEvent = parse(wire.clone());
    let realtime::ServerEvent::ResponseDone(done) = &event else {
        panic!("response.done must be typed");
    };
    let usage = done.response.usage.value().unwrap();
    let input = usage.input_token_details.as_ref().unwrap();
    assert_eq!(
        (input.text_tokens, input.audio_tokens, input.cached_tokens),
        (Some(119), Some(13), Some(64))
    );
    let output = usage.output_token_details.as_ref().unwrap();
    assert_eq!(
        (output.text_tokens, output.audio_tokens),
        (Some(30), Some(91))
    );
    assert_eq!(serde_json::to_value(&event).unwrap(), wire);
}

#[test]
fn realtime_transcription_completed_usage_tokens_and_duration() {
    let tokens = json!({
        "type": "conversation.item.input_audio_transcription.completed",
        "event_id": "event_CCXGRvtUVrax5SJAnNOWZ", "item_id": "item_CCXGQ4e1ht4cOraEYcuR2",
        "content_index": 0, "transcript": "Hey, can you hear me?",
        "usage": {"type": "tokens", "total_tokens": 22, "input_tokens": 13,
            "input_token_details": {"text_tokens": 0, "audio_tokens": 13}, "output_tokens": 9}
    });
    let event: realtime::ServerEvent = parse(tokens.clone());
    let realtime::ServerEvent::TranscriptionCompleted(done) = &event else {
        panic!("transcription completion must be typed");
    };
    assert_eq!(done.usage.value().unwrap().input_tokens, Some(13));
    assert_eq!(serde_json::to_value(&event).unwrap(), tokens);

    let duration = json!({
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": "item_1", "content_index": 0, "transcript": "Hello.",
        "usage": {"type": "duration", "seconds": 1.5}
    });
    let event: realtime::ServerEvent = parse(duration.clone());
    let realtime::ServerEvent::TranscriptionCompleted(done) = &event else {
        panic!("transcription completion must be typed");
    };
    assert_eq!(done.usage.value().unwrap().seconds, Some(1.5));
}

#[test]
fn realtime_unknown_event_kept_verbatim() {
    let wire = json!({"type": "response.output_audio.delta", "event_id": "e1",
        "delta": "AAAA", "future_field": {"a": [1, 2]}});
    let event: realtime::ServerEvent = parse(wire.clone());
    assert!(matches!(event, realtime::ServerEvent::Other(_)));
    assert_eq!(serde_json::to_value(&event).unwrap(), wire);

    let client: realtime::ClientEvent =
        parse(json!({"type": "input_audio_buffer.append", "audio": "AAAA"}));
    assert!(matches!(client, realtime::ClientEvent::Other(_)));
    let update = json!({"type": "session.update", "event_id": "e2",
        "session": {"type": "realtime", "output_modalities": ["audio"]}});
    let client: realtime::ClientEvent = parse(update.clone());
    assert!(matches!(client, realtime::ClientEvent::SessionUpdate(_)));
    assert_eq!(serde_json::to_value(&client).unwrap(), update);
}

fn eval_run_wire(status: &str) -> Value {
    json!({
        "object": "eval.run", "id": "evalrun_67e0c7d31560819090d60c0780591042",
        "eval_id": "eval_67e0c726d560819083f19a957c4c640b",
        "report_url": "https://platform.openai.com/evaluations/eval_67e0c726d560819083f19a957c4c640b",
        "status": status, "model": "o3-mini", "name": "bulk_with_negative_examples_o3-mini",
        "created_at": 1742784467,
        "result_counts": {"total": 1, "errored": 0, "failed": 0, "passed": 1},
        "per_model_usage": [{"model_name": "o3-mini", "invocation_count": 1, "prompt_tokens": 563,
            "completion_tokens": 874, "total_tokens": 1437, "cached_tokens": 0}],
        "per_testing_criteria_results": [{"testing_criteria": "Push Notification Summary Grader", "passed": 1, "failed": 0}]
    })
}

#[test]
fn eval_run_status_canceled_and_cancelled_both_recognised() {
    for literal in ["canceled", "cancelled"] {
        let wire = eval_run_wire(literal);
        let run: evals::EvalRun = parse(wire.clone());
        assert!(run.status.is_canceled(), "{literal}");
        assert_eq!(serde_json::to_value(&run).unwrap(), wire, "{literal}");
    }
    let completed: evals::EvalRun = parse(eval_run_wire("completed"));
    assert!(!completed.status.is_canceled());
    assert_eq!(completed.status, evals::RunStatus::Completed);
    let usage = completed.per_model_usage.value().unwrap();
    assert_eq!(usage[0].prompt_tokens, Some(563));
    assert_eq!(usage[0].completion_tokens, Some(874));
}

#[test]
fn eval_run_status_keeps_a_literal_it_does_not_name() {
    let wire = eval_run_wire("a_state_added_later");
    let run: evals::EvalRun = parse(wire.clone());
    assert_eq!(run.status.as_str(), "a_state_added_later");
    assert_eq!(serde_json::to_value(&run).unwrap(), wire);
}

#[test]
fn eval_run_with_null_usage_round_trips() {
    let wire = json!({
        "object": "eval.run", "id": "evalrun_1", "eval_id": "eval_1", "status": "queued",
        "model": "gpt-6-astra", "created_at": 1743092069, "per_model_usage": null,
        "per_testing_criteria_results": null
    });
    let run: evals::EvalRun = parse(wire.clone());
    assert!(run.per_model_usage.value().is_none());
    assert_eq!(serde_json::to_value(&run).unwrap(), wire);
    assert_round_trip::<evals::CreateRunRequest>(json!({
        "name": "bulk", "data_source": {"type": "completions", "model": "gpt-6-astra"}
    }));
    assert_round_trip::<evals::CreateRequest>(json!({
        "name": "Categorization", "data_source_config": {"type": "custom", "item_schema": {}},
        "testing_criteria": [{"type": "string_check"}]
    }));
}

#[test]
fn batch_object_keeps_provider_status_literal() {
    let wire = json!({
        "id": "batch_abc123", "object": "batch", "endpoint": "/v1/chat/completions",
        "model": "gpt-6-astra", "errors": null, "input_file_id": "file-abc123",
        "completion_window": "24h", "status": "completed", "output_file_id": "file-cvaTdG",
        "error_file_id": "file-HOWS94", "created_at": 1711471533, "in_progress_at": 1711471538,
        "expires_at": 1711557933, "finalizing_at": 1711493133, "completed_at": 1711493163,
        "failed_at": null, "expired_at": null, "cancelling_at": null, "cancelled_at": null,
        "request_counts": {"total": 100, "completed": 95, "failed": 5},
        "usage": {"input_tokens": 1500, "input_tokens_details": {"cached_tokens": 1024},
            "output_tokens": 500, "output_tokens_details": {"reasoning_tokens": 300}}
    });
    let batch: batches::Batch = parse(wire.clone());
    assert_eq!(batch.status, "completed");
    assert_eq!(batch.request_counts.as_ref().unwrap().completed, 95);
    assert_eq!(serde_json::to_value(&batch).unwrap(), wire);

    let odd: batches::Batch = parse(json!({"id": "batch_2", "status": "a_state_added_later"}));
    assert_eq!(odd.status, "a_state_added_later");
    assert_round_trip::<batches::CreateRequest>(json!({
        "input_file_id": "file-abc123", "endpoint": "/v1/chat/completions", "completion_window": "24h"
    }));
}

#[test]
fn fine_tuning_job_trained_tokens_null_until_done() {
    let wire = json!({
        "object": "fine_tuning.job", "id": "ftjob-abc123", "model": "gpt-4o-mini-2024-07-18",
        "created_at": 1721764800, "fine_tuned_model": null, "organization_id": "org-123",
        "result_files": [], "status": "queued", "validation_file": null,
        "training_file": "file-abc123",
        "method": {"type": "supervised", "supervised": {"hyperparameters":
            {"batch_size": "auto", "learning_rate_multiplier": "auto", "n_epochs": "auto"}}},
        "metadata": null, "error": {}, "finished_at": null, "seed": null, "trained_tokens": null
    });
    let job: fine_tuning::FineTuningJob = parse(wire.clone());
    assert!(job.trained_tokens.value().is_none());
    assert_eq!(serde_json::to_value(&job).unwrap(), wire);

    let done: fine_tuning::FineTuningJob =
        parse(json!({"id": "ftjob-1", "status": "succeeded", "trained_tokens": 5768}));
    assert_eq!(done.trained_tokens.value(), Some(&5768));
    assert_round_trip::<fine_tuning::CreateRequest>(json!({
        "model": "gpt-4o-mini", "training_file": "file-abc123",
        "hyperparameters": {"n_epochs": 2}
    }));
}

#[test]
fn file_vector_store_and_assistant_objects_round_trip() {
    assert_round_trip::<files::File>(json!({
        "id": "file-abc123", "object": "file", "bytes": 120000, "created_at": 1677610602,
        "expires_at": 1680202602, "filename": "salesOverview.pdf", "purpose": "assistants",
        "status": "processed"
    }));
    assert_round_trip::<files::CreateRequest>(json!({"purpose": "batch"}));
    assert_round_trip::<vector_stores::VectorStore>(json!({
        "id": "vs_123", "object": "vector_store", "created_at": 1698107661, "usage_bytes": 123456,
        "last_active_at": 1698107661, "name": "my_vector_store", "status": "completed",
        "file_counts": {"in_progress": 0, "completed": 100, "cancelled": 0, "failed": 0, "total": 100},
        "metadata": {}
    }));
    assert_round_trip::<vector_stores::VectorStoreFile>(json!({
        "id": "file-abc123", "object": "vector_store.file", "usage_bytes": 1234,
        "created_at": 1698107661, "vector_store_id": "vs_abc123", "status": "completed",
        "last_error": null,
        "chunking_strategy": {"type": "static",
            "static": {"max_chunk_size_tokens": 800, "chunk_overlap_tokens": 400}}
    }));
    assert_round_trip::<assistants::Thread>(json!({
        "id": "thread_abc123", "object": "thread", "created_at": 1698107661,
        "metadata": {}, "tool_resources": {}
    }));
    assert_round_trip::<assistants::Message>(json!({
        "id": "msg_abc123", "object": "thread.message", "created_at": 1698983503,
        "thread_id": "thread_abc123", "role": "assistant",
        "content": [{"type": "text", "text": {"value": "Hi! How can I help you today?", "annotations": []}}],
        "assistant_id": "asst_abc123", "run_id": "run_abc123", "attachments": [], "metadata": {},
        "status": "completed", "completed_at": 1698983503, "incomplete_at": null,
        "incomplete_details": null
    }));
}

#[test]
fn assistants_run_usage_and_status() {
    let wire = json!({
        "id": "run_abc123", "object": "thread.run", "created_at": 1698107661,
        "assistant_id": "asst_abc123", "thread_id": "thread_abc123", "status": "completed",
        "started_at": 1699073476, "expires_at": null, "cancelled_at": null, "failed_at": null,
        "completed_at": 1699073498, "last_error": null, "model": "gpt-4.1",
        "tools": [{"type": "file_search"}, {"type": "code_interpreter"}], "metadata": {},
        "incomplete_details": null,
        "usage": {"prompt_tokens": 123, "completion_tokens": 456, "total_tokens": 579},
        "max_prompt_tokens": 1000, "max_completion_tokens": 1000,
        "truncation_strategy": {"type": "auto"}, "tool_choice": "auto",
        "parallel_tool_calls": true, "required_action": null
    });
    let run: assistants::Run = parse(wire.clone());
    assert_eq!(run.status, "completed");
    assert_eq!(run.usage.value().unwrap().total_tokens, 579);
    assert_eq!(serde_json::to_value(&run).unwrap(), wire);

    let pending: assistants::Run = parse(json!({
        "id": "run_2", "status": "requires_action", "usage": null,
        "required_action": {"type": "submit_tool_outputs", "submit_tool_outputs": {"tool_calls": []}}
    }));
    assert!(pending.usage.value().is_none());
    assert!(pending.required_action.value().is_some());
    assert_round_trip::<assistants::CreateRunRequest>(json!({
        "assistant_id": "asst_abc123", "max_completion_tokens": 1000, "stream": true
    }));
    assert_round_trip::<assistants::SubmitToolOutputsRequest>(json!({
        "tool_outputs": [{"tool_call_id": "call_001", "output": "70 degrees"}]
    }));
}

#[test]
fn container_and_video_objects_round_trip() {
    assert_round_trip::<containers::Container>(json!({
        "id": "cntr_682dfebaacac8198bbfe9c2474fb6f4a085685cbe3cb5863", "object": "container",
        "created_at": 1747844794, "status": "running",
        "expires_after": {"anchor": "last_active_at", "minutes": 20},
        "last_active_at": 1747844794, "memory_limit": "1g", "name": "My Container"
    }));
    assert_round_trip::<containers::ContainerFile>(json!({
        "id": "cfile_682e0e8a43c88191a7978f477a09bdf5", "object": "container.file",
        "created_at": 1747848842, "bytes": 880,
        "container_id": "cntr_682e0e7318108198aa783fd921ff305e08e78805b9fdbb04",
        "path": "/mnt/data/88e12fa445d32636f190a0b33daed6cb-tsconfig.json", "source": "user"
    }));
    let wire = json!({
        "id": "video_123", "object": "video", "model": "sora-2", "status": "queued",
        "progress": 0, "created_at": 1712697600, "completed_at": null, "error": null,
        "expires_at": null, "prompt": "A calico cat playing a piano on stage",
        "remixed_from_video_id": null, "size": "720x1280", "seconds": "4"
    });
    let video: video::Video = parse(wire.clone());
    assert_eq!(video.seconds.as_deref(), Some("4"));
    assert_eq!(serde_json::to_value(&video).unwrap(), wire);
    assert_round_trip::<video::CreateRequest>(json!({
        "prompt": "A calico cat playing a piano on stage", "model": "sora-2", "seconds": "4"
    }));
}

#[test]
fn skill_object_and_list_round_trip() {
    let skill = json!({
        "id": "skill_01JAbcdefghijklmnopqrstuvw", "created_at": "2024-10-30T23:58:27.427722Z",
        "display_name": "display_name", "latest_version_id": "latest_version_id",
        "source": {"type": "custom"}, "type": "skill", "updated_at": "2024-10-30T23:58:27.427722Z"
    });
    assert_round_trip::<skills::Skill>(skill.clone());
    assert_round_trip::<skills::ListResponse>(json!({
        "data": [skill], "has_more": false, "next_page": null
    }));
}

#[test]
fn resource_ids_are_plain_strings() {
    let file: files::File = parse(json!({"id": "file-abc123"}));
    let vector_store: vector_stores::VectorStore = parse(json!({"id": "vs_123"}));
    let container: containers::Container = parse(json!({"id": "cntr_1"}));
    let eval: evals::Eval = parse(json!({"id": "eval_1"}));
    let thread: assistants::Thread = parse(json!({"id": "thread_1"}));
    assert_eq!(
        [file.id, vector_store.id, container.id, eval.id, thread.id],
        ["file-abc123", "vs_123", "cntr_1", "eval_1", "thread_1"],
    );
}

#[test]
fn page_keeps_null_cursors_apart_from_absent_ones() {
    let with_null =
        json!({"object": "list", "data": [], "first_id": null, "last_id": null, "has_more": false});
    assert_round_trip::<Page<files::File>>(with_null);
    let absent = json!({"object": "list", "data": [], "has_more": false});
    assert_round_trip::<Page<files::File>>(absent);
}

#[test]
fn unknown_resource_fields_survive_a_round_trip() {
    assert_round_trip::<files::File>(json!({"id": "f", "future_field": {"a": 1}}));
    assert_round_trip::<batches::Batch>(json!({"id": "b", "status": "x", "future_field": [1]}));
    assert_round_trip::<fine_tuning::FineTuningJob>(
        json!({"id": "j", "status": "x", "future_field": 1}),
    );
    assert_round_trip::<vector_stores::VectorStore>(json!({"id": "v", "future_field": 1}));
    assert_round_trip::<assistants::Run>(json!({"id": "r", "status": "x", "future_field": 1}));
    assert_round_trip::<evals::EvalRun>(json!({"id": "e", "status": "queued", "future_field": 1}));
    assert_round_trip::<video::Video>(json!({"id": "v", "status": "x", "future_field": 1}));
    assert_round_trip::<responses::CompactResponse>(
        json!({"id": "c", "output": [], "future_field": 1}),
    );
}

/// Doc example, not recorded: https://platform.openai.com/docs/api-reference/vector-stores/search
/// (checked 2026-11-07).
#[test]
fn vector_store_search_round_trips_and_keeps_null_next_page() {
    assert_round_trip::<vector_stores::SearchRequest>(json!({
        "query": "What is the return policy?",
        "filters": {"type": "eq", "key": "author", "value": "John Doe"},
        "max_num_results": 10,
        "ranking_options": {"ranker": "auto", "score_threshold": 0.0},
        "rewrite_query": true
    }));
    assert_round_trip::<vector_stores::SearchResponse>(json!({
        "object": "vector_store.search_results.page",
        "search_query": ["What is the return policy?"],
        "data": [{
            "file_id": "file_123", "filename": "document.pdf", "score": 0.95,
            "attributes": {"author": "John Doe", "date": 1699564800},
            "content": [{"type": "text", "text": "Relevant chunk"}]
        }],
        "has_more": false,
        "next_page": null
    }));
    let array_query: vector_stores::SearchRequest = parse(json!({"query": ["a", "b"]}));
    assert!(array_query.query.is_array());
}

#[test]
fn a_run_event_carries_a_run_only_for_thread_run_events() {
    use litellm_protocol::assistants::RunEvent;
    let run = json!({"id": "run_1", "object": "thread.run", "status": "completed"});
    let event = |name: &str| RunEvent {
        event: name.to_owned(),
        data: run.clone(),
    };
    for name in [
        "thread.run",
        "thread.run.created",
        "thread.run.requires_action",
    ] {
        assert_eq!(
            event(name).run().map(|r| r.id),
            Some("run_1".to_owned()),
            "{name}"
        );
    }
    for name in [
        "thread.run.step.completed",
        "thread.message.delta",
        "thread.runner",
        "error",
        "done",
    ] {
        assert!(event(name).run().is_none(), "{name}");
    }
    let broken = RunEvent {
        event: "thread.run.created".to_owned(),
        data: json!({"object": "thread.run"}),
    };
    assert!(broken.run().is_none());
}

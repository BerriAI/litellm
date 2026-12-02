//! Resource limits of the platform features (design §8.23 common conventions; plan Task 55
//! group 5): zip bombs, oversized PDFs, uploads and documents, skills per organization, the public
//! index, queues, contexts, outputs and events each have a cap, and a request over it gets an
//! explicit refusal instead of a silent truncation or an out-of-memory.
//!
//! Every cap is pinned by the test of the feature that owns it, because the cap and its refusal
//! live in that feature's code. This matrix names each of them and fails when one is renamed or
//! removed, so no cap can lose its test unnoticed. The caps that wait for the
//! `feature/smart-routing-runtime` lane (shadow evaluation concurrency of 16, router session
//! count) are listed in the P9 ledger, not here.

use super::{Cited, assert_cited};

#[test]
fn every_named_cap_rejects_explicitly_and_never_truncates_silently() {
    assert_cited(&[
        Cited {
            family: "zip: total unpacked size",
            file: "infra_documents/zip.rs",
            test: "zip_bomb_by_total_unpacked_size_is_rejected_before_unpacking_all",
        },
        Cited {
            family: "pdf: buffer limit, extraction in the worker",
            file: "infra_documents/pdf.rs",
            test: "a_pdf_over_the_buffer_limit_is_not_extracted_inline",
        },
        Cited {
            family: "pdf: buffer limit at ingest is 413",
            file: "app/resources/vector_stores/rag_ingest.rs",
            test: "pdf_over_the_buffer_limit_is_413_and_a_malformed_pdf_is_a_400",
        },
        Cited {
            family: "upload and document over the cap, nothing stored",
            file: "app/resources/vector_stores/rag_ingest.rs",
            test: "eicar_and_an_upload_over_the_cap_are_refused_and_nothing_is_stored",
        },
        Cited {
            family: "oversized document over HTTP is 413, nothing stored",
            file: "app/resources/vector_stores/rag_ingest/http.rs",
            test: "another_teams_store_is_404_malware_is_400_and_an_oversized_document_is_413_and_nothing_is_stored",
        },
        Cited {
            family: "skill bundle over 64 MiB is 413 before buffering",
            file: "app/platform/skills.rs",
            test: "skill_over_64mib_is_413_before_buffering",
        },
        Cited {
            family: "skills per organization",
            file: "app/platform/skills.rs",
            test: "org_over_10000_skills_is_rejected_and_names_are_unique",
        },
        Cited {
            family: "public skill index",
            file: "app/platform/skills.rs",
            test: "public_index_is_capped_at_1000",
        },
        Cited {
            family: "priority queue length and per principal",
            file: "app/router/priority_queue.rs",
            test: "group_queue_cap_and_per_principal_cap_reject_with_429_without_enqueueing",
        },
        Cited {
            family: "priority queue length in Redis",
            file: "infra_redis/priority_queue.rs",
            test: "group_queue_cap_and_per_principal_cap_reject_without_enqueueing",
        },
        Cited {
            family: "RAG context bytes and chunk count",
            file: "app/inference/rag_query.rs",
            test: "context_is_capped_in_bytes_and_chunk_count",
        },
        Cited {
            family: "search result counts are refused, not trimmed",
            file: "app/inference/search_call.rs",
            test: "counts_above_the_caps_are_refused_and_never_trimmed",
        },
        Cited {
            family: "code execution rounds and seconds",
            file: "app/sandbox/code_exec.rs",
            test: "loop_stops_at_10_rounds_and_120s_per_round",
        },
        Cited {
            family: "generated files over the output cap",
            file: "app/sandbox/code_exec.rs",
            test: "generated_files_over_the_output_cap_are_refused_not_truncated_silently",
        },
        Cited {
            family: "A2A event over the cap ends the stream with an error event",
            file: "infra_a2a/client.rs",
            test: "sse_event_over_the_cap_ends_the_stream_with_an_error_event",
        },
        Cited {
            family: "harness turn prompt bounded by the inbound limit",
            file: "api_http/harness.rs",
            test: "creating_a_session_reads_a_strict_body_and_a_turn_prompt_is_bounded_by_the_inbound_limit",
        },
        Cited {
            family: "RAG query concurrency permit",
            file: "app/resources/vector_stores/rag_retrieval.rs",
            test: "the_concurrency_permit_of_a_rag_query_is_released_on_success_cancel_and_drop",
        },
    ]);
}

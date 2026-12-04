//! The rules of a RAG ingest that need no database (plan Task 33; design §8.23.8): what
//! `ingest_options` may say, which stores a request names, the one source a request has, and the
//! inspection of a document while it arrives (EICAR across chunk joins, the size cap that refuses
//! and never cuts).

use bytes::Bytes;
use futures_util::{StreamExt, stream};
use litellm_app::error::AppError;
use litellm_app::inference::rag::{IngestSource, Refusal, inspected, options_of, request_of};
use litellm_app::uploads::{BodyError, BodyStream};
use serde_json::{Value, json};

const EICAR: &str = "X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*";

fn reason(error: AppError) -> String {
    match error {
        AppError::InvalidRequest { reason } => reason,
        other => panic!("expected an invalid request, got {other:?}"),
    }
}

fn options(extra: Value) -> Value {
    let mut base = json!({"vector_store": {"vector_store_id": "vs_1"}});
    if let (Some(base), Some(extra)) = (base.as_object_mut(), extra.as_object()) {
        base.extend(extra.clone());
    }
    base
}

fn chunks(parts: &[&[u8]]) -> BodyStream {
    let items: Vec<Result<Bytes, BodyError>> = parts
        .iter()
        .map(|part| Ok(Bytes::copy_from_slice(part)))
        .collect();
    Box::pin(stream::iter(items))
}

#[test]
fn the_store_is_named_by_the_vector_store_section_and_nothing_else_of_it_is_used() {
    let parsed = options_of(&options(json!({}))).unwrap();
    assert_eq!(parsed.store, "vs_1");
    assert_eq!(parsed.store_ids, ["vs_1"]);
    assert!(parsed.ocr_model.is_none());
    let connection =
        options(json!({"vector_store": {"vector_store_id": "vs_1", "s3_bucket": "b"}}));
    assert!(reason(options_of(&connection).unwrap_err()).contains("vector_store.s3_bucket"));
}

#[test]
fn vector_store_options_with_inline_credentials_are_rejected_by_name_never_by_value() {
    for key in ["aws_secret_access_key", "api_key", "vertex_credentials"] {
        let hostile = options(json!({"vector_store": {
            "vector_store_id": "vs_1",
            key: "sk-do-not-echo-this"
        }}));
        let message = reason(options_of(&hostile).unwrap_err());
        assert!(message.contains(key), "{message}");
        assert!(!message.contains("sk-do-not-echo-this"), "{message}");
    }
}

#[test]
fn a_vector_store_connection_names_no_credential_of_any_organization() {
    let named = options(json!({"vector_store": {
        "vector_store_id": "vs_1",
        "litellm_credential_name": "someone-elses"
    }}));
    assert!(reason(options_of(&named).unwrap_err()).contains("litellm_credential_name"));
}

#[test]
fn foreign_vector_store_id_anywhere_in_the_options_is_collected_for_the_ownership_check() {
    let nested = options(json!({"chunking_strategy": {
        "type": "static",
        "inner": [{"vector_store_id": "vs_other"}, {"deeper": {"vector_store_id": "vs_third"}}]
    }}));
    let parsed = options_of(&nested).unwrap();
    assert_eq!(parsed.store, "vs_1");
    let mut collected = parsed.store_ids;
    collected.sort();
    assert_eq!(collected, ["vs_1", "vs_other", "vs_third"]);
}

#[test]
fn options_outside_the_allowlist_and_a_malformed_ocr_section_are_refused() {
    assert!(
        options_of(&json!({"vector_store": {"vector_store_id": "vs_1"}, "callback": "x"})).is_err()
    );
    assert!(options_of(&json!({})).is_err());
    assert!(options_of(&json!("vs_1")).is_err());
    assert!(options_of(&options(json!({"ocr": {"model": ""}}))).is_err());
    assert!(options_of(&options(json!({"ocr": {"model": "m", "api_key": "k"}}))).is_err());
    let ocr = options_of(&options(json!({"ocr": {"model": "ocr-model"}}))).unwrap();
    assert_eq!(ocr.ocr_model.as_deref(), Some("ocr-model"));
}

#[test]
fn a_request_has_exactly_one_source() {
    let with = |extra: Value| {
        let mut json = json!({"ingest_options": options(json!({}))});
        if let (Some(json), Some(extra)) = (json.as_object_mut(), extra.as_object()) {
            json.extend(extra.clone());
        }
        json
    };
    assert!(matches!(
        request_of(&with(json!({"file_id": "file_1"})), None).unwrap().source,
        IngestSource::FileId(id) if id == "file_1"
    ));
    assert!(matches!(
        request_of(
            &with(json!({"file_url": "https://example.com/a.pdf"})),
            None
        )
        .unwrap()
        .source,
        IngestSource::Url(_)
    ));
    assert!(request_of(&with(json!({})), None).is_err(), "no source");
    assert!(
        request_of(
            &with(json!({"file_id": "f", "file_url": "https://example.com/a"})),
            None
        )
        .is_err(),
        "two sources are one too many"
    );
}

#[tokio::test]
async fn eicar_test_string_is_rejected_even_when_a_chunk_boundary_splits_it() {
    let (head, tail) = EICAR.as_bytes().split_at(30);
    let (body, verdict) = inspected(chunks(&[b"harmless text ", head, tail, b" more"]), 1 << 20);
    let items: Vec<_> = body.collect().await;
    assert_eq!(*verdict.lock().unwrap(), Some(Refusal::Eicar));
    assert!(
        items.last().unwrap().is_err(),
        "the stream ends with an error"
    );
    assert!(
        items.iter().filter(|item| item.is_ok()).count() <= 2,
        "nothing is passed on after the chunk that completes the string"
    );
}

#[tokio::test]
async fn upload_over_the_cap_is_refused_while_streaming_and_never_cut() {
    let (body, verdict) = inspected(chunks(&[b"12345", b"67890", b"x", b"never read"]), 10);
    let items: Vec<_> = body.collect().await;
    assert_eq!(*verdict.lock().unwrap(), Some(Refusal::TooLarge));
    let passed: usize = items
        .iter()
        .filter_map(|item| item.as_ref().ok())
        .map(Bytes::len)
        .sum();
    assert_eq!(passed, 10, "what was within the cap went through whole");
    assert!(items.last().unwrap().is_err());
    assert_eq!(
        items.len(),
        3,
        "the stream stops at the first byte past the cap"
    );
}

#[tokio::test]
async fn a_document_within_the_cap_passes_whole_and_leaves_no_refusal() {
    let (body, verdict) = inspected(chunks(&[b"hello ", b"world"]), 11);
    let items: Vec<_> = body.collect().await;
    assert!(items.iter().all(Result::is_ok));
    assert!(verdict.lock().unwrap().is_none());
    let whole: Vec<u8> = items.into_iter().flat_map(|item| item.unwrap()).collect();
    assert_eq!(whole, b"hello world");
}

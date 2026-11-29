use litellm_domain::rag::chunk::{ChunkError, split};
use litellm_domain::rag::upload::{
    EICAR_LEN, MAX_UPLOAD_BYTES, Sniffed, UploadError, accept, eicar, sniff,
    validate_vector_store_options, within_size,
};
use serde_json::json;

fn chunks(text: &str, size: usize, overlap: usize) -> Vec<String> {
    split(text, size, overlap).unwrap()
}

#[test]
fn words_are_merged_up_to_the_size_and_overlap_by_whole_words() {
    assert_eq!(
        chunks("aaaa bbbb cccc dddd", 10, 3),
        ["aaaa bbbb", "bbbb cccc", "cccc dddd"]
    );
}

#[test]
fn paragraphs_are_the_first_boundary_and_stay_together_while_they_fit() {
    assert_eq!(chunks("ab\n\ncd", 10, 3), ["ab\n\ncd"]);
}

#[test]
fn the_last_piece_of_a_chunk_is_carried_into_the_next_even_without_overlap() {
    assert_eq!(chunks("ab\n\ncd", 3, 0), ["ab", "ab\n\ncd"]);
}

#[test]
fn text_without_a_boundary_is_cut_by_characters_with_the_overlap() {
    let text = "x".repeat(25);
    assert_eq!(
        chunks(&text, 10, 2),
        ["x".repeat(10), "x".repeat(10), "x".repeat(9)]
    );
}

#[test]
fn lengths_count_characters_not_bytes() {
    assert_eq!(chunks("你好世界", 3, 1), ["你好世", "世界"]);
}

#[test]
fn a_piece_as_long_as_the_size_is_split_down_to_single_characters() {
    assert_eq!(chunks("ab c", 1, 0), ["a", "b", "c"]);
}

#[test]
fn blank_text_has_no_chunks_and_chunks_are_trimmed() {
    assert!(chunks("", 10, 3).is_empty());
    assert!(chunks(" \n\n \n", 10, 3).is_empty());
    assert_eq!(chunks("  ab  ", 10, 3), ["ab"]);
}

#[test]
fn a_size_or_overlap_that_would_not_advance_is_refused() {
    assert_eq!(split("a", 0, 0), Err(ChunkError::ZeroSize));
    assert_eq!(split("a", 5, 5), Err(ChunkError::OverlapNotBelowSize));
    assert_eq!(split("a", 5, 9), Err(ChunkError::OverlapNotBelowSize));
}

#[test]
fn sniff_tells_pdf_text_and_everything_else_apart() {
    assert_eq!(sniff(b"%PDF-1.7\n%\xe2\xe3"), Sniffed::Pdf);
    assert_eq!(sniff("héllo 你好".as_bytes()), Sniffed::Utf8Text);
    assert_eq!(sniff(b"\xff\xfeA\x00"), Sniffed::Other);
    assert_eq!(sniff(b"plain\x00text"), Sniffed::Other);
    assert_eq!(sniff(&[0x89, b'P', b'N', b'G']), Sniffed::Other);
}

#[test]
fn a_character_cut_by_the_end_of_the_head_is_still_text() {
    let cut = &"你".as_bytes()[..2];
    assert_eq!(sniff(cut), Sniffed::Utf8Text);
    assert_eq!(sniff(&[b'a', 0xff, b'b']), Sniffed::Other);
}

#[test]
fn a_declared_type_must_match_the_content() {
    let pdf = b"%PDF-1.4 body";
    let text = b"just words";
    assert_eq!(accept(Some("application/pdf"), pdf), Ok(Sniffed::Pdf));
    assert_eq!(
        accept(Some("text/plain; charset=utf-8"), text),
        Ok(Sniffed::Utf8Text)
    );
    assert_eq!(
        accept(Some("application/pdf"), text),
        Err(UploadError::TypeMismatch)
    );
    assert_eq!(
        accept(Some("TEXT/Markdown"), pdf),
        Err(UploadError::TypeMismatch)
    );
    assert_eq!(accept(None, pdf), Ok(Sniffed::Pdf));
    assert_eq!(
        accept(Some("application/octet-stream"), text),
        Ok(Sniffed::Utf8Text)
    );
    assert_eq!(
        accept(Some("text/plain"), b"\xff\xfe\x00"),
        Err(UploadError::UnsupportedType)
    );
}

#[test]
fn a_file_over_the_limit_is_refused() {
    assert_eq!(within_size(MAX_UPLOAD_BYTES), Ok(()));
    assert_eq!(
        within_size(MAX_UPLOAD_BYTES + 1),
        Err(UploadError::TooLarge)
    );
}

#[test]
fn the_eicar_test_string_is_found_anywhere_in_the_data() {
    let eicar_text = format!(
        "{}{}",
        r"X5O!P%@AP[4\PZX54(P^)7CC)7}$", "EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    );
    assert_eq!(eicar_text.len(), EICAR_LEN);
    assert!(eicar(eicar_text.as_bytes()));
    let buried = format!("header\n{eicar_text}\ntrailer");
    assert!(eicar(buried.as_bytes()));
    assert!(!eicar(b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE"));
    assert!(!eicar(&eicar_text.as_bytes()[..EICAR_LEN - 1]));
}

#[test]
fn vector_store_options_may_name_a_credential_and_never_carry_one() {
    assert_eq!(validate_vector_store_options(&json!(null)), Ok(()));
    assert_eq!(
        validate_vector_store_options(&json!({
            "custom_llm_provider": "openai",
            "vector_store_id": "vs_1",
            "litellm_credential_name": "org-openai",
            "ttl_days": 7
        })),
        Ok(())
    );
    for field in [
        "api_key",
        "api_base",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "aws_sts_endpoint",
        "aws_web_identity_token",
        "aws_region_name",
        "vertex_credentials",
        "ssl_verify",
        "vector_db_config",
    ] {
        let mut section = serde_json::Map::new();
        section.insert("custom_llm_provider".to_owned(), json!("openai"));
        section.insert(field.to_owned(), json!("secret-value-not-to-be-echoed"));
        let error = validate_vector_store_options(&section.into()).unwrap_err();
        assert_eq!(error, UploadError::VectorStoreField(field.to_owned()));
        assert!(!error.to_string().contains("secret-value"));
    }
    assert_eq!(
        validate_vector_store_options(&json!("openai")),
        Err(UploadError::VectorStoreNotAnObject)
    );
}

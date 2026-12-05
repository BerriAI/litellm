//! Conventions of the management API that every resource shares (design §8.11; plan P10 Task 4):
//! the quoted `ETag`, `If-Match` forms, opaque cursors and the page window.

use axum::extract::FromRequestParts;
use http::header::ETAG;
use http::{Request, StatusCode};
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::etag::{etag_value, with_etag};
use litellm_api_http::admin::extract::{IfMatch, Page};
use litellm_api_http::admin::paging::{decode_cursor, encode_cursor, paged};

async fn if_match(header: Option<&str>) -> Result<IfMatch, AdminError> {
    let mut builder = Request::builder().uri("/admin/v1/x");
    if let Some(value) = header {
        builder = builder.header("if-match", value);
    }
    let (mut parts, _) = builder.body(()).unwrap().into_parts();
    IfMatch::from_request_parts(&mut parts, &()).await
}

async fn page(query: &str) -> Result<Page, AdminError> {
    let (mut parts, _) = Request::builder()
        .uri(format!("/admin/v1/x?{query}"))
        .body(())
        .unwrap()
        .into_parts();
    Page::from_request_parts(&mut parts, &()).await
}

#[test]
fn etag_is_the_quoted_version_and_replaces_an_existing_tag() {
    assert_eq!(etag_value(7), "\"7\"");
    let response = with_etag(
        with_etag(axum::response::Response::new(axum::body::Body::empty()), 3),
        4,
    );
    assert_eq!(response.headers().get(ETAG).unwrap(), "\"4\"");
}

#[tokio::test]
async fn if_match_takes_a_quoted_or_bare_version_and_nothing_else() {
    assert_eq!(if_match(Some("\"12\"")).await.unwrap(), IfMatch(Some(12)));
    assert_eq!(if_match(Some("12")).await.unwrap(), IfMatch(Some(12)));
    assert_eq!(if_match(None).await.unwrap(), IfMatch(None));
    for refused in ["W/\"12\"", "*", "latest", "\"-1\"", ""] {
        let error = if_match(Some(refused)).await.unwrap_err();
        assert_eq!(error.status(), StatusCode::BAD_REQUEST, "{refused:?}");
        assert_eq!(error.code(), "invalid_request", "{refused:?}");
    }
}

#[tokio::test]
async fn a_write_without_if_match_is_precondition_required() {
    let error = if_match(None).await.unwrap().require().unwrap_err();
    assert_eq!(error.status(), StatusCode::PRECONDITION_REQUIRED);
    assert_eq!(error.code(), "precondition_required");
}

#[tokio::test]
async fn a_limit_above_the_cap_or_zero_is_refused_never_clamped() {
    assert_eq!(page("limit=200").await.unwrap().limit, 200);
    for above in ["limit=201", "limit=100000"] {
        let error = page(above).await.unwrap_err();
        assert_eq!(error.status(), StatusCode::BAD_REQUEST, "{above}");
        assert_eq!(error.code(), "invalid_request", "{above}");
    }
    assert_eq!(page("").await.unwrap().limit, 50);
    assert_eq!(page("limit=0").await.unwrap_err().code(), "invalid_request");
}

#[test]
fn cursor_is_opaque_and_round_trips() {
    let cursor = encode_cursor(&"alpha team", "01JXYZ");
    assert!(
        cursor
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
        "url-safe, not readable text: {cursor}"
    );
    assert!(!cursor.contains("alpha"));
    let (key, id): (String, String) = decode_cursor(&cursor).unwrap();
    assert_eq!((key.as_str(), id.as_str()), ("alpha team", "01JXYZ"));
}

#[test]
fn malformed_cursors_are_bad_requests() {
    for bad in ["", "not base64 !!", "e30", "WzFd"] {
        let error = decode_cursor::<String>(bad).unwrap_err();
        assert_eq!(error.status(), StatusCode::BAD_REQUEST, "{bad:?}");
    }
}

#[test]
fn the_extra_row_only_says_there_is_a_next_page() {
    let (rows, next) = paged(vec![1, 2, 3], 2, |n| format!("c{n}"));
    assert_eq!((rows, next), (vec![1, 2], Some("c2".to_owned())));
    let (rows, next) = paged(vec![1, 2], 2, |n| format!("c{n}"));
    assert_eq!((rows, next), (vec![1, 2], None));
}

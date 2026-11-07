//! The fake destination (plan D11) and the SigV4 verification it carries: what it records, the
//! answers it can be programmed with and the signatures it can check. It simulates no vendor.

use std::io;
use std::time::Duration;

use http::{HeaderMap, HeaderValue};
use jiff::Timestamp;
use litellm_domain::identity::webhook::signature_header;
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, SignatureRule};
use litellm_test_suite::sigv4::{
    SigV4Credentials, SigV4Error, SignedRequest, authorization, verify,
};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::support::bounded;

fn credentials() -> SigV4Credentials {
    SigV4Credentials {
        access_key: "AKIDEXAMPLE".to_owned(),
        secret_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".to_owned(),
        region: "us-east-1".to_owned(),
        service: "service".to_owned(),
    }
}

fn headers_of(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in pairs {
        headers.append(
            http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    headers
}

fn request<'a>(
    method: &'a str,
    uri: &'a str,
    headers: &'a HeaderMap,
    body: &'a [u8],
) -> SignedRequest<'a> {
    SignedRequest {
        method,
        uri,
        headers,
        body,
    }
}

/// AWS Signature Version 4 test suite, case `get-vanilla` (AWS documentation, "Signature
/// Version 4 test suite"). The signature was recomputed independently with openssl on
/// 2026-11-07 from the documented canonical request, string to sign and signing key chain.
const VANILLA_AUTHORIZATION: &str = "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31";

fn vanilla(authorization: &str) -> HeaderMap {
    headers_of(&[
        ("host", "example.amazonaws.com"),
        ("x-amz-date", "20150830T123600Z"),
        ("authorization", authorization),
    ])
}

#[test]
fn sigv4_accepts_the_published_vanilla_vector() {
    let headers = vanilla(VANILLA_AUTHORIZATION);
    assert_eq!(
        verify(&credentials(), &request("GET", "/", &headers, b"")),
        Ok(())
    );
    let unsigned = headers_of(&[
        ("host", "example.amazonaws.com"),
        ("x-amz-date", "20150830T123600Z"),
    ]);
    assert_eq!(
        authorization(
            &credentials(),
            &request("GET", "/", &unsigned, b""),
            &["host", "x-amz-date"]
        )
        .as_deref(),
        Ok(VANILLA_AUTHORIZATION)
    );
}

#[test]
fn sigv4_refuses_every_way_a_signature_can_be_wrong() {
    let ok = credentials();
    let headers = vanilla(VANILLA_AUTHORIZATION);
    let get = |headers: &HeaderMap, creds: &SigV4Credentials| {
        verify(creds, &request("GET", "/", headers, b""))
    };
    assert_eq!(
        get(
            &headers,
            &SigV4Credentials {
                secret_key: "other".to_owned(),
                ..ok.clone()
            }
        ),
        Err(SigV4Error::SignatureMismatch)
    );
    assert_eq!(
        get(
            &headers,
            &SigV4Credentials {
                access_key: "AKIDOTHER".to_owned(),
                ..ok.clone()
            }
        ),
        Err(SigV4Error::WrongAccessKey)
    );
    assert_eq!(
        get(
            &headers,
            &SigV4Credentials {
                region: "eu-west-1".to_owned(),
                ..ok.clone()
            }
        ),
        Err(SigV4Error::WrongScope)
    );
    assert_eq!(
        get(
            &headers,
            &SigV4Credentials {
                service: "s3".to_owned(),
                ..ok.clone()
            }
        ),
        Err(SigV4Error::WrongScope)
    );
    let flipped = VANILLA_AUTHORIZATION.replace("5fa00fa3", "5fa00fa4");
    assert_eq!(
        get(&vanilla(&flipped), &ok),
        Err(SigV4Error::SignatureMismatch)
    );
    let other_day = headers_of(&[
        ("host", "example.amazonaws.com"),
        ("x-amz-date", "20150831T123600Z"),
        ("authorization", VANILLA_AUTHORIZATION),
    ]);
    assert_eq!(get(&other_day, &ok), Err(SigV4Error::WrongScope));
    let other_host = headers_of(&[
        ("host", "evil.example.com"),
        ("x-amz-date", "20150830T123600Z"),
        ("authorization", VANILLA_AUTHORIZATION),
    ]);
    assert_eq!(get(&other_host, &ok), Err(SigV4Error::SignatureMismatch));
    assert_eq!(
        verify(&ok, &request("POST", "/", &headers, b"")),
        Err(SigV4Error::SignatureMismatch)
    );
    assert_eq!(
        verify(&ok, &request("GET", "/other", &headers, b"")),
        Err(SigV4Error::SignatureMismatch)
    );
    let no_date = headers_of(&[
        ("host", "example.amazonaws.com"),
        ("authorization", VANILLA_AUTHORIZATION),
    ]);
    assert_eq!(get(&no_date, &ok), Err(SigV4Error::MissingDate));
    let bare = headers_of(&[
        ("host", "example.amazonaws.com"),
        ("x-amz-date", "20150830T123600Z"),
    ]);
    assert_eq!(get(&bare, &ok), Err(SigV4Error::MissingAuthorization));
}

#[test]
fn sigv4_refuses_malformed_and_under_signed_headers() {
    let ok = credentials();
    let malformed = [
        "AWS4-HMAC-SHA512 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=00",
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service, SignedHeaders=host;x-amz-date, Signature=00",
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/other, SignedHeaders=host;x-amz-date, Signature=00",
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date",
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=00",
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=zz",
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Extra=1, Signature=00",
        "Bearer token",
    ];
    for value in malformed {
        let headers = vanilla(value);
        assert_eq!(
            verify(&ok, &request("GET", "/", &headers, b"")),
            Err(SigV4Error::Malformed),
            "{value}"
        );
    }
    for signed in ["host", "x-amz-date"] {
        let under = VANILLA_AUTHORIZATION.replace("host;x-amz-date", signed);
        let headers = vanilla(&under);
        assert_eq!(
            verify(&ok, &request("GET", "/", &headers, b"")),
            Err(SigV4Error::MissingSignedHeader(
                if signed == "host" {
                    "x-amz-date"
                } else {
                    "host"
                }
                .to_owned()
            )),
            "{signed}"
        );
    }
    let absent = VANILLA_AUTHORIZATION.replace("host;x-amz-date", "host;x-amz-date;x-extra");
    assert_eq!(
        verify(&ok, &request("GET", "/", &vanilla(&absent), b"")),
        Err(SigV4Error::MissingSignedHeader("x-extra".to_owned()))
    );
}

fn signed_put(body: &[u8], query: &str, declare_hash: bool) -> (HeaderMap, String) {
    let mut pairs = vec![
        ("host", "bucket.example.com"),
        ("x-amz-date", "20260107T101500Z"),
        ("x-custom", "  two   words "),
    ];
    let hash = hex::encode(Sha256::digest(body));
    if declare_hash {
        pairs.push(("x-amz-content-sha256", hash.as_str()));
    }
    let mut headers = headers_of(&pairs);
    let uri = format!("/folder name/key.json?{query}");
    let mut signed = vec!["host", "x-amz-date", "x-custom"];
    if declare_hash {
        signed.push("x-amz-content-sha256");
    }
    signed.sort_unstable();
    let value = authorization(
        &credentials(),
        &request("PUT", &uri, &headers, body),
        &signed,
    )
    .unwrap();
    headers.insert(
        http::header::AUTHORIZATION,
        HeaderValue::from_str(&value).unwrap(),
    );
    (headers, uri)
}

#[test]
fn sigv4_signs_and_verifies_path_query_headers_and_body() {
    let body = b"{\"event\":1}";
    let (headers, uri) = signed_put(body, "b=2&a=1%20x&c", true);
    let ok = credentials();
    assert_eq!(verify(&ok, &request("PUT", &uri, &headers, body)), Ok(()));
    assert_eq!(
        verify(
            &ok,
            &request(
                "PUT",
                "/folder%20name/key.json?c=&a=1%20x&b=2",
                &headers,
                body
            )
        ),
        Ok(()),
        "query order and the encoding of the path are canonical"
    );
    assert_eq!(
        verify(&ok, &request("PUT", &uri, &headers, b"{\"event\":2}")),
        Err(SigV4Error::PayloadHashMismatch)
    );
    assert_eq!(
        verify(
            &ok,
            &request(
                "PUT",
                "/folder name/key.json?b=2&a=1%20x&c&d=1",
                &headers,
                body
            )
        ),
        Err(SigV4Error::SignatureMismatch)
    );
    let mut padded = headers.clone();
    padded.insert("x-custom", HeaderValue::from_static("two words"));
    assert_eq!(
        verify(&ok, &request("PUT", &uri, &padded, body)),
        Ok(()),
        "runs of white space collapse"
    );
    padded.insert("x-custom", HeaderValue::from_static("three words"));
    assert_eq!(
        verify(&ok, &request("PUT", &uri, &padded, body)),
        Err(SigV4Error::SignatureMismatch)
    );
}

#[test]
fn sigv4_without_a_declared_payload_hash_signs_the_body() {
    let body = b"payload";
    let (headers, uri) = signed_put(body, "", false);
    let ok = credentials();
    assert_eq!(verify(&ok, &request("PUT", &uri, &headers, body)), Ok(()));
    assert_eq!(
        verify(&ok, &request("PUT", &uri, &headers, b"payloaX")),
        Err(SigV4Error::SignatureMismatch)
    );
}

fn authority(dest: &FakeDestination) -> String {
    dest.url("").trim_start_matches("http://").to_owned()
}

async fn send(
    dest: &FakeDestination,
    method: &str,
    uri: &str,
    headers: &[(String, String)],
    body: &[u8],
) -> io::Result<(u16, Vec<u8>)> {
    let mut stream = TcpStream::connect(authority(dest)).await?;
    let mut head = format!(
        "{method} {uri} HTTP/1.1\r\nconnection: close\r\ncontent-length: {}\r\n",
        body.len()
    );
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body).await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "no status line"))?;
    let body = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map_or_else(Vec::new, |at| raw[at + 4..].to_vec());
    Ok((status, body))
}

fn host_of(dest: &FakeDestination) -> (String, String) {
    ("host".to_owned(), authority(dest))
}

#[tokio::test]
async fn it_records_method_path_headers_body_and_time_of_any_request() {
    let dest = FakeDestination::start().await.unwrap();
    let before = Timestamp::now();
    let (status, _) = bounded(send(
        &dest,
        "PUT",
        "/bucket/key.json?x=1",
        &[host_of(&dest), ("x-trace".to_owned(), "t1".to_owned())],
        b"hello",
    ))
    .await
    .unwrap();
    assert_eq!(status, 200);
    let received = dest.received();
    assert_eq!(received.len(), 1);
    assert_eq!(received[0].method, http::Method::PUT);
    assert_eq!(received[0].uri, "/bucket/key.json?x=1");
    assert_eq!(received[0].headers.get("x-trace").unwrap(), "t1");
    assert_eq!(received[0].body.as_ref(), b"hello");
    assert_eq!(received[0].status, 200);
    assert!(received[0].at >= before && received[0].at <= Timestamp::now());
}

#[tokio::test]
async fn it_redirects_cuts_the_connection_and_delays_as_programmed() {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Redirect(
        307,
        "https://elsewhere.example.com/x".to_owned(),
    ));
    let (status, _) = bounded(send(&dest, "POST", "/ingest", &[host_of(&dest)], b"[]"))
        .await
        .unwrap();
    assert_eq!(status, 307);

    dest.set(Behavior::Disconnect);
    match bounded(send(&dest, "POST", "/ingest", &[host_of(&dest)], b"[]")).await {
        Err(_) => {}
        Ok((_, body)) => assert!(body.len() < 1024, "the answer must be cut short"),
    }

    dest.set(Behavior::Delay(Duration::from_millis(300)));
    let started = std::time::Instant::now();
    let (status, _) = bounded(send(&dest, "POST", "/ingest", &[host_of(&dest)], b"[]"))
        .await
        .unwrap();
    assert_eq!(status, 200);
    assert!(started.elapsed() >= Duration::from_millis(300));

    dest.set(Behavior::Script(vec![
        Behavior::Status(500),
        Behavior::StatusRetryAfter(429, "7".to_owned()),
        Behavior::Status(413),
        Behavior::Ok,
    ]));
    let mut statuses = Vec::new();
    for _ in 0..5 {
        statuses.push(
            bounded(send(&dest, "POST", "/ingest", &[host_of(&dest)], b"[]"))
                .await
                .unwrap()
                .0,
        );
    }
    assert_eq!(statuses, vec![500, 429, 413, 200, 200]);
    assert_eq!(dest.received().len(), 8);
}

#[tokio::test]
async fn a_rejected_event_is_named_by_its_index_and_a_batch_without_one_is_not() {
    let dest = FakeDestination::start().await.unwrap();
    let body = br#"[{"event_id":"a"},{"event_id":"b"},{"event_id":"c"}]"#;
    dest.set(Behavior::RejectEvent("b".to_owned()));
    let (status, answer) = bounded(send(&dest, "POST", "/ingest", &[host_of(&dest)], body))
        .await
        .unwrap();
    assert_eq!(
        (status, String::from_utf8_lossy(&answer).into_owned()),
        (400, "{\"index\":1}".to_owned())
    );
    dest.set(Behavior::RejectBatchHolding {
        ids: vec!["c".to_owned()],
        delay: Duration::ZERO,
    });
    let (status, answer) = bounded(send(&dest, "POST", "/ingest", &[host_of(&dest)], body))
        .await
        .unwrap();
    assert_eq!((status, answer.is_empty()), (400, true));
}

fn hmac_headers(
    dest: &FakeDestination,
    secrets: &[&str],
    at: i64,
    body: &[u8],
) -> Vec<(String, String)> {
    let mut headers = vec![host_of(dest)];
    for secret in secrets {
        headers.push((
            "x-litellm-signature".to_owned(),
            signature_header(secret.as_bytes(), at, body).unwrap(),
        ));
    }
    headers
}

#[tokio::test]
async fn the_hmac_rule_needs_a_fresh_valid_signature_per_live_secret() {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::RequireSignature(SignatureRule::Hmac {
        secrets: vec!["current".to_owned(), "next".to_owned()],
        tolerance_s: 300,
    }));
    let body = br#"[{"event_id":"a"}]"#;
    let now = Timestamp::now().as_second();
    let cases = [
        (hmac_headers(&dest, &["current", "next"], now, body), 200),
        (hmac_headers(&dest, &["next", "current"], now, body), 200),
        (hmac_headers(&dest, &["current"], now, body), 403),
        (hmac_headers(&dest, &["current", "wrong"], now, body), 403),
        (
            hmac_headers(&dest, &["current", "next"], now - 3600, body),
            403,
        ),
        (vec![host_of(&dest)], 403),
    ];
    for (headers, expected) in cases {
        let (status, _) = bounded(send(&dest, "POST", "/ingest", &headers, body))
            .await
            .unwrap();
        assert_eq!(status, expected, "{headers:?}");
    }
    let received = dest.received();
    assert!(received[0].hmac_valid("current", 300) && received[0].hmac_valid("next", 300));
    assert!(received[2].hmac_valid("current", 300) && !received[2].hmac_valid("next", 300));
    assert!(!received[4].hmac_valid("current", 300));
    assert!(
        received[4].hmac_valid("current", 7200),
        "the tolerance is the caller's"
    );
}

#[tokio::test]
async fn the_sigv4_rule_checks_the_signature_of_what_arrived() {
    let dest = FakeDestination::start().await.unwrap();
    let ok = credentials();
    dest.set(Behavior::RequireSignature(SignatureRule::SigV4(ok.clone())));
    let body = b"{\"event\":1}";
    let host = authority(&dest);
    let hash = hex::encode(Sha256::digest(body));
    let mut signing = headers_of(&[
        ("host", &host),
        ("x-amz-date", "20260107T101500Z"),
        ("x-amz-content-sha256", &hash),
    ]);
    let value = authorization(
        &ok,
        &request("PUT", "/bucket/key.json", &signing, body),
        &["host", "x-amz-content-sha256", "x-amz-date"],
    )
    .unwrap();
    signing.insert(
        http::header::AUTHORIZATION,
        HeaderValue::from_str(&value).unwrap(),
    );
    let wire: Vec<(String, String)> = signing
        .iter()
        .map(|(name, value)| (name.as_str().to_owned(), value.to_str().unwrap().to_owned()))
        .collect();
    let (status, _) = bounded(send(&dest, "PUT", "/bucket/key.json", &wire, body))
        .await
        .unwrap();
    assert_eq!(status, 200);
    let (status, answer) = bounded(send(&dest, "PUT", "/bucket/other.json", &wire, body))
        .await
        .unwrap();
    assert_eq!(status, 403);
    assert!(String::from_utf8_lossy(&answer).contains("SignatureDoesNotMatch"));
    let received = dest.received();
    assert_eq!(received[0].sigv4(&ok), Ok(()));
    assert_eq!(received[1].sigv4(&ok), Err(SigV4Error::SignatureMismatch));
}

//! The multipart upload parser (plan P4 Task 13; design §8.18.2). Every case feeds the real parser
//! a body built here and reads what comes out; the bounds are asserted on the bytes the parser
//! pulled from the source, not on what a client declared.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use futures_util::{StreamExt, stream};
use http::{HeaderMap, HeaderValue, header};
use litellm_infra_http::multipart::MultipartUploadParser;
use litellm_ports::upload::{
    BodyError, BodyStream, CHUNK_BYTES, FilePart, TEXT_FIELDS_BYTES, UploadError, UploadLimits,
    UploadParser, UploadSource,
};

const BOUNDARY: &str = "X-TEST-BOUNDARY";
const MIB: u64 = 1024 * 1024;

enum Part<'a> {
    Text(&'a str, &'a str),
    File {
        name: &'a str,
        filename: &'a str,
        content_type: &'a str,
        body: &'a [u8],
    },
}

fn file<'a>(body: &'a [u8]) -> Part<'a> {
    Part::File {
        name: "file",
        filename: "data.txt",
        content_type: "text/plain",
        body,
    }
}

fn encode(parts: &[Part<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    for part in parts {
        out.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        match part {
            Part::Text(name, value) => {
                out.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                );
                out.extend_from_slice(value.as_bytes());
            }
            Part::File {
                name,
                filename,
                content_type,
                body,
            } => {
                out.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
                    )
                    .as_bytes(),
                );
                out.extend_from_slice(body);
            }
        }
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    out
}

fn headers(length: Option<usize>) -> HeaderMap {
    let mut map = HeaderMap::new();
    map.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_str(&format!("multipart/form-data; boundary={BOUNDARY}")).unwrap(),
    );
    if let Some(length) = length {
        map.insert(header::CONTENT_LENGTH, HeaderValue::from(length));
    }
    map
}

fn limits() -> UploadLimits {
    UploadLimits {
        max_body_bytes: 8 * MIB,
        max_file_bytes: 4 * MIB,
        max_text_bytes: TEXT_FIELDS_BYTES,
        max_parts: 8,
        max_files: 1,
        idle_timeout: Duration::from_secs(5),
        total_timeout: Duration::from_secs(30),
        text_fields: &["purpose", "target_model_names"],
        file_fields: &["file"],
    }
}

fn chunks(data: Vec<u8>, size: usize) -> BodyStream {
    let pieces: Vec<Result<Bytes, BodyError>> = data
        .chunks(size)
        .map(|piece| Ok(Bytes::copy_from_slice(piece)))
        .collect();
    stream::iter(pieces).boxed()
}

async fn open(
    body: BodyStream,
    declared: Option<usize>,
    limits: UploadLimits,
) -> Result<Box<dyn UploadSource>, UploadError> {
    MultipartUploadParser
        .parse(&headers(declared), body, limits)
        .await
}

async fn drain(mut part: FilePart) -> Result<Vec<u8>, UploadError> {
    let mut all = Vec::new();
    while let Some(chunk) = part.body.next().await {
        let chunk = chunk?;
        assert!(
            chunk.len() <= CHUNK_BYTES,
            "a chunk of {} bytes",
            chunk.len()
        );
        all.extend_from_slice(&chunk);
    }
    Ok(all)
}

/// Reads the text fields and the first file part to its end.
async fn upload(
    source: &mut dyn UploadSource,
) -> Result<(Vec<(String, String)>, Option<Vec<u8>>), UploadError> {
    let fields = source.next_text_fields(TEXT_FIELDS_BYTES).await?;
    let pairs = fields
        .0
        .into_iter()
        .map(|field| (field.name, field.value))
        .collect();
    match source.next_file_part().await? {
        Some(part) => Ok((pairs, Some(drain(part).await?))),
        None => Ok((pairs, None)),
    }
}

/// A source that never ends and counts what is pulled from it.
fn endless(chunk: usize, pulled: Arc<AtomicU64>, dropped: Arc<AtomicBool>) -> BodyStream {
    struct Flag(Arc<AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let opening = format!(
        "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nassistants\r\n--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\nContent-Type: text/plain\r\n\r\n"
    );
    let body = Bytes::from(vec![b'a'; chunk]);
    stream::unfold(
        (Some(Bytes::from(opening)), pulled, Flag(dropped)),
        move |(first, pulled, flag)| {
            let body = body.clone();
            async move {
                let next = first.unwrap_or(body);
                pulled.fetch_add(u64::try_from(next.len()).unwrap(), Ordering::SeqCst);
                Some((Ok(next), (None, pulled, flag)))
            }
        },
    )
    .boxed()
}

#[tokio::test]
async fn text_fields_over_64_kib_are_rejected() {
    let big = "x".repeat(TEXT_FIELDS_BYTES + 1);
    let body = encode(&[Part::Text("purpose", &big), file(b"hello")]);
    let mut source = open(chunks(body, 8192), None, limits()).await.unwrap();
    let error = source
        .next_text_fields(TEXT_FIELDS_BYTES)
        .await
        .unwrap_err();
    assert_eq!(
        error,
        UploadError::TextTooLarge {
            limit_bytes: TEXT_FIELDS_BYTES
        }
    );
}

#[tokio::test]
async fn text_fields_and_file_arrive_in_order() {
    let body = encode(&[
        Part::Text("purpose", "assistants"),
        Part::Text("target_model_names", "a,b"),
        file(b"hello world"),
    ]);
    let mut source = open(chunks(body, 7), None, limits()).await.unwrap();
    let (fields, content) = upload(&mut *source).await.unwrap();
    assert_eq!(
        fields,
        vec![
            ("purpose".to_owned(), "assistants".to_owned()),
            ("target_model_names".to_owned(), "a,b".to_owned())
        ]
    );
    assert_eq!(content.unwrap(), b"hello world");
    assert!(source.next_file_part().await.unwrap().is_none());
}

#[tokio::test]
async fn file_part_is_forwarded_through_bounded_channel_without_disk() {
    let marker = format!("lgw-upload-marker-{}", ulid::Ulid::new());
    let content: Vec<u8> = (0..3 * MIB).map(|i| (i % 251) as u8).collect();
    let body = encode(&[
        Part::Text("purpose", "assistants"),
        Part::File {
            name: "file",
            filename: &format!("{marker}.bin"),
            content_type: "application/octet-stream",
            body: &content,
        },
    ]);
    let mut source = open(chunks(body, 100_000), None, limits()).await.unwrap();
    let (_, read) = upload(&mut *source).await.unwrap();
    assert_eq!(read.unwrap(), content);
    let leftovers: Vec<String> = std::fs::read_dir(std::env::temp_dir())
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains(&marker))
        .collect();
    assert!(leftovers.is_empty(), "the parser wrote {leftovers:?}");
}

#[tokio::test]
async fn parser_reads_no_further_than_the_channel_holds_while_the_consumer_waits() {
    let pulled = Arc::new(AtomicU64::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mut big = limits();
    big.max_file_bytes = 1024 * MIB;
    big.max_body_bytes = 1024 * MIB;
    let mut source = open(endless(64 * 1024, Arc::clone(&pulled), dropped), None, big)
        .await
        .unwrap();
    source.next_text_fields(TEXT_FIELDS_BYTES).await.unwrap();
    let part = source.next_file_part().await.unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let held = pulled.load(Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        held,
        pulled.load(Ordering::SeqCst),
        "the parser kept reading with nobody consuming"
    );
    let channel = 8 * CHUNK_BYTES as u64;
    assert!(
        held <= channel,
        "the parser pulled {held} bytes ahead of a consumer that read none"
    );
    drop(part);
}

#[tokio::test]
async fn file_over_limit_ends_the_read_at_the_first_byte_over() {
    let pulled = Arc::new(AtomicU64::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mut small = limits();
    small.max_file_bytes = MIB;
    let mut source = open(
        endless(64 * 1024, Arc::clone(&pulled), Arc::clone(&dropped)),
        None,
        small,
    )
    .await
    .unwrap();
    source.next_text_fields(TEXT_FIELDS_BYTES).await.unwrap();
    let part = source.next_file_part().await.unwrap().unwrap();
    let error = drain(part).await.unwrap_err();
    assert_eq!(error, UploadError::TooLarge { limit_bytes: MIB });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let read = pulled.load(Ordering::SeqCst);
    assert!(
        read <= MIB + 2 * 64 * 1024 + 4096,
        "{read} bytes were pulled for a limit of {MIB}"
    );
    assert!(
        dropped.load(Ordering::SeqCst),
        "the source was not dropped after the limit"
    );
}

#[tokio::test]
async fn body_over_the_total_limit_ends_the_read_whatever_the_parts_say() {
    let pulled = Arc::new(AtomicU64::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mut small = limits();
    small.max_file_bytes = 1024 * MIB;
    small.max_body_bytes = 2 * MIB;
    let mut source = open(
        endless(64 * 1024, Arc::clone(&pulled), dropped),
        None,
        small,
    )
    .await
    .unwrap();
    source.next_text_fields(TEXT_FIELDS_BYTES).await.unwrap();
    let part = source.next_file_part().await.unwrap().unwrap();
    let error = drain(part).await.unwrap_err();
    assert_eq!(
        error,
        UploadError::TooLarge {
            limit_bytes: 2 * MIB
        }
    );
    assert!(pulled.load(Ordering::SeqCst) <= 2 * MIB + 64 * 1024);
}

#[tokio::test]
async fn declared_length_over_the_limit_is_refused_before_a_byte_is_read() {
    let pulled = Arc::new(AtomicU64::new(0));
    let source = endless(1024, Arc::clone(&pulled), Arc::new(AtomicBool::new(false)));
    let error = open(source, Some(9 * 1024 * 1024), limits())
        .await
        .err()
        .unwrap();
    assert_eq!(
        error,
        UploadError::TooLarge {
            limit_bytes: 8 * MIB
        }
    );
    assert_eq!(pulled.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_declared_length_that_is_too_small_does_not_raise_the_limit() {
    let pulled = Arc::new(AtomicU64::new(0));
    let mut small = limits();
    small.max_file_bytes = MIB;
    let mut source = open(
        endless(
            64 * 1024,
            Arc::clone(&pulled),
            Arc::new(AtomicBool::new(false)),
        ),
        Some(100),
        small,
    )
    .await
    .unwrap();
    source.next_text_fields(TEXT_FIELDS_BYTES).await.unwrap();
    let part = source.next_file_part().await.unwrap().unwrap();
    assert_eq!(
        drain(part).await.unwrap_err(),
        UploadError::TooLarge { limit_bytes: MIB }
    );
}

fn dripping(data: Vec<u8>, pause: Duration) -> BodyStream {
    stream::unfold(data.into_iter(), move |mut bytes| async move {
        tokio::time::sleep(pause).await;
        let next = bytes.next()?;
        Some((Ok(Bytes::copy_from_slice(&[next])), bytes))
    })
    .boxed()
}

#[tokio::test]
async fn multipart_total_read_timeout_returns_408() {
    let body = encode(&[Part::Text("purpose", "assistants"), file(&[b'a'; 4000])]);
    let mut timed = limits();
    timed.idle_timeout = Duration::from_secs(5);
    timed.total_timeout = Duration::from_millis(400);
    let mut source = open(dripping(body, Duration::from_millis(5)), None, timed)
        .await
        .unwrap();
    let error = upload(&mut *source).await.unwrap_err();
    assert_eq!(error, UploadError::Timeout);
}

#[tokio::test]
async fn a_silent_body_ends_at_the_idle_timeout() {
    let body = encode(&[Part::Text("purpose", "assistants"), file(&[b'a'; 4000])]);
    let half = body.len() / 2;
    let head: Vec<Result<Bytes, BodyError>> = vec![Ok(Bytes::copy_from_slice(&body[..half]))];
    let silent = stream::iter(head)
        .chain(stream::pending::<Result<Bytes, BodyError>>())
        .boxed();
    let mut timed = limits();
    timed.idle_timeout = Duration::from_millis(300);
    let mut source = open(silent, None, timed).await.unwrap();
    let error = upload(&mut *source).await.unwrap_err();
    assert_eq!(error, UploadError::Timeout);
}

#[tokio::test]
async fn part_names_are_allow_listed() {
    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "unknown text part",
            encode(&[Part::Text("admin", "yes"), file(b"x")]),
        ),
        (
            "unknown file part",
            encode(&[Part::File {
                name: "attachment",
                filename: "a.txt",
                content_type: "text/plain",
                body: b"x",
            }]),
        ),
        (
            "text sent under a file name",
            encode(&[Part::File {
                name: "purpose",
                filename: "a.txt",
                content_type: "text/plain",
                body: b"x",
            }]),
        ),
        (
            "file sent under a text name",
            encode(&[Part::Text("file", "x")]),
        ),
    ];
    for (name, body) in cases {
        let mut source = open(chunks(body, 64), None, limits()).await.unwrap();
        assert_eq!(
            upload(&mut *source).await.unwrap_err(),
            UploadError::PartNotAllowed,
            "{name}"
        );
    }
}

#[tokio::test]
async fn text_after_the_file_is_out_of_order() {
    let body = encode(&[file(b"abc"), Part::Text("purpose", "assistants")]);
    let mut source = open(chunks(body, 64), None, limits()).await.unwrap();
    let fields = source.next_text_fields(TEXT_FIELDS_BYTES).await.unwrap();
    assert!(fields.0.is_empty());
    let part = source.next_file_part().await.unwrap().unwrap();
    assert_eq!(drain(part).await.unwrap(), b"abc");
    assert_eq!(
        source.next_file_part().await.unwrap_err(),
        UploadError::OutOfOrder
    );
}

#[tokio::test]
async fn files_and_parts_are_counted() {
    let two_files = encode(&[file(b"a"), file(b"b")]);
    let mut source = open(chunks(two_files, 64), None, limits()).await.unwrap();
    source.next_text_fields(TEXT_FIELDS_BYTES).await.unwrap();
    let first = source.next_file_part().await.unwrap().unwrap();
    drain(first).await.unwrap();
    assert_eq!(
        source.next_file_part().await.unwrap_err(),
        UploadError::TooManyFiles { limit: 1 }
    );

    let many: Vec<Part<'_>> = (0..9).map(|_| Part::Text("purpose", "x")).collect();
    let mut source = open(chunks(encode(&many), 64), None, limits())
        .await
        .unwrap();
    assert_eq!(
        source
            .next_text_fields(TEXT_FIELDS_BYTES)
            .await
            .unwrap_err(),
        UploadError::TooManyParts { limit: 8 }
    );
}

#[tokio::test]
async fn a_part_header_that_never_ends_is_refused_without_buffering_the_body() {
    let pulled = Arc::new(AtomicU64::new(0));
    let counted = Arc::clone(&pulled);
    let flood: BodyStream = stream::unfold(0_u32, move |step| {
        let counted = Arc::clone(&counted);
        async move {
            let chunk = if step == 0 {
                Bytes::from(format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\nX-Pad: ").into_bytes())
            } else {
                Bytes::from(vec![b'x'; 8192])
            };
            counted.fetch_add(u64::try_from(chunk.len()).unwrap(), Ordering::SeqCst);
            Some((Ok(chunk), step + 1))
        }
    })
    .boxed();
    let mut source = open(flood, None, limits()).await.unwrap();
    let error = source
        .next_text_fields(TEXT_FIELDS_BYTES)
        .await
        .unwrap_err();
    assert_eq!(error, UploadError::Malformed);
    assert!(
        pulled.load(Ordering::SeqCst) <= 64 * 1024,
        "{} bytes pulled for one header",
        pulled.load(Ordering::SeqCst)
    );
}

#[tokio::test]
async fn a_body_that_is_not_multipart_is_malformed() {
    let mut plain = HeaderMap::new();
    plain.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let error = MultipartUploadParser
        .parse(&plain, chunks(b"{}".to_vec(), 2), limits())
        .await
        .err()
        .unwrap();
    assert_eq!(error, UploadError::Malformed);

    let mut missing = HeaderMap::new();
    missing.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("multipart/form-data"),
    );
    let error = MultipartUploadParser
        .parse(&missing, chunks(b"x".to_vec(), 1), limits())
        .await
        .err()
        .unwrap();
    assert_eq!(error, UploadError::Malformed);

    let mut doubled = headers(Some(10));
    doubled.append(header::CONTENT_LENGTH, HeaderValue::from(11));
    let error = MultipartUploadParser
        .parse(&doubled, chunks(b"x".to_vec(), 1), limits())
        .await
        .err()
        .unwrap();
    assert_eq!(error, UploadError::Malformed);
}

#[tokio::test]
async fn a_truncated_body_never_completes_a_file() {
    let body = encode(&[Part::Text("purpose", "assistants"), file(&[b'a'; 5000])]);
    let cut = body[..body.len() - 400].to_vec();
    let mut source = open(chunks(cut, 512), None, limits()).await.unwrap();
    assert!(upload(&mut *source).await.is_err());
}

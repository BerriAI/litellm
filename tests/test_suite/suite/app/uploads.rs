//! What every entry that accepts file bytes shares (plan P4 Task 13; design §8.18.2): the body
//! limit table, file name and type validation, and the tee. The parser under the limits is the
//! real `multer` one.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::{StreamExt, stream};
use http::{HeaderMap, HeaderValue, header};
use litellm_app::error::AppError;
use litellm_app::uploads::{
    BodyError, BodyLimits, BodyStream, CapError, Fanout, FanoutEnd, FanoutSpec, FileCheck,
    LimitChangeError, Tap, UploadRoute, cap_stream,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{DeploymentId, UserId};
use litellm_infra_http::multipart::MultipartUploadParser;
use litellm_ports::upload::{FileBody, TEXT_FIELDS_BYTES, UploadError, UploadParser};
use ulid::Ulid;

use crate::support::bounded;

const MIB: u64 = 1024 * 1024;
const BOUNDARY: &str = "X-LIMIT-BOUNDARY";

fn check(name: &str, content_type: &str) -> Result<FileCheck, UploadError> {
    FileCheck::of(UploadRoute::FilesCreate, Some(name), Some(content_type))
}

#[test]
fn dangerous_filename_and_forbidden_extension_are_415() {
    let rejected = [
        ("no extension", "report"),
        ("hidden file", ".htaccess"),
        ("executable", "run.exe"),
        ("script", "install.sh"),
        ("shared library", "libx.so"),
        ("double extension", "report.exe.txt"),
        ("double extension dll", "a.dll.pdf"),
        ("trailing dot", "report.txt."),
        ("trailing space", "report.txt "),
        ("leading space", " report.txt"),
        ("dot dot", "a..txt"),
        ("windows device", "CON.txt"),
        ("windows device lower", "nul.txt"),
        ("windows device com", "com1.txt"),
        ("php script", "page.php"),
        ("empty", ""),
        ("only an extension", ".txt"),
        ("unknown extension", "archive.zip"),
        ("macro document", "sheet.xlsm"),
    ];
    for (name, file) in rejected {
        assert_eq!(
            check(file, "application/octet-stream").unwrap_err(),
            UploadError::UnsupportedMedia,
            "{name}: {file:?}"
        );
    }
    assert_eq!(
        FileCheck::of(UploadRoute::FilesCreate, None, Some("text/plain")).unwrap_err(),
        UploadError::UnsupportedMedia
    );
}

#[test]
fn filenames_never_become_paths() {
    let long = format!("{}.txt", "a".repeat(300));
    let attacks = [
        ("parent", "../etc/passwd.txt"),
        ("parent windows", "..\\windows\\system32\\a.txt"),
        ("absolute", "/etc/passwd.txt"),
        ("absolute windows", "C:\\boot.txt"),
        ("nested", "a/b.txt"),
        ("nul byte", "a\0b.txt"),
        ("nul before extension", "a.txt\0.png"),
        ("newline", "a\nb.txt"),
        ("carriage return", "a\rb.txt"),
        ("tab", "a\tb.txt"),
        ("escape", "a\u{1b}[0m.txt"),
        ("too long", long.as_str()),
        ("fullwidth solidus", "..\u{ff0f}a.txt"),
        ("fullwidth full stop", "\u{ff0e}\u{ff0e}\u{ff0f}a.txt"),
        ("one dot leader", "\u{2024}\u{2024}/a.txt"),
        ("division slash", "a\u{2215}b.txt"),
        ("fraction slash", "a\u{2044}b.txt"),
        ("right to left override", "a\u{202e}txt.exe"),
        ("zero width joiner", "a\u{200d}.txt"),
        ("percent encoded", "%2e%2e%2fa.txt"),
        ("semicolon", "a;b.txt"),
        ("quote", "a\"b.txt"),
        ("backslash only", "\\.txt"),
        ("colon stream", "a.txt:evil"),
    ];
    for (name, file) in attacks {
        assert_eq!(
            check(file, "text/plain").unwrap_err(),
            UploadError::UnsupportedMedia,
            "{name}: {file:?}"
        );
    }
    let accepted = [
        "report.txt",
        "年度 报告 (final).md",
        "résumé.pdf",
        "re\u{301}sume\u{301}.pdf",
        "data-2026_01.v2.csv",
        "notes[1],2+3.txt",
    ];
    for file in accepted {
        let verdict = check(file, "application/octet-stream").unwrap();
        assert_eq!(verdict.filename.as_str(), file);
        assert!(
            !verdict.filename.as_str().contains(['/', '\\', '\0']),
            "{file:?}"
        );
    }
}

#[test]
fn declared_type_must_agree_with_the_extension() {
    assert!(check("a.png", "image/png").is_ok());
    assert!(check("a.png", "IMAGE/PNG; charset=binary").is_ok());
    assert!(check("a.png", "application/octet-stream").is_ok());
    assert_eq!(
        check("a.png", "image/jpeg").unwrap_err(),
        UploadError::UnsupportedMedia
    );
    assert_eq!(
        check("a.png", "text/html").unwrap_err(),
        UploadError::UnsupportedMedia
    );
    assert_eq!(
        check("a.txt", "application/x-msdownload").unwrap_err(),
        UploadError::UnsupportedMedia
    );
    for malformed in [
        "",
        "image",
        "image/png/extra",
        "image/p ng",
        "image/png\r\nX: y",
    ] {
        assert_eq!(
            check("a.png", malformed).unwrap_err(),
            UploadError::UnsupportedMedia,
            "{malformed:?}"
        );
    }
    let missing = FileCheck::of(UploadRoute::FilesCreate, Some("a.txt"), None).unwrap();
    assert_eq!(missing.content_type, "text/plain");
}

#[test]
fn first_bytes_must_match_the_extension() {
    let png = b"\x89PNG\r\n\x1a\n....".as_slice();
    let cases: [(&str, &[u8], bool); 14] = [
        ("a.png", png, true),
        ("a.png", b"<html><script>alert(1)</script>", false),
        ("a.png", b"MZ\x90\x00", false),
        ("a.pdf", b"%PDF-1.7\n", true),
        ("a.pdf", b"#!/bin/sh\n", false),
        ("a.txt", "plain text é".as_bytes(), true),
        ("a.txt", b"binary\0inside", false),
        ("a.txt", b"\x7fELF\x02\x01\x01\x00\x00\x00", false),
        ("a.jsonl", b"{\"a\":1}\n", true),
        ("a.wav", b"RIFF\x24\x00\x00\x00WAVEfmt ", true),
        ("a.wav", b"RIFF\x24\x00\x00\x00AVI LIST", false),
        ("a.mp4", b"\x00\x00\x00\x18ftypmp42", true),
        ("a.mp3", b"ID3\x03\x00", true),
        ("a.docx", b"PK\x03\x04", true),
    ];
    for (file, head, ok) in cases {
        let verdict = FileCheck::of(UploadRoute::FilesCreate, Some(file), None).unwrap();
        assert_eq!(verdict.sniff(head).is_ok(), ok, "{file}: {head:?}");
    }
    let truncated = FileCheck::of(UploadRoute::FilesCreate, Some("a.txt"), None).unwrap();
    assert!(
        truncated.sniff(&"é".as_bytes()[..1]).is_ok(),
        "a window that ends inside a character is not a bad file"
    );
}

#[test]
fn every_route_accepts_only_its_own_kinds_of_file() {
    let table: [(UploadRoute, &str, bool); 20] = [
        (UploadRoute::AudioTranscription, "a.mp3", true),
        (UploadRoute::AudioTranscription, "a.png", false),
        (UploadRoute::AudioTranscription, "a.pdf", false),
        (UploadRoute::AudioTranslation, "a.wav", true),
        (UploadRoute::AudioTranslation, "a.txt", false),
        (UploadRoute::ImageEdit, "a.png", true),
        (UploadRoute::ImageEdit, "a.mp3", false),
        (UploadRoute::ImageVariation, "a.webp", true),
        (UploadRoute::ImageVariation, "a.pdf", false),
        (UploadRoute::Ocr, "a.pdf", true),
        (UploadRoute::Ocr, "a.mp4", false),
        (UploadRoute::RagIngest, "a.docx", true),
        (UploadRoute::RagIngest, "a.wav", false),
        (UploadRoute::Videos, "a.mp4", true),
        (UploadRoute::Videos, "a.pdf", false),
        (UploadRoute::ContainerFiles, "a.csv", true),
        (UploadRoute::ContainerFiles, "a.png", false),
        (UploadRoute::VectorStoreFiles, "a.md", true),
        (UploadRoute::VectorStoreFiles, "a.mp3", false),
        (UploadRoute::FilesBatch, "a.jsonl", true),
    ];
    for (route, file, ok) in table {
        assert_eq!(
            FileCheck::of(route, Some(file), None).is_ok(),
            ok,
            "{route:?} {file}"
        );
    }
    for route in UploadRoute::ALL {
        let verdict = FileCheck::of(route, Some("a.exe"), None);
        assert!(verdict.is_err(), "{route:?} must not accept an executable");
    }
}

#[test]
fn the_default_limit_table_is_the_design_table() {
    let limits = BodyLimits::default();
    let one = |route| limits.resolve(route, None);
    assert_eq!(limits.json_bytes, 32 * MIB);
    assert_eq!(limits.ws_frame_bytes, 15 * MIB);
    assert_eq!(one(UploadRoute::FilesCreate).file_bytes, 512 * MIB);
    assert_eq!(one(UploadRoute::FilesBatch).file_bytes, 200 * MIB);
    assert_eq!(one(UploadRoute::FilesBatch).max_lines, Some(50_000));
    assert_eq!(one(UploadRoute::AudioTranscription).file_bytes, 25 * MIB);
    assert_eq!(one(UploadRoute::AudioTranslation).file_bytes, 25 * MIB);
    assert_eq!(one(UploadRoute::ImageEdit).file_bytes, 50 * MIB);
    assert_eq!(one(UploadRoute::ImageEdit).total_file_bytes, 100 * MIB);
    assert_eq!(one(UploadRoute::ImageVariation).total_file_bytes, 100 * MIB);
    assert_eq!(one(UploadRoute::Ocr).file_bytes, 50 * MIB);
    assert_eq!(one(UploadRoute::RagIngest).file_bytes, 512 * MIB);
    assert_eq!(one(UploadRoute::Videos).file_bytes, 100 * MIB);
    assert_eq!(one(UploadRoute::ContainerFiles).file_bytes, 512 * MIB);
    assert_eq!(one(UploadRoute::VectorStoreFiles).file_bytes, 512 * MIB);
    assert_eq!(one(UploadRoute::Passthrough).file_bytes, 32 * MIB);
}

fn admin() -> Subject {
    Subject {
        caller: Caller::Session {
            user: UserId::new(Ulid::new()),
        },
        grants: vec![RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Platform,
        }],
    }
}

fn member() -> Subject {
    Subject {
        caller: Caller::Session {
            user: UserId::new(Ulid::new()),
        },
        grants: vec![RoleGrant {
            role: Role::TeamAdmin,
            scope: RoleScope::Team(litellm_domain::ids::TeamId::new(Ulid::new())),
        }],
    }
}

#[test]
fn team_can_lower_limit_but_not_raise() {
    let limits = BodyLimits::default();
    for route in UploadRoute::ALL {
        let base = limits.resolve(route, None);
        let lowered = limits.resolve(route, Some(MIB));
        assert_eq!(lowered.file_bytes, MIB, "{route:?}");
        assert!(
            lowered.total_file_bytes <= base.total_file_bytes,
            "{route:?}"
        );
        let raised = limits.resolve(route, Some(base.file_bytes + 1));
        assert_eq!(
            raised, base,
            "a team cap above the route limit changes nothing: {route:?}"
        );
        let ratio = base.total_file_bytes / base.file_bytes;
        assert_eq!(lowered.total_file_bytes, MIB * ratio, "{route:?}");
    }
    let parser = limits.upload_limits(UploadRoute::FilesCreate, Some(MIB));
    assert_eq!(parser.max_file_bytes, MIB);
    assert!(parser.max_body_bytes < 2 * MIB);
}

#[test]
fn a_route_limit_is_raised_only_by_a_platform_administrator() {
    for route in UploadRoute::ALL {
        let mut limits = BodyLimits::default();
        let default = limits.resolve(route, None).file_bytes;
        assert_eq!(
            limits.set_route(&member(), route, default + 1),
            Err(LimitChangeError::NeedsPlatformAdmin),
            "{route:?}"
        );
        assert_eq!(limits.resolve(route, None).file_bytes, default);
        limits.set_route(&member(), route, default - 1).unwrap();
        assert_eq!(limits.resolve(route, None).file_bytes, default - 1);
        limits.set_route(&admin(), route, default + 1).unwrap();
        assert_eq!(limits.resolve(route, None).file_bytes, default + 1);
        assert_eq!(
            limits.set_route(&admin(), route, 0),
            Err(LimitChangeError::Zero)
        );
    }
}

fn headers() -> HeaderMap {
    let mut map = HeaderMap::new();
    map.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_str(&format!("multipart/form-data; boundary={BOUNDARY}")).unwrap(),
    );
    map
}

struct Generator {
    heads: std::collections::VecDeque<Bytes>,
    each: u64,
    left: u64,
    in_file: bool,
    closed: bool,
}

/// A multipart body of `files` files of `each` bytes under the file part names of `route`,
/// produced as it is read from one shared chunk, so no case holds the bytes it sends.
fn generated(route: UploadRoute, files: usize, each: u64) -> (BodyStream, Arc<AtomicU64>) {
    let (_, file_names) = route.part_names();
    let pulled = Arc::new(AtomicU64::new(0));
    let chunk = Bytes::from(vec![b'a'; MIB as usize]);
    let heads = (0..files)
        .map(|n| {
            let name = file_names[n % file_names.len()];
            Bytes::from(format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"a.txt\"\r\nContent-Type: text/plain\r\n\r\n"
            ))
        })
        .collect();
    let state = Generator {
        heads,
        each,
        left: 0,
        in_file: false,
        closed: false,
    };
    let counted = Arc::clone(&pulled);
    let body = stream::unfold(state, move |mut g| {
        let chunk = chunk.clone();
        let counted = Arc::clone(&counted);
        async move {
            let next = if !g.in_file {
                if let Some(head) = g.heads.pop_front() {
                    g.in_file = true;
                    g.left = g.each;
                    head
                } else if !g.closed {
                    g.closed = true;
                    Bytes::from(format!("--{BOUNDARY}--\r\n"))
                } else {
                    return None;
                }
            } else if g.left == 0 {
                g.in_file = false;
                Bytes::from_static(b"\r\n")
            } else {
                let take = g.left.min(chunk.len() as u64);
                g.left -= take;
                chunk.slice(..usize::try_from(take).unwrap())
            };
            counted.fetch_add(next.len() as u64, Ordering::SeqCst);
            Some((Ok::<Bytes, BodyError>(next), g))
        }
    });
    (body.boxed(), pulled)
}

async fn read_first_file(
    route: UploadRoute,
    body: BodyStream,
    team_cap: Option<u64>,
) -> Result<u64, UploadError> {
    let limits = BodyLimits::default().upload_limits(route, team_cap);
    let mut source = MultipartUploadParser
        .parse(&headers(), body, limits)
        .await?;
    source.next_text_fields(TEXT_FIELDS_BYTES).await?;
    let mut total = 0_u64;
    while let Some(mut part) = source.next_file_part().await? {
        while let Some(chunk) = part.body.next().await {
            total += chunk?.len() as u64;
        }
    }
    Ok(total)
}

#[tokio::test]
async fn body_limit_table_413_per_route() {
    bounded(async {
        let table = BodyLimits::default();
        for route in UploadRoute::ALL {
            if route == UploadRoute::Passthrough {
                continue;
            }
            let limit = table.resolve(route, None);
            let (body, pulled) = generated(route, 1, limit.file_bytes + 1);
            let outcome = read_first_file(route, body, None).await;
            assert_eq!(
                outcome,
                Err(UploadError::TooLarge {
                    limit_bytes: limit.file_bytes
                }),
                "{route:?} must refuse one byte over {}",
                limit.file_bytes
            );
            assert!(
                pulled.load(Ordering::SeqCst) <= limit.file_bytes + 4 * MIB,
                "{route:?}: the read went on to {} bytes",
                pulled.load(Ordering::SeqCst)
            );
            let (body, _) = generated(route, 1, limit.file_bytes);
            assert_eq!(
                read_first_file(route, body, None).await,
                Ok(limit.file_bytes),
                "{route:?} must take a file of exactly the limit"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn files_of_one_request_are_bounded_together() {
    bounded(async {
        for route in [
            UploadRoute::ImageEdit,
            UploadRoute::ImageVariation,
            UploadRoute::Videos,
        ] {
            let limit = BodyLimits::default().resolve(route, None);
            let each = limit.file_bytes * 4 / 5;
            let files = limit.max_files.min(3);
            let (body, pulled) = generated(route, files, each);
            let outcome = read_first_file(route, body, None).await;
            if each * u64::try_from(files).unwrap() > limit.total_file_bytes {
                assert!(
                    matches!(outcome, Err(UploadError::TooLarge { .. })),
                    "{route:?}: {outcome:?}"
                );
                assert!(
                    pulled.load(Ordering::SeqCst) <= limit.total_file_bytes + 4 * MIB,
                    "{route:?}"
                );
            }
        }
        let route = UploadRoute::ImageEdit;
        let limit = BodyLimits::default().resolve(route, None);
        let (body, _) = generated(route, 3, 40 * MIB);
        let outcome = read_first_file(route, body, None).await;
        assert!(
            matches!(outcome, Err(UploadError::TooLarge { .. })),
            "three files of 40 MiB exceed {} together: {outcome:?}",
            limit.total_file_bytes
        );
        let (body, _) = generated(route, 2, 40 * MIB);
        assert_eq!(read_first_file(route, body, None).await, Ok(80 * MIB));
    })
    .await;
}

#[tokio::test]
async fn a_passthrough_body_is_held_to_its_limit_as_it_is_read() {
    let limit = BodyLimits::default()
        .resolve(UploadRoute::Passthrough, None)
        .file_bytes;
    let pulled = Arc::new(AtomicU64::new(0));
    let counted = Arc::clone(&pulled);
    let chunk = Bytes::from(vec![0_u8; MIB as usize]);
    let endless: BodyStream = stream::unfold((), move |()| {
        let chunk = chunk.clone();
        let counted = Arc::clone(&counted);
        async move {
            counted.fetch_add(chunk.len() as u64, Ordering::SeqCst);
            Some((Ok::<Bytes, BodyError>(chunk), ()))
        }
    })
    .boxed();
    let mut capped = Box::pin(cap_stream(endless, limit, None).unwrap());
    let mut seen = 0_u64;
    let error = loop {
        match capped.next().await {
            Some(Ok(chunk)) => seen += chunk.len() as u64,
            Some(Err(error)) => break error,
            None => panic!("an endless body ended"),
        }
    };
    assert_eq!(error, CapError::TooLarge { limit_bytes: limit });
    assert_eq!(seen, limit);
    assert_eq!(pulled.load(Ordering::SeqCst), limit + MIB);
    assert!(
        capped.next().await.is_none(),
        "the stream ends after its error"
    );

    let unread = Arc::new(AtomicU64::new(0));
    let untouched = Arc::clone(&unread);
    let never: BodyStream = stream::unfold((), move |()| {
        let untouched = Arc::clone(&untouched);
        async move {
            untouched.fetch_add(1, Ordering::SeqCst);
            Some((Ok::<Bytes, BodyError>(Bytes::new()), ()))
        }
    })
    .boxed();
    let refused = cap_stream(never, limit, Some(limit + 1)).err().unwrap();
    assert_eq!(refused, CapError::TooLarge { limit_bytes: limit });
    assert_eq!(unread.load(Ordering::SeqCst), 0);
    assert!(matches!(
        AppError::from(refused),
        AppError::PayloadTooLarge { .. }
    ));
}

fn deployments(n: usize) -> Vec<DeploymentId> {
    (0..n).map(|_| DeploymentId::new(Ulid::new())).collect()
}

fn text_spec(max_bytes: u64, tap: Option<Box<dyn Tap>>) -> FanoutSpec {
    FanoutSpec {
        check: FileCheck::of(UploadRoute::FilesCreate, Some("a.txt"), Some("text/plain")).unwrap(),
        max_bytes,
        tap,
    }
}

async fn collect(
    stream: impl futures_util::Stream<Item = Result<Bytes, std::io::Error>>,
) -> Result<Vec<u8>, ()> {
    let mut stream = Box::pin(stream);
    let mut all = Vec::new();
    while let Some(item) = stream.next().await {
        all.extend_from_slice(&item.map_err(|_| ())?);
    }
    Ok(all)
}

fn text_chunk(n: usize) -> Bytes {
    Bytes::from(vec![b'a' + u8::try_from(n % 26).unwrap(); 64 * 1024])
}

#[tokio::test]
async fn tee_slow_upstream_applies_backpressure_not_buffering() {
    bounded(async {
        let (sink, body) = FileBody::channel();
        let fanout = Fanout::new(body, text_spec(1024 * MIB, None));
        let ids = deployments(2);
        fanout.expect(&ids);
        let fast = fanout.take(ids[0]).unwrap();
        let slow = fanout.take(ids[1]).unwrap();
        let sent = Arc::new(AtomicUsize::new(0));
        let produced = Arc::clone(&sent);
        let producer = tokio::spawn(async move {
            for n in 0..200 {
                assert!(sink.send(Ok(text_chunk(n))).await);
                produced.fetch_add(1, Ordering::SeqCst);
            }
        });
        let fast_read = tokio::spawn(collect(fast));
        tokio::time::sleep(Duration::from_millis(500)).await;
        let held = sent.load(Ordering::SeqCst);
        assert!(
            held <= 8 + 8 + 4,
            "{held} chunks were taken from the source while one upstream read nothing"
        );
        assert!(held < 200);
        let slow_read = tokio::spawn(collect(slow));
        producer.await.unwrap();
        let fast_bytes = fast_read.await.unwrap().unwrap();
        let slow_bytes = slow_read.await.unwrap().unwrap();
        assert_eq!(fast_bytes.len(), 200 * 64 * 1024);
        assert_eq!(fast_bytes, slow_bytes);
        assert_eq!(fanout.completed_bytes(), Some(200 * 64 * 1024));
    })
    .await;
}

#[tokio::test]
async fn one_upstream_failing_fails_only_its_binding() {
    bounded(async {
        let (sink, body) = FileBody::channel();
        let fanout = Fanout::new(body, text_spec(1024 * MIB, None));
        let ids = deployments(3);
        fanout.expect(&ids);
        let healthy_a = fanout.take(ids[0]).unwrap();
        let mut failing = fanout.take(ids[1]).unwrap();
        let healthy_b = fanout.take(ids[2]).unwrap();
        let a = tokio::spawn(collect(healthy_a));
        let b = tokio::spawn(collect(healthy_b));
        let producer = tokio::spawn(async move {
            for n in 0..40 {
                assert!(sink.send(Ok(text_chunk(n))).await);
            }
        });
        assert!(failing.next().await.unwrap().is_ok());
        drop(failing);
        producer.await.unwrap();
        let a = a.await.unwrap().unwrap();
        let b = b.await.unwrap().unwrap();
        assert_eq!(a.len(), 40 * 64 * 1024);
        assert_eq!(a, b);
        assert_eq!(fanout.completed_bytes(), Some(40 * 64 * 1024));
    })
    .await;
}

#[tokio::test]
async fn when_every_upstream_stops_reading_the_source_is_left_alone() {
    bounded(async {
        let (sink, body) = FileBody::channel();
        let fanout = Fanout::new(body, text_spec(1024 * MIB, None));
        let ids = deployments(2);
        fanout.expect(&ids);
        let one = fanout.take(ids[0]).unwrap();
        let two = fanout.take(ids[1]).unwrap();
        let sent = Arc::new(AtomicUsize::new(0));
        let produced = Arc::clone(&sent);
        let producer = tokio::spawn(async move {
            for n in 0..400 {
                if !sink.send(Ok(text_chunk(n))).await {
                    return;
                }
                produced.fetch_add(1, Ordering::SeqCst);
            }
        });
        drop(one);
        drop(two);
        producer.await.unwrap();
        assert!(
            sent.load(Ordering::SeqCst) < 400,
            "the source kept being read"
        );
        assert!(matches!(fanout.take_end(), Some(FanoutEnd::Abandoned)));
        assert_eq!(fanout.completed_bytes(), None);
    })
    .await;
}

#[tokio::test]
async fn content_length_is_not_trusted_the_counted_bytes_are() {
    bounded(async {
        let (sink, body) = FileBody::channel();
        let fanout = Fanout::new(body, text_spec(100_000, None));
        let ids = deployments(2);
        fanout.expect(&ids);
        let reads: Vec<_> = ids
            .iter()
            .map(|id| tokio::spawn(collect(fanout.take(*id).unwrap())))
            .collect();
        let producer = tokio::spawn(async move {
            for n in 0..10 {
                if !sink.send(Ok(text_chunk(n))).await {
                    return;
                }
            }
        });
        producer.await.unwrap();
        for read in reads {
            assert!(
                read.await.unwrap().is_err(),
                "an upstream saw a complete body"
            );
        }
        match fanout.take_end() {
            Some(FanoutEnd::Rejected(AppError::PayloadTooLarge { limit_bytes })) => {
                assert_eq!(limit_bytes, 100_000);
            }
            other => panic!("{other:?}"),
        }
    })
    .await;
}

#[tokio::test]
async fn a_file_that_is_not_what_its_name_says_reaches_no_upstream() {
    bounded(async {
        let (sink, body) = FileBody::channel();
        let spec = FanoutSpec {
            check: FileCheck::of(UploadRoute::FilesCreate, Some("a.png"), Some("image/png"))
                .unwrap(),
            max_bytes: 10 * MIB,
            tap: None,
        };
        let fanout = Fanout::new(body, spec);
        let ids = deployments(2);
        fanout.expect(&ids);
        let reads: Vec<_> = ids
            .iter()
            .map(|id| {
                let mut stream = fanout.take(*id).unwrap();
                tokio::spawn(async move {
                    let first = stream.next().await;
                    assert!(matches!(first, Some(Err(_))), "{first:?}");
                })
            })
            .collect();
        assert!(
            sink.send(Ok(Bytes::from_static(b"<html>not a png</html>")))
                .await
        );
        drop(sink);
        for read in reads {
            read.await.unwrap();
        }
        assert!(matches!(
            fanout.take_end(),
            Some(FanoutEnd::Rejected(AppError::UnsupportedMediaType))
        ));
    })
    .await;
}

struct RefuseAt {
    chunks: usize,
    at: usize,
}

impl Tap for RefuseAt {
    fn feed<'a>(&'a mut self, _: &'a Bytes) -> BoxFuture<'a, Result<(), AppError>> {
        Box::pin(async move {
            self.chunks += 1;
            if self.chunks == self.at {
                return Err(AppError::InvalidRequest {
                    reason: "refused by the tap".to_owned(),
                });
            }
            Ok(())
        })
    }

    fn end(&mut self) -> BoxFuture<'_, Result<(), AppError>> {
        Box::pin(std::future::ready(Ok(())))
    }
}

#[tokio::test]
async fn a_refusal_at_the_end_of_the_file_still_stops_every_upstream() {
    bounded(async {
        struct RefuseAtEnd;
        impl Tap for RefuseAtEnd {
            fn feed<'a>(&'a mut self, _: &'a Bytes) -> BoxFuture<'a, Result<(), AppError>> {
                Box::pin(std::future::ready(Ok(())))
            }

            fn end(&mut self) -> BoxFuture<'_, Result<(), AppError>> {
                Box::pin(std::future::ready(Err(AppError::InvalidRequest {
                    reason: "refused at the end".to_owned(),
                })))
            }
        }
        let (sink, body) = FileBody::channel();
        let fanout = Fanout::new(body, text_spec(MIB, Some(Box::new(RefuseAtEnd))));
        let ids = deployments(1);
        fanout.expect(&ids);
        let read = tokio::spawn(collect(fanout.take(ids[0]).unwrap()));
        assert!(sink.send(Ok(text_chunk(1))).await);
        drop(sink);
        assert!(
            read.await.unwrap().is_err(),
            "the upstream saw the file end normally"
        );
        assert_eq!(fanout.completed_bytes(), None);
        assert!(matches!(
            fanout.take_end(),
            Some(FanoutEnd::Rejected(AppError::InvalidRequest { .. }))
        ));
    })
    .await;
}

#[tokio::test]
async fn a_refusal_by_the_tap_stops_every_upstream_before_the_end() {
    bounded(async {
        let (sink, body) = FileBody::channel();
        let fanout = Fanout::new(
            body,
            text_spec(1024 * MIB, Some(Box::new(RefuseAt { chunks: 0, at: 3 }))),
        );
        let ids = deployments(2);
        fanout.expect(&ids);
        let reads: Vec<_> = ids
            .iter()
            .map(|id| tokio::spawn(collect(fanout.take(*id).unwrap())))
            .collect();
        let producer = tokio::spawn(async move {
            for n in 0..50 {
                if !sink.send(Ok(text_chunk(n))).await {
                    return n;
                }
            }
            50
        });
        let produced = producer.await.unwrap();
        assert!(produced < 50, "the source was read to its end");
        for read in reads {
            assert!(read.await.unwrap().is_err());
        }
        assert!(matches!(
            fanout.take_end(),
            Some(FanoutEnd::Rejected(AppError::InvalidRequest { .. }))
        ));
    })
    .await;
}

#[tokio::test]
async fn an_empty_file_is_refused() {
    bounded(async {
        let (sink, body) = FileBody::channel();
        let fanout = Fanout::new(body, text_spec(MIB, None));
        let ids = deployments(1);
        fanout.expect(&ids);
        let read = tokio::spawn(collect(fanout.take(ids[0]).unwrap()));
        drop(sink);
        assert!(read.await.unwrap().is_err());
        assert!(matches!(
            fanout.take_end(),
            Some(FanoutEnd::Rejected(AppError::InvalidRequest { .. }))
        ));
    })
    .await;
}

#[tokio::test]
async fn nothing_is_read_until_every_branch_is_taken() {
    bounded(async {
        let (sink, body) = FileBody::channel();
        let fanout = Fanout::new(body, text_spec(2 * MIB, None));
        let ids = deployments(2);
        fanout.expect(&ids);
        let first = fanout.take(ids[0]).unwrap();
        let sent = Arc::new(AtomicUsize::new(0));
        let produced = Arc::clone(&sent);
        let producer = tokio::spawn(async move {
            for n in 0..20 {
                if !sink.send(Ok(text_chunk(n))).await {
                    return;
                }
                produced.fetch_add(1, Ordering::SeqCst);
            }
        });
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(sent.load(Ordering::SeqCst), 8, "only the channel filled");
        let second = fanout.take(ids[1]).unwrap();
        let (a, b) = tokio::join!(collect(first), collect(second));
        assert_eq!(a.unwrap().len(), 20 * 64 * 1024);
        assert_eq!(b.unwrap().len(), 20 * 64 * 1024);
        producer.await.unwrap();
    })
    .await;
}

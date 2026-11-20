use std::time::Duration;

use litellm_infra_documents::PdfTextExtractor;
use litellm_ports::documents::{DocError, PdfExtractor, PdfLimits};

use super::body;
use crate::support::bounded;

/// A PDF 1.4 file with one Helvetica text line per page and a correct cross-reference table.
pub(super) fn pdf(pages: &[&str]) -> Vec<u8> {
    let page_count = pages.len();
    let font = 3 + 2 * page_count;
    let mut objects: Vec<String> = vec![
        "<</Type/Catalog/Pages 2 0 R>>".to_owned(),
        format!(
            "<</Type/Pages/Kids[{}]/Count {page_count}>>",
            (0..page_count)
                .map(|i| format!("{} 0 R", 3 + 2 * i))
                .collect::<Vec<_>>()
                .join(" ")
        ),
    ];
    for (i, text) in pages.iter().enumerate() {
        let content = format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET");
        objects.push(format!(
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents {} 0 R/Resources<</Font<</F1 {font} 0 R>>>>>>",
            4 + 2 * i
        ));
        objects.push(format!(
            "<</Length {}>>\nstream\n{content}\nendstream",
            content.len()
        ));
    }
    objects.push("<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>".to_owned());
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, object) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{object}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn limits() -> PdfLimits {
    PdfLimits {
        owner: None,
        max_bytes: 64 * 1024 * 1024,
        max_pages: 100,
        max_chars: 100_000,
        timeout: Duration::from_secs(30),
    }
}

async fn extract(bytes: Vec<u8>, limits: PdfLimits) -> Result<String, DocError> {
    extractor().extract_text(body(bytes), limits).await
}

#[tokio::test]
async fn text_of_every_page_is_extracted_in_order() {
    bounded(async {
        let text = extract(pdf(&["First page", "Second page"]), limits())
            .await
            .unwrap();
        let first = text.find("First page").unwrap();
        let second = text.find("Second page").unwrap();
        assert!(first < second, "{text:?}");
    })
    .await;
}

#[tokio::test]
async fn malformed_pdf_is_a_typed_error_and_never_a_panic() {
    bounded(async {
        let valid = pdf(&["Hello"]);
        let truncated = valid[..valid.len() / 2].to_vec();
        let mut flipped = valid.clone();
        for byte in flipped.iter_mut().skip(40).step_by(7) {
            *byte = byte.wrapping_add(113);
        }
        let cases = [
            Vec::new(),
            b"not a pdf at all".to_vec(),
            b"%PDF-1.4\n1 0 obj\n<<".to_vec(),
            truncated,
            flipped,
        ];
        for case in cases {
            let result = extract(case, limits()).await;
            assert!(
                matches!(result, Err(DocError::Malformed | DocError::Failed) | Ok(_)),
                "{result:?}"
            );
        }
        assert_eq!(
            extract(b"not a pdf at all".to_vec(), limits()).await,
            Err(DocError::Malformed)
        );
    })
    .await;
}

#[tokio::test]
async fn pdf_page_and_output_limits_apply() {
    bounded(async {
        let three = pdf(&["one", "two", "three"]);
        let two_pages = PdfLimits {
            max_pages: 2,
            ..limits()
        };
        assert_eq!(
            extract(three.clone(), two_pages).await,
            Err(DocError::TooManyPages)
        );
        assert!(extract(three, limits()).await.is_ok());
        let short = PdfLimits {
            max_chars: 5,
            ..limits()
        };
        assert_eq!(
            extract(pdf(&["a long line of text"]), short).await,
            Err(DocError::TextTooLong)
        );
    })
    .await;
}

#[tokio::test]
async fn a_pdf_over_the_buffer_limit_is_not_extracted_inline() {
    bounded(async {
        let bytes = pdf(&["Hello"]);
        let exact = PdfLimits {
            max_bytes: bytes.len() as u64,
            ..limits()
        };
        assert!(extract(bytes.clone(), exact).await.is_ok());
        let under = PdfLimits {
            max_bytes: bytes.len() as u64 - 1,
            ..limits()
        };
        assert_eq!(
            extract(bytes, under).await,
            Err(DocError::TooLargeForInline)
        );
    })
    .await;
}

#[tokio::test]
async fn a_body_that_never_ends_is_abandoned_at_the_time_limit() {
    bounded(async {
        let stalled = PdfLimits {
            timeout: Duration::from_millis(200),
            ..limits()
        };
        let body = futures_util::StreamExt::boxed(futures_util::stream::pending());
        assert_eq!(
            extractor().extract_text(body, stalled).await,
            Err(DocError::Timeout)
        );
    })
    .await;
}

fn extractor() -> PdfTextExtractor {
    PdfTextExtractor::new(2, 2)
}

#[tokio::test]
async fn extractions_beyond_the_concurrency_limit_are_refused_not_queued_forever() {
    bounded(async {
        let permits = std::sync::Arc::new(tokio::sync::Semaphore::new(2));
        let extractor = PdfTextExtractor::with_permits(std::sync::Arc::clone(&permits), 2);
        let held = std::sync::Arc::clone(&permits)
            .acquire_many_owned(2)
            .await
            .unwrap();
        let short = PdfLimits {
            timeout: Duration::from_millis(300),
            ..limits()
        };
        let started = std::time::Instant::now();
        assert_eq!(
            extractor.extract_text(body(pdf(&["Hello"])), short).await,
            Err(DocError::Busy)
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(permits.available_permits(), 0, "nothing was started");

        drop(held);
        assert!(
            extractor
                .extract_text(body(pdf(&["Hello"])), limits())
                .await
                .is_ok()
        );
        assert_eq!(permits.available_permits(), 2, "the permit comes back");
        assert_eq!(
            extractor
                .extract_text(body(b"garbage".to_vec()), limits())
                .await,
            Err(DocError::Malformed)
        );
        assert_eq!(permits.available_permits(), 2, "also after a failed parse");
    })
    .await;
}

#[tokio::test]
async fn parallel_uploads_all_finish_within_a_small_limit() {
    bounded(async {
        let extractor = PdfTextExtractor::new(1, 1);
        let runs = (0..6).map(|n| {
            let extractor = extractor.clone();
            async move {
                extractor
                    .extract_text(body(pdf(&[&format!("page {n}")])), limits())
                    .await
            }
        });
        for result in futures_util::future::join_all(runs).await {
            assert!(result.is_ok(), "{result:?}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_parse_is_not_started_with_too_little_time_left() {
    bounded(async {
        let permits = std::sync::Arc::new(tokio::sync::Semaphore::new(2));
        let extractor = PdfTextExtractor::with_permits(std::sync::Arc::clone(&permits), 2);
        let hurried = PdfLimits {
            timeout: Duration::from_millis(100),
            ..limits()
        };
        assert_eq!(
            extractor.extract_text(body(pdf(&["Hello"])), hurried).await,
            Err(DocError::Timeout)
        );
        assert_eq!(permits.available_permits(), 2, "no parse was started");
        assert!(
            extractor
                .extract_text(body(pdf(&["Hello"])), limits())
                .await
                .is_ok()
        );
    })
    .await;
}

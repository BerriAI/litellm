use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use litellm_host::lifecycle::CallEvent;
use litellm_host::lifecycle::ExecutionEvent;
use litellm_llms::base_llm::ocr::{error::PagesFault, settings::OcrSettings};

use rstest::rstest;

use super::*;

const MODEL: &str = "azure_ai/doc-intelligence/prebuilt-read";
const LAYOUT_MODEL: &str = "azure_ai/doc-intelligence/prebuilt-layout";
const INVOICE_MODEL: &str = "azure_ai/doc-intelligence/prebuilt-invoice";
const RECEIPT_MODEL: &str = "azure_ai/doc-intelligence/prebuilt-receipt";
const CONTRACT_MODEL: &str = "azure_ai/doc-intelligence/prebuilt-contract";

fn read_request(base: &str, options: Value) -> LiteLLMOcrRequest {
    ocr_request(MODEL, base, options)
}

#[tokio::test]
async fn pages_features_and_extra_options_map_to_the_analyze_call() {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {"pages": []}
    }))])
    .await;
    let request = read_request(
        &upstream.uri(),
        json!({
            "pages": [2, 0, 0, 1],
            "features": ["keyValuePairs", "languages"],
            "future_option": {"nested": null},
            "extra_body": {"provider_option": false}
        }),
    )
    .with_document(
        document(
            json!({"type": "document_url", "document_url": "https://example.com/document.pdf"}),
        )
        .into(),
    );

    perform(request).await.unwrap();

    let sent = only_request(&upstream).await;
    assert!(
        sent.url.path().ends_with("/prebuilt-read:analyze"),
        "{}",
        sent.url
    );
    assert_eq!(sent.query("pages").as_deref(), Some("1,2,3"));
    assert_eq!(
        sent.query("features").as_deref(),
        Some("keyValuePairs,languages")
    );
    assert_eq!(
        sent.json(),
        json!({
            "urlSource": "https://example.com/document.pdf",
            "future_option": {"nested": null},
            "provider_option": false
        })
    );
}

fn pages_error(param: &str, fault: PagesFault) -> Error {
    Error::Pages {
        param: param.into(),
        fault,
    }
}

#[rstest]
#[case::boolean_page(json!({"pages": [true]}), pages_error("pages", PagesFault::Mixed))]
#[case::mixed_pages(json!({"pages": [1, "2"]}), pages_error("pages", PagesFault::Mixed))]
#[case::negative_page(json!({"pages": [-1]}), pages_error("pages", PagesFault::Negative))]
#[case::injected_pages(json!({"pages": "1&&features=bad"}), pages_error("pages", PagesFault::Range))]
#[case::injected_features(json!({"features": "languages&pages=1"}), Error::Features { param: "features".into() })]
#[case::bad_req_format(json!({"req_format": "azure"}), Error::RequestFormat)]
#[case::bad_format(json!({"outputContentFormat": "html"}), Error::OutputContentFormat { param: "outputContentFormat".into() })]
#[case::extra_body_bad_format(
    json!({"extra_body": {"outputContentFormat": "html"}}),
    Error::OutputContentFormat { param: "extra_body.outputContentFormat".into() }
)]
#[case::extra_body_negative_page(json!({"extra_body": {"pages": [-1]}}), pages_error("extra_body.pages", PagesFault::Negative))]
#[case::extra_body_zero_page(json!({"extra_body": {"pages": [0]}}), pages_error("extra_body.pages", PagesFault::BelowFirstPage))]
#[case::extra_body_bad_features(json!({"extra_body": {"features": 5}}), Error::Features { param: "extra_body.features".into() })]
#[case::bad_top_level_pages_under_extra_body_pages(
    json!({"pages": "abc", "extra_body": {"pages": "2"}}),
    pages_error("pages", PagesFault::Range)
)]
#[case::extra_body_bad_query_fields(
    json!({"extra_body": {"queryFields": 5}}),
    Error::UnsupportedParam {
        param: "extra_body.queryFields".into(),
        reason: "expected a list of non-empty field names",
    }
)]
#[tokio::test]
async fn invalid_pages_features_and_format_are_rejected_before_sending(
    #[case] options: Value,
    #[case] expected: Error,
) {
    let upstream = upstream([json_response(json!({}))]).await;

    let result = match decode_request(wire(
        MODEL,
        &upstream.uri(),
        json!({"type": "document_url", "document_url": "https://example.com/a.pdf"}),
        options.clone(),
    )) {
        Ok(request) => perform(request).await,
        Err(error) => Err(error),
    };

    assert!(
        received(&upstream).await.is_empty(),
        "sent invalid options: {options}"
    );
    let error = result.unwrap_err();
    assert_eq!(
        std::mem::discriminant(&error),
        std::mem::discriminant(&expected)
    );
    assert_eq!(error.http_status_code(), Some(400));
    assert_eq!(error.to_string(), expected.to_string());
}

#[rstest]
#[case::negative_page(
    json!({"pages": [-1], "features": ["languages"], "drop_params": true}),
    [None, Some("languages")]
)]
#[case::injected_pages(
    json!({"pages": "1&&features=bad", "features": "languages", "drop_params": true}),
    [None, Some("languages")]
)]
#[case::numeric_features(json!({"pages": [0], "features": [1], "drop_params": true}), [Some("1"), None])]
#[case::injected_features(
    json!({"pages": [0], "features": "languages&pages=9", "drop_params": true}),
    [Some("1"), None]
)]
#[tokio::test]
async fn drop_params_sends_the_call_without_only_the_invalid_pages_or_features(
    #[case] options: Value,
    #[case] expected: [Option<&str>; 2],
) {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {"pages": [{"pageNumber": 1, "lines": [{"content": "hello"}]}]}
    }))])
    .await;

    perform(read_request(&upstream.uri(), options))
        .await
        .unwrap();

    let sent = only_request(&upstream).await;
    assert_eq!(
        ["pages", "features"].map(|name| sent.query(name)),
        expected.map(|value| value.map(String::from))
    );
    assert_eq!(sent.query("drop_params"), None);
}

#[rstest]
#[case::no_options(json!({}))]
#[case::litellm_format(json!({"req_format": "litellm"}))]
#[tokio::test]
async fn an_inline_document_is_sent_as_base64_and_only_page_text_is_kept(#[case] options: Value) {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {"pages": [{"pageNumber": 1, "lines": [{"content": "hello"}]}]}
    }))])
    .await;

    let response = perform(read_request(&upstream.uri(), options))
        .await
        .unwrap();

    assert_eq!(response.pages.len(), 1);
    assert_eq!(response.pages[0].index, 0);
    assert_eq!(response.pages[0].markdown, "hello");
    assert_eq!(response.provider_native_response, None);
    let serialized = response.into_json();
    for field in ["content", "tables", "keyValuePairs"] {
        assert_eq!(serialized.get(field), Some(&Value::Null), "{field}");
    }
    let sent = only_request(&upstream).await;
    for field in ["pages", "features", "req_format"] {
        assert_eq!(sent.query(field), None, "{field}");
    }
    assert_eq!(sent.json(), json!({"base64Source": "YWJj"}));
}

#[rstest]
#[case::lower_case("markdown")]
#[case::capitalized("Markdown")]
#[tokio::test]
async fn markdown_output_is_requested_on_the_analyze_call_and_split_into_pages(
    #[case] output_content_format: &str,
) {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {
            "content": "# Tïtle\n\n<!-- PageBreak -->\n\n| a |",
            "contentFormat": "markdown",
            "stringIndexType": "unicodeCodePoint",
            "pages": [
                {"pageNumber": 1, "spans": [{"offset": 0, "length": 29}], "lines": [{"content": "Tïtle"}]},
                {"pageNumber": 2, "spans": [{"offset": 29, "length": 5}], "lines": [{"content": "a"}]}
            ]
        }
    }))])
    .await;

    let response = perform(ocr_request(
        LAYOUT_MODEL,
        &upstream.uri(),
        json!({"outputContentFormat": output_content_format, "pages": [0, 1]}),
    ))
    .await
    .unwrap();

    let sent = only_request(&upstream).await;
    assert_eq!(
        sent.query("outputContentFormat").as_deref(),
        Some("markdown")
    );
    assert_eq!(
        sent.query("stringIndexType").as_deref(),
        Some("unicodeCodePoint")
    );
    assert_eq!(sent.query("pages").as_deref(), Some("1,2"));
    assert_eq!(sent.json(), json!({"base64Source": "YWJj"}));
    assert_eq!(
        response.content.as_deref(),
        Some("# Tïtle\n\n<!-- PageBreak -->\n\n| a |")
    );
    let pages = response
        .pages
        .iter()
        .map(|page| page.markdown.as_str())
        .collect::<Vec<_>>();
    assert_eq!(pages, ["# Tïtle\n\n<!-- PageBreak -->\n\n", "| a |"]);
    assert_eq!(
        response.extra_fields.get("stringIndexType"),
        Some(&json!("unicodeCodePoint"))
    );
    assert_eq!(
        response.usage_info.as_ref().unwrap().pages_processed,
        Some(2)
    );
}

#[rstest]
#[case::spans_cover_the_content_once(vec![vec![(0, 256)], vec![(256, 256)]], &["a".repeat(256), "a".repeat(256)])]
#[case::spans_pass_the_content_by_one_character(vec![vec![(0, 257)], vec![(256, 256)]], &["A".to_owned(), "B".to_owned()])]
#[case::page_repeats_one_span(vec![vec![(0, 512), (0, 512)]], &["A".to_owned()])]
#[tokio::test]
async fn markdown_pages_whose_span_text_passes_the_content_fall_back_to_their_lines(
    #[case] spans_per_page: Vec<Vec<(usize, usize)>>,
    #[case] expected: &[String],
) {
    let pages = spans_per_page
        .iter()
        .zip(["A", "B"])
        .enumerate()
        .map(|(index, (spans, line))| {
            json!({
                "pageNumber": index + 1,
                "spans": spans
                    .iter()
                    .map(|&(offset, length)| json!({"offset": offset, "length": length}))
                    .collect::<Vec<_>>(),
                "lines": [{"content": line}]
            })
        })
        .collect::<Vec<_>>();
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {
            "content": "a".repeat(512),
            "contentFormat": "markdown",
            "stringIndexType": "unicodeCodePoint",
            "pages": pages
        }
    }))])
    .await;

    let response = perform(ocr_request(
        LAYOUT_MODEL,
        &upstream.uri(),
        json!({"outputContentFormat": "markdown"}),
    ))
    .await
    .unwrap();

    let markdown = response
        .pages
        .iter()
        .map(|page| page.markdown.clone())
        .collect::<Vec<_>>();
    assert_eq!(markdown, expected);
}

#[rstest]
#[case::native_markdown(LAYOUT_MODEL, json!({"outputContentFormat": "markdown", "req_format": "native"}), Some("markdown"))]
#[case::markdown_on_read(MODEL, json!({"outputContentFormat": "markdown"}), Some("markdown"))]
#[case::text(LAYOUT_MODEL, json!({"outputContentFormat": "text"}), Some("text"))]
#[case::omitted(LAYOUT_MODEL, json!({}), None)]
#[tokio::test]
async fn only_layout_markdown_in_litellm_format_asks_for_code_point_offsets(
    #[case] model: &str,
    #[case] options: Value,
    #[case] output_content_format: Option<&str>,
) {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {
            "contentFormat": "text",
            "stringIndexType": "textElements",
            "pages": [{"pageNumber": 1, "lines": [{"content": "hello"}]}]
        }
    }))])
    .await;

    let response = perform(ocr_request(model, &upstream.uri(), options))
        .await
        .unwrap();

    let sent = only_request(&upstream).await;
    assert_eq!(
        sent.query("outputContentFormat").as_deref(),
        output_content_format
    );
    assert_eq!(sent.query("stringIndexType"), None);
    assert_eq!(sent.json(), json!({"base64Source": "YWJj"}));
    assert_eq!(response.pages[0].markdown, "hello");
    assert_eq!(response.extra_fields.get("stringIndexType"), None);
}

#[rstest]
#[case::snake_case(json!({"output_content_format": "markdown"}), Some("markdown"))]
#[case::padded(json!({"outputContentFormat": " markdown "}), Some("markdown"))]
#[case::empty(json!({"outputContentFormat": ""}), None)]
#[case::empty_camel_case_falls_back_to_snake_case(
    json!({"outputContentFormat": "", "output_content_format": "markdown"}),
    Some("markdown")
)]
#[case::dropped(json!({"outputContentFormat": "html", "drop_params": true}), None)]
#[tokio::test]
async fn the_requested_output_content_format_reaches_azure_in_its_query_spelling(
    #[case] options: Value,
    #[case] output_content_format: Option<&str>,
) {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {"pages": [{"pageNumber": 1, "lines": [{"content": "hello"}]}]}
    }))])
    .await;

    let response = perform(ocr_request(MODEL, &upstream.uri(), options))
        .await
        .unwrap();

    let sent = only_request(&upstream).await;
    assert_eq!(
        sent.query("outputContentFormat").as_deref(),
        output_content_format
    );
    assert_eq!(sent.query("output_content_format"), None);
    assert_eq!(sent.query("drop_params"), None);
    assert_eq!(sent.json(), json!({"base64Source": "YWJj"}));
    assert_eq!(response.pages[0].markdown, "hello");
}

#[rstest]
#[case::output_content_format(
    json!({"extra_body": {"outputContentFormat": "markdown"}}),
    [None, None, Some("markdown"), Some("unicodeCodePoint")]
)]
#[case::pages_and_features(
    json!({"extra_body": {"pages": "2", "features": ["languages"]}}),
    [Some("2"), Some("languages"), None, None]
)]
#[case::over_the_top_level(
    json!({"pages": [0], "outputContentFormat": "text", "extra_body": {"pages": "2-3", "outputContentFormat": "markdown"}}),
    [Some("2-3"), None, Some("markdown"), Some("unicodeCodePoint")]
)]
#[case::dropped(
    json!({"extra_body": {"outputContentFormat": "html"}, "drop_params": true}),
    [None, None, None, None]
)]
#[case::azure_page_numbers(
    json!({"extra_body": {"pages": [1, 2]}}),
    [Some("1,2"), None, None, None]
)]
#[case::dropped_falls_back_to_the_top_level(
    json!({
        "drop_params": true,
        "pages": [0],
        "features": "languages",
        "outputContentFormat": "markdown",
        "extra_body": {"pages": "abc", "features": 5, "outputContentFormat": "html"}
    }),
    [Some("1"), Some("languages"), Some("markdown"), Some("unicodeCodePoint")]
)]
#[case::null_falls_back_to_the_top_level(
    json!({"output_content_format": "markdown", "extra_body": {"outputContentFormat": null}}),
    [None, None, Some("markdown"), Some("unicodeCodePoint")]
)]
#[tokio::test]
async fn azure_query_params_in_extra_body_reach_the_analyze_query(
    #[case] options: Value,
    #[case] expected: [Option<&str>; 4],
) {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {"pages": [{"pageNumber": 1, "lines": [{"content": "hello"}]}]}
    }))])
    .await;

    perform(ocr_request(LAYOUT_MODEL, &upstream.uri(), options))
        .await
        .unwrap();

    let sent = only_request(&upstream).await;
    assert_eq!(
        [
            "pages",
            "features",
            "outputContentFormat",
            "stringIndexType"
        ]
        .map(|name| sent.query(name)),
        expected.map(|value| value.map(String::from))
    );
}

#[rstest]
#[case::extra_body(json!({"extra_body": {
    "features": ["queryFields"],
    "queryFields": ["Total", "Vendor"],
    "locale": "en-US",
    "stringIndexType": "utf16CodeUnit"
}}))]
#[case::top_level(json!({
    "features": ["queryFields"],
    "queryFields": "Total,Vendor",
    "locale": "en-US",
    "stringIndexType": "UTF16CODEUNIT"
}))]
#[tokio::test]
async fn other_azure_query_options_reach_the_analyze_query(#[case] options: Value) {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {"pages": [{"pageNumber": 1, "lines": [{"content": "hello"}]}]}
    }))])
    .await;

    perform(ocr_request(LAYOUT_MODEL, &upstream.uri(), options))
        .await
        .unwrap();

    let sent = only_request(&upstream).await;
    assert_eq!(
        ["features", "queryFields", "locale", "stringIndexType"].map(|name| sent.query(name)),
        [
            Some("queryFields"),
            Some("Total,Vendor"),
            Some("en-US"),
            Some("utf16CodeUnit")
        ]
        .map(|value| value.map(String::from))
    );
}

#[rstest]
#[case::no_features(LAYOUT_MODEL, "", 2, json!({}), [None, None])]
#[case::free_features_only(
    LAYOUT_MODEL,
    "",
    2,
    json!({"features": ["languages", "barcodes", "keyValuePairs"]}),
    [None, None]
)]
#[case::every_paid_add_on(
    LAYOUT_MODEL,
    "",
    2,
    json!({
        "features": ["ocrHighResolution", "formulas", "styleFont", "queryFields"],
        "queryFields": ["Total"]
    }),
    [Some(6), Some(2)]
)]
#[case::extra_body_in_any_case(
    LAYOUT_MODEL,
    "",
    2,
    json!({"extra_body": {"features": "STYLEFONT, queryFields", "queryFields": "Total"}}),
    [Some(2), Some(2)]
)]
#[case::query_fields_only(
    LAYOUT_MODEL,
    "",
    2,
    json!({"features": ["queryFields"], "queryFields": ["Total"]}),
    [None, Some(2)]
)]
#[case::layout_query_fields_without_field_list(
    LAYOUT_MODEL,
    "",
    2,
    json!({"features": ["queryFields"]}),
    [None, Some(2)]
)]
#[case::dropped_invalid_features(
    LAYOUT_MODEL,
    "",
    2,
    json!({"features": "ocrHighResolution&pages=1", "drop_params": true}),
    [None, None]
)]
#[case::features_in_api_base_add_to_the_request(
    LAYOUT_MODEL,
    "/?Features=formulas,%20styleFont",
    2,
    json!({"features": ["styleFont", "queryFields"], "queryFields": ["Total"]}),
    [Some(4), Some(2)]
)]
#[case::no_pages_analyzed(
    LAYOUT_MODEL,
    "",
    0,
    json!({"features": ["ocrHighResolution", "queryFields"], "queryFields": ["Total"]}),
    [None, None]
)]
#[case::off_layout_add_ons_count_pages_and_query_fields_count_documents(
    INVOICE_MODEL,
    "",
    2,
    json!({"features": ["ocrHighResolution", "queryFields"], "queryFields": ["Total"]}),
    [Some(2), None]
)]
#[case::read_add_ons(MODEL, "", 2, json!({"features": ["formulas", "styleFont"]}), [Some(4), None])]
#[tokio::test]
async fn usage_counts_the_pages_each_paid_add_on_bills(
    #[case] model: &str,
    #[case] api_base_query: &str,
    #[case] page_count: i64,
    #[case] options: Value,
    #[case] expected: [Option<i64>; 2],
) {
    let pages = (1..=page_count)
        .map(|page_number| json!({"pageNumber": page_number, "lines": [{"content": "Total: $42.00"}]}))
        .collect::<Vec<_>>();
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {"pages": pages}
    }))])
    .await;

    let usage = perform(ocr_request(
        model,
        &format!("{}{api_base_query}", upstream.uri()),
        options,
    ))
    .await
    .unwrap()
    .usage_info
    .unwrap();

    assert_eq!(usage.pages_processed, Some(page_count));
    assert_eq!(
        [
            usage.pages_processed_add_on,
            usage.pages_processed_query_fields
        ],
        expected
    );
}

#[rstest]
#[case::one_document_over_several_pages(INVOICE_MODEL, "", 4, 1, json!({"features": ["queryFields"], "queryFields": ["Total"]}), Some(1))]
#[case::each_document(RECEIPT_MODEL, "", 3, 3, json!({"features": ["queryFields"], "queryFields": ["Total"]}), Some(3))]
#[case::no_document_found(INVOICE_MODEL, "", 1, 0, json!({"features": ["queryFields"], "queryFields": ["Total"]}), None)]
#[case::no_field_list(RECEIPT_MODEL, "", 3, 3, json!({"features": ["queryFields"]}), None)]
#[case::contract_runs_no_query_fields(
    CONTRACT_MODEL,
    "",
    2,
    1,
    json!({"features": ["queryFields"], "queryFields": ["Total"]}),
    None
)]
#[case::field_list_in_api_base(INVOICE_MODEL, "/?queryFields=Total", 2, 2, json!({"features": ["queryFields"]}), Some(2))]
#[tokio::test]
async fn query_fields_off_layout_count_the_documents_found(
    #[case] model: &str,
    #[case] api_base_query: &str,
    #[case] page_count: i64,
    #[case] document_count: usize,
    #[case] options: Value,
    #[case] expected: Option<i64>,
) {
    let pages = (1..=page_count)
        .map(|page_number| json!({"pageNumber": page_number, "lines": [{"content": "Total: $42.00"}]}))
        .collect::<Vec<_>>();
    let documents = vec![json!({"docType": "receipt.retailMeal", "fields": {}}); document_count];
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {"pages": pages, "documents": documents}
    }))])
    .await;

    let usage = perform(ocr_request(
        model,
        &format!("{}{api_base_query}", upstream.uri()),
        options,
    ))
    .await
    .unwrap()
    .usage_info
    .unwrap();

    assert_eq!(usage.pages_processed, Some(page_count));
    assert_eq!(usage.pages_processed_query_fields, expected);
}

#[rstest]
#[case::top_level(json!({"output": "figures"}), "output")]
#[case::extra_body(json!({"extra_body": {"output": "pdf"}}), "extra_body.output")]
#[tokio::test]
async fn output_is_rejected_before_sending(#[case] options: Value, #[case] param: &str) {
    let upstream = upstream([json_response(json!({}))]).await;

    let error = perform(ocr_request(LAYOUT_MODEL, &upstream.uri(), options))
        .await
        .unwrap_err();

    assert!(received(&upstream).await.is_empty());
    assert!(matches!(&error, Error::UnsupportedParam { param: rejected, .. } if rejected == param));
    assert_eq!(error.http_status_code(), Some(400));
}

#[tokio::test]
async fn native_format_normalizes_pages_and_keeps_the_provider_response() {
    let operation = json!({
        "status": "succeeded",
        "operationExtension": 42,
        "analyzeResult": {
            "content": "A\n\nB",
            "tables": [{"cells": []}],
            "keyValuePairs": [{"key": {"content": "A"}}],
            "pages": [{
                "pageNumber": "2",
                "width": "8.5",
                "height": 11,
                "unit": "inch",
                "lines": [{"content": "A"}, {"content": null}, {"content": "B"}]
            }]
        }
    });
    let upstream = upstream([json_response(operation.clone())]).await;

    let result = perform(read_request(
        &upstream.uri(),
        json!({"req_format": "native"}),
    ))
    .await
    .unwrap();

    assert_eq!(result.pages[0].index, 1);
    assert_eq!(result.pages[0].markdown, "A\n\nB");
    assert_eq!(
        serde_json::to_value(&result.pages[0].dimensions).unwrap(),
        json!({"width": 816, "height": 1056, "dpi": 96})
    );
    assert_eq!(result.usage_info.as_ref().unwrap().pages_processed, Some(1));
    let serialized = result.clone().into_json();
    assert_eq!(serialized["content"], "A\n\nB");
    assert_eq!(serialized["tables"], json!([{"cells": []}]));
    assert_eq!(
        serialized["keyValuePairs"],
        json!([{"key": {"content": "A"}}])
    );
    assert!(serialized.get("key_value_pairs").is_none());
    assert_eq!(
        result.provider_native_response.map(Value::Object),
        Some(operation)
    );
}

#[tokio::test]
async fn client_settings_choose_the_api_version_and_the_inch_to_pixel_dpi() {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": {"pages": [{"pageNumber": 1, "width": 8.5, "height": 11, "unit": "inch"}]}
    }))])
    .await;
    let route = ocr_route_with(OcrSettings {
        document_intelligence_api_version: "2099-01-01".into(),
        document_intelligence_dpi: 72,
        ..OcrSettings::default()
    });

    let result = route
        .execute(read_request(&upstream.uri(), json!({})), &(), None)
        .await
        .unwrap();

    assert_eq!(
        only_request(&upstream)
            .await
            .query("api-version")
            .as_deref(),
        Some("2099-01-01")
    );
    assert_eq!(
        serde_json::to_value(&result.pages[0].dimensions).unwrap(),
        json!({"width": 612, "height": 792, "dpi": 72})
    );
}

#[tokio::test]
async fn an_accepted_response_polls_to_success_with_only_credentials() {
    let operation = json!({"status": "succeeded", "analyzeResult": {"pages": []}});
    let upstream = MockServer::start().await;
    respond_in_order(
        &upstream,
        [
            accepted(&upstream, json!({})),
            json_response(json!({"status": "running"})).insert_header("Retry-After", "0"),
            json_response(operation.clone()),
        ],
    )
    .await;
    let request = with_headers(
        read_request(&upstream.uri(), json!({"req_format": "native"})),
        &[("X-Trace", "initial-only")],
    );

    let result = perform(request).await.unwrap();

    assert_eq!(
        result.provider_native_response.map(Value::Object),
        Some(operation)
    );
    let requests = received(&upstream).await;
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0].header("x-trace"), Some("initial-only"));
    for poll in &requests[1..] {
        assert_eq!(poll.method.as_str(), "GET");
        assert_eq!(poll.url.path(), "/operation");
        assert_eq!(poll.header("x-trace"), None);
        assert_eq!(poll.header("ocp-apim-subscription-key"), Some("test-key"));
    }
}

#[tokio::test]
async fn polling_forwards_bearer_credentials() {
    let upstream = MockServer::start().await;
    respond_in_order(
        &upstream,
        [
            accepted(&upstream, json!({})),
            json_response(json!({"status": "succeeded"})),
        ],
    )
    .await;
    let request = with_headers(
        without_api_key(read_request(&upstream.uri(), json!({}))),
        &[("Authorization", "Bearer token")],
    );

    perform(request).await.unwrap();

    assert_eq!(
        received(&upstream).await[1].header("authorization"),
        Some("Bearer token")
    );
}

#[tokio::test]
async fn response_received_fires_for_the_submission_and_the_completed_poll() {
    let upstream = MockServer::start().await;
    respond_in_order(
        &upstream,
        [
            accepted(&upstream, json!({"submitted": true})),
            json_response(json!({"status": "succeeded"})),
        ],
    )
    .await;
    let observed = Arc::new(Mutex::new(Vec::new()));
    let recorder = observed.clone();
    let host =
        LocalOcrHost::new(read_request(&upstream.uri(), json!({}))).with_observer(move |event| {
            if let CallEvent::Execution(ExecutionEvent::ProviderResponseReceived { raw }) = event {
                recorder.lock().unwrap().push(raw.body.clone());
            }
        });

    perform_with(host).await.unwrap();

    assert_eq!(received(&upstream).await.len(), 2);
    assert_eq!(
        *observed.lock().unwrap(),
        [r#"{"submitted":true}"#, r#"{"status":"succeeded"}"#]
    );
}

#[tokio::test]
async fn polling_does_not_follow_redirects() {
    let upstream = MockServer::start().await;
    respond_in_order(
        &upstream,
        [
            accepted(&upstream, json!({})),
            ResponseTemplate::new(302)
                .insert_header("Location", format!("{}/redirected", upstream.uri())),
            json_response(json!({"status": "succeeded"})),
        ],
    )
    .await;

    let error = perform(read_request(&upstream.uri(), json!({})))
        .await
        .unwrap_err();

    assert_eq!(
        error.upstream_response().map(|response| response.status),
        Some(302),
        "{error}"
    );
    assert_eq!(received(&upstream).await.len(), 2);
}

#[tokio::test]
async fn a_failed_operation_is_an_error() {
    let upstream = MockServer::start().await;
    respond_in_order(
        &upstream,
        [
            accepted(&upstream, json!({})),
            json_response(json!({"status": "failed"})),
        ],
    )
    .await;

    let error = perform(read_request(&upstream.uri(), json!({})))
        .await
        .unwrap_err();

    assert!(error.to_string().contains("status failed"), "{error}");
}

#[tokio::test]
async fn the_polling_deadline_bounds_the_retry_delay() {
    let upstream = MockServer::start().await;
    respond_in_order(
        &upstream,
        [
            accepted(&upstream, json!({})),
            json_response(json!({"status": "notStarted"})).insert_header("Retry-After", "9999"),
        ],
    )
    .await;
    let route = ocr_route_with(OcrSettings {
        poll_timeout: Duration::from_millis(100),
        ..OcrSettings::default()
    });

    let error = tokio::time::timeout(
        Duration::from_secs(1),
        route.execute(read_request(&upstream.uri(), json!({})), &(), None),
    )
    .await
    .expect("the deadline cuts the retry delay short")
    .unwrap_err();

    assert!(error.to_string().contains("timed out"), "{error}");
}

#[rstest]
#[case::null_pages(json!({"pages": null}), "pages")]
#[case::null_page(json!({"pages": [null]}), "pages[0]")]
#[case::null_lines(json!({"pages": [{"lines": null}]}), "lines")]
#[case::bad_width(json!({"pages": [{"width": "bad"}]}), "width")]
#[tokio::test]
async fn malformed_provider_pages_report_the_response_path(
    #[case] analysis: Value,
    #[case] path: &str,
) {
    let upstream = upstream([json_response(json!({
        "status": "succeeded",
        "analyzeResult": analysis
    }))])
    .await;

    let error = perform(read_request(&upstream.uri(), json!({})))
        .await
        .unwrap_err();

    assert!(error.to_string().contains(path), "{error}");
}

#[rstest]
#[case::missing(None, false)]
#[case::relative(Some("/relative"), true)]
#[case::cross_origin(Some("http://example.com/operation"), false)]
#[case::with_userinfo(Some("http://user:password@127.0.0.1/operation"), false)]
#[tokio::test]
async fn an_unusable_operation_location_is_rejected(
    #[case] location: Option<&str>,
    #[case] unparseable: bool,
) {
    let response = location
        .into_iter()
        .fold(ResponseTemplate::new(202), |response, location| {
            response.insert_header("Operation-Location", location)
        });
    let upstream = upstream([response]).await;

    let error = perform(read_request(&upstream.uri(), json!({})))
        .await
        .unwrap_err();

    assert!(error.to_string().contains("operation-location"), "{error}");
    assert!(error.is_response());
    assert_eq!(
        litellm_error::find::<url::ParseError>(&error).is_some(),
        unparseable
    );
    assert_eq!(received(&upstream).await.len(), 1);
}

#[tokio::test]
async fn the_model_id_is_percent_encoded() {
    let upstream = upstream([json_response(json!({"status": "succeeded"}))]).await;

    perform(ocr_request(
        "azure_ai/doc-intelligence/a ?#é",
        &upstream.uri(),
        json!({}),
    ))
    .await
    .unwrap();

    let sent = only_request(&upstream).await;
    assert!(
        sent.url.path().ends_with("/a%20%3F%23%C3%A9:analyze"),
        "{}",
        sent.url
    );
}

#[rstest]
#[case::dot("azure_ai/doc-intelligence/.")]
#[case::dot_dot("azure_ai/doc-intelligence/..")]
#[tokio::test]
async fn dot_segment_model_ids_are_rejected(#[case] model: &str) {
    let error = perform(ocr_request(model, UNREACHABLE_BASE, json!({})))
        .await
        .unwrap_err();

    assert!(error.to_string().contains("dot segment"), "{error}");
}

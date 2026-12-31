import pytest

from litellm.llms.base_llm.ocr.transformation import OCRPage, OCRResponse, OCRUsageInfo


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            OCRUsageInfo(pages_processed=2),
            {"pages_processed": 2, "pages_processed_annotation": None, "credits": None, "doc_size_bytes": None},
        ),
        (
            OCRUsageInfo(pages_processed=2, pages_processed_add_on=6, pages_processed_query_fields=2),
            {
                "pages_processed": 2,
                "pages_processed_annotation": None,
                "pages_processed_add_on": 6,
                "pages_processed_query_fields": 2,
                "credits": None,
                "doc_size_bytes": None,
            },
        ),
    ],
    ids=["no-add-ons", "add-ons"],
)
def test_ocr_usage_lists_add_on_pages_only_when_counted(usage: OCRUsageInfo, expected: dict[str, object]):
    response = OCRResponse(pages=[OCRPage(index=0, markdown="page")], model="ocr-model", usage_info=usage)

    assert response.model_dump(mode="json")["usage_info"] == expected
    assert OCRResponse.model_validate_json(response.model_dump_json()).usage_info == usage

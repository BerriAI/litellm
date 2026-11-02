use litellm_protocol::{a2a, generate_content};
use serde_json::json;

#[test]
fn generate_content_request_subset_keeps_extra() {
    let request = json!({
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "model": "gemini-2.0-flash-exp",
        "future_field": "preserved",
        "nested_future": {"keep": true}
    });

    let req: generate_content::Request = serde_json::from_value(request.clone()).unwrap();
    let serialized = serde_json::to_value(req).unwrap();

    // Extra fields should be preserved
    assert_eq!(serialized.get("future_field"), request.get("future_field"));
    assert_eq!(
        serialized.get("nested_future"),
        request.get("nested_future")
    );
}

#[test]
fn a2a_parts_text_data_file() {
    // Test that a2a Part enum handles text, data, and file variants
    let text_part = json!({"text": "Hello, world!"});
    let part: a2a::Part = serde_json::from_value(text_part.clone()).unwrap();
    assert_eq!(serde_json::to_value(part).unwrap(), text_part);

    let data_part = json!({"data": "base64encodedcontent"});
    let part: a2a::Part = serde_json::from_value(data_part.clone()).unwrap();
    assert_eq!(serde_json::to_value(part).unwrap(), data_part);

    let file_part = json!({"file_id": "file_abc123"});
    let part: a2a::Part = serde_json::from_value(file_part.clone()).unwrap();
    assert_eq!(serde_json::to_value(part).unwrap(), file_part);
}

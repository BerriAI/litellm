//! `x-litellm-request-prioritization-used` (design §8.24.8): present exactly when the call
//! waited in the group's priority queue.

use litellm_api_http::inference::gateway_headers;
use litellm_app::inference::ResponseHeaders;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::ids::RequestId;
use ulid::Ulid;

fn headers(prioritized: bool) -> ResponseHeaders {
    ResponseHeaders {
        request_id: RequestId::from_ulid(Ulid::new()),
        model_group: "gpt".to_owned(),
        deployment: None,
        fallback: false,
        dropped_params: Vec::new(),
        prioritized,
        policies: Vec::new(),
        response_cost: None,
        ratelimit: RateLimitHeaders::default(),
        extra: Vec::new(),
    }
}

#[test]
fn response_header_marks_prioritization_used() {
    let marked = gateway_headers(&headers(true));
    assert_eq!(
        marked
            .get("x-litellm-request-prioritization-used")
            .map(|v| v.as_bytes()),
        Some(b"true".as_slice())
    );
    assert!(
        gateway_headers(&headers(false))
            .get("x-litellm-request-prioritization-used")
            .is_none()
    );
}

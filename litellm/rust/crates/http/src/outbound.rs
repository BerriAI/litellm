//! Building the request a route hands to the transport. The body is serialized
//! once, into the [`reqwest::Request`] that is sent, and a [`RequestSigner`]
//! reads those exact bytes back out of it.
//!
//! Host hooks may rewrite the wire request (redaction, guardrails) and a
//! signature such as AWS SigV4 covers the body, so a route builds this after
//! its hooks ran and signs last.

use std::time::Duration;

use reqwest::{
    Request, Url,
    header::{CONTENT_TYPE, HeaderMap},
};
use serde::Serialize;

use crate::{Error, error::Repr};

/// Returns the headers to add to the request; it never sees a mutable request.
pub trait RequestSigner: Send + Sync {
    fn sign(&self, request: &Request) -> Result<HeaderMap, Error>;

    fn owned_headers(&self) -> &'static [&'static str] {
        &[]
    }
}

pub fn json(
    url: &str,
    headers: &[(String, String)],
    body: &impl Serialize,
    timeout: Option<Duration>,
) -> Result<Request, Error> {
    json_bytes(
        url,
        headers,
        serde_json::to_vec(body).map_err(Repr::RequestBody)?,
        timeout,
    )
}

pub fn json_bytes(
    url: &str,
    headers: &[(String, String)],
    body: impl Into<reqwest::Body>,
    timeout: Option<Duration>,
) -> Result<Request, Error> {
    let url = Url::parse(url).map_err(Repr::ParseUrl)?;
    let with_headers = headers.iter().fold(
        http::Request::post(url.as_str()),
        |builder, (name, value)| builder.header(name, value),
    );
    let has_content_type = with_headers
        .headers_ref()
        .is_some_and(|headers| headers.contains_key(CONTENT_TYPE));
    let builder = if has_content_type {
        with_headers
    } else {
        with_headers.header(CONTENT_TYPE, "application/json")
    };
    let mut request = from_http(builder.body(body).map_err(Repr::Request)?)?;
    *request.timeout_mut() = timeout;
    Ok(request)
}

pub fn from_http<B: Into<reqwest::Body>>(request: http::Request<B>) -> Result<Request, Error> {
    Request::try_from(request).map_err(|error| Repr::RequestUrl(error.without_url()).into())
}

pub fn sign_request(mut request: Request, signer: &dyn RequestSigner) -> Result<Request, Error> {
    let signature = signer.sign(&request)?;
    let headers = request.headers_mut();
    for name in signer.owned_headers() {
        headers.remove(*name);
    }
    headers.extend(signature);
    Ok(request)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use reqwest::header::HeaderValue;
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[derive(Default)]
    struct Recording(Mutex<Vec<u8>>);

    impl RequestSigner for Recording {
        fn sign(&self, request: &Request) -> Result<HeaderMap, Error> {
            *self.0.lock().unwrap() = request.body().unwrap().as_bytes().unwrap().to_vec();
            Ok(HeaderMap::from_iter([(
                reqwest::header::AUTHORIZATION,
                HeaderValue::from_static("signed"),
            )]))
        }
    }

    #[test]
    fn the_signer_sees_exactly_the_bytes_that_are_sent() {
        let signer = Recording::default();
        let request = sign_request(
            json(
                "https://provider.test/",
                &[("x-caller".into(), "kept".into())],
                &json!({"b": 1, "a": [true, null]}),
                Some(Duration::from_secs(7)),
            )
            .unwrap(),
            &signer,
        )
        .unwrap();

        assert_eq!(
            request.body().unwrap().as_bytes().unwrap(),
            signer.0.lock().unwrap().as_slice()
        );
        assert_eq!(request.headers()["authorization"], "signed");
        assert_eq!(request.headers()["x-caller"], "kept");
        assert_eq!(request.timeout(), Some(&Duration::from_secs(7)));
    }

    #[test]
    fn the_content_type_is_part_of_what_the_signer_sees() {
        struct RequiresContentType;
        impl RequestSigner for RequiresContentType {
            fn sign(&self, request: &Request) -> Result<HeaderMap, Error> {
                request
                    .headers()
                    .contains_key(CONTENT_TYPE)
                    .then(HeaderMap::new)
                    .ok_or_else(|| Error::signature(std::fmt::Error))
            }
        }

        let defaulted = sign_request(
            json("https://u.test/", &[], &json!({}), None).unwrap(),
            &RequiresContentType,
        )
        .unwrap();
        assert_eq!(defaulted.headers()[CONTENT_TYPE], "application/json");

        let provider = sign_request(
            json(
                "https://u.test/",
                &[("Content-Type".into(), "application/x-amz-json-1.1".into())],
                &json!({}),
                None,
            )
            .unwrap(),
            &RequiresContentType,
        )
        .unwrap();
        assert_eq!(
            provider.headers()[CONTENT_TYPE],
            "application/x-amz-json-1.1"
        );
        assert_eq!(provider.headers().len(), 1);
    }

    #[test]
    fn a_signer_failure_produces_no_request() {
        struct Refuses;
        impl RequestSigner for Refuses {
            fn sign(&self, _request: &Request) -> Result<HeaderMap, Error> {
                Err(Error::unsignable_body())
            }
        }

        let error = sign_request(
            json("https://u.test/", &[], &json!({}), None).unwrap(),
            &Refuses,
        )
        .unwrap_err();
        assert!(!error.may_have_reached_provider());
    }

    #[test]
    fn a_header_the_signer_owns_is_dropped_even_when_the_signer_omits_it() {
        struct OwnsDate;
        impl RequestSigner for OwnsDate {
            fn sign(&self, _request: &Request) -> Result<HeaderMap, Error> {
                Ok(HeaderMap::from_iter([(
                    reqwest::header::AUTHORIZATION,
                    HeaderValue::from_static("signed"),
                )]))
            }

            fn owned_headers(&self) -> &'static [&'static str] {
                &["date", "authorization"]
            }
        }

        let request = sign_request(
            json(
                "https://u.test/",
                &[
                    ("Date".into(), "caller".into()),
                    ("Authorization".into(), "caller".into()),
                    ("x-kept".into(), "1".into()),
                ],
                &json!({}),
                None,
            )
            .unwrap(),
            &OwnsDate,
        )
        .unwrap();

        assert!(!request.headers().contains_key("date"));
        assert_eq!(request.headers()["authorization"], "signed");
        assert_eq!(request.headers()["x-kept"], "1");
    }

    #[rstest]
    #[case::unicode_domain("https://例え.test/v1/chat/completions")]
    #[case::unicode_path("https://provider.test/模型/v1/chat/completions")]
    #[case::unicode_query("https://provider.test/v1/chat/completions?region=日本")]
    #[case::ascii("https://provider.test/v1/chat/completions?region=us-east-1")]
    #[case::escaped("https://provider.test/%E6%A8%A1%E5%9E%8B?q=%E6%97%A5%E6%9C%AC")]
    fn provider_urls_keep_reqwest_normalization(#[case] url: &str) {
        let body = json!({"text": "日本"});
        let timeout = Duration::from_secs(7);
        let expected = reqwest::Client::new()
            .post(url)
            .header(CONTENT_TYPE, "application/json")
            .header("x-caller", "kept")
            .body(serde_json::to_vec(&body).unwrap())
            .timeout(timeout)
            .build()
            .unwrap();
        let signer = Recording::default();
        let request = sign_request(
            json(
                url,
                &[("x-caller".into(), "kept".into())],
                &body,
                Some(timeout),
            )
            .unwrap(),
            &signer,
        )
        .unwrap();

        assert_eq!(request.url(), expected.url());
        assert_eq!(request.method(), expected.method());
        assert_eq!(request.timeout(), expected.timeout());
        assert_eq!(
            request.headers()[CONTENT_TYPE],
            expected.headers()[CONTENT_TYPE]
        );
        assert_eq!(
            request.headers()["x-caller"],
            expected.headers()["x-caller"]
        );
        assert_eq!(request.headers()["authorization"], "signed");
        assert_eq!(
            request.body().unwrap().as_bytes(),
            expected.body().unwrap().as_bytes()
        );
        assert_eq!(
            request.body().unwrap().as_bytes().unwrap(),
            signer.0.lock().unwrap().as_slice()
        );
    }

    #[rstest]
    #[case::relative_url("not a url", "kept")]
    #[case::invalid_host("https://[", "kept")]
    #[case::invalid_port("https://u.test:invalid", "kept")]
    #[case::invalid_header("https://u.test/", "\u{7f}")]
    fn a_request_that_cannot_be_sent_fails_when_it_is_built(
        #[case] url: &str,
        #[case] header: &str,
    ) {
        assert!(
            reqwest::Client::new()
                .post(url)
                .header("x-caller", header)
                .build()
                .is_err()
        );
        assert!(matches!(
            json(url, &[("x-caller".into(), header.into())], &json!({}), None),
            Err(error) if error.is_request()
        ));
    }

    #[test]
    fn a_relative_http_request_is_the_callers_fault_and_never_reached_the_provider() {
        let request = http::Request::get("/private?api_key=secret")
            .body(Vec::<u8>::new())
            .unwrap();

        let error = from_http(request).unwrap_err();

        assert!(error.is_request());
        assert!(!error.may_have_reached_provider());
        let report = litellm_error::Report::new(&error).to_string();
        assert!(!report.contains("secret"), "{report}");
    }
}

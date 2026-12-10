//! OpenAI's Live endpoint, derived from the deployment's HTTP API base

use litellm_secret_value::SecretValue;
use url::Url;

use crate::{Error, ErrorDetail, base_llm::live::LiveUpstream};

const LIVE_PATH: &str = "/v1/live/sessions";

/// The Live endpoint on the host `api_base` names. Its path, query and fragment are replaced, and an HTTP scheme
/// becomes its WebSocket counterpart
pub fn openai_live_upstream(api_base: &str, api_key: &SecretValue) -> Result<LiveUpstream, Error> {
    let mut url = Url::parse(api_base)
        .map_err(|error| Error::InvalidRequest(ErrorDetail::invalid("api_base", error)))?;
    let scheme = match url.scheme() {
        "https" => Some("wss"),
        "http" => Some("ws"),
        _ => None,
    };
    if let Some(scheme) = scheme {
        url.set_scheme(scheme).map_err(|()| {
            Error::InvalidRequest(ErrorDetail::Expected {
                subject: "api_base",
                expected: "an http or https URL",
            })
        })?;
    }
    url.set_path(LIVE_PATH);
    url.set_query(None);
    url.set_fragment(None);
    Ok(LiveUpstream {
        url: SecretValue::new(url),
        headers: vec![(
            "Authorization".to_owned(),
            SecretValue::new(format!("Bearer {}", api_key.expose())),
        )],
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::default_base("https://api.openai.com/", "wss://api.openai.com/v1/live/sessions")]
    #[case::versioned_base(
        "https://api.openai.com/v1?x=1#f",
        "wss://api.openai.com/v1/live/sessions"
    )]
    #[case::plain_http_with_port("http://127.0.0.1:8080", "ws://127.0.0.1:8080/v1/live/sessions")]
    #[case::already_websocket("wss://gateway.example/v1", "wss://gateway.example/v1/live/sessions")]
    fn the_live_endpoint_sits_on_the_api_base_host(#[case] api_base: &str, #[case] url: &str) {
        let upstream = openai_live_upstream(api_base, &SecretValue::new("k")).expect("an upstream");
        assert_eq!(upstream.url.expose(), url);
    }

    #[rstest]
    fn the_key_is_sent_as_a_bearer_token() {
        let key = "credential-value";
        let upstream = openai_live_upstream("https://api.openai.com/", &SecretValue::new(key))
            .expect("an upstream");
        assert_eq!(
            upstream.headers,
            vec![(
                "Authorization".to_owned(),
                SecretValue::new(["Bearer", key].join(" "))
            )]
        );
    }

    #[rstest]
    fn an_api_base_without_a_scheme_is_refused() {
        assert!(
            openai_live_upstream("api.openai.com", &SecretValue::new("k"))
                .is_err_and(|error| error.is_request())
        );
    }
}

//! Where a Live session connects upstream, and the start frame it opens with there

use litellm_llms_types::formats::live::SessionStart;
use litellm_secret_value::SecretValue;
use url::Url;

use crate::{Error, ErrorDetail};

/// A provider's Live endpoint and the headers that authenticate to it. The URL can carry credentials, so it is
/// kept as a secret like the header values
#[derive(Clone, Debug, PartialEq)]
pub struct LiveUpstream {
    pub url: SecretValue,
    pub headers: Vec<(String, SecretValue)>,
}

impl LiveUpstream {
    /// The endpoint that joins a session already running upstream, such as one a browser started over WebRTC
    pub fn attach(&self, session_id: &str) -> Result<Self, Error> {
        let mut url = Url::parse(self.url.expose())
            .map_err(|error| Error::InvalidRequest(ErrorDetail::invalid("Live URL", error)))?;
        url.path_segments_mut()
            .map_err(|()| {
                Error::InvalidRequest(ErrorDetail::Expected {
                    subject: "Live URL",
                    expected: "a URL with a path",
                })
            })?
            .pop_if_empty()
            .extend([session_id, "attach"]);
        Ok(Self {
            url: SecretValue::new(url),
            headers: self.headers.clone(),
        })
    }
}

/// The client's start frame as the deployment's provider should get it, naming the deployment's model in place of
/// the name the client asked for
pub fn start_for_deployment(mut start: SessionStart, model: &str) -> SessionStart {
    model.clone_into(&mut start.session.model);
    start
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn upstream(url: &str) -> LiveUpstream {
        LiveUpstream {
            url: SecretValue::new(url),
            headers: vec![("api-key".to_owned(), SecretValue::new("credential-value"))],
        }
    }

    #[rstest]
    #[case::plain(
        "wss://api.example.com/v1/live/sessions",
        "sess_1",
        "wss://api.example.com/v1/live/sessions/sess_1/attach"
    )]
    #[case::trailing_slash(
        "wss://api.example.com/v1/live/sessions/",
        "sess_1",
        "wss://api.example.com/v1/live/sessions/sess_1/attach"
    )]
    #[case::reserved_characters(
        "wss://h/v1/live/sessions",
        "a?b/c",
        "wss://h/v1/live/sessions/a%3Fb%2Fc/attach"
    )]
    fn attaching_names_the_session_under_the_live_endpoint(
        #[case] url: &str,
        #[case] session_id: &str,
        #[case] attached: &str,
    ) {
        let attach = upstream(url).attach(session_id).expect("attaches");
        assert_eq!(attach.url.expose(), attached);
        assert_eq!(attach.headers, upstream(url).headers);
    }

    #[rstest]
    fn credentials_stay_out_of_debug_output() {
        let url = ["wss://user:", "credential-value", "@h/v1/live/sessions"].concat();
        let shown = format!("{:?}", upstream(&url));
        assert!(!shown.contains("credential-value"));
        assert!(shown.contains("[REDACTED]"));
    }

    #[rstest]
    fn the_deployment_model_replaces_the_requested_one_and_nothing_else() {
        let start = SessionStart::parse(
            r#"{"type":"session.start","event_id":"e","session":{"model":"my-alias","voice":"marin"}}"#,
        )
        .expect("a start frame");
        assert_eq!(
            serde_json::to_value(start_for_deployment(start, "gpt-live-1")).expect("serializes"),
            json!({"type": "session.start", "event_id": "e", "session": {"model": "gpt-live-1", "voice": "marin"}})
        );
    }
}

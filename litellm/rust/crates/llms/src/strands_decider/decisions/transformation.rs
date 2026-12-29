//! Strands Decider: System One on a plain host, or on an AgentCore runtime named by its ARN,
//! whose runtime errors come back inside a successful response

use std::sync::LazyLock;

use fancy_regex::Regex;
use percent_encoding::percent_decode_str;
use reqwest::header::HeaderMap;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use url::Url;

use litellm_auth_aws::aws_partition;
use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{DecisionsIRRequest, DecisionsIRResponse};
use litellm_python_compat::urllib::quote;

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, DecisionsResponseError, HostCredential, SentRequest,
    read_decisions_response, unversioned_url,
};

const SESSION_HEADER: &str = "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id";
const RESERVED_HEADER_PREFIXES: [&str; 2] = ["x-amzn-bedrock-agentcore-runtime-", "x-amz-"];

static RUNTIME_ARN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\Aarn:aws(?:-[a-z]+)*:bedrock-agentcore:(?P<region>[a-z0-9-]+):[0-9]{12}:runtime/[A-Za-z0-9_-]+\z",
    )
    .expect("constant AgentCore runtime ARN pattern")
});

pub struct StrandsDeciderDecisionsConfig;

pub const STRANDS_DECIDER_DECISIONS_CONFIG: StrandsDeciderDecisionsConfig =
    StrandsDeciderDecisionsConfig;

impl BaseDecisionsConfig for StrandsDeciderDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["STRANDS_DECIDER_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["STRANDS_DECIDER_API_BASE"]
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn host_credential(&self) -> Option<HostCredential> {
        Some(HostCredential::Signature)
    }

    fn needs_host_credential(&self, api_base: &str, _secrets: &dyn Lookup) -> bool {
        AgentCoreRuntime::from_arn(api_base).is_some()
    }

    fn get_complete_url(&self, api_base: &str, _model: &str) -> String {
        AgentCoreRuntime::from_arn(api_base).map_or_else(
            || unversioned_url(api_base, self.path()),
            |runtime| runtime.invocations_url(),
        )
    }

    fn sign_request(
        &self,
        headers: Vec<(String, String)>,
        api_base: &str,
    ) -> Vec<(String, String)> {
        let Some(runtime) = AgentCoreRuntime::from_arn(api_base) else {
            return headers;
        };
        let (dropped, kept): (Vec<_>, Vec<_>) = headers
            .into_iter()
            .partition(|(name, _)| is_reserved_header(name));
        if !dropped.is_empty() {
            let mut names: Vec<&str> = dropped.iter().map(|(name, _)| name.as_str()).collect();
            names.sort_unstable();
            tracing::warn!(
                "Strands Decider: not forwarding reserved AgentCore header(s) {names:?}"
            );
        }
        kept.into_iter()
            .chain([(SESSION_HEADER.to_owned(), runtime.default_session_id())])
            .collect()
    }

    fn transform_decisions_response(
        &self,
        sent: &SentRequest<'_>,
        _headers: &HeaderMap,
        body: &[u8],
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        if AgentCoreRuntime::invoked_by(sent.url).is_some()
            && let Some(error) = runtime_error(body)
        {
            return Err(DecisionsResponseError::Upstream {
                status: match error.code.as_str() {
                    "bad_request" | "invalid_request" => 400,
                    "loading" => 503,
                    _ => 500,
                },
                message: format!(
                    "Strands Decider runtime error '{}': {}",
                    error.code, error.message
                ),
            });
        }
        read_decisions_response(self, body, request)
    }
}

/// An AgentCore runtime a base names by its ARN
struct AgentCoreRuntime {
    arn: String,
    region: String,
}

impl AgentCoreRuntime {
    fn from_arn(api_base: &str) -> Option<Self> {
        let captures = RUNTIME_ARN.captures(api_base).ok()??;
        Some(Self {
            arn: api_base.to_owned(),
            region: captures.name("region")?.as_str().to_owned(),
        })
    }

    /// The runtime `url` invokes, when it is one's invocations URL
    fn invoked_by(url: &str) -> Option<Self> {
        let parsed = Url::parse(url).ok()?;
        let encoded = parsed
            .path()
            .strip_prefix("/runtimes/")?
            .strip_suffix("/invocations")?;
        if encoded.is_empty() || encoded.contains('/') {
            return None;
        }
        let runtime = Self::from_arn(&percent_decode_str(encoded).decode_utf8_lossy())?;
        (runtime.invocations_url() == url).then_some(runtime)
    }

    fn invocations_url(&self) -> String {
        let suffix = aws_partition(&self.region).dns_suffix;
        format!(
            "https://bedrock-agentcore.{}.{suffix}/runtimes/{}/invocations",
            self.region,
            quote(&self.arn, "")
        )
    }

    fn default_session_id(&self) -> String {
        format!(
            "litellm-decider-{}",
            hex::encode(Sha256::digest(self.arn.as_bytes()))
        )
    }
}

fn is_reserved_header(name: &str) -> bool {
    let lowered = name.to_ascii_lowercase();
    lowered == "host"
        || RESERVED_HEADER_PREFIXES
            .iter()
            .any(|prefix| lowered.starts_with(prefix))
}

#[derive(Deserialize)]
struct RuntimeError {
    code: String,
    #[serde(default)]
    message: String,
}

#[derive(Deserialize)]
struct RuntimeReply {
    #[serde(default)]
    error: Option<RuntimeError>,
    #[serde(default)]
    answers: Option<serde_json::Value>,
}

/// The error a runtime reports in place of answers
fn runtime_error(body: &[u8]) -> Option<RuntimeError> {
    let reply: RuntimeReply = serde_json::from_slice(body).ok()?;
    reply.answers.is_none().then_some(reply.error)?
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;

    use crate::base_llm::decisions::transformation::systemone_request_to_ir;

    const ARN: &str =
        "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/fake_decider-Ab12Cd34Ef";
    const INVOCATIONS: &str = "https://bedrock-agentcore.us-west-2.amazonaws.com/runtimes/arn%3Aaws%3Abedrock-agentcore%3Aus-west-2%3A123456789012%3Aruntime%2Ffake_decider-Ab12Cd34Ef/invocations";

    fn request() -> DecisionsIRRequest {
        systemone_request_to_ir(
            serde_json::from_value(serde_json::json!({
                "model": "decider",
                "state": "s",
                "questions": {"q": {"type": "noul", "instructions": "?"}},
            }))
            .unwrap(),
        )
    }

    fn headers(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[rstest]
    #[case::runtime(ARN, INVOCATIONS)]
    #[case::china_partition(
        "arn:aws-cn:bedrock-agentcore:cn-north-1:123456789012:runtime/x-1",
        "https://bedrock-agentcore.cn-north-1.amazonaws.com.cn/runtimes/arn%3Aaws-cn%3Abedrock-agentcore%3Acn-north-1%3A123456789012%3Aruntime%2Fx-1/invocations"
    )]
    #[case::plain_base(
        "https://decider.example.com/v1",
        "https://decider.example.com/v1/systemone"
    )]
    fn a_runtime_arn_is_invoked_on_agentcore(#[case] api_base: &str, #[case] url: &str) {
        assert_eq!(
            STRANDS_DECIDER_DECISIONS_CONFIG.get_complete_url(api_base, "decider"),
            url
        );
    }

    #[rstest]
    fn a_runtime_call_drops_reserved_headers_and_names_its_session() {
        let sent = STRANDS_DECIDER_DECISIONS_CONFIG.sign_request(
            headers(&[
                ("X-Amz-Date", "20300101T000000Z"),
                (SESSION_HEADER, "spoofed"),
                ("Host", "elsewhere"),
                ("X-Team", "fuzz"),
            ]),
            ARN,
        );

        assert_eq!(
            sent,
            headers(&[
                ("X-Team", "fuzz"),
                (
                    SESSION_HEADER,
                    "litellm-decider-d5ee091187c7bed47a580e157887fcbdf797e8f4cd25b14d42acb9c2054a3925"
                ),
            ])
        );
    }

    #[rstest]
    fn a_plain_base_sends_its_headers_unchanged() {
        let sent = STRANDS_DECIDER_DECISIONS_CONFIG.sign_request(
            headers(&[("X-Amz-Date", "1")]),
            "https://decider.example.com",
        );

        assert_eq!(sent, headers(&[("X-Amz-Date", "1")]));
    }

    #[rstest]
    #[case::bad_request("bad_request", 400)]
    #[case::invalid_request("invalid_request", 400)]
    #[case::loading("loading", 503)]
    #[case::other("crashed", 500)]
    fn a_runtime_error_keeps_the_status_it_stands_for(#[case] code: &str, #[case] status: u16) {
        let body = serde_json::json!({"error": {"code": code, "message": "nope"}}).to_string();

        let error = STRANDS_DECIDER_DECISIONS_CONFIG
            .transform_decisions_response(
                &SentRequest {
                    model: "decider",
                    url: INVOCATIONS,
                },
                &HeaderMap::new(),
                body.as_bytes(),
                &request(),
            )
            .unwrap_err();

        assert!(matches!(
            error,
            DecisionsResponseError::Upstream { status: got, message }
                if got == status && message == format!("Strands Decider runtime error '{code}': nope")
        ));
    }

    #[rstest]
    fn an_error_from_a_plain_base_is_an_unreadable_response() {
        let error = STRANDS_DECIDER_DECISIONS_CONFIG
            .transform_decisions_response(
                &SentRequest {
                    model: "decider",
                    url: "https://decider.example.com/v1/systemone",
                },
                &HeaderMap::new(),
                br#"{"error": {"code": "bad_request"}}"#,
                &request(),
            )
            .unwrap_err();

        assert!(matches!(error, DecisionsResponseError::Unreadable(_)));
    }
}

//! The APIs the Rust app serves, each told by the path a request is sent to, and what of a request
//! and of a deployment each one reads as Python does. A check whose rule differs between them asks
//! the request's [`Api`], so a rule one API needs never reaches another's requests.

use litellm_gateway_inference::{decisions, messages};
use litellm_llms_types::formats::messages::MessagesOptionalParams;
use litellm_python_compat::unicode::isspace;
use litellm_router_core::Deployment;
use serde_json::{Map, Value};

use crate::Gateway;

const MESSAGES_PATH: &str = "/v1/messages";
const MESSAGES_REQUIRED: [&str; 2] = ["model", "messages"];
/// The params beyond the typed ones that the router reads for every API.
const ROUTER_PARAMS: [&str; 2] = ["weight", "request_timeout"];
const DECISIONS_MODEL_INFO: [&str; 4] = [
    "supports_box_questions",
    "supports_audio_input",
    "supports_video_input",
    "supports_pdf_input",
];

/// The API a request is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
pub(in crate::admit) enum Api {
    /// `POST /v1/messages`.
    Messages,
    /// `POST /v1/decisions` or `/decisions`, the OpenAI Decisions format.
    Decisions,
    /// `POST /v1/systemone` or `/systemone`, the System One format.
    SystemOne,
}

impl Api {
    /// The API a request sent to `path` is written in, `None` for a path no Rust route serves.
    pub(in crate::admit) fn of(path: &str) -> Option<Self> {
        match path {
            MESSAGES_PATH => Some(Self::Messages),
            "/v1/decisions" | "/decisions" => Some(Self::Decisions),
            "/v1/systemone" | "/systemone" => Some(Self::SystemOne),
            _ => None,
        }
    }

    /// Whether the Rust route reads the body's `key` as Python does: a field of the request type or
    /// one of the call settings Python takes from the call's kwargs and never sends on.
    pub(in crate::admit) fn reads(self, key: &str) -> bool {
        match self {
            Self::Messages => {
                MESSAGES_REQUIRED.contains(&key)
                    || messages::REQUEST_SETTINGS.contains(&key)
                    || MessagesOptionalParams::fields().any(|name| name == key)
            }
            Self::Decisions => {
                decisions::OPENAI_FIELDS.contains(&key)
                    || decisions::PROVIDER_REQUEST_FIELDS.contains(&key)
                    || decisions::REQUEST_SETTINGS.contains(&key)
            }
            Self::SystemOne => {
                decisions::SYSTEMONE_FIELDS.contains(&key)
                    || decisions::PROVIDER_REQUEST_FIELDS.contains(&key)
                    || decisions::REQUEST_SETTINGS.contains(&key)
            }
        }
    }

    /// The query keys the Rust route reads as Python does: the `beta` an Anthropic SDK sends.
    pub(in crate::admit) const fn query_keys(self) -> &'static [&'static str] {
        match self {
            Self::Messages => &["beta"],
            Self::Decisions | Self::SystemOne => &[],
        }
    }

    /// The `model_info.mode` values a call of this API is served under as Python serves it. For
    /// Messages, `chat` and `completion` change neither where Python sends a Claude call nor how it
    /// prices it, while `responses` and `batch` reroute it, `embedding` holds a prompt to its
    /// window exactly in pre-call checks the Rust app does not port, and `image_generation` bills
    /// by the second. The Decisions route reads the mode itself, as Python's
    /// `decisions_media_flag` does, and serves the decision modes.
    pub(in crate::admit) const fn served_modes(self) -> &'static [&'static str] {
        match self {
            Self::Messages => &["chat", "completion"],
            Self::Decisions | Self::SystemOne => &["decisions", "evaluation"],
        }
    }

    /// The `model_info` keys the route reads as Python does, beyond the ones the router reads.
    /// Messages reads `base_model`, the model whose prices and context window the deployment
    /// takes. A Decisions deployment that names one is left to Python.
    pub(in crate::admit) const fn model_info(self) -> &'static [&'static str] {
        match self {
            Self::Messages => &["base_model"],
            Self::Decisions | Self::SystemOne => &DECISIONS_MODEL_INFO,
        }
    }

    /// Whether `litellm_params` holds `key` beyond its typed params, read by the router or the
    /// call as Python's are. A Messages call reads `base_model`, the model whose prices, context
    /// window and capabilities the deployment takes. A Decisions call reads the body params a
    /// deployment sets for every call and its `extra_headers`, and leaves a `base_model` deployment
    /// to Python.
    pub(in crate::admit) fn reads_param(self, key: &str) -> bool {
        ROUTER_PARAMS.contains(&key)
            || match self {
                Self::Messages => matches!(key, "additional_drop_params" | "base_model"),
                Self::Decisions | Self::SystemOne => {
                    decisions::DEPLOYMENT_BODY_PARAMS.contains(&key) || key == "extra_headers"
                }
            }
    }

    /// Whether the Rust route prices the call `fields` asks of `deployment`. A call it does not is
    /// left `Deferred`.
    pub(in crate::admit) fn prices(
        self,
        inference: &Gateway,
        deployment: &Deployment,
        fields: &Map<String, Value>,
    ) -> bool {
        match self {
            Self::Messages => inference.prices(deployment, fields),
            Self::Decisions | Self::SystemOne => inference.prices_decisions(deployment),
        }
    }

    /// The end user the body names to the proxy (`get_end_user_id_from_request_body`), trimmed of
    /// whitespace (`isspace`), and nobody when nothing is left. A Messages body names it in
    /// `metadata.user_id` and an OpenAI Decisions body in `safety_identifier`. Every other place
    /// the proxy reads an end user from is a key or a header an earlier check sends to Python.
    pub(in crate::admit) fn end_user_id(self, fields: &Map<String, Value>) -> Option<&str> {
        let named = match self {
            Self::Messages => fields.get("metadata")?.get("user_id")?,
            Self::Decisions => fields.get("safety_identifier")?,
            Self::SystemOne => return None,
        };
        Some(named.as_str()?.trim_matches(isspace)).filter(|end_user_id| !end_user_id.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::messages("/v1/messages", Some(Api::Messages))]
    #[case::decisions("/v1/decisions", Some(Api::Decisions))]
    #[case::bare_decisions("/decisions", Some(Api::Decisions))]
    #[case::systemone("/v1/systemone", Some(Api::SystemOne))]
    #[case::bare_systemone("/systemone", Some(Api::SystemOne))]
    #[case::extraction("/v1/extraction", None)]
    #[case::a_provider_route("/laya/v1/systemone", None)]
    #[case::a_trailing_slash("/v1/decisions/", None)]
    fn the_api_is_told_by_the_path(#[case] path: &str, #[case] api: Option<Api>) {
        assert_eq!(Api::of(path), api);
    }

    #[rstest]
    #[case::messages_metadata(Api::Messages, json!({"metadata": {"user_id": " eu-1\n"}}), Some("eu-1"))]
    #[case::messages_safety_identifier(Api::Messages, json!({"safety_identifier": "eu-1"}), None)]
    #[case::decisions_safety_identifier(Api::Decisions, json!({"safety_identifier": "\teu-1 "}), Some("eu-1"))]
    #[case::decisions_whitespace(Api::Decisions, json!({"safety_identifier": " "}), None)]
    #[case::decisions_metadata(Api::Decisions, json!({"metadata": {"user_id": "eu-1"}}), None)]
    #[case::systemone_safety_identifier(Api::SystemOne, json!({"safety_identifier": "eu-1"}), None)]
    fn each_api_names_its_end_user_where_its_body_does(
        #[case] api: Api,
        #[case] sent: Value,
        #[case] end_user: Option<&str>,
    ) {
        assert_eq!(api.end_user_id(sent.as_object().unwrap()), end_user);
    }
}

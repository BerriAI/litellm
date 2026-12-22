//! TypeSafe Decisions: the System One wire, taking images as assets only when the caller opts in
//! by header

use serde_json::Value;

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{DecisionsIRInput, DecisionsIRRequest};

use crate::base_llm::decisions::{
    message_assets::{IMAGE_MEDIA_TYPES, with_message_images_as_assets},
    transformation::{BaseDecisionsConfig, UnsupportedDecisionsRequest, ir_to_systemone_request},
};

const IMAGES_HEADER: &str = "typesafe-danger-zone-images";

pub struct TypeSafeDecisionsConfig;

pub const TYPESAFE_DECISIONS_CONFIG: TypeSafeDecisionsConfig = TypeSafeDecisionsConfig;

impl BaseDecisionsConfig for TypeSafeDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["TYPESAFE_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["TYPESAFE_API_BASE"]
    }

    fn image_media_types(&self) -> Option<&'static [&'static str]> {
        Some(IMAGE_MEDIA_TYPES)
    }

    fn inlines_remote_images(&self) -> bool {
        true
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("https://api.typesafe.ai".to_owned())
    }

    fn supports_images_in(&self, input: &DecisionsIRInput, headers: &[(String, String)]) -> bool {
        matches!(input, DecisionsIRInput::Messages(_)) && self.supports_assets(headers)
    }

    fn supports_assets(&self, headers: &[(String, String)]) -> bool {
        headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case(IMAGES_HEADER) && value.trim().eq_ignore_ascii_case("true")
        })
    }

    fn supports_box_questions(
        &self,
        deployment_flag: Option<bool>,
        in_catalog: bool,
        headers: &[(String, String)],
    ) -> bool {
        self.supports_assets(headers) && deployment_flag.unwrap_or(in_catalog)
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        Ok(serde_json::to_value(ir_to_systemone_request(
            model,
            &with_message_images_as_assets(request.clone()),
        ))
        .expect("System One requests serialize"))
    }
}

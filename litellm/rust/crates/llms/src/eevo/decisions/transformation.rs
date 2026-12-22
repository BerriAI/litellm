//! Eevo Decisions: the System One wire, with every image sent as a named asset

use serde_json::Value;

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::DecisionsIRRequest;

use crate::base_llm::decisions::{
    message_assets::{
        IMAGE_MEDIA_TYPES, with_message_images_as_assets, with_state_images_as_assets,
    },
    transformation::{BaseDecisionsConfig, UnsupportedDecisionsRequest, ir_to_systemone_request},
};

const DEFAULT_API_BASE: &str = "https://eevo.io/api";

pub struct EevoDecisionsConfig;

pub const EEVO_DECISIONS_CONFIG: EevoDecisionsConfig = EevoDecisionsConfig;

impl BaseDecisionsConfig for EevoDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["EEVO_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["EEVO_API_BASE"]
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn image_media_types(&self) -> Option<&'static [&'static str]> {
        Some(IMAGE_MEDIA_TYPES)
    }

    fn inlines_remote_images(&self) -> bool {
        true
    }

    fn sends_images_as_assets(&self) -> bool {
        true
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some(DEFAULT_API_BASE.to_owned())
    }

    fn supports_assets(&self, _headers: &[(String, String)]) -> bool {
        true
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        let request = with_state_images_as_assets(with_message_images_as_assets(request.clone()));
        Ok(
            serde_json::to_value(ir_to_systemone_request(model, &request))
                .expect("System One requests serialize"),
        )
    }
}

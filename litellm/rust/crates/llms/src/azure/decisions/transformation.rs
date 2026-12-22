//! Azure OpenAI Decisions: the OpenAI wire on the resource's `/openai/v1/decisions` route,
//! signed with an `api-key` header

use serde_json::Value;

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{DecisionsIRRequest, DecisionsIRResponse};

use crate::azure_ai::common_utils::AZURE_API_BASE_ENV;
use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, DecisionsResponseError, UnsupportedDecisionsRequest,
    api_key_header_environment,
};
use crate::openai::decisions::transformation::OPENAI_DECISIONS_CONFIG;
use crate::url_utils::add_path_to_api_base;

const DECISIONS_ROUTE: &str = "/openai/v1/decisions";
const API_KEY_HEADER: &str = "api-key";

pub struct AzureDecisionsConfig;

pub const AZURE_DECISIONS_CONFIG: AzureDecisionsConfig = AzureDecisionsConfig;

impl BaseDecisionsConfig for AzureDecisionsConfig {
    /// None, since Python prefers a deployment's own Entra credentials to an environment key, so it
    /// picks between them when it authenticates the call
    fn api_key_env(&self) -> &'static [&'static str] {
        &[]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &[AZURE_API_BASE_ENV]
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn supports_safety_identifier(&self) -> bool {
        OPENAI_DECISIONS_CONFIG.supports_safety_identifier()
    }

    fn safety_identifier_max_length(&self) -> Option<usize> {
        OPENAI_DECISIONS_CONFIG.safety_identifier_max_length()
    }

    fn supports_prompt_cache(&self) -> bool {
        OPENAI_DECISIONS_CONFIG.supports_prompt_cache()
    }

    fn supports_developer_and_system_messages(&self) -> bool {
        OPENAI_DECISIONS_CONFIG.supports_developer_and_system_messages()
    }

    fn supports_images(&self) -> bool {
        OPENAI_DECISIONS_CONFIG.supports_images()
    }

    fn supports_json_input(&self) -> bool {
        OPENAI_DECISIONS_CONFIG.supports_json_input()
    }

    fn supports_audio_input(&self, deployment_flag: Option<bool>, in_catalog: bool) -> bool {
        OPENAI_DECISIONS_CONFIG.supports_audio_input(deployment_flag, in_catalog)
    }

    fn supports_video_input(&self, deployment_flag: Option<bool>, in_catalog: bool) -> bool {
        OPENAI_DECISIONS_CONFIG.supports_video_input(deployment_flag, in_catalog)
    }

    fn supports_pdf_input(&self, deployment_flag: Option<bool>, in_catalog: bool) -> bool {
        OPENAI_DECISIONS_CONFIG.supports_pdf_input(deployment_flag, in_catalog)
    }

    fn mints_credential(&self, _api_base: &str, _secrets: &dyn Lookup) -> bool {
        true
    }

    fn validate_environment(
        &self,
        headers: &[(String, String)],
        api_key: Option<&str>,
    ) -> Vec<(String, String)> {
        api_key_header_environment(headers, API_KEY_HEADER, api_key)
    }

    fn get_complete_url(&self, api_base: &str, _model: &str) -> String {
        if api_base.contains(DECISIONS_ROUTE) {
            return url::Url::parse(api_base).map_or_else(|_| api_base.to_owned(), String::from);
        }
        add_path_to_api_base(api_base, DECISIONS_ROUTE)
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        OPENAI_DECISIONS_CONFIG.transform_decisions_request(model, request)
    }

    fn parse_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        OPENAI_DECISIONS_CONFIG.parse_response(payload, request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;

    fn headers(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[rstest]
    fn the_key_replaces_a_callers_api_key_and_authorization() {
        let sent = AZURE_DECISIONS_CONFIG.validate_environment(
            &headers(&[
                ("API-Key", "caller"),
                ("Authorization", "Bearer caller"),
                ("x-trace", "7"),
            ]),
            Some("azure-test-key"),
        );

        assert_eq!(
            sent,
            headers(&[
                ("x-trace", "7"),
                ("api-key", "azure-test-key"),
                ("Content-Type", "application/json"),
            ])
        );
    }

    #[rstest]
    #[case::resource(
        "https://r.openai.azure.com",
        "https://r.openai.azure.com/openai/v1/decisions"
    )]
    #[case::openai_path(
        "https://r.openai.azure.com/openai/",
        "https://r.openai.azure.com/openai/v1/decisions"
    )]
    #[case::full_route(
        "https://r.openai.azure.com/openai/v1/decisions?x=1",
        "https://r.openai.azure.com/openai/v1/decisions?x=1"
    )]
    fn the_url_is_the_resources_decisions_route(#[case] api_base: &str, #[case] url: &str) {
        assert_eq!(
            AZURE_DECISIONS_CONFIG.get_complete_url(api_base, "deployment"),
            url
        );
    }
}

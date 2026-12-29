use serde_json::Value;

use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, UnsupportedDecisionsRequest,
};
use crate::cloudflare::common_utils::{
    CLOUDFLARE_ACCOUNT_ID_ENV, CLOUDFLARE_MISSING_API_BASE_MESSAGE, unwrap_workers_ai_result,
    workers_ai_canonical_model, workers_ai_default_api_base, workers_ai_request_model,
    workers_ai_run_url,
};

const IMAGE_MEDIA_TYPES: &[&str] = &["image/png", "image/jpeg", "image/jpg", "image/webp"];

pub struct CloudflareDecisionsConfig;

pub const CLOUDFLARE_DECISIONS_CONFIG: CloudflareDecisionsConfig = CloudflareDecisionsConfig;

impl BaseDecisionsConfig for CloudflareDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["CLOUDFLARE_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["CLOUDFLARE_API_BASE"]
    }

    fn secret_names(&self) -> Vec<&'static str> {
        [
            self.api_key_env(),
            self.api_base_env(),
            &[CLOUDFLARE_ACCOUNT_ID_ENV],
        ]
        .concat()
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn max_images(&self) -> Option<usize> {
        Some(4)
    }

    fn max_image_bytes(&self) -> Option<usize> {
        Some(4 * 1024 * 1024)
    }

    fn max_total_image_bytes(&self) -> Option<usize> {
        Some(8 * 1024 * 1024)
    }

    fn image_media_types(&self) -> Option<&'static [&'static str]> {
        Some(IMAGE_MEDIA_TYPES)
    }

    fn inlines_remote_images(&self) -> bool {
        true
    }

    fn get_default_api_base(&self, secrets: &dyn Lookup) -> Option<String> {
        workers_ai_default_api_base(secrets)
    }

    fn missing_api_base_message(&self, _custom_llm_provider: &str) -> String {
        CLOUDFLARE_MISSING_API_BASE_MESSAGE.to_owned()
    }

    fn canonical_model(&self, model: &str) -> Result<String, UnsupportedDecisionsRequest> {
        Ok(workers_ai_canonical_model(model))
    }

    fn request_model<'a>(&self, model: &'a str) -> &'a str {
        workers_ai_request_model(model)
    }

    fn get_complete_url(&self, api_base: &str, model: &str) -> String {
        workers_ai_run_url(api_base, model)
    }

    fn unwrap_response(&self, payload: Value) -> Value {
        unwrap_workers_ai_result(payload)
    }
}

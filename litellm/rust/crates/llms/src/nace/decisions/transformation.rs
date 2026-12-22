//! Nace Decisions: the System One wire with inline images only, naming the LiteLLM client it
//! comes from

use serde_json::Value;

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{
    DecisionsIRInput, DecisionsIRRequest, DecisionsMedia,
};

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, UnsupportedDecisionsRequest, bearer_environment, ir_to_systemone_request,
    remote_image_urls,
};

const CLIENT_HEADER: &str = "X-Nace-Client";
const CLIENT_MAX_LENGTH: usize = 64;
const TEXT_ONLY_MODEL: &str = "drex-v2.0";
const IMAGE_MEDIA_TYPES: &[&str] = &["image/png", "image/jpeg", "image/jpg", "image/webp"];

pub struct NaceDecisionsConfig {
    supports_images: bool,
}

pub const NACE_DECISIONS_CONFIG: NaceDecisionsConfig = NaceDecisionsConfig {
    supports_images: true,
};

pub const NACE_TEXT_ONLY_DECISIONS_CONFIG: NaceDecisionsConfig = NaceDecisionsConfig {
    supports_images: false,
};

impl NaceDecisionsConfig {
    pub fn for_model(model: &str) -> &'static Self {
        if model == TEXT_ONLY_MODEL {
            &NACE_TEXT_ONLY_DECISIONS_CONFIG
        } else {
            &NACE_DECISIONS_CONFIG
        }
    }
}

impl BaseDecisionsConfig for NaceDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["NACE_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["NACE_API_BASE", "NACE_BASE_URL"]
    }

    fn supports_images(&self) -> bool {
        self.supports_images
    }

    fn max_images(&self) -> Option<usize> {
        Some(8)
    }

    fn image_media_types(&self) -> Option<&'static [&'static str]> {
        Some(IMAGE_MEDIA_TYPES)
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("https://console.nace.ai".to_owned())
    }

    fn validate_environment(
        &self,
        headers: &[(String, String)],
        api_key: Option<&str>,
    ) -> Vec<(String, String)> {
        let without_client: Vec<(String, String)> = headers
            .iter()
            .filter(|(name, _)| !name.eq_ignore_ascii_case(CLIENT_HEADER))
            .cloned()
            .collect();
        let mut sent = bearer_environment(&without_client, api_key);
        sent.push((CLIENT_HEADER.to_owned(), client_name()));
        sent
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        if !remote_image_urls(&request.input).is_empty() {
            return Err(UnsupportedDecisionsRequest {
                reason: "Nace requires inline base64 images or data URLs, not remote image URLs"
                    .to_owned(),
            });
        }
        let request = DecisionsIRRequest {
            input: with_images_as_data_urls(&request.input),
            ..request.clone()
        };
        Ok(
            serde_json::to_value(ir_to_systemone_request(model, &request))
                .expect("System One requests serialize"),
        )
    }
}

fn client_name() -> String {
    let version: String = env!("LITELLM_VERSION")
        .chars()
        .map(|character| match character {
            'A'..='Z' | 'a'..='z' | '0'..='9' | ' ' | '.' | '_' | '@' | '+' | '-' => character,
            _ => '-',
        })
        .collect();
    format!("litellm/{version}")
        .chars()
        .take(CLIENT_MAX_LENGTH)
        .collect()
}

fn with_images_as_data_urls(input: &DecisionsIRInput) -> DecisionsIRInput {
    match input {
        DecisionsIRInput::State { state, images } => DecisionsIRInput::State {
            state: state.clone(),
            images: images
                .iter()
                .map(|image| match image {
                    DecisionsMedia::Base64(media) => DecisionsMedia::Url(format!(
                        "data:{};base64,{}",
                        media.content_type, media.base64
                    )),
                    DecisionsMedia::Url(_) => image.clone(),
                })
                .collect(),
        },
        DecisionsIRInput::Messages(_) => input.clone(),
    }
}

//! TypeSafe Decisions: the System One wire, taking images as assets only when the caller opts in
//! by header

use indexmap::IndexMap;
use serde_json::Value;
use sha2::{Digest, Sha256};

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{
    DecisionsAsset, DecisionsAssetFormat, DecisionsAssetKind, DecisionsIRInput, DecisionsIRRequest,
    DecisionsJson, DecisionsMedia, OpenAIDecisionContent, OpenAIDecisionContentPart,
    OpenAIDecisionInputMessage,
};

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, UnsupportedDecisionsRequest, image_media_type, ir_to_systemone_request,
};

const IMAGES_HEADER: &str = "typesafe-danger-zone-images";
const IMAGE_MEDIA_TYPES: &[&str] = &["image/png", "image/jpeg", "image/jpg"];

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
            &with_images_as_assets(request),
        ))
        .expect("System One requests serialize"))
    }
}

fn image_reference(image_url: &str) -> String {
    let digest = hex::encode(Sha256::digest(image_url.as_bytes()));
    format!("image-{}", &digest[..32])
}

fn image_asset(image_url: &str) -> Option<DecisionsAsset> {
    let format = match image_media_type(&DecisionsMedia::Url(image_url.to_owned()))?.as_str() {
        "image/png" => DecisionsAssetFormat::Png,
        "image/jpeg" | "image/jpg" => DecisionsAssetFormat::Jpg,
        _ => return None,
    };
    let data = image_url.split_once(',').map_or("", |(_, data)| data);
    Some(DecisionsAsset {
        kind: Some(DecisionsAssetKind::Image),
        format,
        data_base64: data.replace('-', "+").replace('_', "/"),
    })
}

fn message_texts(message: &OpenAIDecisionInputMessage) -> Vec<String> {
    match &message.content {
        OpenAIDecisionContent::Text(text) => vec![text.clone()],
        OpenAIDecisionContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                OpenAIDecisionContentPart::InputText(part) => Some(part.text.clone()),
                OpenAIDecisionContentPart::InputImage(part) => {
                    Some(match image_asset(&part.image_url) {
                        Some(_) => image_reference(&part.image_url),
                        None => part.image_url.clone(),
                    })
                }
                OpenAIDecisionContentPart::InputJson(_) => None,
            })
            .collect(),
    }
}

fn message_assets(message: &OpenAIDecisionInputMessage) -> Vec<(String, DecisionsAsset)> {
    match &message.content {
        OpenAIDecisionContent::Text(_) => Vec::new(),
        OpenAIDecisionContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                OpenAIDecisionContentPart::InputImage(part) => Some((
                    image_reference(&part.image_url),
                    image_asset(&part.image_url)?,
                )),
                _ => None,
            })
            .collect(),
    }
}

fn with_images_as_assets(request: &DecisionsIRRequest) -> DecisionsIRRequest {
    let DecisionsIRInput::Messages(messages) = &request.input else {
        return request.clone();
    };
    let state = messages
        .iter()
        .flat_map(message_texts)
        .collect::<Vec<_>>()
        .join("\n\n");
    let assets: IndexMap<String, DecisionsAsset> = request
        .assets
        .clone()
        .into_iter()
        .chain(messages.iter().flat_map(message_assets))
        .collect();
    DecisionsIRRequest {
        input: DecisionsIRInput::State {
            state: DecisionsJson::Text(state),
            images: Vec::new(),
        },
        assets,
        ..request.clone()
    }
}

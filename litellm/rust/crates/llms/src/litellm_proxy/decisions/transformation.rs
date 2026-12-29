//! A hop to another LiteLLM proxy: the OpenAI wire for `/v1/decisions` and the System One wire
//! for `/v1/systemone`, each passing on `drop_params`, the media and the proxy's reported cost

use reqwest::header::HeaderMap;
use serde_json::{Map, Value, json};

use litellm_llms_types::formats::decisions::{
    DecisionsIRInput, DecisionsIRRequest, DecisionsIRResponse, OpenAIDecisionContent,
    OpenAIDecisionContentPart, OpenAIDecisionInputImage, OpenAIDecisionInputMessage,
    OpenAIDecisionRequest, OpenAIDecisionResponse, SystemOneRequest,
};

use crate::base_llm::decisions::transformation::{
    BaseDecisionsConfig, DecisionsResponseError, SentRequest, UnsupportedDecisionsRequest,
    ir_to_systemone_request, kept_image_positions, read_decisions_response,
};
use crate::bivia::decisions::transformation::BIVIA_DECISIONS_CONFIG;
use crate::openai::decisions::transformation::{
    OPENAI_DECISIONS_CONFIG, ir_to_openai_request, openai_request_json, openai_response_to_ir,
};

const COST_HEADER: &str = "x-litellm-response-cost";
const EVIDENCE_FIELDS: &[&str] = &["citations", "decision_id", "mode"];
const MISSING_API_BASE: &str =
    "api_base is required for the LiteLLM proxy, set api_base or LITELLM_PROXY_API_BASE";
const API_KEY_ENV: &[&str] = &["LITELLM_PROXY_API_KEY"];
const API_BASE_ENV: &[&str] = &["LITELLM_PROXY_API_BASE"];

pub struct LiteLlmProxyDecisionsConfig;

pub const LITELLM_PROXY_DECISIONS_CONFIG: LiteLlmProxyDecisionsConfig = LiteLlmProxyDecisionsConfig;

pub struct LiteLlmProxySystemOneConfig;

pub const LITELLM_PROXY_SYSTEMONE_CONFIG: LiteLlmProxySystemOneConfig = LiteLlmProxySystemOneConfig;

impl BaseDecisionsConfig for LiteLlmProxyDecisionsConfig {
    fn path(&self) -> &'static str {
        "/v1/decisions"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        API_KEY_ENV
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        API_BASE_ENV
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn supports_safety_identifier(&self) -> bool {
        true
    }

    fn safety_identifier_max_length(&self) -> Option<usize> {
        OPENAI_DECISIONS_CONFIG.safety_identifier_max_length()
    }

    fn supports_prompt_cache(&self) -> bool {
        true
    }

    fn supports_developer_and_system_messages(&self) -> bool {
        true
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn supports_json_input(&self) -> bool {
        true
    }

    fn openai_evidence_fields(&self) -> &'static [&'static str] {
        EVIDENCE_FIELDS
    }

    fn provider_request_fields(&self) -> &'static [&'static str] {
        BIVIA_DECISIONS_CONFIG.provider_request_fields()
    }

    fn confidence_optional(&self) -> bool {
        true
    }

    fn provider_reported_cost(&self, response: &DecisionsIRResponse) -> Option<f64> {
        response.reported_cost
    }

    fn missing_api_base_message(&self, _custom_llm_provider: &str) -> String {
        MISSING_API_BASE.to_owned()
    }

    fn supports_box_questions(
        &self,
        deployment_flag: Option<bool>,
        _in_catalog: bool,
        _headers: &[(String, String)],
    ) -> bool {
        allowed_unless_turned_off(deployment_flag)
    }

    fn supports_audio_input(&self, deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        allowed_unless_turned_off(deployment_flag)
    }

    fn supports_video_input(&self, deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        allowed_unless_turned_off(deployment_flag)
    }

    fn supports_pdf_input(&self, deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        allowed_unless_turned_off(deployment_flag)
    }

    fn systemone_config(&self) -> Option<&'static dyn BaseDecisionsConfig> {
        Some(&LITELLM_PROXY_SYSTEMONE_CONFIG)
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        let without_media = DecisionsIRRequest {
            input: with_dropped_image_parts(request),
            audio: Vec::new(),
            videos: Vec::new(),
            documents: Vec::new(),
            ..request.clone()
        };
        Ok(openai_request_json(OpenAIDecisionRequest {
            audio: request.audio.clone(),
            videos: request.videos.clone(),
            documents: (!request.documents.is_empty()).then(|| json!(request.documents)),
            extra: hop_fields(request),
            ..ir_to_openai_request(self.request_model(model), &without_media)?
        }))
    }

    fn parse_response(
        &self,
        payload: Value,
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        let mut response: OpenAIDecisionResponse = serde_json::from_value(payload)?;
        let extra = std::mem::take(&mut response.extra);
        Ok(DecisionsIRResponse {
            extra,
            ..openai_response_to_ir(response, request)?
        })
    }

    fn transform_decisions_response(
        &self,
        _sent: &SentRequest<'_>,
        headers: &HeaderMap,
        body: &[u8],
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        read_with_reported_cost(self, headers, body, request)
    }
}

impl BaseDecisionsConfig for LiteLlmProxySystemOneConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        API_KEY_ENV
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        API_BASE_ENV
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn supports_safety_identifier(&self) -> bool {
        true
    }

    fn safety_identifier_max_length(&self) -> Option<usize> {
        OPENAI_DECISIONS_CONFIG.safety_identifier_max_length()
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn provider_request_fields(&self) -> &'static [&'static str] {
        BIVIA_DECISIONS_CONFIG.provider_request_fields()
    }

    fn confidence_optional(&self) -> bool {
        true
    }

    fn provider_reported_cost(&self, response: &DecisionsIRResponse) -> Option<f64> {
        response.reported_cost
    }

    fn missing_api_base_message(&self, _custom_llm_provider: &str) -> String {
        MISSING_API_BASE.to_owned()
    }

    fn supports_assets(&self, _headers: &[(String, String)]) -> bool {
        true
    }

    fn supports_box_questions(
        &self,
        deployment_flag: Option<bool>,
        _in_catalog: bool,
        _headers: &[(String, String)],
    ) -> bool {
        allowed_unless_turned_off(deployment_flag)
    }

    fn supports_audio_input(&self, deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        allowed_unless_turned_off(deployment_flag)
    }

    fn supports_video_input(&self, deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        allowed_unless_turned_off(deployment_flag)
    }

    fn supports_pdf_input(&self, deployment_flag: Option<bool>, _in_catalog: bool) -> bool {
        allowed_unless_turned_off(deployment_flag)
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        let body = ir_to_systemone_request(self.request_model(model), request);
        let safety_identifier = request
            .safety_identifier
            .clone()
            .map(|identifier| ("safety_identifier".to_owned(), Value::String(identifier)));
        let mut hop = serde_json::to_value(SystemOneRequest {
            extra: body
                .extra
                .into_iter()
                .chain(safety_identifier)
                .chain(hop_fields(request))
                .collect(),
            ..body
        })
        .expect("System One requests serialize");
        if let Some(images) = hop.get_mut("images").and_then(Value::as_array_mut) {
            *images = std::mem::take(images)
                .into_iter()
                .zip(dropped_around_each_image(request))
                .flat_map(|(image, dropped)| between_slots(image, dropped, Value::Null))
                .collect();
        }
        Ok(hop)
    }

    fn transform_decisions_response(
        &self,
        _sent: &SentRequest<'_>,
        headers: &HeaderMap,
        body: &[u8],
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        read_with_reported_cost(self, headers, body, request)
    }
}

fn allowed_unless_turned_off(deployment_flag: Option<bool>) -> bool {
    deployment_flag != Some(false)
}

fn hop_fields(request: &DecisionsIRRequest) -> Map<String, Value> {
    let drop_params = request
        .drop_params
        .then(|| ("drop_params".to_owned(), Value::Bool(true)));
    request
        .provider_fields
        .clone()
        .into_iter()
        .chain(drop_params)
        .collect()
}

/// How many dropped images were given before each kept one, and after the last one. A hop that
/// passes on `drop_params` fills their places, so the proxy behind drops them again and names the
/// others by the same positions
fn dropped_around_each_image(request: &DecisionsIRRequest) -> Vec<(usize, usize)> {
    let kept = kept_image_positions(request);
    if !request.drop_params {
        return vec![(0, 0); kept.len()];
    }
    let total = kept.len() + request.dropped_image_positions.len();
    let last = kept.len().saturating_sub(1);
    kept.iter()
        .enumerate()
        .map(|(index, position)| {
            let previous = index.checked_sub(1).map_or(0, |index| kept[index]);
            let after = if index == last { total - position } else { 0 };
            (position - previous - 1, after)
        })
        .collect()
}

fn between_slots<T: Clone>(
    item: T,
    (before, after): (usize, usize),
    slot: T,
) -> impl Iterator<Item = T> {
    std::iter::repeat_n(slot.clone(), before)
        .chain([item])
        .chain(std::iter::repeat_n(slot, after))
}

fn with_dropped_image_parts(request: &DecisionsIRRequest) -> DecisionsIRInput {
    let DecisionsIRInput::Messages(messages) = &request.input else {
        return request.input.clone();
    };
    let dropped_part = OpenAIDecisionContentPart::InputImage(OpenAIDecisionInputImage {
        image_url: String::new(),
        detail: None,
        prompt_cache_breakpoint: None,
    });
    let mut dropped = dropped_around_each_image(request).into_iter();
    let mut slotted = |part: &OpenAIDecisionContentPart| {
        let around = match part {
            OpenAIDecisionContentPart::InputImage(_) => dropped.next().unwrap_or_default(),
            _ => (0, 0),
        };
        between_slots(part.clone(), around, dropped_part.clone())
    };
    DecisionsIRInput::Messages(
        messages
            .iter()
            .map(|message| match &message.content {
                OpenAIDecisionContent::Text(_) => message.clone(),
                OpenAIDecisionContent::Parts(parts) => OpenAIDecisionInputMessage {
                    content: OpenAIDecisionContent::Parts(
                        parts.iter().flat_map(&mut slotted).collect(),
                    ),
                    ..message.clone()
                },
            })
            .collect(),
    )
}

fn read_with_reported_cost(
    config: &dyn BaseDecisionsConfig,
    headers: &HeaderMap,
    body: &[u8],
    request: &DecisionsIRRequest,
) -> Result<DecisionsIRResponse, DecisionsResponseError> {
    Ok(DecisionsIRResponse {
        reported_cost: response_cost(headers),
        ..read_decisions_response(config, body, request)?
    })
}

fn response_cost(headers: &HeaderMap) -> Option<f64> {
    headers.get(COST_HEADER)?.to_str().ok()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    use reqwest::header::HeaderValue;
    use rstest::{fixture, rstest};
    use serde_json::json;

    use crate::base_llm::decisions::transformation::systemone_request_to_ir;

    #[fixture]
    fn request() -> DecisionsIRRequest {
        DecisionsIRRequest {
            drop_params: true,
            safety_identifier: Some("user-1".to_owned()),
            ..systemone_request_to_ir(
                serde_json::from_value(json!({
                    "model": "ignored",
                    "state": "s",
                    "audio": ["data:audio/wav;base64,AAAA"],
                    "questions": {"spam": {"type": "noul", "instructions": "Spam?"}},
                }))
                .unwrap(),
            )
        }
    }

    #[rstest]
    fn the_openai_hop_passes_on_media_and_drop_params(request: DecisionsIRRequest) {
        let body = LITELLM_PROXY_DECISIONS_CONFIG
            .transform_decisions_request("m", &request)
            .unwrap();

        assert_eq!(
            body,
            json!({
                "model": "m",
                "input": "s",
                "questions": [{"type": "predicate", "name": "spam", "instructions": "Spam?"}],
                "safety_identifier": "user-1",
                "audio": ["data:audio/wav;base64,AAAA"],
                "drop_params": true,
            })
        );
    }

    #[rstest]
    fn the_system_one_hop_passes_on_safety_identifier_and_drop_params(request: DecisionsIRRequest) {
        let body = LITELLM_PROXY_SYSTEMONE_CONFIG
            .transform_decisions_request("m", &request)
            .unwrap();

        assert_eq!(
            serde_json::to_string(&body).unwrap(),
            r#"{"model":"m","state":"s","audio":["data:audio/wav;base64,AAAA"],"questions":{"spam":{"type":"noul","instructions":"Spam?"}},"safety_identifier":"user-1","drop_params":true}"#
        );
    }

    #[rstest]
    #[case::number("0.25", Some(0.25))]
    #[case::not_a_number("free", None)]
    fn the_proxys_cost_header_is_the_reported_cost(
        request: DecisionsIRRequest,
        #[case] header: &'static str,
        #[case] cost: Option<f64>,
    ) {
        let headers = HeaderMap::from_iter([(
            reqwest::header::HeaderName::from_static(COST_HEADER),
            HeaderValue::from_static(header),
        )]);

        let response = LITELLM_PROXY_SYSTEMONE_CONFIG
            .transform_decisions_response(
                &SentRequest::default(),
                &headers,
                br#"{"answers": {"spam": {"type": "noul", "noul": 0.1}}}"#,
                &request,
            )
            .unwrap();

        assert_eq!(
            LITELLM_PROXY_SYSTEMONE_CONFIG.provider_reported_cost(&response),
            cost
        );
    }

    #[rstest]
    fn the_openai_hop_keeps_the_proxys_extra_fields(request: DecisionsIRRequest) {
        let response = LITELLM_PROXY_DECISIONS_CONFIG
            .transform_decisions_response(
                &SentRequest::default(),
                &HeaderMap::new(),
                br#"{"model": "m", "answers": [{"type": "predicate", "name": "spam", "probability": 0.1}], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}, "citations": ["a"]}"#,
                &request,
            )
            .unwrap();

        assert_eq!(response.extra.get("citations"), Some(&json!(["a"])));
    }

    #[rstest]
    #[case::passed_on(true, json!([null, "a", null, "b"]))]
    #[case::not_the_callers(false, json!(["a", "b"]))]
    fn the_system_one_hop_marks_dropped_images_only_with_drop_params(
        #[case] drop_params: bool,
        #[case] images: Value,
    ) {
        let request = DecisionsIRRequest {
            drop_params,
            dropped_image_positions: [1, 3].into(),
            ..systemone_request_to_ir(
                serde_json::from_value(json!({
                    "model": "ignored",
                    "state": "s",
                    "images": ["a", "b"],
                    "questions": {},
                }))
                .unwrap(),
            )
        };

        let body = LITELLM_PROXY_SYSTEMONE_CONFIG
            .transform_decisions_request("m", &request)
            .unwrap();

        assert_eq!(body["images"], images);
    }
}

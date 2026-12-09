use std::collections::BTreeMap;

use axum::{
    Json,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use litellm_auth::InputSource;
use litellm_inference_ocr::{
    OcrRoute,
    types::{LiteLLMOcrRequest, OcrConnectionInputs, OcrDocumentInput},
};
use litellm_llms::base_llm::ocr::transformation::decode_request_value;
use litellm_llms_types::formats::{chat_completions::ChatCompletionsUsage, ocr::OcrDocument};
use litellm_router_core::{Attempt, Op};
use serde_json::{Map, Value};

use crate::{
    CallType, Checked, Error,
    error::ErrorFormat,
    model_restamp::ReportedModel,
    record::Recorder,
    request::{InferenceBody, Upload},
    routing::{self, Host, Prompt, RouteAttempt},
    serve::{self, Endpoint},
    stream_event::Counts,
};

pub(crate) async fn create<H: Host>(Checked { call, body }: Checked<H, InferenceBody>) -> Response {
    let (body, upload) = match body {
        Ok(InferenceBody { fields, upload }) => (Ok(fields), upload),
        Err(error) => (Err(error), None),
    };
    serve::run(&call, body, |body| {
        Ok(OcrAttempt::new(
            &call.gateway.ocr,
            &call.headers,
            upload,
            body,
            call.gateway.ocr_body_fields_as_request,
        ))
    })
    .await
}

struct OcrAttempt<'a> {
    route: &'a OcrRoute,
    upload: Option<Upload>,
    document: Value,
    options: Map<String, Value>,
    body_fields_as_request: bool,
}

impl<'a> OcrAttempt<'a> {
    fn new(
        route: &'a OcrRoute,
        headers: &HeaderMap,
        upload: Option<Upload>,
        body: Map<String, Value>,
        body_fields_as_request: bool,
    ) -> Self {
        let header_format = headers
            .get("x-req-format")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let document = body.get("document").cloned().unwrap_or_default();
        let format = body
            .get("req_format")
            .filter(|value| !value.is_null())
            .cloned()
            .or_else(|| header_format.map(Value::String));
        let format = format.map(|value| match value {
            Value::String(value) => Value::String(value.trim().to_ascii_lowercase()),
            value => value,
        });
        let options = body
            .into_iter()
            .filter(|(name, _)| !matches!(name.as_str(), "model" | "document" | "req_format"))
            .chain(format.map(|value| ("req_format".into(), value)))
            .collect();
        Self {
            route,
            upload,
            document,
            options,
            body_fields_as_request,
        }
    }
}

impl Endpoint for OcrAttempt<'_> {
    const CALL_TYPE: CallType = CallType::Aocr;
    const OP: Op = Op::OCR;
    const PATH: &'static str = "/ocr";
    const ERRORS: ErrorFormat = ErrorFormat::OpenAi;

    /// OCR counts pages, not tokens.
    fn usage(_counts: Counts) -> Option<ChatCompletionsUsage> {
        None
    }

    /// The `id` an OCR answer names, as Python's `get_spend_logs_id` reads `response_obj["id"]`.
    fn response_id(output: &Self::Output) -> Option<String> {
        output.get("id").and_then(Value::as_str).map(str::to_owned)
    }

    fn is_streaming(_: &Map<String, Value>) -> bool {
        false
    }

    fn render(output: Value, _reported: ReportedModel<'_>) -> Result<Response, Error> {
        Ok(Json(output).into_response())
    }
}

impl RouteAttempt for OcrAttempt<'_> {
    type Output = Value;

    fn prompt(&self) -> Option<Prompt<'_>> {
        None
    }

    async fn run(&self, attempt: &Attempt) -> Result<Value, Error> {
        let deployment = &attempt.deployment;
        let document = match &self.upload {
            Some(upload) => OcrDocumentInput::Bytes {
                bytes: upload.bytes.clone(),
                file_name: upload.file_name.clone(),
                mime_type: upload.mime_type.clone(),
            },
            None => decode_request_value::<OcrDocument>(self.document.clone(), "document")?.into(),
        };
        let input_sources = request_input_sources(
            &self.options,
            attempt.params.as_deref(),
            self.body_fields_as_request,
        );
        let call = LiteLLMOcrRequest::from_inputs(
            deployment.params.model.clone(),
            document,
            deployment.params.custom_llm_provider.as_deref(),
            routing::attempt_body(&self.options, attempt).into(),
            OcrConnectionInputs {
                api_key: deployment.params.api_key.clone(),
                api_base: deployment.params.api_base.clone(),
                timeout: routing::timeout(
                    deployment,
                    attempt.timeout,
                    <Self as Endpoint>::is_streaming(&self.options),
                    None,
                ),
                input_sources,
                ..Default::default()
            },
        )?;
        let response = self.route.execute(call, &Recorder, None).await?;
        Ok(match response.provider_native_response {
            Some(native) => Value::Object(native),
            None => response.into_json(),
        })
    }

    /// Nothing: Python's router reads no `usage` off an OCR response.
    fn counts(_output: &Value) -> Option<Counts> {
        None
    }
}

fn request_input_sources(
    options: &Map<String, Value>,
    attempt_params: Option<&Map<String, Value>>,
    body_fields_as_request: bool,
) -> BTreeMap<String, InputSource> {
    options
        .keys()
        .filter(|name| {
            body_fields_as_request
                && !matches!(name.as_str(), "api_key" | "api_base" | "extra_headers")
                && !attempt_params.is_some_and(|params| params.contains_key(name.as_str()))
        })
        .map(|name| (name.clone(), InputSource::Request))
        .collect()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::no_stream_flag(json!({"model": "ocr"}))]
    #[case::a_stream_flag(json!({"model": "ocr", "stream": true}))]
    fn an_ocr_call_always_runs_under_the_unary_timeout(#[case] body: Value) {
        let body: Map<String, Value> = serde_json::from_value(body).unwrap();
        assert!(!<OcrAttempt<'_> as Endpoint>::is_streaming(&body));
    }

    #[rstest]
    #[case::caller_field_tagged(
        json!({"vertex_credentials": "/etc/passwd", "api_key": "k"}),
        None,
        true,
        &["vertex_credentials"],
    )]
    #[case::fallback_override_untagged(
        json!({"vertex_credentials": null, "vertex_project": "caller-proj"}),
        Some(json!({"vertex_credentials": "/var/secrets/gcp.json"})),
        true,
        &["vertex_project"],
    )]
    #[case::opt_out_tags_nothing(
        json!({"vertex_credentials": "/etc/passwd"}),
        None,
        false,
        &[],
    )]
    fn request_input_sources_tracks_caller_fields_except_fallback_overrides(
        #[case] options: Value,
        #[case] attempt_params: Option<Value>,
        #[case] body_fields_as_request: bool,
        #[case] expected_keys: &[&str],
    ) {
        let options: Map<String, Value> = serde_json::from_value(options).unwrap();
        let attempt_params: Option<Map<String, Value>> =
            attempt_params.map(|v| serde_json::from_value(v).unwrap());
        let sources =
            request_input_sources(&options, attempt_params.as_ref(), body_fields_as_request);
        let expected: BTreeMap<String, InputSource> = expected_keys
            .iter()
            .map(|k| ((*k).to_string(), InputSource::Request))
            .collect();
        assert_eq!(sources, expected);
    }
}

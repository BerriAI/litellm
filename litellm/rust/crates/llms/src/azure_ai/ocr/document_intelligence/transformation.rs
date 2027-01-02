use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use base64::{Engine, engine::general_purpose::STANDARD};
use litellm_auth::{InputSource, Sourced};
use litellm_auth_azure::{AzureAuthInputs, SECRET_NAMES as AZURE_AUTH_SECRET_NAMES};
use litellm_core_utils::{call_arguments::CallArguments, url_utils::ApiUrl};
use litellm_llms_types::serde_compat::FiniteF64;
use litellm_python_compat::pydantic::ValidatedI64;
use reqwest::Url;
use serde::{Deserialize, Serialize, de::IgnoredAny};
use serde_json::{Map, Value};
use serde_with::{DefaultOnError, serde_as};
use tokio::time::Instant;

use crate::base_llm::ocr::{
    document::InlineDocument,
    error::{Error, PagesFault, PollUrl},
    handler::{CallHooks, OcrClient, read_json_response},
    settings::OcrSettings,
    transformation::{
        BaseOcrConfig, DROP_PARAMS_PARAM, DecodedOcrResponse, OCR_INLINE_MAX_BYTES,
        OCR_POLL_RETRY_SECS, OcrConnection, OcrCredentialInputs, OcrResponseContext,
        PreparedOcrRequest, ResolvedOcrCredentials, decode_and_normalize_response, decode_response,
        drop_if_invalid, drops_unsupported_params, response_format,
    },
};
use litellm_llms_types::formats::ocr::{
    LiteLLMOcrResponse, OcrDocument, OcrPage, OcrPageDimensions, OcrResponseFormat, OcrUsageInfo,
};

const AZURE_DI_SUBSCRIPTION_HEADER: &str = "Ocp-Apim-Subscription-Key";
const AZURE_DI_DEFAULT_WIDTH: f64 = 8.5;
const AZURE_DI_DEFAULT_HEIGHT: f64 = 11.0;

const AZURE_DI_API_KEY_ENV: &str = "AZURE_DOCUMENT_INTELLIGENCE_API_KEY";
const AZURE_DI_ENDPOINT_ENV: &str = "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT";
const OUTPUT_CONTENT_FORMAT_PARAM: &str = "outputContentFormat";
const OUTPUT_CONTENT_FORMAT_ALIAS: &str = "output_content_format";
const PAGES_PARAM: &str = "pages";
const FEATURES_PARAM: &str = "features";
const LOCALE_PARAM: &str = "locale";
const QUERY_FIELDS_PARAM: &str = "queryFields";
const QUERY_FIELDS_FEATURE: &str = "queryFields";
const PAGE_PRICED_ADD_ON_FEATURES: [&str; 3] = ["ocrHighResolution", "formulas", "styleFont"];
const OUTPUT_PARAM: &str = "output";
const EXTRA_BODY_PARAM: &str = "extra_body";
const STRING_INDEX_TYPE_FIELD: &str = "stringIndexType";
const LAYOUT_MODEL_ID: &str = "prebuilt-layout";
const CONTRACT_MODEL_ID: &str = "prebuilt-contract";
const UNRETURNABLE_OUTPUT_REASON: &str =
    "LiteLLM does not return the analyze result id that Azure serves figures and PDFs from";
const UNSLICEABLE_INDEX_TYPE_REASON: &str = "LiteLLM splits prebuilt-layout markdown into pages only with unicodeCodePoint or utf16CodeUnit offsets";
const STRING_INDEX_TYPE_REASON: &str = "expected textElements, unicodeCodePoint or utf16CodeUnit";
const LOCALE_REASON: &str = "expected one locale such as en-US";
const QUERY_FIELDS_REASON: &str = "expected a list of non-empty field names";

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    strum::EnumString,
    strum::IntoStaticStr,
    strum::Display,
    strum::VariantArray,
    serde_with::SerializeDisplay,
)]
#[strum(ascii_case_insensitive)]
pub enum OutputContentFormat {
    #[strum(serialize = "text")]
    Text,
    #[strum(serialize = "markdown")]
    Markdown,
}

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    strum::EnumString,
    strum::IntoStaticStr,
    strum::Display,
    strum::VariantArray,
    serde_with::SerializeDisplay,
)]
#[strum(ascii_case_insensitive)]
pub enum StringIndexType {
    #[strum(serialize = "textElements")]
    TextElements,
    #[strum(serialize = "unicodeCodePoint")]
    UnicodeCodePoint,
    #[strum(serialize = "utf16CodeUnit")]
    Utf16CodeUnit,
}

impl StringIndexType {
    fn code_unit_width(self) -> Option<fn(char) -> usize> {
        match self {
            Self::UnicodeCodePoint => Some(|_| 1),
            Self::Utf16CodeUnit => Some(char::len_utf16),
            Self::TextElements => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DocumentIntelligenceParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pages: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub features: Option<String>,
    #[serde(
        rename = "outputContentFormat",
        skip_serializing_if = "Option::is_none"
    )]
    pub output_content_format: Option<OutputContentFormat>,
    #[serde(rename = "stringIndexType", skip_serializing_if = "Option::is_none")]
    pub string_index_type: Option<StringIndexType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
    #[serde(rename = "queryFields", skip_serializing_if = "Option::is_none")]
    pub query_fields: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DocumentIntelligenceRequest {
    UrlSource {
        #[serde(rename = "urlSource")]
        url_source: String,
    },
    Base64Source {
        #[serde(rename = "base64Source")]
        base64_source: String,
    },
}

#[derive(
    Clone, Debug, PartialEq, strum::EnumString, strum::Display, serde_with::DeserializeFromStr,
)]
enum OperationStatus {
    #[strum(serialize = "succeeded")]
    Succeeded,
    #[strum(serialize = "running")]
    Running,
    #[strum(serialize = "notStarted")]
    NotStarted,
    #[strum(serialize = "failed")]
    Failed,
    #[strum(default, transparent)]
    Unknown(String),
}

#[derive(Clone, Debug, Deserialize)]
pub struct AzureDocumentIntelligenceOperation {
    status: Option<OperationStatus>,
    #[serde(rename = "analyzeResult")]
    analyze_result: Option<AzureDocumentIntelligenceAnalyzeResult>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct AzureDocumentIntelligenceAnalyzeResult {
    pub content: Option<String>,
    #[serde(rename = "contentFormat")]
    pub content_format: Option<String>,
    #[serde(rename = "stringIndexType")]
    pub string_index_type: Option<String>,
    #[serde(default)]
    pub pages: Vec<AzureDocumentIntelligencePage>,
    pub tables: Option<Vec<Map<String, Value>>>,
    #[serde(rename = "keyValuePairs")]
    pub key_value_pairs: Option<Vec<Map<String, Value>>>,
    #[serde(default)]
    pub documents: Vec<IgnoredAny>,
}

#[serde_as]
#[derive(Clone, Debug, Deserialize)]
struct AzureDocumentIntelligencePage {
    #[serde(rename = "pageNumber")]
    #[serde_as(deserialize_as = "Option<ValidatedI64>")]
    pub page_number: Option<i64>,
    #[serde_as(deserialize_as = "Option<FiniteF64>")]
    pub width: Option<f64>,
    #[serde_as(deserialize_as = "Option<FiniteF64>")]
    pub height: Option<f64>,
    pub unit: Option<String>,
    #[serde(default)]
    pub lines: Vec<AzureDocumentIntelligenceLine>,
    #[serde(default)]
    #[serde_as(deserialize_as = "DefaultOnError")]
    pub spans: Option<Vec<AzureDocumentIntelligenceSpan>>,
}

#[derive(Clone, Debug, Deserialize)]
struct AzureDocumentIntelligenceLine {
    pub content: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct AzureDocumentIntelligenceSpan {
    pub offset: usize,
    pub length: usize,
}

impl AzureDocumentIntelligenceSpan {
    fn end(&self) -> usize {
        self.offset.saturating_add(self.length)
    }
}

#[derive(Clone, Debug)]
pub struct AzureDocumentIntelligenceOcrConfig;

impl BaseOcrConfig for AzureDocumentIntelligenceOcrConfig {
    type OcrParams = DocumentIntelligenceParams;
    type ProviderRequest = DocumentIntelligenceRequest;
    type Environment = Vec<(String, String)>;

    fn get_supported_ocr_params(&self, _model: &str) -> &'static [&'static str] {
        &[
            "pages",
            "features",
            OUTPUT_CONTENT_FORMAT_PARAM,
            OUTPUT_CONTENT_FORMAT_ALIAS,
            LOCALE_PARAM,
            QUERY_FIELDS_PARAM,
            STRING_INDEX_TYPE_FIELD,
            OUTPUT_PARAM,
            "req_format",
            DROP_PARAMS_PARAM,
        ]
    }

    fn get_api_key_env_var(&self) -> Option<&'static str> {
        Some(AZURE_DI_API_KEY_ENV)
    }

    fn secret_names(&self) -> Vec<&'static str> {
        [
            [AZURE_DI_API_KEY_ENV, AZURE_DI_ENDPOINT_ENV].as_slice(),
            AZURE_AUTH_SECRET_NAMES,
        ]
        .into_iter()
        .flatten()
        .copied()
        .collect()
    }

    fn resolve_connection_params(&self, inputs: OcrCredentialInputs) -> ResolvedOcrCredentials {
        ResolvedOcrCredentials {
            api_key: inputs.api_key.and_then(|key| {
                inputs
                    .dynamic_api_key
                    .filter(|value| !value.value().expose().is_empty())
                    .or(Some(key))
            }),
            api_base: inputs.api_base.and_then(|base| {
                inputs
                    .dynamic_api_base
                    .filter(|value| !value.value().is_empty())
                    .or(Some(base))
            }),
        }
    }

    fn map_ocr_params(
        &self,
        non_default_params: &CallArguments,
        model: &str,
    ) -> Result<DocumentIntelligenceParams, Error> {
        reject_unreturnable_output(non_default_params)?;
        let output_content_format = resolve_query_option(
            non_default_params,
            OUTPUT_CONTENT_FORMAT_PARAM,
            parse_optional_output_content_format,
            requested_output_content_format(non_default_params)?,
        )?;
        let slices_markdown_pages = output_content_format == Some(OutputContentFormat::Markdown)
            && response_format(non_default_params)? != OcrResponseFormat::Native
            && model_id(model).is_ok_and(|id| id == LAYOUT_MODEL_ID);
        Ok(DocumentIntelligenceParams {
            pages: resolve_query_option(
                non_default_params,
                PAGES_PARAM,
                |pages, path| normalize_pages_param(pages, PageNumbering::Azure, path),
                drop_if_invalid(
                    non_default_params,
                    normalize_pages_param(
                        non_default_params.get(PAGES_PARAM),
                        PageNumbering::ZeroBasedIndex,
                        PAGES_PARAM,
                    ),
                )?,
            )?,
            features: resolve_query_option(
                non_default_params,
                FEATURES_PARAM,
                normalize_features_param,
                drop_if_invalid(
                    non_default_params,
                    normalize_features_param(
                        non_default_params.get(FEATURES_PARAM),
                        FEATURES_PARAM,
                    ),
                )?,
            )?,
            output_content_format,
            string_index_type: query_option(
                non_default_params,
                STRING_INDEX_TYPE_FIELD,
                |value, path| parse_string_index_type(value, path, slices_markdown_pages),
            )?
            .or(slices_markdown_pages.then_some(StringIndexType::UnicodeCodePoint)),
            locale: query_option(non_default_params, LOCALE_PARAM, normalize_locale)?,
            query_fields: query_option(
                non_default_params,
                QUERY_FIELDS_PARAM,
                normalize_query_list,
            )?,
        })
    }

    async fn validate_environment(
        &self,
        request: &PreparedOcrRequest,
        client: &OcrClient,
    ) -> Result<Self::Environment, Error> {
        let config = crate::azure_ai::ocr::common_utils::azure_auth_inputs(request)?;
        self.resolve_headers(
            &client.auth().azure,
            &request.connection,
            &config,
            &|name: &str| request.connection.secret(name),
        )
        .await
    }

    fn get_complete_url(
        &self,
        request: &PreparedOcrRequest,
        optional_params: &Self::OcrParams,
        _environment: &Self::Environment,
    ) -> Result<String, Error> {
        let endpoint = nonblank(request.connection.api_base.clone())
            .or_else(|| nonblank(request.connection.secret(AZURE_DI_ENDPOINT_ENV)))
            .ok_or(Error::Auth(litellm_auth::Error::MissingApiBase {
                provider: "Azure Document Intelligence",
                guidance: "Set AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT or pass api_base",
            }))?;
        self.build_ocr_url(
            &endpoint,
            &request.model,
            optional_params,
            &request
                .connection
                .settings
                .document_intelligence_api_version,
        )
    }

    fn transform_ocr_request(
        &self,
        _model: &str,
        document: OcrDocument,
        _optional_params: &DocumentIntelligenceParams,
        _headers: &[(String, String)],
    ) -> Result<DocumentIntelligenceRequest, Error> {
        build_request(document)
    }

    fn transform_ocr_response(
        &self,
        model: &str,
        raw_response: &[u8],
        request_format: OcrResponseFormat,
    ) -> Result<LiteLLMOcrResponse, Error> {
        decode_and_normalize_response(model, raw_response, request_format, |model, response| {
            transform_completed_response(
                model,
                response,
                OcrSettings::default().document_intelligence_dpi,
                &AnalyzeQuery::default(),
            )
        })
    }

    async fn async_transform_ocr_response(
        &self,
        model: &str,
        raw_response: reqwest::Response,
        context: OcrResponseContext<'_>,
    ) -> Result<LiteLLMOcrResponse, Error> {
        let decoded = read_operation_response(
            context.client.polling_http(),
            raw_response,
            context.url,
            context.headers,
            context.connection,
            context.request_format == OcrResponseFormat::Native,
            context.hooks,
        )
        .await?;
        Ok(LiteLLMOcrResponse {
            provider_native_response: decoded.native,
            ..transform_completed_response(
                model,
                decoded.data,
                context.connection.settings.document_intelligence_dpi,
                &AnalyzeQuery::from_url(context.url),
            )?
        })
    }
}

#[derive(Clone, Copy, strum::VariantArray)]
enum PageNumbering {
    ZeroBasedIndex,
    Azure,
}

impl PageNumbering {
    fn azure_page_number(self, page: i64) -> Result<i64, PagesFault> {
        match self {
            _ if page < 0 => Err(PagesFault::Negative),
            Self::ZeroBasedIndex => page.checked_add(1).ok_or(PagesFault::OutOfRange),
            Self::Azure if page == 0 => Err(PagesFault::BelowFirstPage),
            Self::Azure => Ok(page),
        }
    }
}

fn normalize_pages_param(
    pages: Option<&Value>,
    numbering: PageNumbering,
    path: &str,
) -> Result<Option<String>, Error> {
    page_ranges(pages, numbering).map_err(|fault| Error::Pages {
        param: path.to_owned(),
        fault,
    })
}

fn page_ranges(
    pages: Option<&Value>,
    numbering: PageNumbering,
) -> Result<Option<String>, PagesFault> {
    let normalized = match pages {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(pages)) if pages.is_empty() => return Ok(None),
        Some(Value::Array(pages)) if pages.iter().all(Value::is_number) => pages
            .iter()
            .map(|page| {
                page.as_i64()
                    .ok_or(PagesFault::OutOfRange)
                    .and_then(|page| numbering.azure_page_number(page))
            })
            .collect::<Result<BTreeSet<_>, _>>()?
            .into_iter()
            .map(|page| page.to_string())
            .collect::<Vec<_>>()
            .join(","),
        Some(Value::Array(tokens)) => tokens
            .iter()
            .map(|token| token.as_str().map(str::trim).ok_or(PagesFault::Mixed))
            .collect::<Result<Vec<_>, _>>()?
            .join(","),
        Some(Value::String(range)) => range
            .split(',')
            .map(str::trim)
            .collect::<Vec<_>>()
            .join(","),
        Some(_) => {
            return Err(PagesFault::Shape);
        }
    };
    if !normalized.split(',').all(valid_page_token) {
        return Err(PagesFault::Range);
    }
    if normalized
        .split([',', '-'])
        .any(|page| page.chars().all(|digit| digit == '0'))
    {
        return Err(PagesFault::BelowFirstPage);
    }
    Ok(Some(normalized))
}

fn valid_page_token(token: &str) -> bool {
    let mut parts = token.split('-');
    let start = parts.next().unwrap_or_default();
    if start.is_empty() || !start.chars().all(|character| character.is_ascii_digit()) {
        return false;
    }
    match parts.next() {
        None => true,
        Some(end) => {
            !end.is_empty()
                && end.chars().all(|character| character.is_ascii_digit())
                && parts.next().is_none()
        }
    }
}

fn normalize_features_param(features: Option<&Value>, path: &str) -> Result<Option<String>, Error> {
    let invalid = || Error::Features {
        param: path.to_owned(),
    };
    let tokens = match features {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(names)) => names
            .iter()
            .map(|name| name.as_str().ok_or_else(invalid))
            .collect::<Result<Vec<_>, _>>()?,
        Some(Value::String(names)) => names.split(',').collect(),
        Some(_) => return Err(invalid()),
    };
    if tokens.is_empty() {
        return Ok(None);
    }
    let normalized = tokens.iter().map(|token| token.trim()).collect::<Vec<_>>();
    if !normalized.iter().all(|token| {
        let Some((first, rest)) = token.as_bytes().split_first() else {
            return false;
        };
        first.is_ascii_alphabetic() && rest.iter().all(u8::is_ascii_alphanumeric)
    }) {
        return Err(invalid());
    }
    Ok(Some(normalized.join(",")))
}

fn resolve_query_option<T>(
    arguments: &CallArguments,
    name: &str,
    parse_extra_body_value: impl FnOnce(Option<&Value>, &str) -> Result<Option<T>, Error>,
    top_level_value: Option<T>,
) -> Result<Option<T>, Error> {
    let requested = arguments
        .get(EXTRA_BODY_PARAM)
        .and_then(|extra_body| extra_body.get(name))
        .filter(|value| !is_unset(value));
    match parse_extra_body_value(requested, &format!("{EXTRA_BODY_PARAM}.{name}")) {
        Ok(None) => Ok(top_level_value),
        Err(_) if drops_unsupported_params(arguments) => Ok(top_level_value),
        resolved => resolved,
    }
}

fn query_option<T>(
    arguments: &CallArguments,
    name: &str,
    parse: impl Fn(Option<&Value>, &str) -> Result<Option<T>, Error>,
) -> Result<Option<T>, Error> {
    let top_level_value = drop_if_invalid(
        arguments,
        parse(arguments.get(name).filter(|value| !is_unset(value)), name),
    )?;
    resolve_query_option(arguments, name, parse, top_level_value)
}

fn invalid_field(path: &str, reason: &'static str) -> Error {
    Error::UnsupportedParam {
        param: path.to_owned(),
        reason,
    }
}

fn reject_unreturnable_output(arguments: &CallArguments) -> Result<(), Error> {
    let extra_body_output = arguments
        .get(EXTRA_BODY_PARAM)
        .and_then(|extra_body| extra_body.get(OUTPUT_PARAM));
    let requested = [
        (OUTPUT_PARAM.to_owned(), arguments.get(OUTPUT_PARAM)),
        (
            format!("{EXTRA_BODY_PARAM}.{OUTPUT_PARAM}"),
            extra_body_output,
        ),
    ]
    .into_iter()
    .find(|(_, value)| value.is_some_and(|value| !is_unset(value)));
    match requested {
        Some(_) if drops_unsupported_params(arguments) => Ok(()),
        Some((param, _)) => Err(Error::UnsupportedParam {
            param,
            reason: UNRETURNABLE_OUTPUT_REASON,
        }),
        None => Ok(()),
    }
}

fn parse_string_index_type(
    value: Option<&Value>,
    path: &str,
    slices_markdown_pages: bool,
) -> Result<Option<StringIndexType>, Error> {
    let parsed = value
        .map(|value| {
            value
                .as_str()
                .and_then(|name| name.trim().parse::<StringIndexType>().ok())
                .ok_or_else(|| invalid_field(path, STRING_INDEX_TYPE_REASON))
        })
        .transpose()?;
    match parsed {
        Some(index_type) if slices_markdown_pages && index_type.code_unit_width().is_none() => {
            Err(Error::UnsupportedParam {
                param: path.to_owned(),
                reason: UNSLICEABLE_INDEX_TYPE_REASON,
            })
        }
        parsed => Ok(parsed),
    }
}

fn normalize_locale(value: Option<&Value>, path: &str) -> Result<Option<String>, Error> {
    value
        .map(|value| {
            value
                .as_str()
                .map(str::trim)
                .filter(|locale| {
                    !locale.is_empty()
                        && locale
                            .chars()
                            .all(|character| character.is_ascii_alphanumeric() || character == '-')
                })
                .map(str::to_owned)
                .ok_or_else(|| invalid_field(path, LOCALE_REASON))
        })
        .transpose()
}

fn normalize_query_list(value: Option<&Value>, path: &str) -> Result<Option<String>, Error> {
    let invalid = || invalid_field(path, QUERY_FIELDS_REASON);
    let tokens = match value {
        None => return Ok(None),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| item.as_str().ok_or_else(invalid))
            .collect::<Result<Vec<_>, _>>()?,
        Some(Value::String(items)) => items.split(',').collect(),
        Some(_) => return Err(invalid()),
    };
    if tokens.is_empty() {
        return Ok(None);
    }
    let normalized = tokens.iter().map(|token| token.trim()).collect::<Vec<_>>();
    if normalized.iter().any(|token| token.is_empty()) {
        return Err(invalid());
    }
    Ok(Some(normalized.join(",")))
}

fn parse_optional_output_content_format(
    format: Option<&Value>,
    path: &str,
) -> Result<Option<OutputContentFormat>, Error> {
    format
        .map(|format| parse_output_content_format(format, path))
        .transpose()
}

fn requested_output_content_format(
    params: &CallArguments,
) -> Result<Option<OutputContentFormat>, Error> {
    let requested = [OUTPUT_CONTENT_FORMAT_PARAM, OUTPUT_CONTENT_FORMAT_ALIAS]
        .into_iter()
        .filter_map(|name| params.get(name).map(|format| (format, name)))
        .find(|(format, _)| !is_unset(format));
    match requested
        .map(|(format, name)| parse_output_content_format(format, name))
        .transpose()
    {
        Err(Error::OutputContentFormat { .. }) if drops_unsupported_params(params) => Ok(None),
        parsed => parsed,
    }
}

fn is_unset(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(value) => value.trim().is_empty(),
        Value::Array(items) => items.is_empty(),
        _ => false,
    }
}

fn parse_output_content_format(format: &Value, path: &str) -> Result<OutputContentFormat, Error> {
    let invalid = || Error::OutputContentFormat {
        param: path.to_owned(),
    };
    format
        .as_str()
        .ok_or_else(invalid)?
        .trim()
        .parse()
        .map_err(|_| invalid())
}

fn build_request(document: OcrDocument) -> Result<DocumentIntelligenceRequest, Error> {
    let source = document.source();
    if source.is_empty() {
        return Err(Error::MissingDocumentUrl);
    }
    Ok(if let Some(document) = InlineDocument::parse(source)? {
        DocumentIntelligenceRequest::Base64Source {
            base64_source: STANDARD.encode(document.decode(OCR_INLINE_MAX_BYTES)?),
        }
    } else {
        DocumentIntelligenceRequest::UrlSource {
            url_source: source.to_string(),
        }
    })
}

#[derive(Default)]
struct AnalyzeQuery {
    features: Vec<String>,
    sends_query_fields: bool,
}

impl AnalyzeQuery {
    fn from_url(url: &str) -> Self {
        let pairs = Url::parse(url)
            .map(|url| {
                url.query_pairs()
                    .map(|(name, value)| (name.into_owned(), value.into_owned()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        Self {
            features: pairs
                .iter()
                .filter(|(name, _)| name.eq_ignore_ascii_case(FEATURES_PARAM))
                .flat_map(|(_, features)| {
                    features.split(',').map(|feature| feature.trim().to_owned())
                })
                .collect(),
            sends_query_fields: pairs.iter().any(|(name, value)| {
                name.eq_ignore_ascii_case(QUERY_FIELDS_PARAM) && !value.trim().is_empty()
            }),
        }
    }

    fn requests(&self, feature: &str) -> bool {
        self.features
            .iter()
            .any(|requested| requested.eq_ignore_ascii_case(feature))
    }
}

fn usage_info(
    model: &str,
    pages_processed: i64,
    documents: i64,
    query: &AnalyzeQuery,
) -> Result<OcrUsageInfo, Error> {
    let add_ons = PAGE_PRICED_ADD_ON_FEATURES
        .into_iter()
        .filter(|name| query.requests(name))
        .count();
    let add_on_pages = i64::try_from(add_ons)
        .ok()
        .and_then(|add_ons| pages_processed.checked_mul(add_ons))
        .ok_or(Error::NumericRange("pages"))?;
    let query_fields_pages = match (query.requests(QUERY_FIELDS_FEATURE), model_id(model)) {
        (false, _) | (true, Ok(CONTRACT_MODEL_ID)) => 0,
        (true, Ok(LAYOUT_MODEL_ID)) => pages_processed,
        (true, _) if query.sends_query_fields => documents,
        (true, _) => 0,
    };
    Ok(OcrUsageInfo {
        pages_processed: Some(pages_processed),
        pages_processed_add_on: (add_on_pages > 0).then_some(add_on_pages),
        pages_processed_query_fields: (query_fields_pages > 0).then_some(query_fields_pages),
        ..Default::default()
    })
}

fn transform_completed_response(
    model: &str,
    response: AzureDocumentIntelligenceOperation,
    dpi: i64,
    query: &AnalyzeQuery,
) -> Result<LiteLLMOcrResponse, Error> {
    if response.status != Some(OperationStatus::Succeeded) {
        return Err(Error::OperationStatus(
            response
                .status
                .map(|status| status.to_string())
                .unwrap_or_else(|| "None".into()),
        ));
    }
    let result = response.analyze_result.unwrap_or_default();
    let documents =
        i64::try_from(result.documents.len()).map_err(|_| Error::NumericRange("documents"))?;
    let code_unit_width = result
        .string_index_type
        .as_deref()
        .and_then(|unit| unit.parse::<StringIndexType>().ok())
        .and_then(StringIndexType::code_unit_width);
    let markdown_content = result
        .content
        .as_deref()
        .filter(|_| {
            result.content_format.as_deref() == Some(<&str>::from(OutputContentFormat::Markdown))
                && result.pages.iter().all(|page| page.spans.is_some())
        })
        .zip(code_unit_width)
        .map(|(content, code_unit_width)| {
            IndexedText::new(
                content,
                code_unit_width,
                result
                    .pages
                    .iter()
                    .flat_map(|page| page.spans.iter().flatten()),
            )
        })
        .filter(|content| span_text_bytes(content, &result.pages) <= content.text.len());
    let pages = result
        .pages
        .into_iter()
        .map(|page| transform_azure_page(page, markdown_content.as_ref(), dpi))
        .collect::<Result<Vec<_>, _>>()?;
    let pages_processed = i64::try_from(pages.len()).map_err(|_| Error::NumericRange("pages"))?;
    Ok(LiteLLMOcrResponse {
        content: result.content,
        tables: result.tables,
        key_value_pairs: result.key_value_pairs,
        usage_info: Some(usage_info(model, pages_processed, documents, query)?),
        extra_fields: result
            .string_index_type
            .filter(|unit| unit != <&str>::from(StringIndexType::TextElements))
            .map(|unit| Map::from_iter([(STRING_INDEX_TYPE_FIELD.to_owned(), Value::String(unit))]))
            .unwrap_or_default(),
        ..LiteLLMOcrResponse::new(model, pages)
    })
}

fn span_text_bytes(content: &IndexedText<'_>, pages: &[AzureDocumentIntelligencePage]) -> usize {
    pages
        .iter()
        .flat_map(|page| page.spans.iter().flatten())
        .map(|span| content.slice(span).len())
        .fold(0, usize::saturating_add)
}

fn transform_azure_page(
    page: AzureDocumentIntelligencePage,
    markdown_content: Option<&IndexedText<'_>>,
    dpi: i64,
) -> Result<OcrPage, Error> {
    let index = page
        .page_number
        .unwrap_or(1)
        .checked_sub(1)
        .ok_or(Error::NumericRange("page.pageNumber"))?;
    let dimensions = convert_dimensions(
        page.width.unwrap_or(AZURE_DI_DEFAULT_WIDTH),
        page.height.unwrap_or(AZURE_DI_DEFAULT_HEIGHT),
        page.unit.as_deref().unwrap_or("inch"),
        dpi,
    )?;
    let markdown = match markdown_content {
        Some(content) => page
            .spans
            .iter()
            .flatten()
            .map(|span| content.slice(span))
            .collect::<String>(),
        None => page
            .lines
            .iter()
            .map(|line| line.content.as_deref().unwrap_or_default())
            .collect::<Vec<_>>()
            .join("\n"),
    };
    Ok(OcrPage {
        index,
        markdown,
        dimensions: Some(dimensions),
        ..Default::default()
    })
}

struct IndexedText<'a> {
    text: &'a str,
    byte_offsets: BTreeMap<usize, usize>,
}

impl<'a> IndexedText<'a> {
    fn new<'s>(
        text: &'a str,
        code_unit_width: fn(char) -> usize,
        spans: impl Iterator<Item = &'s AzureDocumentIntelligenceSpan>,
    ) -> Self {
        let span_bounds = spans
            .flat_map(|span| [span.offset, span.end()])
            .collect::<BTreeSet<_>>();
        Self {
            text,
            byte_offsets: text
                .char_indices()
                .scan(0, |code_units, (byte_offset, character)| {
                    let offset = *code_units;
                    *code_units += code_unit_width(character);
                    Some((offset, byte_offset))
                })
                .filter(|(offset, _)| span_bounds.contains(offset))
                .collect(),
        }
    }

    fn slice(&self, span: &AzureDocumentIntelligenceSpan) -> &'a str {
        let byte_offset = |offset: usize| {
            self.byte_offsets
                .get(&offset)
                .copied()
                .unwrap_or(self.text.len())
        };
        self.text
            .get(byte_offset(span.offset)..byte_offset(span.end()))
            .unwrap_or_default()
    }
}

fn convert_dimensions(
    width: f64,
    height: f64,
    unit: &str,
    dpi: i64,
) -> Result<OcrPageDimensions, Error> {
    let scale = if unit == "inch" { dpi as f64 } else { 1.0 };
    Ok(OcrPageDimensions {
        width: Some(pixel_dimension(width, scale, "page.width")?),
        height: Some(pixel_dimension(height, scale, "page.height")?),
        dpi: Some(dpi),
    })
}

fn pixel_dimension(value: f64, scale: f64, field: &'static str) -> Result<i64, Error> {
    let value = value * scale;
    if !value.is_finite() || value < i64::MIN as f64 || value >= -(i64::MIN as f64) {
        return Err(Error::NumericRange(field));
    }
    Ok(value.trunc() as i64)
}

async fn read_operation_response(
    http_client: &litellm_http::Client,
    response: reqwest::Response,
    original_url: &str,
    headers: &[(String, String)],
    connection: &OcrConnection,
    native: bool,
    hooks: &dyn CallHooks<Error>,
) -> Result<DecodedOcrResponse<AzureDocumentIntelligenceOperation>, Error> {
    if response.status() != reqwest::StatusCode::ACCEPTED {
        let bytes = crate::base_llm::ocr::handler::read_response_bytes(
            response,
            connection.max_response_bytes,
        )
        .await?;
        hooks.response_received(&bytes).await?;
        return decode_response(&bytes, native);
    }
    let location = response
        .headers()
        .get("operation-location")
        .and_then(|value| value.to_str().ok())
        .ok_or(Error::PollLocation)?
        .to_string();
    let original = Url::parse(original_url).map_err(|source| Error::InvalidPollUrl {
        url: PollUrl::Submission,
        source,
    })?;
    let operation = Url::parse(&location).map_err(|source| Error::InvalidPollUrl {
        url: PollUrl::OperationLocation,
        source,
    })?;
    if original.origin() != operation.origin()
        || !operation.username().is_empty()
        || operation.password().is_some()
    {
        return Err(Error::PollOrigin);
    }
    let bytes =
        crate::base_llm::ocr::handler::read_response_bytes(response, connection.max_response_bytes)
            .await?;
    hooks.response_received(&bytes).await?;
    poll_operation(http_client, operation, headers, connection, native, hooks).await
}

async fn poll_operation(
    http_client: &litellm_http::Client,
    url: Url,
    headers: &[(String, String)],
    connection: &OcrConnection,
    native: bool,
    hooks: &dyn CallHooks<Error>,
) -> Result<DecodedOcrResponse<AzureDocumentIntelligenceOperation>, Error> {
    let deadline = Instant::now()
        .checked_add(connection.settings.poll_timeout)
        .ok_or(Error::PollTimeout)?;

    loop {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or(Error::PollTimeout)?;
        let builder = http_client
            .get(url.clone())
            .timeout(remaining.min(connection.timeout));
        let builder = litellm_http::request::with_headers(
            builder,
            headers,
            litellm_http::request::HeaderPolicy::Only(&[
                AZURE_DI_SUBSCRIPTION_HEADER,
                "authorization",
            ]),
        );
        let response =
            tokio::time::timeout_at(deadline, litellm_http::request::http_request(builder))
                .await
                .map_err(|_| Error::PollTimeout)??;
        let retry = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(OCR_POLL_RETRY_SECS)
            .max(1);
        let decoded = tokio::time::timeout_at(
            deadline,
            read_json_response::<AzureDocumentIntelligenceOperation>(
                response,
                native,
                connection.max_response_bytes,
            ),
        )
        .await
        .map_err(|_| Error::PollTimeout)??;
        match &decoded.data.status {
            Some(OperationStatus::Succeeded) => {
                hooks.response_received(decoded.text.as_bytes()).await?;
                return Ok(decoded);
            }
            Some(OperationStatus::Running | OperationStatus::NotStarted) => {
                tokio::time::timeout_at(deadline, tokio::time::sleep(Duration::from_secs(retry)))
                    .await
                    .map_err(|_| Error::PollTimeout)?;
            }
            status => {
                return Err(Error::OperationStatus(
                    status
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "None".into()),
                ));
            }
        }
    }
}

impl AzureDocumentIntelligenceOcrConfig {
    pub fn analyze_path(model: &str) -> Result<[String; 3], Error> {
        Ok([
            "documentintelligence".into(),
            "documentModels".into(),
            format!("{}:analyze", model_id(model)?),
        ])
    }

    fn build_ocr_url(
        &self,
        endpoint: &str,
        model: &str,
        params: &DocumentIntelligenceParams,
        api_version: &str,
    ) -> Result<String, Error> {
        let path = Self::analyze_path(model)?;
        ApiUrl::parse(endpoint)
            .and_then(|url| url.complete_path(&path.each_ref().map(String::as_str)))
            .map(|url| {
                url.append_query_pairs(
                    [("api-version", api_version)]
                        .into_iter()
                        .chain(params.pages.iter().map(|pages| ("pages", pages.as_str())))
                        .chain(
                            params
                                .features
                                .iter()
                                .map(|features| ("features", features.as_str())),
                        )
                        .chain(
                            params
                                .output_content_format
                                .map(|format| (OUTPUT_CONTENT_FORMAT_PARAM, format.into())),
                        )
                        .chain(
                            params
                                .string_index_type
                                .map(|index_type| (STRING_INDEX_TYPE_FIELD, index_type.into())),
                        )
                        .chain(
                            [
                                (LOCALE_PARAM, params.locale.as_deref()),
                                (QUERY_FIELDS_PARAM, params.query_fields.as_deref()),
                            ]
                            .into_iter()
                            .filter_map(|(name, value)| value.map(|value| (name, value))),
                        ),
                )
                .into_string()
            })
            .map_err(|error| Error::request_field("api_base", error))
    }

    async fn resolve_headers(
        &self,
        auth: &litellm_auth_azure::AzureAuthService,
        connection: &OcrConnection,
        config: &AzureAuthInputs,
        env_lookup: &(dyn Fn(&str) -> Option<String> + Sync),
    ) -> Result<Vec<(String, String)>, Error> {
        if litellm_http::request::has_header(&connection.extra_headers, "authorization")
            || litellm_http::request::has_header(
                &connection.extra_headers,
                AZURE_DI_SUBSCRIPTION_HEADER,
            )
        {
            super::super::common_utils::validate_destination(
                connection,
                connection.extra_headers_source,
            )?;
            return Ok(connection.extra_headers.clone());
        }
        let key = nonblank(
            connection
                .api_key
                .as_ref()
                .map(|key| key.expose().to_string()),
        )
        .map(|value| Sourced::new(value, connection.api_key_source))
        .or_else(|| {
            nonblank(self.get_api_key_env_var().and_then(env_lookup))
                .map(|value| Sourced::new(value, InputSource::Environment))
        });
        if let Some(key) = key {
            super::super::common_utils::validate_destination(connection, key.source())?;
            return Ok(
                std::iter::once((AZURE_DI_SUBSCRIPTION_HEADER.into(), key.into_value()))
                    .chain(connection.extra_headers.clone())
                    .collect(),
            );
        }
        let token = super::super::common_utils::resolve_entra(auth, config, env_lookup)
            .await?
            .ok_or(Error::MissingCredential {
                credential: "Azure Document Intelligence credentials",
                guidance: "set AZURE_DOCUMENT_INTELLIGENCE_API_KEY or configure Entra ID",
            })?;
        super::super::common_utils::validate_destination(connection, token.source())?;
        Ok(
            std::iter::once(("Authorization".into(), format!("Bearer {}", token.value())))
                .chain(connection.extra_headers.clone())
                .collect(),
        )
    }
}

fn model_id(model: &str) -> Result<&str, Error> {
    let model = model.rsplit('/').next().unwrap_or(model);
    if matches!(model, "." | "..") {
        return Err(Error::DotModel);
    }
    Ok(model)
}

fn nonblank(value: Option<String>) -> Option<String> {
    value
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;
    use crate::base_llm::ocr::error::DROP_PARAMS_HINT;

    #[rstest]
    #[case::succeeded("succeeded", OperationStatus::Succeeded)]
    #[case::running("running", OperationStatus::Running)]
    #[case::not_started("notStarted", OperationStatus::NotStarted)]
    #[case::failed("failed", OperationStatus::Failed)]
    fn operation_status_parses_known_values(
        #[case] input: &str,
        #[case] expected: OperationStatus,
    ) {
        let parsed = serde_json::from_value::<OperationStatus>(json!(input)).unwrap();

        assert_eq!(parsed, expected);
        assert_eq!(parsed.to_string(), input);
    }

    #[rstest]
    #[case::unknown("queued")]
    #[case::case_sensitive("NotStarted")]
    #[case::escaped("future\"\\\n")]
    #[case::empty("")]
    fn operation_status_preserves_unknown_values(#[case] input: &str) {
        let parsed = serde_json::from_value::<OperationStatus>(json!(input)).unwrap();

        assert_eq!(parsed, OperationStatus::Unknown(input.into()));
        assert_eq!(parsed.to_string(), input);
    }

    #[rstest]
    #[case::number(json!(1))]
    #[case::boolean(json!(true))]
    #[case::array(json!([]))]
    #[case::null(Value::Null)]
    #[case::object(json!({"status": "succeeded"}))]
    fn operation_status_rejects_non_string_json(#[case] input: Value) {
        assert!(serde_json::from_value::<OperationStatus>(input).is_err());
    }

    fn map(value: Value) -> Result<DocumentIntelligenceParams, Error> {
        map_for_model(value, "azure_ai/doc-intelligence/prebuilt-layout")
    }

    fn map_for_model(value: Value, model: &str) -> Result<DocumentIntelligenceParams, Error> {
        let arguments = serde_json::from_value(value).unwrap();
        AzureDocumentIntelligenceOcrConfig.map_ocr_params(&arguments, model)
    }

    #[test]
    fn empty_options_do_not_create_query_fields() {
        let overrides =
            serde_json::from_value(json!({"pages":[], "features":null, "req_format":"native"}))
                .unwrap();
        let mapped = AzureDocumentIntelligenceOcrConfig
            .map_ocr_params(&overrides, "model")
            .unwrap();
        assert_eq!(serde_json::to_value(mapped).unwrap(), json!({}));
    }

    #[test]
    fn input_params_retain_unknown_fields() {
        let arguments = serde_json::from_value(json!({
            "pages": [0],
            "future_ocr_option": true,
            "extra_body": {"provider_option": "value"}
        }))
        .unwrap();
        let mapped = AzureDocumentIntelligenceOcrConfig
            .map_ocr_params(&arguments, "model")
            .unwrap();
        assert_eq!(mapped.pages.as_deref(), Some("1"));
        assert_eq!(mapped.features, None);
        assert_eq!(arguments["pages"], json!([0]));
        assert_eq!(arguments["future_ocr_option"], true);
        assert_eq!(arguments["extra_body"], json!({"provider_option": "value"}));
    }

    #[test]
    fn options_normalize_query_fields_without_consuming_extensions() {
        let arguments = serde_json::from_value(json!({
            "pages":"4", "features":"languages", "extension":true
        }))
        .unwrap();
        let mapped = AzureDocumentIntelligenceOcrConfig
            .map_ocr_params(&arguments, "model")
            .unwrap();
        assert_eq!(
            serde_json::to_value(mapped).unwrap(),
            json!({
                "pages":"4", "features":"languages"
            })
        );
        assert_eq!(arguments["extension"], true);
    }

    #[test]
    fn response_numbers_follow_python_validation_before_dimension_conversion() {
        let response = AzureDocumentIntelligenceOcrConfig.transform_ocr_response(
            "model",
            br#"{"status":"succeeded","analyzeResult":{"pages":[{"pageNumber":2.0,"width":" 8.5 ","height":true}]}}"#,
            OcrResponseFormat::Litellm,
        ).unwrap();
        assert_eq!(response.pages[0].index, 1);
        let dimensions = response.pages[0].dimensions.as_ref().unwrap();
        assert_eq!(dimensions.width, Some(816));
        assert_eq!(dimensions.height, Some(96));
    }

    #[test]
    fn pixel_dimension_rejects_out_of_range_value() {
        assert!(pixel_dimension(9_223_372_036_854_775_808.0, 1.0, "width").is_err());
    }

    #[rstest]
    #[case(json!([0, 1, 2]), Some("1,2,3"))]
    #[case(json!([2, 0, 0, 1]), Some("1,2,3"))]
    #[case(json!([]), None)]
    #[case(Value::Null, None)]
    #[case(json!([i64::MAX - 1]), Some("9223372036854775807"))]
    #[case(json!("3-9"), Some("3-9"))]
    #[case(json!("1-3, 5"), Some("1-3,5"))]
    #[case(json!(["1", "3-5"]), Some("1,3-5"))]
    fn page_mapping_matches_python(#[case] input: Value, #[case] expected: Option<&str>) {
        assert_eq!(
            map(json!({"pages": input})).unwrap().pages.as_deref(),
            expected
        );
    }

    #[rstest]
    #[case(json!("a,b"))]
    #[case(json!([-1]))]
    #[case(json!([true, false]))]
    #[case(json!([1, "2"]))]
    #[case(json!(["1", 2]))]
    #[case(json!([1.0]))]
    #[case(json!([i64::MAX]))]
    #[case(json!([u64::MAX]))]
    #[case(json!([null]))]
    #[case(json!([[1]]))]
    #[case(json!(5))]
    #[case::bare_hyphen(json!("-"))]
    #[case::open_range_from_zero(json!("0-"))]
    #[case::open_range_to_zero(json!("-0"))]
    #[case::double_range(json!("1-2-3"))]
    fn page_mapping_rejects_invalid_shapes_and_overflow(#[case] input: Value) {
        assert!(map(json!({"pages": input})).is_err());
    }

    #[rstest]
    #[case::open_end(json!("27-"))]
    #[case::open_start(json!("-2"))]
    #[case::last_page_text(json!("-1"))]
    #[case::last_page_text_list(json!(["-1"]))]
    #[case::spaced_range(json!("1 - 3"))]
    #[case::spaced_open_end(json!(["2", "28 -"]))]
    fn page_text_outside_the_digit_range_grammar_is_a_400_with_the_drop_params_hint(
        #[case] input: Value,
    ) {
        let error = map(json!({"pages": input})).unwrap_err();

        assert_eq!(
            format!("{error:?}"),
            format!("{:?}", pages_error("pages", PagesFault::Range))
        );
        assert_eq!(error.http_status_code(), Some(400));
        assert!(error.to_string().ends_with(DROP_PARAMS_HINT), "{error}");
    }

    #[rstest]
    #[case(json!(["keyValuePairs"]), "keyValuePairs")]
    #[case(json!(["keyValuePairs", "languages"]), "keyValuePairs,languages")]
    #[case(json!("keyValuePairs"), "keyValuePairs")]
    #[case(json!("keyValuePairs,languages"), "keyValuePairs,languages")]
    #[case(json!("keyValuePairs, languages"), "keyValuePairs,languages")]
    fn feature_mapping_matches_python(#[case] input: Value, #[case] expected: &str) {
        assert_eq!(
            map(json!({"features": input})).unwrap().features.as_deref(),
            Some(expected)
        );
    }

    #[rstest]
    #[case(json!("keyValuePairs&pages=9"))]
    #[case(json!("key value pairs"))]
    #[case(json!(""))]
    #[case(json!([1, 2]))]
    #[case(json!([["keyValuePairs"]]))]
    #[case(json!({"feature":"keyValuePairs"}))]
    #[case(json!(5))]
    fn invalid_feature_mapping_matches_python(#[case] input: Value) {
        assert!(map(json!({"features": input})).is_err());
    }

    #[test]
    fn empty_feature_list_is_omitted() {
        assert_eq!(map(json!({"features": []})).unwrap().features, None);
    }

    #[rstest]
    #[case::markdown(
        json!({"outputContentFormat": "markdown"}),
        Some(OutputContentFormat::Markdown),
        Some("unicodeCodePoint")
    )]
    #[case::markdown_litellm_format(
        json!({"outputContentFormat": "markdown", "req_format": "litellm"}),
        Some(OutputContentFormat::Markdown),
        Some("unicodeCodePoint")
    )]
    #[case::markdown_native_format(
        json!({"outputContentFormat": "markdown", "req_format": "native"}),
        Some(OutputContentFormat::Markdown),
        None
    )]
    #[case::capitalized_markdown(
        json!({"outputContentFormat": "Markdown"}),
        Some(OutputContentFormat::Markdown),
        Some("unicodeCodePoint")
    )]
    #[case::text(json!({"outputContentFormat": "text"}), Some(OutputContentFormat::Text), None)]
    #[case::upper_case_text(json!({"outputContentFormat": "TEXT"}), Some(OutputContentFormat::Text), None)]
    #[case::padded_markdown(
        json!({"outputContentFormat": " markdown\n"}),
        Some(OutputContentFormat::Markdown),
        Some("unicodeCodePoint")
    )]
    #[case::snake_case_markdown(
        json!({"output_content_format": "markdown"}),
        Some(OutputContentFormat::Markdown),
        Some("unicodeCodePoint")
    )]
    #[case::camel_case_wins_over_snake_case(
        json!({"outputContentFormat": "text", "output_content_format": "markdown"}),
        Some(OutputContentFormat::Text),
        None
    )]
    #[case::empty_camel_case_falls_back_to_snake_case(
        json!({"outputContentFormat": "", "output_content_format": "markdown"}),
        Some(OutputContentFormat::Markdown),
        Some("unicodeCodePoint")
    )]
    #[case::null_camel_case_falls_back_to_snake_case(
        json!({"outputContentFormat": null, "output_content_format": "markdown"}),
        Some(OutputContentFormat::Markdown),
        Some("unicodeCodePoint")
    )]
    #[case::empty(json!({"outputContentFormat": ""}), None, None)]
    #[case::blank(json!({"outputContentFormat": "  "}), None, None)]
    #[case::null(json!({"outputContentFormat": null}), None, None)]
    #[case::empty_list(json!({"outputContentFormat": []}), None, None)]
    #[case::omitted(json!({}), None, None)]
    fn output_content_format_maps_to_query_fields(
        #[case] options: Value,
        #[case] format: Option<OutputContentFormat>,
        #[case] string_index_type: Option<&str>,
    ) {
        let mapped = map(options).unwrap();

        assert_eq!(mapped.output_content_format, format);
        assert_eq!(
            mapped.string_index_type.map(<&str>::from),
            string_index_type
        );
    }

    #[rstest]
    #[case::layout("azure_ai/doc-intelligence/prebuilt-layout", Some("unicodeCodePoint"))]
    #[case::bare_layout("prebuilt-layout", Some("unicodeCodePoint"))]
    #[case::read("azure_ai/doc-intelligence/prebuilt-read", None)]
    #[case::invoice("azure_ai/doc-intelligence/prebuilt-invoice", None)]
    #[case::custom("azure_ai/doc-intelligence/my-extraction-model", None)]
    fn only_the_layout_model_asks_for_code_point_offsets(
        #[case] model: &str,
        #[case] string_index_type: Option<&str>,
    ) {
        let mapped = map_for_model(json!({"outputContentFormat": "markdown"}), model).unwrap();

        assert_eq!(
            mapped.output_content_format,
            Some(OutputContentFormat::Markdown)
        );
        assert_eq!(
            mapped.string_index_type.map(<&str>::from),
            string_index_type
        );
    }

    #[rstest]
    #[case::unknown(json!({"outputContentFormat": "html"}), "outputContentFormat")]
    #[case::number(json!({"outputContentFormat": 1}), "outputContentFormat")]
    #[case::boolean(json!({"outputContentFormat": true}), "outputContentFormat")]
    #[case::list(json!({"outputContentFormat": ["markdown"]}), "outputContentFormat")]
    #[case::snake_case_unknown(json!({"output_content_format": "html"}), "output_content_format")]
    #[case::drop_params_off(
        json!({"outputContentFormat": "html", "drop_params": false}),
        "outputContentFormat"
    )]
    fn invalid_output_content_format_is_a_request_error(
        #[case] options: Value,
        #[case] param: &str,
    ) {
        let error = map(options).unwrap_err();

        assert_eq!(
            format!("{error:?}"),
            format!("{:?}", output_content_format_error(param))
        );
        assert_eq!(error.http_status_code(), Some(400));
    }

    #[rstest]
    #[case::unknown(json!({"outputContentFormat": "html", "drop_params": true, "pages": [0]}))]
    #[case::number(json!({"outputContentFormat": 1, "drop_params": true, "pages": [0]}))]
    #[case::snake_case_unknown(
        json!({"output_content_format": "html", "drop_params": true, "pages": [0]})
    )]
    fn drop_params_drops_an_invalid_output_content_format(#[case] options: Value) {
        let mapped = map(options).unwrap();

        assert_eq!(serde_json::to_value(mapped).unwrap(), json!({"pages": "1"}));
    }

    #[rstest]
    #[case::camel_case(json!({"outputContentFormat": "markdown", "drop_params": true}))]
    #[case::snake_case(json!({"output_content_format": "markdown", "drop_params": true}))]
    fn drop_params_keeps_a_valid_output_content_format(#[case] options: Value) {
        let mapped = map(options).unwrap();

        assert_eq!(
            mapped.output_content_format,
            Some(OutputContentFormat::Markdown)
        );
    }

    #[rstest]
    #[case::pair(json!([1, 2]), "1,2")]
    #[case::unsorted_duplicates(json!([3, 1, 1]), "1,3")]
    #[case::range(json!("2-3"), "2-3")]
    #[case::strings(json!(["1", "3-5"]), "1,3-5")]
    fn extra_body_page_numbers_are_azure_page_numbers(
        #[case] pages: Value,
        #[case] expected: &str,
    ) {
        let mapped = map(json!({"pages": [5], "extra_body": {"pages": pages}})).unwrap();

        assert_eq!(mapped.pages.as_deref(), Some(expected));
    }

    #[rstest]
    #[case::zero_page(json!({"pages": [0]}), extra_body_pages_error(PagesFault::BelowFirstPage))]
    #[case::zero_page_string(json!({"pages": "0"}), extra_body_pages_error(PagesFault::BelowFirstPage))]
    #[case::range_from_zero(json!({"pages": "00-2"}), extra_body_pages_error(PagesFault::BelowFirstPage))]
    #[case::zero_in_string_list(
        json!({"pages": ["2", "1-0"]}),
        extra_body_pages_error(PagesFault::BelowFirstPage)
    )]
    #[case::negative_page(json!({"pages": [-1]}), extra_body_pages_error(PagesFault::Negative))]
    #[case::bad_range(json!({"pages": "abc"}), extra_body_pages_error(PagesFault::Range))]
    #[case::bad_features(json!({"features": 5}), features_error("extra_body.features"))]
    #[case::bad_format(
        json!({"outputContentFormat": "html"}),
        output_content_format_error("extra_body.outputContentFormat")
    )]
    #[case::bad_locale(json!({"locale": 5}), extra_body_field_error("locale", LOCALE_REASON))]
    #[case::bad_query_fields(
        json!({"queryFields": ["Total", 7]}),
        extra_body_field_error("queryFields", QUERY_FIELDS_REASON)
    )]
    #[case::blank_query_field(
        json!({"queryFields": "Total,,Vendor"}),
        extra_body_field_error("queryFields", QUERY_FIELDS_REASON)
    )]
    #[case::locale_list(
        json!({"locale": ["en-US", "fr-FR"]}),
        extra_body_field_error("locale", LOCALE_REASON)
    )]
    #[case::locale_comma(
        json!({"locale": "en-US,fr-FR"}),
        extra_body_field_error("locale", LOCALE_REASON)
    )]
    #[case::bad_string_index_type(
        json!({"stringIndexType": "bytes"}),
        extra_body_field_error("stringIndexType", STRING_INDEX_TYPE_REASON)
    )]
    #[case::output(json!({"output": "figures"}), unsupported_output_error("extra_body.output"))]
    fn invalid_extra_body_query_option_is_a_request_error(
        #[case] extra_body: Value,
        #[case] expected: Error,
    ) {
        let error = map(json!({"extra_body": extra_body})).unwrap_err();

        assert_eq!(format!("{error:?}"), format!("{expected:?}"));
        assert_eq!(error.http_status_code(), Some(400));
        assert!(error.to_string().ends_with(DROP_PARAMS_HINT), "{error}");
    }

    #[rstest]
    #[case::bad_range(json!({"pages": "abc"}))]
    #[case::zero_page(json!({"pages": [0]}))]
    #[case::zero_page_string(json!({"pages": "0"}))]
    #[case::bad_features(json!({"features": 5}))]
    #[case::bad_format(json!({"outputContentFormat": "html"}))]
    #[case::bad_locale(json!({"locale": 5}))]
    #[case::bad_query_fields(json!({"queryFields": "Total,,Vendor"}))]
    #[case::locale_list(json!({"locale": ["en-US", "fr-FR"]}))]
    #[case::bad_string_index_type(json!({"stringIndexType": 7}))]
    #[case::output(json!({"output": "figures"}))]
    fn drop_params_drops_an_invalid_extra_body_query_option(#[case] extra_body: Value) {
        let mapped = map(json!({"drop_params": true, "extra_body": extra_body})).unwrap();

        assert_eq!(serde_json::to_value(mapped).unwrap(), json!({}));
    }

    #[rstest]
    #[case::negative_page(json!({"drop_params": true, "pages": [-1]}))]
    #[case::bad_range(json!({"drop_params": true, "pages": "abc"}))]
    #[case::open_range(json!({"drop_params": true, "pages": "27-"}))]
    #[case::last_page_text(json!({"drop_params": true, "pages": ["-1"]}))]
    #[case::zero_page(json!({"drop_params": true, "pages": "0"}))]
    #[case::bad_features(json!({"drop_params": true, "features": [1]}))]
    #[case::injected_features(json!({"drop_params": true, "features": "languages&pages=9"}))]
    #[case::bad_locale(json!({"drop_params": true, "locale": 5}))]
    #[case::locale_list(json!({"drop_params": true, "locale": ["en-US", "fr-FR"]}))]
    #[case::bad_query_fields(json!({"drop_params": true, "queryFields": "Total,,Vendor"}))]
    #[case::bad_string_index_type(json!({"drop_params": true, "stringIndexType": "bytes"}))]
    #[case::bad_format(json!({"drop_params": true, "outputContentFormat": "html"}))]
    #[case::output(json!({"drop_params": true, "output": "figures"}))]
    fn drop_params_drops_an_invalid_top_level_analyze_option(#[case] options: Value) {
        let mapped = map(options).unwrap();

        assert_eq!(serde_json::to_value(mapped).unwrap(), json!({}));
    }

    #[rstest]
    #[case::dropped_pages(
        json!({"drop_params": true, "pages": [0], "extra_body": {"pages": "abc"}}),
        json!({"pages": "1"})
    )]
    #[case::dropped_features(
        json!({"drop_params": true, "features": "languages", "extra_body": {"features": 5}}),
        json!({"features": "languages"})
    )]
    #[case::dropped_format(
        json!({"drop_params": true, "outputContentFormat": "text", "extra_body": {"outputContentFormat": "html"}}),
        json!({"outputContentFormat": "text"})
    )]
    #[case::null_pages(json!({"pages": [0], "extra_body": {"pages": null}}), json!({"pages": "1"}))]
    #[case::empty_features(
        json!({"features": "languages", "extra_body": {"features": []}}),
        json!({"features": "languages"})
    )]
    #[case::null_format(
        json!({"outputContentFormat": "text", "extra_body": {"outputContentFormat": null}}),
        json!({"outputContentFormat": "text"})
    )]
    #[case::null_format_over_snake_case(
        json!({"output_content_format": "text", "extra_body": {"outputContentFormat": null}}),
        json!({"outputContentFormat": "text"})
    )]
    #[case::blank_format(
        json!({"outputContentFormat": "text", "extra_body": {"outputContentFormat": " "}}),
        json!({"outputContentFormat": "text"})
    )]
    #[case::blank_pages(json!({"pages": [0], "extra_body": {"pages": ""}}), json!({"pages": "1"}))]
    #[case::blank_features(
        json!({"features": "languages", "extra_body": {"features": " "}}),
        json!({"features": "languages"})
    )]
    #[case::blank_locale(json!({"extra_body": {"locale": ""}}), json!({}))]
    #[case::empty_locale(
        json!({"locale": "en-US", "extra_body": {"locale": []}}),
        json!({"locale": "en-US"})
    )]
    #[case::empty_string_index_type(
        json!({"stringIndexType": "textElements", "extra_body": {"stringIndexType": []}}),
        json!({"stringIndexType": "textElements"})
    )]
    #[case::empty_format(
        json!({"outputContentFormat": "text", "extra_body": {"outputContentFormat": []}}),
        json!({"outputContentFormat": "text"})
    )]
    #[case::empty_output(json!({"output": [], "extra_body": {"output": []}}), json!({}))]
    fn unset_or_dropped_extra_body_option_falls_back_to_the_top_level_value(
        #[case] options: Value,
        #[case] expected: Value,
    ) {
        let mapped = map(options).unwrap();

        assert_eq!(serde_json::to_value(mapped).unwrap(), expected);
    }

    fn extra_body_field_error(name: &str, reason: &'static str) -> Error {
        invalid_field(&format!("extra_body.{name}"), reason)
    }

    fn pages_error(param: &str, fault: PagesFault) -> Error {
        Error::Pages {
            param: param.into(),
            fault,
        }
    }

    fn extra_body_pages_error(fault: PagesFault) -> Error {
        pages_error("extra_body.pages", fault)
    }

    fn features_error(param: &str) -> Error {
        Error::Features {
            param: param.into(),
        }
    }

    fn output_content_format_error(param: &str) -> Error {
        Error::OutputContentFormat {
            param: param.into(),
        }
    }

    fn unsupported_output_error(param: &str) -> Error {
        Error::UnsupportedParam {
            param: param.into(),
            reason: UNRETURNABLE_OUTPUT_REASON,
        }
    }

    #[rstest]
    #[case::bad_pages(
        json!({"pages": "abc", "extra_body": {"pages": "2"}}),
        pages_error("pages", PagesFault::Range)
    )]
    #[case::bad_features(
        json!({"features": 5, "extra_body": {"features": "languages"}}),
        features_error("features")
    )]
    #[case::bad_format(
        json!({"outputContentFormat": "html", "extra_body": {"outputContentFormat": "markdown"}}),
        output_content_format_error("outputContentFormat")
    )]
    #[case::bad_snake_case_format(
        json!({"output_content_format": "html", "extra_body": {"outputContentFormat": "markdown"}}),
        output_content_format_error("output_content_format")
    )]
    #[case::bad_locale(
        json!({"locale": ["en-US"], "extra_body": {"locale": "fr-FR"}}),
        invalid_field("locale", LOCALE_REASON)
    )]
    #[case::bad_query_fields(
        json!({"queryFields": 7, "extra_body": {"queryFields": "Total"}}),
        invalid_field("queryFields", QUERY_FIELDS_REASON)
    )]
    #[case::bad_string_index_type(
        json!({"stringIndexType": "bytes", "extra_body": {"stringIndexType": "textElements"}}),
        invalid_field("stringIndexType", STRING_INDEX_TYPE_REASON)
    )]
    fn invalid_top_level_option_is_a_request_error_when_extra_body_sets_it(
        #[case] options: Value,
        #[case] expected: Error,
    ) {
        let error = map(options).unwrap_err();

        assert_eq!(format!("{error:?}"), format!("{expected:?}"));
        assert_eq!(error.http_status_code(), Some(400));
        assert!(error.to_string().ends_with(DROP_PARAMS_HINT), "{error}");
    }

    #[rstest]
    #[case::extra_body_pages(
        json!({"pages": [0], "extra_body": {"pages": "abc"}}),
        "invalid OCR extra_body.pages: invalid native page range."
    )]
    #[case::top_level_pages(
        json!({"pages": "abc", "extra_body": {"pages": "2"}}),
        "invalid OCR pages: invalid native page range."
    )]
    #[case::extra_body_features(
        json!({"features": "languages", "extra_body": {"features": 5}}),
        "invalid OCR extra_body.features."
    )]
    #[case::top_level_features(json!({"features": 5}), "invalid OCR features.")]
    #[case::extra_body_format(
        json!({"outputContentFormat": "text", "extra_body": {"outputContentFormat": "html"}}),
        "invalid OCR extra_body.outputContentFormat, expected text or markdown."
    )]
    #[case::snake_case_format(
        json!({"output_content_format": "html"}),
        "invalid OCR output_content_format, expected text or markdown."
    )]
    fn invalid_value_message_names_the_field_it_came_from(
        #[case] options: Value,
        #[case] message: &str,
    ) {
        let error = map(options).unwrap_err();

        assert_eq!(error.to_string(), format!("{message} {DROP_PARAMS_HINT}"));
    }

    #[rstest]
    #[case::strings(
        json!({"extra_body": {"locale": " en-US ", "queryFields": "Total, Vendor", "stringIndexType": "utf16codeunit"}}),
        json!({"locale": "en-US", "queryFields": "Total,Vendor", "stringIndexType": "utf16CodeUnit"})
    )]
    #[case::lists(
        json!({"extra_body": {"locale": "fr", "queryFields": ["Total", "Vendor"]}}),
        json!({"locale": "fr", "queryFields": "Total,Vendor"})
    )]
    #[case::empty_lists(json!({"extra_body": {"queryFields": []}}), json!({}))]
    #[case::top_level(
        json!({"locale": "en-US", "queryFields": ["Total"], "stringIndexType": "textElements"}),
        json!({"locale": "en-US", "queryFields": "Total", "stringIndexType": "textElements"})
    )]
    #[case::extra_body_over_the_top_level(
        json!({"locale": "en-US", "queryFields": "Total", "extra_body": {"locale": "fr-FR", "queryFields": "Vendor"}}),
        json!({"locale": "fr-FR", "queryFields": "Vendor"})
    )]
    #[case::caller_index_type_over_the_markdown_default(
        json!({"outputContentFormat": "markdown", "extra_body": {"stringIndexType": "utf16CodeUnit"}}),
        json!({"outputContentFormat": "markdown", "stringIndexType": "utf16CodeUnit"})
    )]
    #[case::text_elements_without_page_slicing(
        json!({"outputContentFormat": "text", "extra_body": {"stringIndexType": "textElements"}}),
        json!({"outputContentFormat": "text", "stringIndexType": "textElements"})
    )]
    #[case::text_elements_in_native_format(
        json!({"outputContentFormat": "markdown", "req_format": "native", "stringIndexType": "textElements"}),
        json!({"outputContentFormat": "markdown", "stringIndexType": "textElements"})
    )]
    fn other_azure_query_options_are_mapped(#[case] options: Value, #[case] expected: Value) {
        let mapped = map(options).unwrap();

        assert_eq!(serde_json::to_value(mapped).unwrap(), expected);
    }

    #[rstest]
    #[case::top_level(
        json!({"outputContentFormat": "markdown", "stringIndexType": "textElements"}),
        "stringIndexType"
    )]
    #[case::extra_body(
        json!({
            "outputContentFormat": "markdown",
            "stringIndexType": "utf16CodeUnit",
            "extra_body": {"stringIndexType": "TEXTELEMENTS"}
        }),
        "extra_body.stringIndexType"
    )]
    fn text_elements_are_rejected_when_layout_markdown_is_split_into_pages(
        #[case] options: Value,
        #[case] param: &str,
    ) {
        let error = map(options).unwrap_err();

        assert_eq!(
            format!("{error:?}"),
            format!(
                "{:?}",
                Error::UnsupportedParam {
                    param: param.into(),
                    reason: UNSLICEABLE_INDEX_TYPE_REASON,
                }
            )
        );
        assert_eq!(error.http_status_code(), Some(400));
    }

    #[test]
    fn text_elements_on_another_model_reach_azure() {
        let mapped = map_for_model(
            json!({"outputContentFormat": "markdown", "stringIndexType": "textElements"}),
            "azure_ai/doc-intelligence/prebuilt-read",
        )
        .unwrap();

        assert_eq!(
            mapped.string_index_type,
            Some(StringIndexType::TextElements)
        );
    }

    #[rstest]
    #[case::top_level(
        json!({"drop_params": true, "outputContentFormat": "markdown", "stringIndexType": "textElements"}),
        "unicodeCodePoint"
    )]
    #[case::extra_body_falls_back_to_the_top_level(
        json!({
            "drop_params": true,
            "outputContentFormat": "markdown",
            "stringIndexType": "utf16CodeUnit",
            "extra_body": {"stringIndexType": "textElements"}
        }),
        "utf16CodeUnit"
    )]
    fn drop_params_drops_text_elements_when_layout_markdown_is_split_into_pages(
        #[case] options: Value,
        #[case] string_index_type: &str,
    ) {
        let mapped = map(options).unwrap();

        assert_eq!(
            serde_json::to_value(mapped).unwrap(),
            json!({"outputContentFormat": "markdown", "stringIndexType": string_index_type})
        );
    }

    #[rstest]
    #[case::top_level(json!({"output": "figures"}), "output")]
    #[case::extra_body(json!({"extra_body": {"output": ["pdf"]}}), "extra_body.output")]
    fn output_is_rejected_because_its_files_cannot_be_returned(
        #[case] options: Value,
        #[case] param: &str,
    ) {
        let error = map(options).unwrap_err();

        assert_eq!(
            format!("{error:?}"),
            format!("{:?}", unsupported_output_error(param))
        );
        assert_eq!(error.http_status_code(), Some(400));
    }

    #[rstest]
    #[case::top_level(json!({"output": "figures", "drop_params": true}))]
    #[case::extra_body(json!({"extra_body": {"output": "pdf"}, "drop_params": true}))]
    fn drop_params_drops_output(#[case] options: Value) {
        let mapped = map(options).unwrap();

        assert_eq!(serde_json::to_value(mapped).unwrap(), json!({}));
    }

    fn markdown_pages(analyze_result: Value) -> Vec<String> {
        let raw =
            serde_json::to_vec(&json!({"status": "succeeded", "analyzeResult": analyze_result}))
                .unwrap();
        AzureDocumentIntelligenceOcrConfig
            .transform_ocr_response("model", &raw, OcrResponseFormat::Litellm)
            .unwrap()
            .pages
            .into_iter()
            .map(|page| page.markdown)
            .collect()
    }

    #[rstest]
    fn markdown_pages_are_code_point_slices_of_the_content() {
        let content = "# Ünïcode क्ष\n\n<!-- PageBreak -->\n\n## Två 🙂\n\n|a|\n\n> tail";
        let second_page_start = "# Ünïcode क्ष\n\n<!-- PageBreak -->\n\n".chars().count();
        let pages = markdown_pages(json!({
            "content": content,
            "contentFormat": "markdown",
            "stringIndexType": "unicodeCodePoint",
            "pages": [
                {"pageNumber": 1, "spans": [{"offset": 0, "length": second_page_start}],
                 "lines": [{"content": "Ünïcode क्ष"}]},
                {"pageNumber": 2, "spans": [
                    {"offset": second_page_start, "length": 8},
                    {"offset": second_page_start + 10, "length": 3}
                ], "lines": [{"content": "Två"}]}
            ]
        }));

        assert_eq!(
            pages,
            ["# Ünïcode क्ष\n\n<!-- PageBreak -->\n\n", "## Två 🙂|a|"]
        );
    }

    #[rstest]
    fn markdown_pages_are_utf16_slices_of_the_content() {
        let first_page = "# 🙂 𝔸 क्ष\n\n<!-- PageBreak -->\n\n";
        let second_page_start = first_page.encode_utf16().count();
        let raw = serde_json::to_vec(&json!({"status": "succeeded", "analyzeResult": {
            "content": format!("{first_page}## Två 🙂 tail"),
            "contentFormat": "markdown",
            "stringIndexType": "utf16CodeUnit",
            "pages": [
                {"pageNumber": 1, "spans": [{"offset": 0, "length": second_page_start}]},
                {"pageNumber": 2, "spans": [{"offset": second_page_start, "length": 9}]}
            ]
        }}))
        .unwrap();

        let response = AzureDocumentIntelligenceOcrConfig
            .transform_ocr_response("model", &raw, OcrResponseFormat::Litellm)
            .unwrap();

        assert_eq!(
            response
                .pages
                .iter()
                .map(|page| page.markdown.as_str())
                .collect::<Vec<_>>(),
            [first_page, "## Två 🙂"]
        );
        assert_eq!(
            response.extra_fields.get(STRING_INDEX_TYPE_FIELD),
            Some(&json!("utf16CodeUnit"))
        );
    }

    #[rstest]
    #[case::code_points(json!("unicodeCodePoint"), Some(json!("unicodeCodePoint")))]
    #[case::utf16(json!("utf16CodeUnit"), Some(json!("utf16CodeUnit")))]
    #[case::azure_default(json!("textElements"), None)]
    #[case::omitted(Value::Null, None)]
    fn response_reports_a_non_default_string_index_type(
        #[case] string_index_type: Value,
        #[case] reported: Option<Value>,
    ) {
        let raw = serde_json::to_vec(&json!({"status": "succeeded", "analyzeResult": {
            "content": "a",
            "contentFormat": "text",
            "stringIndexType": string_index_type,
            "pages": [{"lines": [{"content": "a"}]}]
        }}))
        .unwrap();

        let response = AzureDocumentIntelligenceOcrConfig
            .transform_ocr_response("model", &raw, OcrResponseFormat::Litellm)
            .unwrap();

        assert_eq!(
            response.extra_fields.get(STRING_INDEX_TYPE_FIELD),
            reported.as_ref()
        );
    }

    #[rstest]
    fn spans_past_the_content_end_are_clamped() {
        let pages = markdown_pages(json!({
            "content": "ab",
            "contentFormat": "markdown",
            "stringIndexType": "unicodeCodePoint",
            "pages": [{"spans": [{"offset": 1, "length": 9}, {"offset": 7, "length": 1}]}]
        }));

        assert_eq!(pages, ["b"]);
    }

    #[rstest]
    #[case::text_content(json!("text"), json!("unicodeCodePoint"))]
    #[case::grapheme_offsets(json!("markdown"), json!("textElements"))]
    #[case::no_index_type(json!("markdown"), Value::Null)]
    #[case::no_content_format(Value::Null, json!("unicodeCodePoint"))]
    fn other_responses_keep_line_joined_pages(
        #[case] content_format: Value,
        #[case] string_index_type: Value,
    ) {
        let pages = markdown_pages(json!({
            "content": "# A\n\nB",
            "contentFormat": content_format,
            "stringIndexType": string_index_type,
            "pages": [{"spans": [{"offset": 0, "length": 6}],
                       "lines": [{"content": "A"}, {"content": "B"}]}]
        }));

        assert_eq!(pages, ["A\nB"]);
    }

    #[rstest]
    #[case::null_spans(json!("markdown"), json!(null))]
    #[case::fractional_offset(json!("markdown"), json!([{"offset": 0.5, "length": 1}]))]
    #[case::missing_length(json!("markdown"), json!([{"offset": 0}]))]
    #[case::negative_offset(json!("markdown"), json!([{"offset": -1, "length": 1}]))]
    #[case::text_content(json!("text"), json!([{"offset": "0", "length": 1}]))]
    fn unusable_page_spans_keep_line_joined_pages(
        #[case] content_format: Value,
        #[case] broken_spans: Value,
    ) {
        let pages = markdown_pages(json!({
            "content": "# A\n\nB",
            "contentFormat": content_format,
            "stringIndexType": "unicodeCodePoint",
            "pages": [
                {"spans": [{"offset": 0, "length": 5}], "lines": [{"content": "A"}]},
                {"spans": broken_spans, "lines": [{"content": "B"}]}
            ]
        }));

        assert_eq!(pages, ["A", "B"]);
    }

    #[tokio::test]
    async fn request_endpoint_cannot_receive_environment_key() {
        let connection = OcrConnection {
            api_base: Some("https://request.example".into()),
            api_base_source: InputSource::Request,
            ..Default::default()
        };

        let error = AzureDocumentIntelligenceOcrConfig
            .resolve_headers(
                &Default::default(),
                &connection,
                &Default::default(),
                &|name| (name == AZURE_DI_API_KEY_ENV).then(|| "environment-key".into()),
            )
            .await
            .unwrap_err();

        assert!(
            litellm_error::Report::new(&error)
                .to_string()
                .contains("request-controlled Azure endpoint")
        );
    }

    #[tokio::test]
    async fn request_endpoint_accepts_request_owned_key() {
        let connection = OcrConnection {
            api_key: Some(litellm_secret_value::SecretValue::new("request-key")),
            api_key_source: InputSource::Request,
            api_base: Some("https://request.example".into()),
            api_base_source: InputSource::Request,
            ..Default::default()
        };

        let headers = AzureDocumentIntelligenceOcrConfig
            .resolve_headers(
                &Default::default(),
                &connection,
                &Default::default(),
                &|_| None,
            )
            .await
            .unwrap();

        assert_eq!(
            headers[0],
            (AZURE_DI_SUBSCRIPTION_HEADER.into(), "request-key".into())
        );
    }
}

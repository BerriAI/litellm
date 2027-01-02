use std::{io, path::PathBuf, sync::Arc};

use litellm_error::Source;
use reqwest::header::HeaderMap;

static NO_HEADERS: std::sync::LazyLock<HeaderMap> = std::sync::LazyLock::new(HeaderMap::new);

/// What the provider (or the document's host) sent back for a failed OCR call.
#[derive(Debug, PartialEq, Eq)]
pub struct UpstreamResponse<'a> {
    pub status: u16,
    pub body: &'a str,
    pub headers: &'a HeaderMap,
}

pub const DROP_PARAMS_HINT: &str = "To drop unsupported params, set `litellm.drop_params = True`, \
     or `drop_params: true` under `litellm_settings` in the proxy config.";

#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error("upstream OCR error ({status}): {body}")]
    Provider {
        status: u16,
        body: String,
        headers: Box<HeaderMap>,
    },
    #[error("File is empty or could not be read")]
    EmptyFile,
    #[error("could not read OCR file {}", path.display())]
    FileRead {
        path: PathBuf,
        #[source]
        cause: Arc<io::Error>,
    },
    #[error("OCR document preparation task failed")]
    DocumentTask(#[source] Arc<tokio::task::JoinError>),
    #[error("invalid MIME type {0:?}")]
    InvalidMimeType(String),
    #[error("{provider} cannot read this document - {guidance}")]
    UnsupportedDocument {
        provider: &'static str,
        guidance: &'static str,
    },
    #[error("{provider} cannot read this document: {message} - {guidance}")]
    RejectedDocument {
        provider: &'static str,
        message: String,
        guidance: &'static str,
    },
    #[error("Invalid `req_format`. Expected 'native' or 'litellm'.")]
    RequestFormat,
    #[error("invalid OCR request field: {path}")]
    RequestField {
        path: String,
        #[source]
        cause: Option<Source>,
    },
    #[error("missing required field: {0}")]
    MissingField(&'static str),
    #[error("document URL is required")]
    MissingDocumentUrl,
    #[error("invalid OCR document data URI")]
    InvalidDataUri,
    #[error("inline OCR document exceeds the size limit")]
    InlineDocumentTooLarge,
    #[error("invalid OCR {param}: {fault}. {hint}", hint = DROP_PARAMS_HINT)]
    Pages { param: String, fault: PagesFault },
    #[error("invalid OCR {param}. {hint}", hint = DROP_PARAMS_HINT)]
    Features { param: String },
    #[error("invalid OCR {param}, expected text or markdown. {hint}", hint = DROP_PARAMS_HINT)]
    OutputContentFormat { param: String },
    #[error("unsupported OCR param {param}: {reason}. {hint}", hint = DROP_PARAMS_HINT)]
    UnsupportedParam { param: String, reason: &'static str },
    #[error("OCR model cannot be a dot segment")]
    DotModel,
    #[error("OCR response exceeds the size limit of {limit} bytes")]
    TooLarge { limit: usize },
    #[error("invalid OCR response field: {path}")]
    ResponseField {
        path: String,
        #[source]
        cause: Option<Source>,
    },
    #[error("OCR response is missing non-empty content")]
    EmptyContent,
    #[error("OCR operation ended with status {0}")]
    OperationStatus(String),
    #[error("OCR response numeric value is out of range: {0}")]
    NumericRange(&'static str),
    #[error("OCR accepted response is missing a valid operation-location")]
    PollLocation,
    #[error("OCR {url} is not a valid URL")]
    InvalidPollUrl {
        url: PollUrl,
        #[source]
        source: url::ParseError,
    },
    #[error("OCR operation-location must use the submission origin without credentials")]
    PollOrigin,
    #[error("OCR polling timed out")]
    PollTimeout,
    #[error("invalid provider: {0}")]
    InvalidProvider(String),
    #[error("invalid model: {provider} has no model {model:?} - use one of: {}", supported.join(", "))]
    InvalidModel {
        provider: &'static str,
        model: String,
        supported: &'static [&'static str],
    },
    #[error("Missing {credential} - {guidance}")]
    MissingCredential {
        credential: &'static str,
        guidance: &'static str,
    },
    #[error("secret resolution failed")]
    Secret(#[source] Arc<litellm_secrets::Error>),
    #[error("the OCR host driver failed")]
    Host(#[source] litellm_host::machine::MachineFault),
    #[error("the OCR host call raised an exception")]
    HostCall,
    #[error(transparent)]
    Auth(#[from] litellm_auth::Error),
    #[error(transparent)]
    Params(#[from] litellm_core_utils::params::Error),
    #[error(transparent)]
    Headers(#[from] litellm_http::request::HeaderError),
    #[error(transparent)]
    Http(#[from] litellm_http::Error),
    #[error(transparent)]
    DocumentDownload(litellm_http::Error),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PagesFault {
    #[error("page index is out of range")]
    OutOfRange,
    #[error("page numbers start at 1")]
    BelowFirstPage,
    #[error("negative page index")]
    Negative,
    #[error("expected only integers or only strings")]
    Mixed,
    #[error("expected an array of integers or strings, or a native page range")]
    Shape,
    #[error("invalid native page range")]
    Range,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PollUrl {
    #[error("submission URL")]
    Submission,
    #[error("operation-location")]
    OperationLocation,
}

impl From<litellm_host::machine::MachineFault> for Error {
    fn from(fault: litellm_host::machine::MachineFault) -> Self {
        Self::Host(fault)
    }
}

impl Error {
    pub fn request_field(
        path: impl Into<String>,
        cause: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::RequestField {
            path: path.into(),
            cause: Some(Source::new(cause)),
        }
    }

    pub fn response_field(
        path: impl Into<String>,
        cause: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::ResponseField {
            path: path.into(),
            cause: Some(Source::new(cause)),
        }
    }

    pub fn upstream_response(&self) -> Option<UpstreamResponse<'_>> {
        match self {
            Self::Provider {
                status,
                body,
                headers,
            } => Some(UpstreamResponse {
                status: *status,
                body,
                headers,
            }),
            Self::DocumentDownload(error) => error.status().map(|status| {
                let body = if error.is_timeout() {
                    "OCR document download timed out"
                } else {
                    "OCR document download failed"
                };
                UpstreamResponse {
                    status,
                    body,
                    headers: &NO_HEADERS,
                }
            }),
            Self::Http(error) => error
                .upstream_response()
                .map(|(status, body)| UpstreamResponse {
                    status,
                    body,
                    headers: &NO_HEADERS,
                }),
            Self::EmptyFile
            | Self::FileRead { .. }
            | Self::DocumentTask(_)
            | Self::InvalidMimeType(_)
            | Self::UnsupportedDocument { .. }
            | Self::RejectedDocument { .. }
            | Self::RequestFormat
            | Self::RequestField { .. }
            | Self::MissingField(_)
            | Self::MissingDocumentUrl
            | Self::InvalidDataUri
            | Self::InlineDocumentTooLarge
            | Self::Pages { .. }
            | Self::Features { .. }
            | Self::OutputContentFormat { .. }
            | Self::UnsupportedParam { .. }
            | Self::DotModel
            | Self::TooLarge { .. }
            | Self::ResponseField { .. }
            | Self::EmptyContent
            | Self::OperationStatus(_)
            | Self::NumericRange(_)
            | Self::PollLocation
            | Self::InvalidPollUrl { .. }
            | Self::PollOrigin
            | Self::PollTimeout
            | Self::InvalidProvider(_)
            | Self::InvalidModel { .. }
            | Self::MissingCredential { .. }
            | Self::Secret(_)
            | Self::Host(_)
            | Self::HostCall
            | Self::Auth(_)
            | Self::Params(_)
            | Self::Headers(_) => None,
        }
    }

    pub fn is_missing_credential(&self) -> bool {
        match self {
            Self::MissingCredential { .. } => true,
            Self::Auth(error) => error.is_missing_credential(),
            Self::Provider { .. }
            | Self::EmptyFile
            | Self::FileRead { .. }
            | Self::DocumentTask(_)
            | Self::InvalidMimeType(_)
            | Self::UnsupportedDocument { .. }
            | Self::RejectedDocument { .. }
            | Self::RequestFormat
            | Self::RequestField { .. }
            | Self::MissingField(_)
            | Self::MissingDocumentUrl
            | Self::InvalidDataUri
            | Self::InlineDocumentTooLarge
            | Self::Pages { .. }
            | Self::Features { .. }
            | Self::OutputContentFormat { .. }
            | Self::UnsupportedParam { .. }
            | Self::DotModel
            | Self::TooLarge { .. }
            | Self::ResponseField { .. }
            | Self::EmptyContent
            | Self::OperationStatus(_)
            | Self::NumericRange(_)
            | Self::PollLocation
            | Self::InvalidPollUrl { .. }
            | Self::PollOrigin
            | Self::PollTimeout
            | Self::InvalidProvider(_)
            | Self::InvalidModel { .. }
            | Self::Secret(_)
            | Self::Host(_)
            | Self::HostCall
            | Self::Params(_)
            | Self::Headers(_)
            | Self::Http(_)
            | Self::DocumentDownload(_) => false,
        }
    }

    pub fn http_status_code(&self) -> Option<u16> {
        if let Some(response) = self.upstream_response() {
            return Some(response.status);
        }
        if let Self::Http(error) = self
            && let Some(status) = error.status()
        {
            return Some(status);
        }
        if let Self::Auth(error) = self
            && litellm_error::find::<litellm_auth_aws::Error>(error)
                .is_some_and(litellm_auth_aws::Error::is_unusable_caller_credentials)
        {
            return Some(401);
        }
        self.is_request().then_some(400)
    }

    pub fn is_unreachable_document(&self) -> bool {
        matches!(self, Self::DocumentDownload(error) if error.is_unreachable_media())
    }

    pub fn is_request(&self) -> bool {
        match self {
            Self::EmptyFile
            | Self::InvalidMimeType(_)
            | Self::UnsupportedDocument { .. }
            | Self::RejectedDocument { .. }
            | Self::RequestFormat
            | Self::RequestField { .. }
            | Self::MissingField(_)
            | Self::MissingDocumentUrl
            | Self::InvalidDataUri
            | Self::InlineDocumentTooLarge
            | Self::Pages { .. }
            | Self::Features { .. }
            | Self::OutputContentFormat { .. }
            | Self::UnsupportedParam { .. }
            | Self::DotModel
            | Self::InvalidProvider(_)
            | Self::InvalidModel { .. }
            | Self::Params(_)
            | Self::Headers(_) => true,
            Self::Auth(error) => {
                error.is_request()
                    || litellm_error::find::<litellm_auth_aws::Error>(error)
                        .is_some_and(litellm_auth_aws::Error::is_request)
            }
            Self::Http(error) => error.is_request(),
            Self::DocumentDownload(error) => error.is_request() || error.is_unreachable_media(),
            Self::Provider { .. }
            | Self::FileRead { .. }
            | Self::DocumentTask(_)
            | Self::TooLarge { .. }
            | Self::ResponseField { .. }
            | Self::EmptyContent
            | Self::OperationStatus(_)
            | Self::NumericRange(_)
            | Self::PollLocation
            | Self::InvalidPollUrl { .. }
            | Self::PollOrigin
            | Self::PollTimeout
            | Self::MissingCredential { .. }
            | Self::Secret(_)
            | Self::Host(_)
            | Self::HostCall => false,
        }
    }

    pub fn is_response(&self) -> bool {
        match self {
            Self::TooLarge { .. }
            | Self::ResponseField { .. }
            | Self::EmptyContent
            | Self::OperationStatus(_)
            | Self::NumericRange(_)
            | Self::PollLocation
            | Self::InvalidPollUrl { .. }
            | Self::PollOrigin
            | Self::PollTimeout => true,
            Self::Http(error) => error.is_response(),
            Self::Provider { .. }
            | Self::EmptyFile
            | Self::FileRead { .. }
            | Self::DocumentTask(_)
            | Self::InvalidMimeType(_)
            | Self::UnsupportedDocument { .. }
            | Self::RejectedDocument { .. }
            | Self::RequestFormat
            | Self::RequestField { .. }
            | Self::MissingField(_)
            | Self::MissingDocumentUrl
            | Self::InvalidDataUri
            | Self::InlineDocumentTooLarge
            | Self::Pages { .. }
            | Self::Features { .. }
            | Self::OutputContentFormat { .. }
            | Self::UnsupportedParam { .. }
            | Self::DotModel
            | Self::InvalidProvider(_)
            | Self::InvalidModel { .. }
            | Self::MissingCredential { .. }
            | Self::Secret(_)
            | Self::Host(_)
            | Self::HostCall
            | Self::Auth(_)
            | Self::Params(_)
            | Self::Headers(_)
            | Self::DocumentDownload(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn aws(failure: litellm_auth_aws::Error) -> Error {
        Error::Auth(litellm_auth::Error::from(failure))
    }

    fn process_failure() -> Source {
        Source::new(io::Error::other("credential process exited with status 1"))
    }

    #[rstest]
    #[case::missing_profile(
        aws(litellm_auth_aws::Error::ProfileNotFound { profile: "absent".into() }),
        Some(401)
    )]
    #[case::sso_login(
        aws(litellm_auth_aws::Error::SsoLoginRequired {
            profile: "sso".into(),
            source: process_failure(),
        }),
        Some(401)
    )]
    #[case::credential_process(
        aws(litellm_auth_aws::Error::Credentials {
            flow: litellm_auth_aws::CredentialFlow::Profile,
            source: process_failure(),
        }),
        None
    )]
    #[case::web_identity_token_naming_the_environment(
        aws(litellm_auth_aws::Error::WebIdentityTokenReference),
        Some(400)
    )]
    #[case::web_identity_token_reference_resolving_to_nothing(
        aws(litellm_auth_aws::Error::Credentials {
            flow: litellm_auth_aws::CredentialFlow::WebIdentity,
            source: Source::new(litellm_auth_aws::Error::MissingWebIdentityToken),
        }),
        Some(401)
    )]
    #[case::web_identity_token_secret_store_outage(
        aws(litellm_auth_aws::Error::Credentials {
            flow: litellm_auth_aws::CredentialFlow::WebIdentity,
            source: Source::new(litellm_auth_aws::Error::WebIdentityToken(process_failure())),
        }),
        None
    )]
    #[case::missing_azure_key(
        Error::Auth(litellm_auth::Error::MissingApiKey {
            provider: "Azure AI",
            environment_variable: "AZURE_AI_API_KEY",
        }),
        None
    )]
    fn aws_credentials_the_caller_must_fix_answer_4xx(
        #[case] error: Error,
        #[case] status: Option<u16>,
    ) {
        assert_eq!(error.http_status_code(), status);
    }
}

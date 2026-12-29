use aws_config::imds::client::error::ImdsError;
use aws_credential_types::provider::error::CredentialsError;
use aws_sdk_sso::operation::get_role_credentials::GetRoleCredentialsError;
use aws_sdk_sts::{
    error::ErrorMetadata,
    operation::{
        assume_role::AssumeRoleError, assume_role_with_web_identity::AssumeRoleWithWebIdentityError,
    },
};
use aws_smithy_runtime_api::client::{
    orchestrator::HttpResponse,
    result::{ConnectorError, SdkError},
};
use litellm_error::Source;

#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
pub enum Error {
    #[error("AWS credential provider returned expired credentials")]
    ExpiredCredentials,
    #[error("could not load AWS {flow} credentials")]
    Credentials {
        flow: CredentialFlow,
        #[source]
        source: Source,
    },
    /// The named profile is in neither the AWS config nor the credentials file, which botocore
    /// raises as `ProfileNotFound`.
    #[error("the AWS profile {profile} is not in the AWS config or credentials files")]
    ProfileNotFound { profile: String },
    /// The profile signs in through AWS SSO and its cached login is absent, expired or refused.
    #[error("the AWS SSO login of profile {profile} is missing or expired, run `aws sso login`")]
    SsoLogin {
        profile: String,
        #[source]
        source: Source,
    },
    /// The profile names part of a credential source, which botocore raises as `PartialCredentialsError`.
    #[error("the AWS profile {profile} has no {missing}")]
    IncompleteProfile {
        profile: String,
        missing: &'static str,
    },
    /// The profile signs in with `aws login`, which the AWS SDK here is built without.
    #[error("the AWS profile {profile} signs in with `aws login`, which is not supported here")]
    LoginSession { profile: String },
    #[error(
        "the AWS web identity token must name a secret or an oidc/ provider, not an environment variable"
    )]
    WebIdentityTokenReference,
    #[error("the AWS web identity token reference resolved to no token")]
    MissingWebIdentityToken,
    #[error("could not read the AWS web identity token")]
    WebIdentityToken(#[source] Source),
    #[error("AWS web identity response had no credentials")]
    MissingWebIdentityCredentials,
    #[error("AWS web identity response had an invalid expiration")]
    WebIdentityExpiration(#[source] Source),
    #[error("header {name} has a value that is not visible ASCII")]
    NonAsciiHeader { name: String },
    #[error("{stage}")]
    Signing {
        stage: SigningStage,
        #[source]
        source: Source,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CredentialFlow {
    #[error("profile")]
    Profile,
    #[error("default chain")]
    DefaultChain,
    #[error("assumed role")]
    AssumeRole,
    #[error("web identity")]
    WebIdentity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SigningStage {
    #[error("SigV4 signing parameters are invalid")]
    Parameters,
    #[error("SigV4 cannot sign this request")]
    Request,
    #[error("SigV4 could not compute the signature")]
    Signature,
    #[error("SigV4 produced an invalid header")]
    Output,
}

/// Why an STS call made to acquire credentials failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StsFailure {
    /// STS refused the web identity token the caller configured.
    InvalidWebIdentityToken { message: String },
    /// STS answered `operation` with an error code, such as `AccessDenied` or `ExpiredToken`.
    Rejected {
        operation: &'static str,
        code: String,
        message: String,
    },
    /// No answer came back from STS.
    Unreachable,
}

impl Error {
    pub fn sts_failure(&self) -> Option<StsFailure> {
        let Self::Credentials { flow, source } = self else {
            return None;
        };
        let cause: &(dyn std::error::Error + 'static) = &**source;
        let rejected = |operation: &'static str, meta: &ErrorMetadata| {
            Some(StsFailure::Rejected {
                operation,
                code: meta.code()?.to_owned(),
                message: meta.message().unwrap_or_default().to_owned(),
            })
        };
        if let Some(error) = litellm_error::find::<AssumeRoleWithWebIdentityError>(cause) {
            return match (flow, error) {
                (
                    CredentialFlow::WebIdentity,
                    AssumeRoleWithWebIdentityError::InvalidIdentityTokenException(_),
                ) => Some(StsFailure::InvalidWebIdentityToken {
                    message: error.meta().message().unwrap_or_default().to_owned(),
                }),
                _ => rejected("AssumeRoleWithWebIdentity", error.meta()),
            };
        }
        if let Some(error) = litellm_error::find::<AssumeRoleError>(cause) {
            return rejected("AssumeRole", error.meta());
        }
        let call: &(dyn std::error::Error + 'static) =
            match litellm_error::find::<SdkError<AssumeRoleError, HttpResponse>>(cause) {
                Some(call) => call,
                None => litellm_error::find::<
                    SdkError<AssumeRoleWithWebIdentityError, HttpResponse>,
                >(cause)?,
            };
        if litellm_error::find::<CredentialsError>(call).is_some() {
            return None;
        }
        litellm_error::find::<ConnectorError>(call).map(|_| StsFailure::Unreachable)
    }

    /// The failure of the profile or default chain that was to provide the credentials. An assumed role
    /// signs its STS call with them, so their failure is the cause of the call's.
    fn source_failure(&self) -> Option<&CredentialsError> {
        let Self::Credentials { flow, source } = self else {
            return None;
        };
        match flow {
            CredentialFlow::DefaultChain | CredentialFlow::Profile => source.downcast_ref(),
            CredentialFlow::AssumeRole => {
                litellm_error::find::<CredentialsError>(litellm_error::find::<
                    SdkError<AssumeRoleError, HttpResponse>,
                >(&**source)?)
            }
            CredentialFlow::WebIdentity => None,
        }
    }

    /// The profile or the default chain names no credentials. As in botocore, that includes an instance
    /// metadata service that gives none, for whatever reason.
    pub fn found_no_credentials(&self) -> bool {
        match self.source_failure() {
            Some(CredentialsError::CredentialsNotLoaded(_)) => true,
            Some(failure @ CredentialsError::ProviderError(_)) => {
                std::error::Error::source(failure).is_some_and(|cause| cause.is::<ImdsError>())
            }
            _ => false,
        }
    }

    pub(crate) fn has_failed_source(&self) -> bool {
        self.source_failure().is_some()
    }

    /// The profile files hold a credential source the AWS SDK cannot use.
    pub(crate) fn has_invalid_source(&self) -> bool {
        matches!(
            self.source_failure(),
            Some(CredentialsError::InvalidConfiguration(_))
        )
    }

    /// For a profile that signs in through AWS SSO, whether logging in again fixes the failure. A
    /// service that did not answer, or answered with anything but a refused token, is an outage.
    pub(crate) fn needs_sso_login(&self) -> bool {
        let Some(source) = self.source_failure() else {
            return false;
        };
        match litellm_error::find::<SdkError<GetRoleCredentialsError, HttpResponse>>(source) {
            Some(SdkError::ServiceError(answer)) => answer.err().is_unauthorized_exception(),
            Some(_) => false,
            None => matches!(source, CredentialsError::ProviderError(_)),
        }
    }

    /// Whether AWS SSO answered that the saved login is no longer good, and not that no usable login is saved.
    pub fn sso_refused_the_login(&self) -> bool {
        matches!(
            self,
            Self::SsoLogin { source, .. }
                if litellm_error::find::<SdkError<GetRoleCredentialsError, HttpResponse>>(source).is_some()
        )
    }

    pub(crate) fn credentials<E: std::error::Error + Send + Sync + 'static>(
        flow: CredentialFlow,
    ) -> impl FnOnce(E) -> Self {
        move |source| Self::Credentials {
            flow,
            source: Source::new(source),
        }
    }

    pub(crate) fn signing<E: std::error::Error + Send + Sync + 'static>(
        stage: SigningStage,
    ) -> impl FnOnce(E) -> Self {
        move |source| Self::Signing {
            stage,
            source: Source::new(source),
        }
    }
}

impl From<Error> for litellm_auth_types::Error {
    fn from(error: Error) -> Self {
        Self::provider(error)
    }
}

#[cfg(test)]
mod tests {
    use aws_sdk_sso::types::error::UnauthorizedException;
    use aws_smithy_types::body::SdkBody;

    use super::*;

    #[rstest::rstest]
    #[case::empty_default_chain(
        CredentialFlow::DefaultChain,
        CredentialsError::not_loaded("no providers in chain provided credentials"),
        true
    )]
    #[case::failed_default_chain(
        CredentialFlow::DefaultChain,
        CredentialsError::provider_error("IMDS answered 500"),
        false
    )]
    #[case::empty_profile(
        CredentialFlow::Profile,
        CredentialsError::not_loaded("the profile has no credentials"),
        true
    )]
    fn only_a_source_that_loaded_nothing_has_no_credentials(
        #[case] flow: CredentialFlow,
        #[case] failure: CredentialsError,
        #[case] empty: bool,
    ) {
        assert_eq!(
            Error::credentials(flow)(failure).found_no_credentials(),
            empty
        );
    }

    #[rstest::rstest]
    #[case::no_saved_login(
        CredentialsError::provider_error(std::io::Error::from(std::io::ErrorKind::NotFound)),
        false
    )]
    #[case::refused_token(
        sso_answer(
            GetRoleCredentialsError::UnauthorizedException(UnauthorizedException::builder().build()),
            401
        ),
        true
    )]
    fn only_an_answer_from_sso_refuses_a_login(
        #[case] failure: CredentialsError,
        #[case] refused: bool,
    ) {
        let error = Error::SsoLogin {
            profile: "work".into(),
            source: Source::new(failure),
        };
        assert_eq!(error.sso_refused_the_login(), refused);
    }

    #[test]
    fn an_sts_answer_without_a_code_is_not_a_refusal() {
        let failure = Error::credentials(CredentialFlow::AssumeRole)(
            CredentialsError::provider_error(AssumeRoleError::unhandled("the answer is not XML")),
        );
        assert_eq!(failure.sts_failure(), None);
    }

    #[test]
    fn a_web_identity_failure_is_not_an_absence_of_credentials() {
        assert!(!Error::MissingWebIdentityToken.found_no_credentials());
    }

    fn sso_answer(error: GetRoleCredentialsError, status: u16) -> CredentialsError {
        CredentialsError::provider_error(SdkError::service_error(
            error,
            HttpResponse::new(status.try_into().unwrap(), SdkBody::empty()),
        ))
    }

    #[rstest::rstest]
    #[case::no_cached_token(
        CredentialsError::provider_error(std::io::Error::from(std::io::ErrorKind::NotFound)),
        true
    )]
    #[case::refused_token(
        sso_answer(
            GetRoleCredentialsError::UnauthorizedException(UnauthorizedException::builder().build()),
            401
        ),
        true
    )]
    #[case::service_failure(
        sso_answer(GetRoleCredentialsError::unhandled("InternalFailure"), 500),
        false
    )]
    #[case::unreachable_service(
        CredentialsError::provider_error(
            SdkError::<GetRoleCredentialsError, HttpResponse>::timeout_error("no answer")
        ),
        false
    )]
    #[case::invalid_profile(CredentialsError::invalid_configuration("no sso_region"), false)]
    fn only_a_login_the_caller_can_renew_needs_one(
        #[case] failure: CredentialsError,
        #[case] expected: bool,
    ) {
        assert_eq!(
            Error::credentials(CredentialFlow::Profile)(failure).needs_sso_login(),
            expected
        );
    }
}

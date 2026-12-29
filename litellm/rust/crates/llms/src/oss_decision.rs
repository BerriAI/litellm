//! The self-hosted Laya and Bespoke decision servers: which models they serve, and the server
//! root and key a call reaches them with

use litellm_env::Lookup;
use url::Url;

use crate::base_llm::decisions::transformation::UnsupportedDecisionsRequest;

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
pub enum OssDecisionProvider {
    #[strum(serialize = "laya")]
    Laya,
    #[strum(serialize = "bespoke")]
    Bespoke,
}

impl OssDecisionProvider {
    pub fn models(self) -> &'static [&'static str] {
        match self {
            Self::Laya => &["english", "multilingual", "typed-decisions"],
            Self::Bespoke => &["nimble-latest", "nimble", "bespokelabs/Bespoke-Nimble-9B"],
        }
    }

    fn api_base_env(self) -> &'static str {
        match self {
            Self::Laya => "LAYA_API_BASE",
            Self::Bespoke => "BESPOKE_API_BASE",
        }
    }

    fn api_key_env(self) -> &'static str {
        match self {
            Self::Laya => "LAYA_API_KEY",
            Self::Bespoke => "BESPOKE_API_KEY",
        }
    }

    pub fn secret_names(self) -> Vec<&'static str> {
        vec![self.api_base_env(), self.api_key_env()]
    }
}

pub fn validate_oss_model(
    provider: OssDecisionProvider,
    model: &str,
) -> Result<String, UnsupportedDecisionsRequest> {
    if provider.models().contains(&model) {
        return Ok(model.to_owned());
    }
    Err(refused(format!(
        "{} model must be one of {}",
        <&str>::from(provider),
        provider.models().join(", ")
    )))
}

/// The server root (without a trailing `/v1`) and the key to send it. The environment key is
/// sent only to the environment's own server
pub fn oss_connection(
    provider: OssDecisionProvider,
    api_base: Option<&str>,
    api_key: Option<&str>,
    secrets: &dyn Lookup,
) -> Result<(Option<String>, Option<String>), UnsupportedDecisionsRequest> {
    let base_env = provider.api_base_env();
    let env_server = secrets
        .get(base_env)
        .filter(|base| !base.is_empty())
        .map(|base| server_root(provider, &base));
    let missing = || {
        refused(format!(
            "{} requires api_base or {base_env} pointing to its server",
            <&str>::from(provider)
        ))
    };
    let server = match api_base {
        None => env_server.clone().ok_or_else(missing)??,
        Some("") => return Err(missing()),
        Some(base) => server_root(provider, base)?,
    };
    let env_key = matches!(&env_server, Some(Ok(env_server)) if *env_server == server)
        .then(|| secrets.get(provider.api_key_env()))
        .flatten();
    let key = api_key
        .filter(|key| !key.is_empty())
        .map(str::to_owned)
        .or(env_key)
        .filter(|key| !key.is_empty());
    Ok((Some(server), key))
}

fn refused(reason: String) -> UnsupportedDecisionsRequest {
    UnsupportedDecisionsRequest { reason }
}

fn server_root(
    provider: OssDecisionProvider,
    base: &str,
) -> Result<String, UnsupportedDecisionsRequest> {
    let name: &str = provider.into();
    let url = Url::parse(base)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.has_host())
        .ok_or_else(|| {
            refused(format!(
                "{name} api_base must be an HTTP or HTTPS server URL"
            ))
        })?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(refused(format!(
            "{name} api_base must not contain credentials, a query, or a fragment"
        )));
    }
    let path = url.path().trim_end_matches('/');
    Ok(format!(
        "{}{}",
        url.origin().ascii_serialization(),
        path.strip_suffix("/v1").unwrap_or(path)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;

    const USER_INFO: &str = "user:pass";

    fn env(name: &str) -> Option<String> {
        match name {
            "LAYA_API_BASE" => Some("http://laya.internal:8000/v1/".to_owned()),
            "LAYA_API_KEY" => Some("env-key".to_owned()),
            _ => None,
        }
    }

    #[rstest]
    #[case::env_server(None, None, "http://laya.internal:8000", Some("env-key"))]
    #[case::same_server_given(
        Some("http://laya.internal:8000"),
        None,
        "http://laya.internal:8000",
        Some("env-key")
    )]
    #[case::other_server(Some("https://other.example/v1"), None, "https://other.example", None)]
    #[case::own_key(
        Some("https://other.example"),
        Some("mine"),
        "https://other.example",
        Some("mine")
    )]
    fn the_environment_key_goes_only_to_the_environment_server(
        #[case] api_base: Option<&str>,
        #[case] api_key: Option<&str>,
        #[case] server: &str,
        #[case] key: Option<&str>,
    ) {
        let (resolved_base, resolved_key) =
            oss_connection(OssDecisionProvider::Laya, api_base, api_key, &env).unwrap();

        assert_eq!(resolved_base.as_deref(), Some(server));
        assert_eq!(resolved_key.as_deref(), key);
    }

    #[rstest]
    #[case::version_path("http://laya.internal/v1/", "http://laya.internal")]
    #[case::host_named_v1("http://v1", "http://v1")]
    #[case::host_named_v1_with_port("http://v1:8000/", "http://v1:8000")]
    #[case::nested_path("https://gateway.example/laya/v1", "https://gateway.example/laya")]
    #[case::version_in_the_middle(
        "https://gateway.example/v1/laya",
        "https://gateway.example/v1/laya"
    )]
    fn only_a_trailing_v1_path_segment_is_dropped(#[case] api_base: &str, #[case] server: &str) {
        let (resolved_base, _) = oss_connection(
            OssDecisionProvider::Bespoke,
            Some(api_base),
            None,
            &|_: &str| None,
        )
        .unwrap();

        assert_eq!(resolved_base.as_deref(), Some(server));
    }

    #[rstest]
    #[case::laya(OssDecisionProvider::Laya, "LAYA_API_BASE")]
    #[case::bespoke(OssDecisionProvider::Bespoke, "BESPOKE_API_BASE")]
    fn the_server_is_read_from_the_providers_environment(
        #[case] provider: OssDecisionProvider,
        #[case] base_env: &str,
    ) {
        let secrets = |name: &str| (name == base_env).then(|| "http://env.internal".to_owned());

        let (resolved_base, _) = oss_connection(provider, None, None, &secrets).unwrap();

        assert_eq!(resolved_base.as_deref(), Some("http://env.internal"));
    }

    #[rstest]
    #[case::not_http("ftp://laya.internal")]
    #[case::credentials(&format!("http://{USER_INFO}@laya.internal"))]
    #[case::query("http://laya.internal/?a=1")]
    #[case::fragment("http://laya.internal/#a")]
    #[case::not_a_url("laya.internal")]
    fn an_api_base_that_is_not_a_plain_server_url_is_refused(#[case] api_base: &str) {
        assert!(oss_connection(OssDecisionProvider::Laya, Some(api_base), None, &env).is_err());
    }

    #[rstest]
    fn a_missing_api_base_is_refused() {
        assert!(oss_connection(OssDecisionProvider::Bespoke, None, None, &|_: &str| None).is_err());
    }

    #[rstest]
    #[case::listed(OssDecisionProvider::Bespoke, "nimble", true)]
    #[case::other_providers(OssDecisionProvider::Bespoke, "english", false)]
    fn only_the_providers_own_models_are_accepted(
        #[case] provider: OssDecisionProvider,
        #[case] model: &str,
        #[case] accepted: bool,
    ) {
        assert_eq!(validate_oss_model(provider, model).is_ok(), accepted);
    }
}

//! The providers whose realtime WebSocket API the gateway passes through, each as data.

use axum::http::{HeaderValue, header::InvalidHeaderValue};
use litellm_env::Lookup;
use litellm_gateway_auth::AuthorizationHeaderScheme;
use litellm_secret_value::SecretValue;
use strum::{IntoStaticStr, VariantArray};
use url::Url;

use crate::Error;

/// One upstream realtime API. AssemblyAI's EU region is its own upstream, with the same key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, IntoStaticStr, VariantArray)]
pub enum Provider {
    #[strum(serialize = "deepgram")]
    Deepgram,
    #[strum(serialize = "assemblyai")]
    AssemblyAi,
    #[strum(serialize = "eu.assemblyai")]
    AssemblyAiEu,
    #[strum(serialize = "mistral")]
    Mistral,
}

impl Provider {
    /// Every gateway path that opens a session with this provider.
    pub fn paths(self) -> &'static [&'static str] {
        match self {
            Self::Deepgram => &["/deepgram/v1/listen", "/deepgram/listen"],
            Self::AssemblyAi => &["/assemblyai/v3/ws"],
            Self::AssemblyAiEu => &["/eu.assemblyai/v3/ws"],
            Self::Mistral => &["/mistral/v1/audio/transcriptions/realtime"],
        }
    }

    /// The provider a gateway path opens a session with.
    pub fn of_path(path: &str) -> Option<Self> {
        Self::VARIANTS
            .iter()
            .copied()
            .find(|provider| provider.paths().contains(&path))
    }

    /// The provider a deployment's model names, as Python's `LlmProviders` spells it.
    pub fn llm_provider(self) -> &'static str {
        match self {
            Self::Deepgram => "deepgram",
            Self::AssemblyAi | Self::AssemblyAiEu => "assemblyai",
            Self::Mistral => "mistral",
        }
    }

    /// The variable the provider's key is read from, as the Python proxy's pass-through reads it.
    pub fn key_variable(self) -> &'static str {
        match self {
            Self::Deepgram => "DEEPGRAM_API_KEY",
            Self::AssemblyAi | Self::AssemblyAiEu => "ASSEMBLYAI_API_KEY",
            Self::Mistral => "MISTRAL_API_KEY",
        }
    }

    /// How the provider reads its key, which is how its own SDK sends one.
    pub fn scheme(self) -> AuthorizationHeaderScheme {
        match self {
            Self::Deepgram => AuthorizationHeaderScheme::Token,
            Self::AssemblyAi | Self::AssemblyAiEu => AuthorizationHeaderScheme::Bare,
            Self::Mistral => AuthorizationHeaderScheme::Bearer,
        }
    }

    /// The `Authorization` schemes a caller's key is read in on this provider's paths: `Bearer`,
    /// which every LiteLLM client sends, then the provider's own [`Self::scheme`].
    pub fn client_schemes(self) -> &'static [AuthorizationHeaderScheme] {
        match self.scheme() {
            AuthorizationHeaderScheme::Bearer => &[AuthorizationHeaderScheme::Bearer],
            AuthorizationHeaderScheme::Token => &[
                AuthorizationHeaderScheme::Bearer,
                AuthorizationHeaderScheme::Token,
            ],
            AuthorizationHeaderScheme::Bare => &[
                AuthorizationHeaderScheme::Bearer,
                AuthorizationHeaderScheme::Bare,
            ],
        }
    }

    /// The provider's key, read from `environment` each time it is asked for.
    pub fn key(self, environment: &dyn Lookup) -> Option<SecretValue> {
        environment
            .truthy(self.key_variable())
            .map(SecretValue::new)
    }

    /// A variable that, if set, overrides the provider's origin.
    fn origin_variable(self) -> Option<&'static str> {
        match self {
            Self::Deepgram => Some("DEEPGRAM_API_BASE"),
            Self::Mistral => Some("MISTRAL_API_BASE"),
            Self::AssemblyAi | Self::AssemblyAiEu => None,
        }
    }

    fn origin(self) -> &'static str {
        match self {
            Self::Deepgram => "wss://api.deepgram.com",
            Self::AssemblyAi => "wss://streaming.assemblyai.com",
            Self::AssemblyAiEu => "wss://streaming.eu.assemblyai.com",
            Self::Mistral => "wss://api.mistral.ai",
        }
    }

    fn path(self) -> &'static str {
        match self {
            Self::Deepgram => "/v1/listen",
            Self::AssemblyAi | Self::AssemblyAiEu => "/v3/ws",
            Self::Mistral => "/v1/audio/transcriptions/realtime",
        }
    }

    /// The upstream URL of a session, with the client's query. An overriding origin may be
    /// `http(s)`, which is read as `ws(s)` as the Python proxy reads it, and its path is kept in
    /// front of the provider's.
    pub(crate) fn url(self, environment: &dyn Lookup, query: Option<&str>) -> Result<Url, Error> {
        let overridden = self
            .origin_variable()
            .and_then(|variable| Some((variable, environment.truthy(variable)?)));
        let (variable, origin) = match &overridden {
            Some((variable, origin)) => (*variable, origin.as_str()),
            None => ("", self.origin()),
        };
        let invalid = || Error::InvalidBase(variable);
        let mut url = Url::parse(origin).map_err(|_| invalid())?;
        let scheme = match url.scheme() {
            "ws" | "http" => "ws",
            "wss" | "https" => "wss",
            _ => return Err(invalid()),
        };
        url.set_scheme(scheme).map_err(|()| invalid())?;
        let path = format!("{}{}", url.path().trim_end_matches('/'), self.path());
        url.set_path(&path);
        url.set_query(query);
        Ok(url)
    }

    /// The `Authorization` value the provider reads its key from.
    pub(crate) fn authorization(
        self,
        key: &SecretValue,
    ) -> Result<HeaderValue, InvalidHeaderValue> {
        self.scheme().header_value(key.expose())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    struct Variables(&'static [(&'static str, &'static str)]);

    impl Lookup for Variables {
        fn get(&self, name: &str) -> Option<String> {
            self.0
                .iter()
                .find(|(variable, _)| *variable == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    #[rstest]
    #[case::deepgram("/deepgram/v1/listen", Some(Provider::Deepgram))]
    #[case::deepgram_alias("/deepgram/listen", Some(Provider::Deepgram))]
    #[case::assemblyai("/assemblyai/v3/ws", Some(Provider::AssemblyAi))]
    #[case::assemblyai_eu("/eu.assemblyai/v3/ws", Some(Provider::AssemblyAiEu))]
    #[case::mistral("/mistral/v1/audio/transcriptions/realtime", Some(Provider::Mistral))]
    #[case::deepgram_speak("/deepgram/v1/speak", None)]
    #[case::prefix_only("/deepgram/v1/listen/extra", None)]
    fn a_path_names_its_provider(#[case] path: &str, #[case] provider: Option<Provider>) {
        assert_eq!(Provider::of_path(path), provider);
    }

    #[rstest]
    #[case::query_as_sent(
        Provider::Deepgram,
        &[],
        Some("model=nova-3&encoding=linear16&sample_rate=16000"),
        "wss://api.deepgram.com/v1/listen?model=nova-3&encoding=linear16&sample_rate=16000"
    )]
    #[case::no_query(Provider::AssemblyAiEu, &[], None, "wss://streaming.eu.assemblyai.com/v3/ws")]
    #[case::replaced_origin(
        Provider::Mistral,
        &[("MISTRAL_API_BASE", "ws://127.0.0.1:9000/")],
        Some("model=voxtral"),
        "ws://127.0.0.1:9000/v1/audio/transcriptions/realtime?model=voxtral"
    )]
    #[case::https_origin_is_read_as_wss(
        Provider::Deepgram,
        &[("DEEPGRAM_API_BASE", "https://deepgram.internal")],
        None,
        "wss://deepgram.internal/v1/listen"
    )]
    #[case::origin_path_kept(
        Provider::Mistral,
        &[("MISTRAL_API_BASE", "http://127.0.0.1:9000/proxy/")],
        None,
        "ws://127.0.0.1:9000/proxy/v1/audio/transcriptions/realtime"
    )]
    #[case::empty_origin_is_unset(
        Provider::Deepgram,
        &[("DEEPGRAM_API_BASE", "")],
        None,
        "wss://api.deepgram.com/v1/listen"
    )]
    fn the_upstream_url_keeps_the_query_and_reads_a_replaced_origin(
        #[case] provider: Provider,
        #[case] variables: &'static [(&'static str, &'static str)],
        #[case] query: Option<&str>,
        #[case] url: &str,
    ) {
        assert_eq!(
            provider.url(&Variables(variables), query).unwrap().as_str(),
            url
        );
    }

    #[rstest]
    #[case::not_a_url(&[("DEEPGRAM_API_BASE", "api.deepgram.com")])]
    #[case::host_and_port(&[("DEEPGRAM_API_BASE", "localhost:9000")])]
    #[case::another_scheme(&[("DEEPGRAM_API_BASE", "ftp://api.deepgram.com")])]
    fn an_overriding_origin_that_is_no_websocket_url_names_its_variable(
        #[case] variables: &'static [(&'static str, &'static str)],
    ) {
        assert!(matches!(
            Provider::Deepgram.url(&Variables(variables), None),
            Err(Error::InvalidBase("DEEPGRAM_API_BASE"))
        ));
    }

    #[rstest]
    #[case::deepgram(Provider::Deepgram, "Token provider-key")]
    #[case::assemblyai(Provider::AssemblyAi, "provider-key")]
    #[case::assemblyai_eu(Provider::AssemblyAiEu, "provider-key")]
    #[case::mistral(Provider::Mistral, "Bearer provider-key")]
    fn each_provider_reads_its_key_in_its_own_scheme(
        #[case] provider: Provider,
        #[case] header: &str,
    ) {
        let value = provider
            .authorization(&SecretValue::new("provider-key"))
            .unwrap();
        assert_eq!(value, header);
        assert!(value.is_sensitive());
    }

    #[rstest]
    #[case::set(&[("ASSEMBLYAI_API_KEY", "key")], true)]
    #[case::empty(&[("ASSEMBLYAI_API_KEY", "")], false)]
    #[case::unset(&[], false)]
    fn a_key_is_held_only_when_its_variable_is_set(
        #[case] variables: &'static [(&'static str, &'static str)],
        #[case] held: bool,
    ) {
        assert_eq!(
            Provider::AssemblyAiEu.key(&Variables(variables)).is_some(),
            held
        );
    }
}

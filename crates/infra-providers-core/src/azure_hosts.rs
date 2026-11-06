//! The one decision of where a gateway-issued Azure AD token may be sent.

use url::Url;

pub const COGNITIVE_SERVICES_SCOPE: &str = "https://cognitiveservices.azure.com/.default";

const AD_HOST_SUFFIXES: [&str; 3] = [
    ".services.ai.azure.com",
    ".openai.azure.com",
    ".cognitiveservices.azure.com",
];

/// Whether a gateway-issued Azure AD token may be sent to `url`: an Azure AI or Azure OpenAI
/// resource host over https, never an arbitrary host a deployment names.
pub fn ad_host_allowed(url: &Url) -> bool {
    url.scheme() == "https"
        && url.host_str().is_some_and(|host| {
            let host = host.to_ascii_lowercase();
            AD_HOST_SUFFIXES.iter().any(|suffix| host.ends_with(suffix))
        })
}

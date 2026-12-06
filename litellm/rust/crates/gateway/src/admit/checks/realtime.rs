//! What a realtime session needs of the gateway beyond what every request does.

use axum::http::request::Parts;

use super::{Admit, Reason, Refused};

/// The gateway serves a session only when the provider's key variable is the key Python would
/// use. Python takes the key of a router deployment for the provider with `use_in_pass_through`
/// before any variable, and reads its variables through the secret manager as well, neither of
/// which the gateway reads. So a provider with such a deployment goes to Python, whatever its
/// region, and so does one whose variable is unset here. The variable is looked up on every
/// handshake through the lookup the realtime router opens the session with, so a session
/// admitted here finds its key there.
pub(super) fn provider_key(admit: &Admit, request: &Parts) -> Option<Reason> {
    let provider = admit.parse_realtime_request(request)?;
    if admit
        .pass_through_providers
        .iter()
        .any(|name| name == provider.llm_provider())
    {
        return Some(Reason::new(Refused::Settings, "use_in_pass_through"));
    }
    provider
        .key(&*admit.provider_keys)
        .is_none()
        .then(|| Reason::new(Refused::Settings, provider.key_variable()))
}

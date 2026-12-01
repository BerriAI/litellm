#![deny(warnings)]
#![forbid(unsafe_code)]
//! Agent platforms served as chat providers (design §7.3.8, bridge rule R2): the A2A protocol's
//! `message/send` and `message/stream` (design §8.23.7).

pub mod a2a;

/// Every agent provider: a2a.
pub fn all(deps: a2a::A2aDeps) -> Vec<litellm_ports::provider::ProviderPorts> {
    vec![a2a::A2aAdapter::new(deps).ports()]
}

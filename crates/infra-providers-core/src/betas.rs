//! The `anthropic-beta` values a call to a hosted Claude sends upstream (design §8.23.19). The
//! betas a call asks for come from the deployment and, when the deployment lets the header
//! through, from the client; each one is placed by the active beta header catalog for the
//! provider that hosts the model. A beta the catalog does not name for the provider is dropped:
//! the catalog is an allowlist and a client header never widens it.

use std::collections::BTreeSet;

use http::HeaderValue;
use litellm_ports::provider::{BetaPlacements, DeploymentView};

/// The request header the betas travel in.
pub const BETA_HEADER: &str = "anthropic-beta";
/// Deployment parameter: comma separated `anthropic-beta` values the deployment asks for.
pub const PARAM_ANTHROPIC_BETA: &str = "anthropic_beta";

/// The betas a call asks for, comma separated: the deployment's own, plus the client's when the
/// deployment lists the header in `forward_headers`.
pub fn requested(d: &DeploymentView<'_>, client_beta: Option<&str>) -> String {
    let own = d
        .provider_params
        .get(PARAM_ANTHROPIC_BETA)
        .map_or("", String::as_str);
    match (
        client_beta,
        d.row.params.forward_headers.contains(BETA_HEADER),
    ) {
        (Some(client), true) => format!("{own},{client}"),
        _ => own.to_owned(),
    }
}

/// The betas of one call as the provider takes them, each list once per name and sorted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Betas {
    /// The `anthropic-beta` header value, as a list.
    pub header: Vec<String>,
    /// The `anthropic_beta` body array.
    pub body: Vec<String>,
}

/// Places the comma separated `requested` betas for `provider` by `catalog`.
pub fn place(catalog: &dyn BetaPlacements, provider: &str, requested: &str) -> Betas {
    let mut header = BTreeSet::new();
    let mut body = BTreeSet::new();
    for beta in requested
        .split(',')
        .map(str::trim)
        .filter(|b| !b.is_empty())
    {
        let placed = catalog.placed(provider, beta);
        header.extend(placed.header);
        body.extend(placed.body);
    }
    Betas {
        header: header.into_iter().collect(),
        body: body.into_iter().collect(),
    }
}

impl Betas {
    /// The header value, `None` when no beta travels in the header.
    pub fn header_value(&self) -> Option<HeaderValue> {
        if self.header.is_empty() {
            return None;
        }
        HeaderValue::from_str(&self.header.join(",")).ok()
    }
}

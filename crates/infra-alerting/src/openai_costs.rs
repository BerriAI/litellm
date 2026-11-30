//! The OpenAI organization costs endpoint as a [`BillingSource`]. The admin key comes from the
//! `[alerting.spend_capture.openai]` configuration (never an inference key), travels in the
//! `Authorization` header only and never reaches `Debug`.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use http::{HeaderValue, Method, Request};
use jiff::civil::Date;
use jiff::tz::TimeZone;
use litellm_domain::integrations::IntegrationScope;
use litellm_ports::alerting::{BillingSource, BillingSourceError};
use litellm_ports::egress::{Egress, EgressError, EgressProvider};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde::Deserialize;
use url::{Host, Url};

pub const COSTS_URL: &str = "https://api.openai.com/v1/organization/costs";

/// The only currency the gateway prices in, so the only one the bill is read in.
const CURRENCY: &str = "usd";

#[derive(Debug, thiserror::Error)]
pub enum OpenError {
    #[error(
        "the costs endpoint must be https (http only on a loopback host) and carry no \
         credentials, query or fragment"
    )]
    Endpoint,
    #[error("the egress for the costs endpoint was refused: {0}")]
    Egress(EgressError),
}

/// Whether the admin key may be sent to `endpoint`: https, or plain http to a loopback host only,
/// with no userinfo, query or fragment that could carry or redirect it.
pub fn check_endpoint(endpoint: &Url) -> Result<(), OpenError> {
    let loopback = match endpoint.host() {
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        Some(Host::Domain(name)) => name == "localhost",
        None => false,
    };
    let scheme = match endpoint.scheme() {
        "https" => true,
        "http" => loopback,
        _ => false,
    };
    let bare = endpoint.username().is_empty()
        && endpoint.password().is_none()
        && endpoint.query().is_none()
        && endpoint.fragment().is_none();
    if scheme && bare {
        Ok(())
    } else {
        Err(OpenError::Endpoint)
    }
}

pub struct OpenAiCosts {
    egress: Arc<dyn Egress>,
    endpoint: Url,
    admin_key: SecretValue,
}

impl fmt::Debug for OpenAiCosts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCosts")
            .field("endpoint", &self.endpoint.as_str())
            .finish_non_exhaustive()
    }
}

impl OpenAiCosts {
    pub fn new(
        egress: Arc<dyn Egress>,
        endpoint: Url,
        admin_key: SecretValue,
    ) -> Result<OpenAiCosts, OpenError> {
        check_endpoint(&endpoint)?;
        Ok(OpenAiCosts {
            egress,
            endpoint,
            admin_key,
        })
    }

    /// The source over the platform egress of `endpoint`.
    pub fn open(
        provider: &dyn EgressProvider,
        endpoint: Url,
        admin_key: SecretValue,
    ) -> Result<OpenAiCosts, OpenError> {
        check_endpoint(&endpoint)?;
        let egress = provider
            .egress_for(&IntegrationScope::Global, &endpoint, None)
            .map_err(OpenError::Egress)?;
        OpenAiCosts::new(egress, endpoint, admin_key)
    }

    /// The request for the one-day bucket of `day` (UTC).
    pub fn request(&self, day: Date) -> Result<Request<Bytes>, BillingSourceError> {
        let start = day
            .to_zoned(TimeZone::UTC)
            .map_err(|_| BillingSourceError::Unreadable)?
            .timestamp()
            .as_second();
        let mut auth = HeaderValue::from_str(&format!("Bearer {}", self.admin_key.expose()))
            .map_err(|_| BillingSourceError::Unreadable)?;
        auth.set_sensitive(true);
        let mut url = self.endpoint.clone();
        url.query_pairs_mut()
            .append_pair("start_time", &start.to_string())
            .append_pair("end_time", &(start + 86_400).to_string())
            .append_pair("bucket_width", "1d")
            .append_pair("limit", "1");
        Request::builder()
            .method(Method::GET)
            .uri(url.as_str())
            .header(AUTHORIZATION, auth)
            .body(Bytes::new())
            .map_err(|_| BillingSourceError::Unreadable)
    }
}

#[derive(Deserialize)]
struct Page {
    data: Vec<Bucket>,
    has_more: bool,
}

#[derive(Deserialize)]
struct Bucket {
    results: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    amount: Amount,
}

#[derive(Deserialize)]
struct Amount {
    value: Decimal,
    currency: String,
}

/// The sum of every cost result of the page. A page that says more follows, or a result in
/// another currency, is not a bill the capture check can compare, so it is unreadable.
pub fn parse_total(body: &[u8]) -> Result<Decimal, BillingSourceError> {
    let page: Page = serde_json::from_slice(body).map_err(|_| BillingSourceError::Unreadable)?;
    if page.has_more {
        return Err(BillingSourceError::Unreadable);
    }
    page.data
        .iter()
        .flat_map(|bucket| &bucket.results)
        .try_fold(Decimal::ZERO, |total, entry| {
            entry
                .amount
                .currency
                .eq_ignore_ascii_case(CURRENCY)
                .then_some(total + entry.amount.value)
                .ok_or(BillingSourceError::Unreadable)
        })
}

impl BillingSource for OpenAiCosts {
    fn billed(&self, day: Date) -> BoxFuture<'_, Result<Decimal, BillingSourceError>> {
        Box::pin(async move {
            let answer = self
                .egress
                .send(self.request(day)?)
                .await
                .map_err(|_| BillingSourceError::Unavailable)?;
            if !(200..300).contains(&answer.status) {
                return Err(BillingSourceError::Unavailable);
            }
            parse_total(&answer.body)
        })
    }
}

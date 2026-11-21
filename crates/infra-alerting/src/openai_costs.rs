//! The OpenAI organization costs endpoint as a [`BillingSource`]. The admin key comes from an
//! opened credential, travels in the `Authorization` header only and never reaches `Debug`.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use http::{HeaderValue, Method, Request};
use jiff::civil::Date;
use jiff::tz::TimeZone;
use litellm_ports::alerting::{BillingSource, BillingSourceError};
use litellm_ports::egress::Egress;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde::Deserialize;

pub const COSTS_URL: &str = "https://api.openai.com/v1/organization/costs";

pub struct OpenAiCosts {
    egress: Arc<dyn Egress>,
    admin_key: SecretValue,
}

impl fmt::Debug for OpenAiCosts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCosts").finish_non_exhaustive()
    }
}

impl OpenAiCosts {
    pub fn new(egress: Arc<dyn Egress>, admin_key: SecretValue) -> OpenAiCosts {
        OpenAiCosts { egress, admin_key }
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
        Request::builder()
            .method(Method::GET)
            .uri(format!(
                "{COSTS_URL}?start_time={start}&end_time={}&bucket_width=1d&limit=1",
                start + 86_400
            ))
            .header(AUTHORIZATION, auth)
            .body(Bytes::new())
            .map_err(|_| BillingSourceError::Unreadable)
    }
}

#[derive(Deserialize)]
struct Page {
    data: Vec<Bucket>,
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
}

/// The sum of every cost result of the page.
pub fn parse_total(body: &[u8]) -> Result<Decimal, BillingSourceError> {
    let page: Page = serde_json::from_slice(body).map_err(|_| BillingSourceError::Unreadable)?;
    Ok(page
        .data
        .iter()
        .flat_map(|bucket| &bucket.results)
        .map(|entry| entry.amount.value)
        .sum())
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

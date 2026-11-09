//! Sends encoded spans to one OTLP/HTTP endpoint and reads the answer (OTLP specification,
//! "OTLP/HTTP Response"). An exporter is a plain value built from the endpoint, the protocol and
//! the rendered headers, so every destination with the same three shares one and none carries
//! any tenant's data between sends.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use http::header::CONTENT_TYPE;
use http::{HeaderName, HeaderValue, Method, Request};
use jiff::Timestamp;
use litellm_domain::ids::EventId;
use litellm_domain::integrations::DeliveryError;
use litellm_infra_integrations_core::{classify, sink};
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceResponse;
use prost::Message;
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;

use super::config::OtlpProtocol;
use super::encode::{metrics_to_json, metrics_to_protobuf, spans_to_json, spans_to_protobuf};
use super::metrics_out::Point;
use super::span::Span;

const MAX_EXPORTERS: usize = 1024;

fn permanent(reason: &'static str) -> DeliveryError {
    DeliveryError::PermanentBatch { reason }
}

pub struct OtlpExporter {
    url: Url,
    protocol: OtlpProtocol,
    headers: Vec<(HeaderName, HeaderValue)>,
}

impl fmt::Debug for OtlpExporter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OtlpExporter")
            .field("host", &self.url.host_str())
            .field("protocol", &self.protocol)
            .field(
                "headers",
                &self
                    .headers
                    .iter()
                    .map(|(name, _)| name)
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl OtlpExporter {
    pub fn new(url: Url, protocol: OtlpProtocol, headers: Vec<(HeaderName, HeaderValue)>) -> Self {
        Self {
            url,
            protocol,
            headers,
        }
    }

    fn request(&self, body: Vec<u8>, first: EventId) -> Result<Request<Bytes>, DeliveryError> {
        let mut builder = Request::builder()
            .method(Method::POST)
            .uri(self.url.as_str())
            .header(CONTENT_TYPE, self.protocol.content_type());
        for (name, value) in &self.headers {
            builder = builder.header(name.clone(), value.clone());
        }
        for (name, value) in sink::event_headers(first) {
            let value = HeaderValue::from_str(&value).map_err(|_| permanent("request_invalid"))?;
            builder = builder.header(name, value);
        }
        builder
            .body(Bytes::from(body))
            .map_err(|_| permanent("request_invalid"))
    }

    /// Posts `spans` and counts the answer: a non-2xx status through [`classify`], a 2xx whose
    /// `partial_success` rejects spans as a rejected batch the framework bisects.
    pub async fn export(
        &self,
        egress: &dyn Egress,
        spans: &[Span],
        first: EventId,
        now: Timestamp,
    ) -> Result<(), DeliveryError> {
        let body = match self.protocol {
            OtlpProtocol::HttpProtobuf => spans_to_protobuf(spans),
            OtlpProtocol::HttpJson => {
                spans_to_json(spans).map_err(|_| permanent("unencodable_batch"))?
            }
        };
        let answer = self.post(egress, body, first, now).await?;
        if rejected_spans(self.protocol, &answer) > 0 {
            return Err(DeliveryError::PermanentEvent { index: None });
        }
        Ok(())
    }

    /// Posts `points` as delta sums. The answer is counted by status alone: a data point the
    /// receiver rejects is not retried, since resending the accepted ones would count them twice.
    pub async fn export_metrics(
        &self,
        egress: &dyn Egress,
        points: &[Point],
        first: EventId,
        now: Timestamp,
    ) -> Result<(), DeliveryError> {
        let body = match self.protocol {
            OtlpProtocol::HttpProtobuf => metrics_to_protobuf(points),
            OtlpProtocol::HttpJson => {
                metrics_to_json(points).map_err(|_| permanent("unencodable_batch"))?
            }
        };
        self.post(egress, body, first, now).await.map(|_| ())
    }

    async fn post(
        &self,
        egress: &dyn Egress,
        body: Vec<u8>,
        first: EventId,
        now: Timestamp,
    ) -> Result<EgressResponse, DeliveryError> {
        let answer = egress
            .send(self.request(body, first)?)
            .await
            .map_err(EgressError::delivery_error)?;
        classify::outcome(&answer, now)?;
        Ok(answer)
    }
}

fn count_of(value: &Value) -> i64 {
    match value {
        Value::Number(number) => number.as_i64().unwrap_or(0),
        Value::String(text) => text.parse().unwrap_or(0),
        _ => 0,
    }
}

fn rejected_spans(protocol: OtlpProtocol, answer: &EgressResponse) -> i64 {
    match protocol {
        OtlpProtocol::HttpProtobuf => ExportTraceServiceResponse::decode(answer.body.as_ref())
            .ok()
            .and_then(|response| response.partial_success)
            .map_or(0, |partial| partial.rejected_spans),
        OtlpProtocol::HttpJson => serde_json::from_slice::<Value>(&answer.body)
            .ok()
            .and_then(|response| {
                let partial = response
                    .get("partialSuccess")
                    .or_else(|| response.get("partial_success"))?;
                let rejected = partial
                    .get("rejectedSpans")
                    .or_else(|| partial.get("rejected_spans"))?;
                Some(count_of(rejected))
            })
            .unwrap_or(0),
    }
}

type ExporterKey = [u8; 32];

fn key_of(url: &Url, protocol: OtlpProtocol, headers: &[(HeaderName, HeaderValue)]) -> ExporterKey {
    let mut digest = Sha256::new();
    let mut part = |bytes: &[u8]| {
        digest.update(u64::try_from(bytes.len()).unwrap_or(u64::MAX).to_be_bytes());
        digest.update(bytes);
    };
    part(url.as_str().as_bytes());
    part(protocol.as_str().as_bytes());
    for (name, value) in headers {
        part(name.as_str().as_bytes());
        part(value.as_bytes());
    }
    digest.finalize().into()
}

/// The exporters in use, one per distinct `(endpoint, protocol, headers)`. The key is a digest,
/// so a header secret is never kept as text, and it holds no scope, org or team: two tenants that
/// name the same endpoint with the same headers share one exporter, which holds no events.
#[derive(Default)]
pub struct ExporterPool {
    exporters: Mutex<HashMap<ExporterKey, Arc<OtlpExporter>>>,
}

impl ExporterPool {
    pub fn exporter(
        &self,
        url: &Url,
        protocol: OtlpProtocol,
        headers: Vec<(HeaderName, HeaderValue)>,
    ) -> Arc<OtlpExporter> {
        let key = key_of(url, protocol, &headers);
        let mut exporters = self
            .exporters
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = exporters.get(&key) {
            return Arc::clone(found);
        }
        if exporters.len() >= MAX_EXPORTERS {
            let evicted = exporters.keys().next().copied();
            if let Some(evicted) = evicted {
                exporters.remove(&evicted);
            }
        }
        let built = Arc::new(OtlpExporter::new(url.clone(), protocol, headers));
        exporters.insert(key, Arc::clone(&built));
        built
    }

    pub fn len(&self) -> usize {
        self.exporters
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

//! Cohere rerank (design §7.4.2 E-P5T23-3): `POST /v2/rerank` with string documents. The response
//! reports `meta.billed_units`; a call is billed in the search units it reports, else in the
//! input tokens it reports, never in both, and a response that reports neither settles at the
//! admission bound.

use std::collections::BTreeSet;

use bytes::Bytes;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundUnit, PRICE_MISSING, Unboundable, UpperBound, price_upper_bound,
    require_prices, unit_upper_bound,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::media::{MediaBody, bound_inputs};
use litellm_ports::provider::{
    Call, DeploymentView, ParamMatrix, Provider, RerankProvider, UnaryResult, UpstreamError,
    upstream_model_of,
};
use litellm_protocol::rerank;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{CohereAdapter, MAX_RESPONSE_BYTES, fail, malformed, refused};

const RERANK_PATH: &str = "/v2/rerank";
const SUPPORTED: [&str; 6] = [
    "model",
    "query",
    "documents",
    "top_n",
    "max_tokens_per_doc",
    "return_documents",
];

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn present(request: &rerank::Request) -> Vec<String> {
    [
        ("top_n", request.top_n.is_some()),
        ("max_tokens_per_doc", request.max_tokens_per_doc.is_some()),
        ("return_documents", request.return_documents.is_some()),
        ("rank_fields", request.rank_fields.is_some()),
        ("max_chunks_per_doc", request.max_chunks_per_doc.is_some()),
    ]
    .into_iter()
    .filter(|(_, set)| *set)
    .map(|(name, _)| name.to_owned())
    .chain(request.extra.keys().cloned())
    .collect()
}

fn document_text(document: &Value) -> Result<&str, UpstreamError> {
    match document {
        Value::String(text) => Ok(text),
        Value::Object(fields) if fields.len() == 1 => fields
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(bad_request),
        _ => Err(bad_request()),
    }
}

fn wire_body(request: &rerank::Request, model: &str) -> Result<Value, UpstreamError> {
    if request.documents.is_empty() || request.top_n == Some(0) {
        return Err(bad_request());
    }
    let documents = request
        .documents
        .iter()
        .map(document_text)
        .collect::<Result<Vec<_>, _>>()?;
    let mut body = json!({"model": model, "query": request.query, "documents": documents});
    if let Some(fields) = body.as_object_mut() {
        if let Some(top) = request.top_n {
            fields.insert("top_n".to_owned(), json!(top));
        }
        if let Some(tokens) = request.max_tokens_per_doc {
            fields.insert("max_tokens_per_doc".to_owned(), json!(tokens));
        }
    }
    Ok(body)
}

#[derive(Deserialize)]
struct Wire {
    id: Option<String>,
    results: Vec<Item>,
    meta: Option<WireMeta>,
}

#[derive(Deserialize)]
struct Item {
    index: u32,
    relevance_score: f64,
}

#[derive(Deserialize)]
struct WireMeta {
    api_version: Option<Value>,
    billed_units: Option<Billed>,
}

#[derive(Deserialize)]
struct Billed {
    search_units: Option<u64>,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

fn usage_of(billed: Option<&Billed>) -> Usage {
    let mut usage = Usage {
        requests: 1,
        ..Usage::default()
    };
    let Some(billed) = billed else {
        return usage;
    };
    match (billed.search_units, billed.input_tokens) {
        (Some(units), _) => {
            usage
                .service
                .insert(ServiceUnit::RerankSearchUnits, Quantity::from_u64(units));
        }
        (None, Some(tokens)) => usage.input_uncached = tokens,
        (None, None) => {}
    }
    usage
}

fn response(
    bytes: &[u8],
    request: &rerank::Request,
) -> Result<(rerank::Response, Usage), UpstreamError> {
    let wire: Wire = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let echo = request.return_documents == Some(true);
    let mut seen = BTreeSet::new();
    let results = wire
        .results
        .into_iter()
        .map(|item| {
            let document = request
                .documents
                .get(usize::try_from(item.index).map_err(|_| malformed())?)
                .ok_or_else(malformed)?;
            if !seen.insert(item.index) {
                return Err(malformed());
            }
            Ok(rerank::RerankResult {
                index: item.index,
                relevance_score: item.relevance_score,
                document: echo
                    .then(|| json!({"text": document_text(document).unwrap_or_default()})),
                extra: litellm_protocol::Extra::default(),
            })
        })
        .collect::<Result<Vec<_>, UpstreamError>>()?;
    let usage = usage_of(
        wire.meta
            .as_ref()
            .and_then(|meta| meta.billed_units.as_ref()),
    );
    let meta = wire.meta.map(|meta| rerank::Meta {
        api_version: meta.api_version,
        billed_units: meta.billed_units.map(|billed| rerank::BilledUnits {
            search_units: billed.search_units,
            input_tokens: billed.input_tokens,
            output_tokens: billed.output_tokens,
            extra: litellm_protocol::Extra::default(),
        }),
        extra: litellm_protocol::Extra::default(),
    });
    Ok((
        rerank::Response {
            id: wire.id,
            results,
            meta,
            extra: litellm_protocol::Extra::default(),
        },
        usage,
    ))
}

impl RerankProvider for CohereAdapter {
    fn rerank<'a>(&'a self, call: Call<'a, rerank::Request>) -> UnaryResult<'a, rerank::Response> {
        Box::pin(self.rerank_call(call))
    }
}

impl CohereAdapter {
    async fn rerank_call(
        &self,
        call: Call<'_, rerank::Request>,
    ) -> Result<(rerank::Response, Usage), UpstreamError> {
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let names = present(&call.request);
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let matrix = ParamMatrix {
            supported: SUPPORTED.iter().map(|name| (*name).to_owned()).collect(),
        };
        matrix
            .check(&names, d.row.params.unsupported_params)
            .map_err(|unsupported| {
                tracing::debug!(param = %unsupported.name, "cohere_parameter_refused");
                bad_request()
            })?;
        let body = wire_body(&call.request, &model)?;
        let out = self.post(
            d,
            call.credentials,
            PodRoute::of(&call),
            RERANK_PATH,
            &body,
            false,
        )?;
        let bytes: Bytes = self
            .sender
            .exchange(out, &call.timeouts, call.request_budget, MAX_RESPONSE_BYTES)
            .await?;
        response(&bytes, &call.request)
    }

    /// The bound of a rerank call: the search units its documents can bill, one per 100.
    pub(super) fn rerank_bound(
        &self,
        d: &DeploymentView<'_>,
        body: &MediaBody,
        price: &PriceVersion,
        priced_at: jiff::Timestamp,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let MediaBody::Rerank(_) = body else {
            return Err(fail("media", "protocol_not_served"));
        };
        let ctx = PricingContext {
            at: self.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        // Ruling 118: the search-unit price before the documents are counted.
        require_prices(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &BilledUnits::of(&Usage::estimated()).service(ServiceUnit::RerankSearchUnits),
            &ctx,
        )?;
        let inputs = bound_inputs(body);
        let mut usage = Usage {
            requests: 1,
            ..Usage::estimated()
        };
        usage.service.insert(
            ServiceUnit::RerankSearchUnits,
            unit_upper_bound(BoundUnit::RerankSearchUnits, &inputs)?,
        );
        price_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        )
    }
}

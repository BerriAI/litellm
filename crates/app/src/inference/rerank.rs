//! `POST /v1/rerank` and `/v2/rerank` (design §8.18.3 A table): the endpoint over the native
//! `RerankProvider`. A Cohere-priced rerank is billed in search units, one per 100 documents.

use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::meter::{InputUnit, Meter, TokenKind};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::money::Quantity;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Outcome, Protocol, ProviderPorts};
use litellm_protocol::rerank::{Request, Response};
use rust_decimal::prelude::ToPrimitive;
use serde_json::{Value, json};

use super::embeddings::Never;
use super::media::{
    never_streams, no_output_cap, prepare_media, refuse_references, unmetered, user_identities,
};
use super::{CallEndpoint, InferenceConfig, PipelineServices, Prepared};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;

/// Documents one Cohere search unit covers.
const DOCUMENTS_PER_UNIT: u64 = 100;

fn document_text(document: &Value) -> &str {
    match document {
        Value::String(text) => text,
        Value::Object(fields) => fields
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        _ => "",
    }
}

/// The search units a rerank of `documents` documents is billed: the upstream's own figure when
/// the response carries one, otherwise one per started 100 documents.
fn search_units(response: &Response, documents: usize) -> (u64, UsageSource) {
    let billed = response
        .meta
        .as_ref()
        .and_then(|meta| meta.billed_units.as_ref())
        .and_then(|billed| billed.search_units);
    match billed {
        Some(units) => (units, UsageSource::Upstream),
        None => (
            u64::try_from(documents)
                .unwrap_or(u64::MAX)
                .div_ceil(DOCUMENTS_PER_UNIT),
            UsageSource::Estimated,
        ),
    }
}

/// `usage` with the search units a rerank of `documents` documents is billed, when the adapter
/// reported none; the booked endpoint and the attached rerank settle with it alike.
pub(crate) fn settled_usage(usage: Usage, response: &Response, documents: usize) -> Usage {
    if !unmetered(&usage) {
        return usage;
    }
    let (units, source) = search_units(response, documents);
    let mut settled = Usage {
        usage_source: source,
        ..usage
    };
    settled
        .service
        .insert(ServiceUnit::RerankSearchUnits, Quantity::from_u64(units));
    settled
}

pub struct RerankEndpoint;

impl CallEndpoint for RerankEndpoint {
    type Req = Request;
    type Resp = Response;
    type Chunk = Never;
    const PROTOCOL: Protocol = Protocol::Rerank;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;
    const STRICT_BODY: bool = true;

    no_output_cap!(Request);
    never_streams!(Request);

    fn unknown_keys(req: &Request) -> Vec<String> {
        super::extra_gate::top_level(&req.extra)
    }

    fn top_extra(req: &mut Request) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &Request) -> &str {
        &req.model
    }

    fn n(_: &Request) -> u32 {
        1
    }

    fn frozen_body(req: &Request) -> FrozenBody {
        FrozenBody::Media(MediaBody::Rerank(req.clone()))
    }

    fn identities(_: &Request) -> RequestIdentities {
        user_identities(None)
    }

    fn prefix_messages(_: &Request) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn settles_at_bound(usage: &Usage) -> bool {
        usage.usage_source == UsageSource::Estimated
            && usage.prompt_total().is_ok_and(|total| total == 0)
    }

    fn at_bound(usage: Usage, bound: &UpperBound) -> Usage {
        let quantity = bound
            .units
            .get(&Meter::Input(InputUnit::Token(TokenKind::Text)))
            .and_then(|quantity| quantity.value().ceil().to_u64());
        let Some(tokens) = quantity else {
            return usage;
        };
        tracing::info!(
            event = "rerank_tokens_settled_at_upper_bound",
            tokens,
            "the upstream billed no input tokens"
        );
        Usage {
            input_uncached: tokens,
            service: std::collections::BTreeMap::new(),
            usage_source: UsageSource::Estimated,
            ..usage
        }
    }

    fn estimate_text(req: &Request) -> String {
        std::iter::once(req.query.as_str())
            .chain(req.documents.iter().map(document_text))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn check(req: &Request, _: &InferenceConfig) -> Result<(), String> {
        if req.documents.is_empty() {
            return Err("`documents` is empty".to_owned());
        }
        if req.top_n == Some(0) {
            return Err("`top_n` must be at least 1".to_owned());
        }
        refuse_references(req, &["query", "documents"])
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: Request,
    ) -> BoxFuture<'a, Result<Prepared<Request>, AppError>> {
        prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Rerank)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Request>,
    ) -> Option<CallResult<'a, Response, Never>> {
        let documents = call.request.documents.len();
        ports.families.rerank.as_ref().map(|port| {
            let pending = port.rerank(call);
            let result: CallResult<'a, Response, Never> = Box::pin(async move {
                let (response, usage) = pending.await?;
                let usage = settled_usage(usage, &response, documents);
                Ok(Outcome::Complete(response, usage))
            });
            result
        })
    }

    fn mock_response(
        _: &Request,
        _: &str,
        _: &MockControls,
        id: &str,
        _: u64,
    ) -> Result<Response, serde_json::Error> {
        serde_json::from_value(json!({ "id": id, "results": [] }))
    }
}

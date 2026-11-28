//! Vertex AI rerank (design §7.4.2 E-P5T22-1): the Discovery Engine ranking API, `POST
//! /v1/projects/{project}/locations/{ranking_location}/rankingConfigs/default_ranking_config:rank`.
//! The response carries no billed figure, so a call is billed in queries of up to 100 records
//! computed from the request, which is also the admission bound.

use bytes::Bytes;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_ports::provider::{
    Call, DeploymentView, RerankProvider, UnaryResult, UpstreamError, upstream_model_of,
};
use litellm_protocol::rerank;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::vertex::{PARAM_PROJECT, VertexAdapter, is_google_endpoint};
use crate::{
    Attempt, JSON, MAX_RESPONSE_BYTES, endpoint, is_path_token, malformed, misconfigured, refused,
};

/// Deployment parameter: the Discovery Engine location of the ranking config (`global`, `us`,
/// `eu`), `global` when absent. It is not the model's Vertex AI location.
pub const PARAM_RANKING_LOCATION: &str = "ranking_location";
const DEFAULT_LOCATION: &str = "global";
const LOCATIONS: [&str; 3] = ["global", "us", "eu"];
const MODEL_PREFIX: &str = "semantic-ranker";
const MAX_RECORDS: usize = 1000;
const QUERY_RECORDS: u64 = 100;
const SUPPORTED: [&str; 5] = ["model", "query", "documents", "top_n", "return_documents"];

pub(crate) fn serves(model: &str) -> bool {
    model.starts_with(MODEL_PREFIX)
}

/// The queries a request is billed as: its records, 100 to a query.
pub(crate) fn billed_queries(request: &rerank::Request) -> u64 {
    let records = u64::try_from(request.documents.len()).unwrap_or(u64::MAX);
    records.div_ceil(QUERY_RECORDS).max(1)
}

pub(crate) fn usage(queries: u64) -> Usage {
    let mut usage = Usage {
        requests: 1,
        ..Usage::estimated()
    };
    usage
        .service
        .insert(ServiceUnit::RerankQueries, Quantity::from_u64(queries));
    usage
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn text<'a>(fields: &'a Map<String, Value>, name: &str) -> Result<Option<&'a str>, UpstreamError> {
    match fields.get(name) {
        None => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.as_str()).filter(|value| !value.is_empty())),
        Some(_) => Err(bad_request()),
    }
}

fn record(index: usize, document: &Value) -> Result<Value, UpstreamError> {
    let (title, content) = match document {
        Value::String(content) => (None, Some(content.as_str()).filter(|c| !c.is_empty())),
        Value::Object(fields) => {
            if fields
                .keys()
                .any(|name| !matches!(name.as_str(), "title" | "text" | "content"))
            {
                return Err(bad_request());
            }
            let content = match (text(fields, "text")?, text(fields, "content")?) {
                (Some(_), Some(_)) => return Err(bad_request()),
                (text, content) => text.or(content),
            };
            (text(fields, "title")?, content)
        }
        _ => return Err(bad_request()),
    };
    if title.is_none() && content.is_none() {
        return Err(bad_request());
    }
    let mut record = Map::new();
    record.insert("id".to_owned(), json!(index.to_string()));
    if let Some(title) = title {
        record.insert("title".to_owned(), json!(title));
    }
    if let Some(content) = content {
        record.insert("content".to_owned(), json!(content));
    }
    Ok(Value::Object(record))
}

fn present(request: &rerank::Request) -> Vec<String> {
    crate::set_names(
        &[
            ("top_n", request.top_n.is_some()),
            ("return_documents", request.return_documents.is_some()),
            ("rank_fields", request.rank_fields.is_some()),
            ("max_chunks_per_doc", request.max_chunks_per_doc.is_some()),
            ("max_tokens_per_doc", request.max_tokens_per_doc.is_some()),
        ],
        request.extra.keys(),
    )
}

fn wire_request(request: &rerank::Request, model: &str) -> Result<Vec<u8>, UpstreamError> {
    if request.documents.is_empty() || request.documents.len() > MAX_RECORDS {
        return Err(bad_request());
    }
    let records = request
        .documents
        .iter()
        .enumerate()
        .map(|(index, document)| record(index, document))
        .collect::<Result<Vec<_>, _>>()?;
    let mut body = json!({
        "model": model,
        "query": request.query,
        "records": records,
        "ignoreRecordDetailsInResponse": true
    });
    match (request.top_n, body.as_object_mut()) {
        (Some(0), _) => return Err(bad_request()),
        (Some(top), Some(fields)) => {
            fields.insert("topN".to_owned(), json!(top));
        }
        _ => {}
    }
    serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))
}

#[derive(Deserialize)]
struct Wire {
    #[serde(default)]
    records: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    id: String,
    score: f64,
}

fn response(bytes: &[u8], request: &rerank::Request) -> Result<rerank::Response, UpstreamError> {
    let wire: Wire = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let echo = request.return_documents == Some(true);
    let results = wire
        .records
        .into_iter()
        .map(|item| {
            let index: u32 = item.id.parse().map_err(|_| malformed())?;
            let document = request
                .documents
                .get(usize::try_from(index).map_err(|_| malformed())?)
                .ok_or_else(malformed)?;
            Ok(rerank::RerankResult {
                index,
                relevance_score: item.score,
                document: echo.then(|| echoed(document)),
                extra: litellm_protocol::Extra::default(),
            })
        })
        .collect::<Result<Vec<_>, UpstreamError>>()?;
    Ok(rerank::Response {
        id: None,
        results,
        meta: None,
        extra: litellm_protocol::Extra::default(),
    })
}

fn echoed(document: &Value) -> Value {
    match document {
        Value::String(text) => json!({"text": text}),
        other => other.clone(),
    }
}

/// The ranking endpoint of the deployment: Discovery Engine's own host for a Google Vertex AI
/// endpoint, the deployment's base URL as is for an endpoint the platform overrode.
pub fn ranking_url(d: &DeploymentView<'_>) -> Result<Url, UpstreamError> {
    let project = d
        .provider_params
        .get(PARAM_PROJECT)
        .map(String::as_str)
        .ok_or_else(|| misconfigured("vertex_project_missing"))?;
    if !is_path_token(project) {
        return Err(misconfigured("vertex_project"));
    }
    let location = d
        .provider_params
        .get(PARAM_RANKING_LOCATION)
        .map_or(DEFAULT_LOCATION, String::as_str);
    if !LOCATIONS.contains(&location) {
        return Err(misconfigured("vertex_ranking_location"));
    }
    let base = if is_google_endpoint(d.base_url) {
        let host = match location {
            DEFAULT_LOCATION => "discoveryengine.googleapis.com".to_owned(),
            other => format!("{other}-discoveryengine.googleapis.com"),
        };
        Url::parse(&format!("https://{host}")).map_err(|_| misconfigured("vertex_ranking_host"))?
    } else {
        d.base_url.clone()
    };
    Ok(endpoint(
        &base,
        &format!(
            "/v1/projects/{project}/locations/{location}/rankingConfigs/default_ranking_config:rank"
        ),
        None,
    ))
}

impl RerankProvider for VertexAdapter {
    fn rerank<'a>(&'a self, call: Call<'a, rerank::Request>) -> UnaryResult<'a, rerank::Response> {
        Box::pin(self.rerank_call(call))
    }
}

impl VertexAdapter {
    async fn rerank_call(
        &self,
        call: Call<'_, rerank::Request>,
    ) -> Result<(rerank::Response, Usage), UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        if !serves(&model) || !is_path_token(&model) {
            return Err(bad_request());
        }
        let attempt = Attempt::of(&call);
        let request = call.request;
        crate::check_params(&SUPPORTED, &present(&request), d)?;
        let body = wire_request(&request, &model)?;
        let url = ranking_url(d)?;
        let out = self.sender.post(&attempt, &url, Bytes::from(body), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        Ok((response(&bytes, &request)?, usage(billed_queries(&request))))
    }
}

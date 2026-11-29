//! HTTP handlers for the Rust decisions API scaffold.

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use litellm_nference_decisions::{DecisionsRequest, SystemOneRequest};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::{BodyError, Checked, Error, Host, JsonObject};

fn parse<T: DeserializeOwned>(body: Result<JsonObject, Error>) -> Result<T, Error> {
    let JsonObject(body) = body?;
    serde_json::from_value(Value::Object(body))
        .map_err(|error| Error::InvalidBody(BodyError::Json(error)))
}

fn not_implemented() -> Response {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({
            "error": {
                "message": "Rust decision inference is not implemented yet",
                "type": "not_implemented",
                "code": "not_implemented"
            }
        })),
    )
        .into_response()
}

pub(crate) async fn decisions<H: Host>(Checked { body, .. }: Checked<H, JsonObject>) -> Response {
    match parse::<DecisionsRequest>(body) {
        Ok(_) => not_implemented(),
        Err(error) => error.into_response(),
    }
}

pub(crate) async fn systemone<H: Host>(Checked { body, .. }: Checked<H, JsonObject>) -> Response {
    match parse::<SystemOneRequest>(body) {
        Ok(_) => not_implemented(),
        Err(error) => error.into_response(),
    }
}

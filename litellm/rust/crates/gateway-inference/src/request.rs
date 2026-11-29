use std::sync::Arc;

use axum::{
    body::Bytes,
    extract::{FromRequest, FromRequestParts, Multipart, Request},
    http::request::Parts,
};
use serde_json::{Map, Value};

use crate::{BodyError, Error};

pub(crate) const MAX_FILE_BYTES: usize = 50 * 1024 * 1024;
/// The largest request body an inference route reads.
pub const MAX_BODY_BYTES: usize = MAX_FILE_BYTES + 1024 * 1024;

pub(crate) struct Upload {
    pub bytes: Bytes,
    pub file_name: Option<String>,
    pub mime_type: Option<String>,
}

/// A request's JSON object body. One already in the request's extensions is taken as parsed, so
/// whoever read the body before the route does not make the route parse it again.
#[derive(Clone)]
pub struct JsonObject(pub Map<String, Value>);

/// The client's JSON object body, held once for the call's record, its route and its log. A
/// change copies it only while another of them still holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct ClientBody(Arc<Value>);

impl ClientBody {
    pub fn new(fields: Map<String, Value>) -> Self {
        Self(Arc::new(Value::Object(fields)))
    }

    pub fn fields(&self) -> &Map<String, Value> {
        match &*self.0 {
            Value::Object(fields) => fields,
            _ => unreachable!("a client body is built from an object"),
        }
    }

    pub(crate) fn fields_mut(&mut self) -> &mut Map<String, Value> {
        match Arc::make_mut(&mut self.0) {
            Value::Object(fields) => fields,
            _ => unreachable!("a client body is built from an object"),
        }
    }

    /// The body as a value its readers share.
    pub fn shared_value(&self) -> Arc<Value> {
        Arc::clone(&self.0)
    }

    /// The body's own fields, copied only while another reader still holds it.
    pub fn into_fields(self) -> Map<String, Value> {
        match Arc::unwrap_or_clone(self.0) {
            Value::Object(fields) => fields,
            _ => unreachable!("a client body is built from an object"),
        }
    }
}

impl Default for ClientBody {
    fn default() -> Self {
        Self::new(Map::new())
    }
}

pub struct RequestId(pub Option<String>);

impl<S: Send + Sync> FromRequestParts<S> for RequestId {
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self, Self::Rejection> {
        Ok(Self(
            parts
                .headers
                .get("x-request-id")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned),
        ))
    }
}

impl<S: Send + Sync> FromRequest<S> for JsonObject {
    type Rejection = Error;

    async fn from_request(mut request: Request, state: &S) -> Result<Self, Self::Rejection> {
        let parsed = request.extensions_mut().remove::<Self>();
        let body = Bytes::from_request(request, state).await.map_err(|error| {
            if error.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE {
                Error::BodyTooLarge
            } else {
                BodyError::Read(error).into()
            }
        })?;
        match parsed {
            Some(parsed) => Ok(parsed),
            None => Ok(Self(object(&body)?)),
        }
    }
}

pub(crate) struct InferenceBody {
    pub fields: Map<String, Value>,
    pub upload: Option<Upload>,
}

impl<S: Send + Sync> FromRequest<S> for InferenceBody {
    type Rejection = Error;

    async fn from_request(request: Request, state: &S) -> Result<Self, Self::Rejection> {
        let multipart = request
            .headers()
            .get("content-type")
            .and_then(|header| header.to_str().ok())
            .is_some_and(|value| {
                value
                    .to_ascii_lowercase()
                    .starts_with("multipart/form-data")
            });
        if !multipart {
            let JsonObject(fields) = JsonObject::from_request(request, state).await?;
            return Ok(Self {
                fields,
                upload: None,
            });
        }
        let multipart = Multipart::from_request(request, state)
            .await
            .map_err(BodyError::Multipart)?;
        parse_multipart(multipart).await
    }
}

fn object(body: &[u8]) -> Result<Map<String, Value>, BodyError> {
    match serde_json::from_slice(body) {
        Ok(Value::Object(body)) => Ok(body),
        Ok(_) => Err(BodyError::NotAnObject),
        Err(error) => Err(BodyError::Json(error)),
    }
}

/// The public model name the request asks for.
pub(crate) fn model(body: &Map<String, Value>) -> Result<&str, BodyError> {
    body.get("model")
        .and_then(Value::as_str)
        .ok_or(BodyError::MissingModel)
}

async fn parse_multipart(mut multipart: Multipart) -> Result<InferenceBody, Error> {
    let mut fields = Map::new();
    let mut upload = None;
    while let Some(field) = multipart.next_field().await.map_err(multipart_error)? {
        let name = field.name().unwrap_or_default().to_owned();
        if name == "file" {
            let file_name = field.file_name().map(str::to_owned);
            let mime_type = field
                .content_type()
                .and_then(|value| value.split(';').next())
                .map(str::trim)
                .filter(|value| *value != "application/octet-stream")
                .map(str::to_owned);
            let bytes = field.bytes().await.map_err(multipart_error)?;
            if bytes.len() > MAX_FILE_BYTES {
                return Err(Error::BodyTooLarge);
            }
            upload = Some(Upload {
                bytes,
                file_name,
                mime_type,
            });
        } else if name != "document" {
            let text = field.text().await.map_err(multipart_error)?;
            let value = serde_json::from_str(&text).unwrap_or(Value::String(text));
            fields.insert(name, value);
        }
    }
    Ok(InferenceBody { fields, upload })
}

fn multipart_error(error: axum::extract::multipart::MultipartError) -> Error {
    if error.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE {
        return Error::BodyTooLarge;
    }
    BodyError::MultipartField(error).into()
}

#[cfg(test)]
mod tests {
    use axum::{
        Router,
        body::{Body, to_bytes},
        extract::DefaultBodyLimit,
        routing::post,
    };
    use rstest::{fixture, rstest};
    use tower::ServiceExt;

    use super::*;

    #[fixture]
    fn limited_uploads() -> Router {
        Router::new()
            .route("/", post(|_: InferenceBody| async {}))
            .layer(DefaultBodyLimit::max(64))
    }

    #[rstest]
    #[case::json("application/json", format!("{{\"text\":\"{}\"}}", "x".repeat(64)))]
    #[case::multipart(
        "multipart/form-data; boundary=test",
        format!("--test\r\nContent-Disposition: form-data; name=\"file\"; filename=\"file.pdf\"\r\n\r\n{}\r\n--test--\r\n", "x".repeat(64)),
    )]
    #[tokio::test]
    async fn uploads_respect_the_configured_body_limit(
        limited_uploads: Router,
        #[case] content_type: &str,
        #[case] payload: String,
    ) {
        let response = limited_uploads
            .oneshot(
                Request::post("/")
                    .header("content-type", content_type)
                    .body(Body::from(payload))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 413);
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(body["error"]["type"], "request_too_large");
        assert_eq!(body["error"]["code"], 413);
    }

    fn already_parsed(sent: &'static str) -> Request {
        let parsed = serde_json::from_str(r#"{"model":"parsed"}"#).unwrap();
        let mut request = Request::post("/").body(Body::from(sent)).unwrap();
        request.extensions_mut().insert(JsonObject(parsed));
        request
    }

    #[rstest]
    #[tokio::test]
    async fn a_body_already_parsed_is_not_parsed_again() {
        let JsonObject(body) = JsonObject::from_request(already_parsed(r#"{"model":"sent"}"#), &())
            .await
            .ok()
            .unwrap();

        assert_eq!(body["model"], "parsed");
    }

    #[rstest]
    #[tokio::test]
    async fn a_body_already_parsed_is_still_held_to_the_body_limit() {
        let limited = Router::new()
            .route("/", post(|_: JsonObject| async {}))
            .layer(DefaultBodyLimit::max(8));

        let response = limited
            .oneshot(already_parsed(r#"{"model":"sent"}"#))
            .await
            .unwrap();

        assert_eq!(response.status(), 413);
    }

    #[rstest]
    fn a_client_body_is_copied_only_when_changed_while_shared() {
        let mut body = ClientBody::new(Map::from_iter([("model".to_owned(), "m".into())]));
        let unshared = Arc::as_ptr(&body.0);
        body.fields_mut().insert("stream".to_owned(), true.into());
        let logged = body.clone();
        assert!(Arc::ptr_eq(&body.shared_value(), &logged.0));
        body.fields_mut().remove("stream");
        assert_eq!(
            (
                Arc::as_ptr(&logged.0) == unshared,
                logged.fields().contains_key("stream"),
                body.into_fields(),
            ),
            (
                true,
                true,
                Map::from_iter([("model".to_owned(), "m".into())])
            )
        );
    }
}

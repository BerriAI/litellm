use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures_util::future::BoxFuture;
use litellm_auth::AuthServices;
use litellm_host::interceptors::WireRequest;
use litellm_http::{
    Client, ClientVariant, HttpClientConfig, HttpClientPool,
    media::{MediaFetcher, UrlPolicy},
    outbound::{RequestSigner, json, sign_request},
    request::header_pairs,
};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::base_llm::ocr::{
    error::Error,
    settings::OcrSettings,
    transformation::{
        BaseOcrConfig, DecodedOcrResponse, OcrRequestContext, OcrResponseContext,
        PreparedOcrRequest, decode_request_value, decode_response,
    },
};
use litellm_llms_types::formats::ocr::{LiteLLMOcrResponse, OcrDocument};
use litellm_secrets::source::SecretSource;

/// The route's view of one call, handed to provider code that has to reach the
/// caller's hooks mid-flight (guardrails on the outgoing body, raw response events).
pub trait CallHooks<E>: Send + Sync {
    fn before_provider_request(&self, wire: WireRequest) -> BoxFuture<'_, Result<WireRequest, E>>;

    fn response_received<'a>(&'a self, body: &'a [u8]) -> BoxFuture<'a, Result<(), E>>;
}

#[derive(Clone)]
pub struct OcrClient {
    provider_http: Client,
    polling_http: Client,
    document_fetcher: MediaFetcher,
    auth: Arc<AuthServices>,
    settings: OcrSettings,
    secrets: Arc<dyn SecretSource>,
    user_agent: Option<String>,
}

impl OcrClient {
    pub fn new(
        pool: &HttpClientPool,
        config: &HttpClientConfig,
        url_policy: UrlPolicy,
        auth: Arc<AuthServices>,
        settings: OcrSettings,
        secrets: Arc<dyn SecretSource>,
    ) -> Result<Self, litellm_http::Error> {
        Ok(Self {
            provider_http: pool.client(config, ClientVariant::Provider)?,
            polling_http: pool.client(config, ClientVariant::NoRedirect)?,
            document_fetcher: MediaFetcher::new(pool, config, url_policy)?,
            auth,
            settings,
            secrets,
            user_agent: config.user_agent.clone(),
        })
    }

    pub fn provider_http(&self) -> &Client {
        &self.provider_http
    }

    pub fn polling_http(&self) -> &Client {
        &self.polling_http
    }

    pub fn document_fetcher(&self) -> &MediaFetcher {
        &self.document_fetcher
    }

    pub fn auth(&self) -> &AuthServices {
        &self.auth
    }

    pub fn settings(&self) -> &OcrSettings {
        &self.settings
    }

    pub fn secret_source(&self) -> &Arc<dyn SecretSource> {
        &self.secrets
    }

    /// The operator's configured `User-Agent`, which the HTTP clients already send by default.
    pub fn user_agent(&self) -> Option<&str> {
        self.user_agent.as_deref()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn for_test() -> Self {
        Self {
            secrets: Arc::new(
                litellm_secrets::source::EnvironmentSecrets::python_compatible(Client::for_test()),
            ),
            provider_http: Client::for_test(),
            polling_http: Client::for_test(),
            document_fetcher: MediaFetcher::for_test(Client::for_test()),
            auth: Arc::new(AuthServices::default()),
            settings: OcrSettings::default(),
            user_agent: None,
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn with_provider_http(self, provider_http: Client) -> Self {
        Self {
            provider_http,
            ..self
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn with_settings(self, settings: OcrSettings) -> Self {
        Self { settings, ..self }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn with_secrets(self, secrets: Arc<dyn SecretSource>) -> Self {
        Self { secrets, ..self }
    }
}

/// Rust counterpart of `BaseLLMHTTPHandler.async_ocr`: prepare the provider request,
/// send it, and hand the response to the config for normalization.
pub async fn ocr<C: BaseOcrConfig>(
    config: &C,
    client: &OcrClient,
    request: &PreparedOcrRequest,
    hooks: &dyn CallHooks<Error>,
) -> Result<LiteLLMOcrResponse, Error> {
    let http = config.prepare_request(request, client, hooks).await?;
    let cleanup = config.request_cleanup(&http);
    let headers = header_pairs(http.headers());
    let result = send(config, client, request, hooks, http, &headers).await;
    if let Some(cleanup) = cleanup {
        let context = OcrRequestContext {
            client,
            connection: &request.connection,
        };
        config.release_request(cleanup, context, &headers).await;
    }
    result
}

async fn send<C: BaseOcrConfig>(
    config: &C,
    client: &OcrClient,
    request: &PreparedOcrRequest,
    hooks: &dyn CallHooks<Error>,
    http: reqwest::Request,
    headers: &[(String, String)],
) -> Result<LiteLLMOcrResponse, Error> {
    let url = http.url().to_string();
    let response = client
        .provider_http()
        .execute(http)
        .await
        .map_err(litellm_http::Error::from)?;
    if !response.status().is_success() {
        let status = response.status().as_u16();
        let headers = response.headers().clone();
        let body = read_error_body(response, request.connection.max_response_bytes).await?;
        return Err(config.get_error_class(body, status, headers));
    }
    let context = OcrResponseContext {
        client,
        connection: &request.connection,
        hooks,
        request_format: request.response_format()?,
        url: &url,
        headers,
        optional_params: &request.optional_params,
    };
    config
        .async_transform_ocr_response(&request.model, response, context)
        .await
}

pub async fn read_json_response<T: DeserializeOwned>(
    response: reqwest::Response,
    native: bool,
    max_response_bytes: usize,
) -> Result<DecodedOcrResponse<T>, Error> {
    let bytes = read_response_bytes(response, max_response_bytes).await?;
    decode_response(&bytes, native)
}

pub async fn read_response_bytes(
    mut response: reqwest::Response,
    limit: usize,
) -> Result<Bytes, Error> {
    if !response.status().is_success() {
        let status = response.status().as_u16();
        let headers = response.headers().clone();
        let body = read_error_body(response, limit).await?;
        return Err(Error::Provider {
            status,
            body,
            headers: Box::new(headers),
        });
    }
    if response
        .content_length()
        .is_some_and(|length| length > limit as u64)
    {
        return Err(Error::TooLarge { limit });
    }
    let mut bytes = BytesMut::new();
    while let Some(chunk) = response.chunk().await.map_err(litellm_http::Error::from)? {
        if chunk.len() > limit.saturating_sub(bytes.len()) {
            return Err(Error::TooLarge { limit });
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes.freeze())
}

async fn read_error_body(mut response: reqwest::Response, limit: usize) -> Result<String, Error> {
    let mut bytes = BytesMut::new();
    while bytes.len() < limit
        && let Some(chunk) = response.chunk().await.map_err(litellm_http::Error::from)?
    {
        let remaining = limit - bytes.len();
        bytes.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub async fn transform_request_body<C: BaseOcrConfig, B: Serialize>(
    config: &C,
    request: &PreparedOcrRequest,
    url: &str,
    headers: &[(String, String)],
    body: B,
    signer: Option<&dyn RequestSigner>,
    hooks: &dyn CallHooks<Error>,
) -> Result<reqwest::Request, Error> {
    let composed = litellm_core_utils::call_arguments::compose_body(
        &request.optional_params,
        &body,
        config.get_supported_ocr_params(&request.model),
    )?;
    config.validate_request_body(&composed)?;
    let changed = hooks
        .before_provider_request(wire_request(url, headers, composed))
        .await?;
    if !changed.body.is_object() {
        return Err(Error::RequestField {
            path: "guardrail.body".into(),
            cause: None,
        });
    }
    config.validate_request_body(&changed.body)?;
    let built = json(
        url,
        &changed.headers,
        &changed.body,
        Some(request.connection.timeout),
    )?;
    Ok(match signer {
        Some(signer) => sign_request(built, signer)?,
        None => built,
    })
}

fn wire_request(url: &str, headers: &[(String, String)], body: Value) -> WireRequest {
    WireRequest {
        url: url.into(),
        headers: headers.to_vec(),
        body,
    }
}

pub fn build_http_request(
    request: &PreparedOcrRequest,
    url: String,
    headers: Vec<(String, String)>,
    body: &impl Serialize,
) -> Result<reqwest::Request, Error> {
    Ok(json(
        &url,
        &headers,
        body,
        Some(request.connection.timeout),
    )?)
}

pub async fn guardrail_document(
    request: &PreparedOcrRequest,
    url: &str,
    headers: &[(String, String)],
    hooks: &dyn CallHooks<Error>,
) -> Result<(OcrDocument, Vec<(String, String)>), Error> {
    let body = serde_json::to_value(&request.document)
        .map_err(|error| Error::request_field("document", error))?;
    let changed = hooks
        .before_provider_request(wire_request(url, headers, body))
        .await?;
    let document = decode_request_value(changed.body, "guardrail.document")?;
    Ok((document, changed.headers))
}

pub fn body_document(body: &Value) -> Result<OcrDocument, Error> {
    let document = body
        .get("document")
        .and_then(Value::as_object)
        .ok_or_else(|| Error::RequestField {
            path: "body.document".into(),
            cause: None,
        })?;
    let source = document
        .iter()
        .filter(|(name, _)| matches!(name.as_str(), "type" | "image_url" | "document_url"))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    decode_request_value(Value::Object(source), "body.document")
}

#[cfg(test)]
mod tests {
    use crate::base_llm::ocr::{error::Error, handler::read_response_bytes};
    use rstest::rstest;
    use std::time::Duration;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    #[rstest::rstest]
    #[tokio::test]
    async fn request_timeout_has_an_http_408_status() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _connection = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(1)).await;
        });
        let error = litellm_http::Client::for_test()
            .get(format!("http://{address}"))
            .timeout(Duration::from_millis(10))
            .send()
            .await
            .unwrap_err();
        assert_eq!(
            Error::from(litellm_http::Error::from(error)).http_status_code(),
            Some(408)
        );
        server.abort();
    }

    /// Answers one request with raw `response` bytes and then holds the connection open, so a
    /// read that waits for the rest of an oversized body hangs instead of passing.
    async fn read_bounded(response: String, limit: usize) -> Result<bytes::Bytes, Error> {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            assert!(socket.read(&mut request).await.unwrap() > 0);
            socket.write_all(response.as_bytes()).await.unwrap();
            std::future::pending::<()>().await;
        });
        let response = litellm_http::Client::for_test()
            .get(format!("http://{address}"))
            .send()
            .await
            .unwrap();
        let result =
            tokio::time::timeout(Duration::from_secs(2), read_response_bytes(response, limit))
                .await;
        server.abort();
        result.expect("bounded reads must finish without waiting for the rest of an oversized body")
    }

    #[rstest]
    #[case::declared("HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\nabcdefgh")]
    #[case::chunked(
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n4\r\nefgh\r\n0\r\n\r\n"
    )]
    #[tokio::test]
    async fn a_body_of_exactly_the_limit_is_read(#[case] response: &str) {
        assert_eq!(read_bounded(response.into(), 8).await.unwrap(), "abcdefgh");
    }

    #[rstest]
    #[case::declared("HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n")]
    #[case::chunked(
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n5\r\nefghi\r\n"
    )]
    #[tokio::test]
    async fn a_body_over_the_limit_is_rejected(#[case] response: &str) {
        assert!(matches!(
            read_bounded(response.into(), 8).await,
            Err(Error::TooLarge { limit: 8 })
        ));
    }

    #[rstest]
    #[case::declared("Content-Length: 1000000")]
    #[case::chunked("Transfer-Encoding: chunked")]
    #[tokio::test]
    async fn an_oversized_error_keeps_its_status_and_a_bounded_body_without_draining(
        #[case] headers: &str,
    ) {
        let prefix = "x".repeat(4096);
        let body = match headers.starts_with("Transfer") {
            true => format!("{:x}\r\n{prefix}\r\n", prefix.len()),
            false => prefix.clone(),
        };

        let error = read_bounded(
            format!("HTTP/1.1 429 Too Many Requests\r\n{headers}\r\n\r\n{body}"),
            prefix.len(),
        )
        .await
        .unwrap_err();

        let response = error.upstream_response().expect("the provider answered");
        assert_eq!((response.status, response.body), (429, prefix.as_str()));
    }

    mod release {
        use std::sync::{Arc, Mutex};

        use futures_util::future::BoxFuture;
        use litellm_core_utils::call_arguments::CallArguments;
        use litellm_host::interceptors::WireRequest;
        use litellm_llms_types::formats::ocr::{
            LiteLLMOcrResponse, OcrDocument, OcrResponseFormat,
        };
        use rstest::rstest;
        use serde_json::{Value, json};
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        use crate::base_llm::ocr::{
            error::Error,
            handler::{CallHooks, OcrClient, ocr},
            transformation::{BaseOcrConfig, OcrConnection, OcrRequestContext, PreparedOcrRequest},
        };

        type Released = Arc<Mutex<Vec<(Value, Vec<(String, String)>)>>>;

        /// A provider whose request leaves state behind when `cleanup` is set.
        struct Leaving {
            url: String,
            cleanup: bool,
            released: Released,
        }

        struct NoHooks;

        impl CallHooks<Error> for NoHooks {
            fn before_provider_request(
                &self,
                wire: WireRequest,
            ) -> BoxFuture<'_, Result<WireRequest, Error>> {
                Box::pin(async move { Ok(wire) })
            }

            fn response_received<'a>(
                &'a self,
                _body: &'a [u8],
            ) -> BoxFuture<'a, Result<(), Error>> {
                Box::pin(async { Ok(()) })
            }
        }

        impl BaseOcrConfig for Leaving {
            type OcrParams = ();
            type ProviderRequest = Value;
            type Environment = Vec<(String, String)>;

            fn secret_names(&self) -> Vec<&'static str> {
                Vec::new()
            }

            fn map_ocr_params(&self, _: &CallArguments, _: &str) -> Result<(), Error> {
                Ok(())
            }

            async fn validate_environment(
                &self,
                _: &PreparedOcrRequest,
                _: &OcrClient,
            ) -> Result<Self::Environment, Error> {
                Ok(Vec::new())
            }

            fn get_complete_url(
                &self,
                _: &PreparedOcrRequest,
                _: &(),
                _: &Self::Environment,
            ) -> Result<String, Error> {
                Ok(self.url.clone())
            }

            fn transform_ocr_request(
                &self,
                _: &str,
                _: OcrDocument,
                _: &(),
                _: &[(String, String)],
            ) -> Result<Value, Error> {
                Ok(json!({}))
            }

            fn transform_ocr_response(
                &self,
                model: &str,
                _: &[u8],
                _: OcrResponseFormat,
            ) -> Result<LiteLLMOcrResponse, Error> {
                Ok(LiteLLMOcrResponse::new(model, Vec::new()))
            }

            async fn prepare_request(
                &self,
                _: &PreparedOcrRequest,
                _: &OcrClient,
                _: &dyn CallHooks<Error>,
            ) -> Result<reqwest::Request, Error> {
                let headers = [("authorization".to_owned(), "Bearer key".to_owned())];
                Ok(litellm_http::outbound::json(
                    &self.url,
                    &headers,
                    &json!({"source": "file-1"}),
                    None,
                )?)
            }

            fn request_cleanup(&self, request: &reqwest::Request) -> Option<Value> {
                let body = request.body()?.as_bytes()?;
                self.cleanup
                    .then(|| serde_json::from_slice::<Value>(body).unwrap()["source"].clone())
            }

            async fn release_request(
                &self,
                cleanup: Value,
                _: OcrRequestContext<'_>,
                headers: &[(String, String)],
            ) {
                self.released
                    .lock()
                    .unwrap()
                    .push((cleanup, headers.to_vec()));
            }
        }

        /// The URL of a server that answers one request with `response`, or of a closed port.
        async fn provider(response: Option<&'static str>) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            match response {
                Some(response) => {
                    tokio::spawn(async move {
                        let (mut socket, _) = listener.accept().await.unwrap();
                        let mut request = [0; 4096];
                        let _ = socket.read(&mut request).await.unwrap();
                        socket.write_all(response.as_bytes()).await.unwrap();
                    });
                }
                None => drop(listener),
            }
            format!("http://{address}/parse")
        }

        fn request() -> PreparedOcrRequest {
            PreparedOcrRequest {
                model: "model".into(),
                document: OcrDocument::DocumentUrl {
                    document_url: "data:application/pdf;base64,YWJj".into(),
                    extra_fields: Default::default(),
                },
                connection: OcrConnection::default(),
                caller_document: true,
                optional_params: CallArguments::default(),
                input_sources: Default::default(),
                azure_ad_token_provider: None,
            }
        }

        #[rstest]
        #[case::success(
            Some("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"),
            true
        )]
        #[case::error_status(
            Some(
                "HTTP/1.1 402 Payment Required\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
            ),
            false
        )]
        #[case::transport_error(None, false)]
        #[tokio::test]
        async fn state_left_by_the_request_is_released_once_whatever_the_outcome(
            #[case] response: Option<&'static str>,
            #[case] succeeds: bool,
        ) {
            let released = Released::default();
            let config = Leaving {
                url: provider(response).await,
                cleanup: true,
                released: released.clone(),
            };

            let result = ocr(&config, &OcrClient::for_test(), &request(), &NoHooks).await;

            assert_eq!(result.is_ok(), succeeds);
            let released = released.lock().unwrap();
            assert_eq!(released.len(), 1);
            assert_eq!(released[0].0, json!("file-1"));
            assert!(
                released[0]
                    .1
                    .contains(&("authorization".to_owned(), "Bearer key".to_owned()))
            );
        }

        #[tokio::test]
        async fn a_provider_without_cleanup_is_never_released() {
            let released = Released::default();
            let config = Leaving {
                url: provider(Some(
                    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                ))
                .await,
                cleanup: false,
                released: released.clone(),
            };

            ocr(&config, &OcrClient::for_test(), &request(), &NoHooks)
                .await
                .unwrap();

            assert!(released.lock().unwrap().is_empty());
        }
    }
}

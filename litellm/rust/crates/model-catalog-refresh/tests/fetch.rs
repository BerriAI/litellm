use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aws_credential_types::Credentials;
use aws_credential_types::provider::error::CredentialsError;
use aws_credential_types::provider::{ProvideCredentials, future};
use litellm_auth_gcp::{GcpAuthFuture, GcpTokenSource};
use litellm_auth_types::{Error, ErrorDetail};
use litellm_http::media::PublicDnsResolver;
use litellm_http::{Client, ClientVariant, HttpClientPool, HttpSettings, Resolution};
use litellm_model_catalog_refresh::{
    Access, Failed, Fetched, GcsAccess, RemoteSource, RetryPolicy, S3Access, Source,
};
use litellm_secret_value::SecretValue;
use rstest::rstest;

const POLICY: RetryPolicy = RetryPolicy {
    max_attempts: 3,
    timeout: Duration::from_secs(5),
    min_delay: Duration::from_millis(10),
    max_delay: Duration::from_millis(50),
};

const OK: &str =
    "HTTP/1.1 200 OK\r\nETag: \"v1\"\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
const UNAVAILABLE: &str = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const NOT_FOUND: &str = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

const SLOW_BODY: &[u8] = b"{      }";

#[derive(Clone, Copy)]
enum Reply {
    Raw(&'static str),
    Stall,
    StallBody,
    SlowBody,
    Oversized,
}

/// A scripted upstream: the n-th request gets the n-th answer, repeating the last, and every request head is kept
struct Upstream {
    base: String,
    heads: Arc<Mutex<Vec<String>>>,
}

impl Upstream {
    fn serve(replies: Vec<Reply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let heads = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&heads);
        std::thread::spawn(move || {
            for (index, stream) in listener.incoming().enumerate() {
                let reply = replies[index.min(replies.len() - 1)];
                let recorded = Arc::clone(&recorded);
                std::thread::spawn(move || {
                    let mut stream = stream.unwrap();
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut head = String::new();
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap() <= 2 {
                            break;
                        }
                        head.push_str(&line);
                    }
                    recorded.lock().unwrap().push(head);
                    match reply {
                        Reply::Raw(raw) => stream.write_all(raw.as_bytes()).unwrap(),
                        Reply::Stall => std::thread::sleep(Duration::from_secs(5)),
                        Reply::Oversized => {
                            let chunk = vec![b' '; 1024 * 1024];
                            let written = stream
                                .write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
                                .and_then(|()| {
                                    (0..=100).try_for_each(|_| stream.write_all(&chunk))
                                });
                            drop(written);
                        }
                        Reply::StallBody => {
                            stream
                                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{")
                                .unwrap();
                            std::thread::sleep(Duration::from_secs(5));
                        }
                        Reply::SlowBody => {
                            stream.set_nodelay(true).unwrap();
                            stream
                                .write_all(
                                    b"HTTP/1.1 200 OK\r\nETag: \"v1\"\r\nContent-Length: 8\r\nConnection: close\r\n\r\n",
                                )
                                .unwrap();
                            for byte in SLOW_BODY {
                                std::thread::sleep(Duration::from_millis(60));
                                stream.write_all(&[*byte]).unwrap();
                            }
                        }
                    }
                });
            }
        });
        Self { base, heads }
    }

    fn url(&self) -> String {
        format!("{}/cost.json", self.base)
    }

    fn heads(&self) -> Vec<String> {
        self.heads.lock().unwrap().clone()
    }
}

fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

#[derive(Clone, Debug)]
struct NoCredentials;

impl ProvideCredentials for NoCredentials {
    fn provide_credentials<'a>(&'a self) -> future::ProvideCredentials<'a>
    where
        Self: 'a,
    {
        future::ProvideCredentials::ready(Err(CredentialsError::not_loaded("no credentials")))
    }
}

fn keys() -> Credentials {
    Credentials::new(
        "AKIDMODELCOST",
        "model-cost-secret",
        None,
        None,
        "model-cost-test",
    )
}

fn environment() -> Access {
    Access {
        s3: S3Access::Environment { region: None },
        gcs: GcsAccess::Environment,
    }
}

fn remote(url: &str, access: Access, policy: RetryPolicy) -> RemoteSource {
    RemoteSource::new(url, Client::for_test(), access, policy)
}

async fn fetched(url: &str, policy: RetryPolicy) -> Result<Fetched, Failed> {
    remote(url, environment(), policy).fetch().await
}

#[rstest]
#[case::every_etag_joined(
    "HTTP/1.1 200 OK\r\nETag: \"a\"\r\nETag: \"b\"\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    Some("\"a\", \"b\"")
)]
#[case::no_etag(
    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    None
)]
#[tokio::test]
async fn a_200_returns_the_body_and_its_etags(
    #[case] response: &'static str,
    #[case] etag: Option<&str>,
) {
    let upstream = Upstream::serve(vec![Reply::Raw(response)]);
    assert_eq!(
        fetched(&upstream.url(), POLICY).await,
        Ok(Fetched {
            body: b"{}".to_vec(),
            etag: etag.map(str::to_owned),
        })
    );
    assert_eq!(upstream.heads().len(), 1);
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn a_fetch_runs_as_a_task_on_a_multi_thread_runtime() {
    let upstream = Upstream::serve(vec![Reply::Raw(OK)]);
    let url = upstream.url();
    let fetched = tokio::spawn(async move {
        remote(
            &url,
            Access {
                s3: S3Access::Environment { region: None },
                gcs: GcsAccess::Environment,
            },
            POLICY,
        )
        .fetch()
        .await
    })
    .await
    .unwrap();
    assert!(fetched.is_ok());
}

#[rstest]
#[tokio::test]
async fn a_redirect_is_not_followed_and_its_body_is_the_document() {
    let upstream = Upstream::serve(vec![
        Reply::Raw(
            "HTTP/1.1 301 Moved Permanently\r\nLocation: /elsewhere.json\r\nContent-Length: 7\r\nConnection: close\r\n\r\n{\"a\":1}",
        ),
        Reply::Raw(OK),
    ]);
    assert_eq!(
        fetched(&upstream.url(), POLICY).await,
        Ok(Fetched {
            body: b"{\"a\":1}".to_vec(),
            etag: None,
        })
    );
    assert_eq!(upstream.heads().len(), 1);
}

#[rstest]
#[tokio::test]
async fn a_retry_after_shorter_than_the_backoff_is_honored() {
    let upstream = Upstream::serve(vec![Reply::Raw(UNAVAILABLE), Reply::Raw(OK)]);
    let policy = RetryPolicy {
        min_delay: Duration::from_secs(10),
        max_delay: Duration::from_secs(10),
        ..POLICY
    };
    let fetched = tokio::time::timeout(Duration::from_secs(2), fetched(&upstream.url(), policy))
        .await
        .expect("Retry-After: 0 replaces the 10s backoff");
    assert!(fetched.is_ok(), "{fetched:?}");
    assert_eq!(upstream.heads().len(), 2);
}

#[rstest]
#[tokio::test]
async fn retryable_failures_stop_at_the_attempt_limit() {
    let upstream = Upstream::serve(vec![Reply::Raw(UNAVAILABLE)]);
    let url = upstream.url();
    assert_eq!(
        fetched(&url, POLICY).await,
        Err(Failed {
            reason: format!("HTTP 503 from {url} (after 3 attempts)"),
            retryable: true,
            retry_after: Some(Duration::ZERO),
        })
    );
    assert_eq!(upstream.heads().len(), 3);
}

#[rstest]
#[tokio::test]
async fn a_404_fails_on_the_first_attempt() {
    let upstream = Upstream::serve(vec![Reply::Raw(NOT_FOUND)]);
    let url = upstream.url();
    assert_eq!(
        fetched(&url, POLICY).await,
        Err(Failed {
            reason: format!("HTTP 404 from {url}"),
            retryable: false,
            retry_after: None,
        })
    );
    assert_eq!(upstream.heads().len(), 1);
}

#[rstest]
#[tokio::test]
async fn a_stalled_response_times_out_and_is_retried() {
    let upstream = Upstream::serve(vec![Reply::Stall]);
    let url = upstream.url();
    let policy = RetryPolicy {
        max_attempts: 2,
        timeout: Duration::from_millis(100),
        ..POLICY
    };
    let failed = fetched(&url, policy).await.unwrap_err();
    assert!(
        failed
            .reason
            .starts_with(&format!("error fetching {url}: "))
            && failed.reason.ends_with(" (after 2 attempts)"),
        "{}",
        failed.reason
    );
    assert!(failed.retryable);
    assert_eq!(upstream.heads().len(), 2);
}

#[rstest]
#[tokio::test]
async fn a_failure_reason_drops_url_credentials() {
    let upstream = Upstream::serve(vec![Reply::Raw(NOT_FOUND)]);
    let address = upstream.base.trim_start_matches("http://");
    let url = format!("http://user:hunter2@{address}/cost.json?X-Amz-Signature=sig-secret#frag");
    let failed = fetched(&url, POLICY).await.unwrap_err();
    assert_eq!(failed.reason, format!("HTTP 404 from {}", upstream.url()));
}

#[rstest]
#[case::unsupported_scheme("ftp://example.com/cost.json", "ftp://example.com/cost.json")]
#[case::not_a_url("not a url", "<unparseable URL>")]
#[case::presigned_without_a_scheme(
    "example.com/cost.json?X-Amz-Signature=sig-secret",
    "<unparseable URL>"
)]
#[case::s3_without_a_key("s3://prices", "s3://prices")]
#[case::file_on_another_host("file://fileserver/cost.json", "file://fileserver/cost.json")]
#[case::relative_file("file:cost.json", "file:cost.json")]
#[tokio::test]
async fn an_unfetchable_url_fails_without_a_request(#[case] url: &str, #[case] shown: &str) {
    let failed = fetched(url, POLICY).await.unwrap_err();
    assert!(
        failed
            .reason
            .starts_with(&format!("error fetching {shown}: ")),
        "{}",
        failed.reason
    );
    assert!(!failed.retryable);
}

fn s3(upstream: &Upstream, credentials: impl ProvideCredentials + 'static) -> S3Access {
    S3Access::Config(Box::new(
        litellm_s3::config(
            "us-west-2".into(),
            Some(&upstream.base),
            Client::for_test(),
            credentials,
        )
        .build(),
    ))
}

async fn fetched_from_s3(
    url: &str,
    upstream: &Upstream,
    credentials: impl ProvideCredentials + 'static,
) -> Result<Fetched, Failed> {
    remote(
        url,
        Access {
            s3: s3(upstream, credentials),
            gcs: GcsAccess::Environment,
        },
        POLICY,
    )
    .fetch()
    .await
}

#[rstest]
#[tokio::test]
async fn an_s3_fetch_sends_a_signed_get_object_to_the_endpoint() {
    let upstream = Upstream::serve(vec![Reply::Raw(OK)]);
    assert_eq!(
        fetched_from_s3("s3://prices/maps/cost.json", &upstream, keys()).await,
        Ok(Fetched {
            body: b"{}".to_vec(),
            etag: Some("\"v1\"".into()),
        })
    );
    let heads = upstream.heads();
    let [head] = heads.as_slice() else {
        panic!("expected one request, got {heads:?}");
    };
    assert!(head.starts_with("GET /prices/maps/cost.json"), "{head}");
    let authorization = header(head, "authorization").unwrap_or_default();
    assert!(
        authorization.starts_with("AWS4-HMAC-SHA256 Credential=AKIDMODELCOST/")
            && authorization.contains("/us-west-2/s3/aws4_request"),
        "{authorization}"
    );
}

#[rstest]
#[tokio::test]
async fn an_s3_body_that_stalls_after_the_headers_times_out() {
    let upstream = Upstream::serve(vec![Reply::StallBody]);
    let url = "s3://prices/cost.json";
    let policy = RetryPolicy {
        timeout: Duration::from_millis(200),
        ..POLICY
    };
    let failed = tokio::time::timeout(
        Duration::from_secs(2),
        remote(
            url,
            Access {
                s3: s3(&upstream, keys()),
                gcs: GcsAccess::Environment,
            },
            policy,
        )
        .fetch(),
    )
    .await
    .expect("the attempt timeout bounds the body read")
    .unwrap_err();
    assert!(
        failed
            .reason
            .starts_with(&format!("error fetching {url}: ")),
        "{}",
        failed.reason
    );
    assert!(!failed.retryable);
    assert_eq!(upstream.heads().len(), 1);
}

#[rstest]
#[case::http(|upstream: &Upstream| (S3Access::Environment { region: None }, upstream.url()))]
#[case::s3(|upstream: &Upstream| (s3(upstream, keys()), "s3://prices/cost.json".to_owned()))]
#[tokio::test]
async fn a_body_that_keeps_arriving_finishes_after_the_timeout(
    #[case] source: fn(&Upstream) -> (S3Access, String),
) {
    let upstream = Upstream::serve(vec![Reply::SlowBody]);
    let (access, url) = source(&upstream);
    let policy = RetryPolicy {
        timeout: Duration::from_millis(300),
        ..POLICY
    };
    assert_eq!(
        remote(
            &url,
            Access {
                s3: access,
                gcs: GcsAccess::Environment,
            },
            policy,
        )
        .fetch()
        .await,
        Ok(Fetched {
            body: SLOW_BODY.to_vec(),
            etag: Some("\"v1\"".into()),
        })
    );
    assert_eq!(upstream.heads().len(), 1);
}

#[rstest]
#[case::missing_key(NOT_FOUND)]
#[case::denied("HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")]
#[tokio::test]
async fn an_s3_error_fails_without_a_retry(#[case] response: &'static str) {
    let upstream = Upstream::serve(vec![Reply::Raw(response), Reply::Raw(OK)]);
    let url = "s3://prices/cost.json";
    let failed = fetched_from_s3(url, &upstream, keys()).await.unwrap_err();
    assert!(
        failed
            .reason
            .starts_with(&format!("error fetching {url}: ")),
        "{}",
        failed.reason
    );
    assert!(!failed.retryable);
    assert_eq!(upstream.heads().len(), 1);
}

#[rstest]
#[tokio::test]
async fn an_s3_fetch_without_credentials_fails_without_a_request() {
    let upstream = Upstream::serve(vec![Reply::Raw(OK)]);
    let url = "s3://prices/cost.json";
    let failed = fetched_from_s3(url, &upstream, NoCredentials)
        .await
        .unwrap_err();
    assert!(
        failed
            .reason
            .starts_with(&format!("error fetching {url}: ")),
        "{}",
        failed.reason
    );
    assert!(!failed.retryable);
    assert!(upstream.heads().is_empty());
}

const GCS_TOKEN: &str = "ya29.model-cost-token";

struct Token(Result<&'static str, &'static str>);

impl GcpTokenSource for Token {
    fn fetch_project_id(&self) -> GcpAuthFuture<'_, String> {
        Box::pin(async { Ok("model-cost-project".into()) })
    }

    fn fetch_token(&self) -> GcpAuthFuture<'_, SecretValue> {
        Box::pin(async move {
            self.0.map(SecretValue::new).map_err(|subject| {
                Error::CredentialAcquisition(ErrorDetail::Unresolved { subject })
            })
        })
    }
}

struct StalledToken;

impl GcpTokenSource for StalledToken {
    fn fetch_project_id(&self) -> GcpAuthFuture<'_, String> {
        Box::pin(std::future::pending())
    }

    fn fetch_token(&self) -> GcpAuthFuture<'_, SecretValue> {
        Box::pin(std::future::pending())
    }
}

async fn fetched_from_gcs(
    url: &str,
    upstream: &Upstream,
    token: impl GcpTokenSource + 'static,
) -> Result<Fetched, Failed> {
    remote(
        url,
        Access {
            s3: S3Access::Environment { region: None },
            gcs: GcsAccess::Config {
                endpoint: format!("{}/", upstream.base),
                token_source: Arc::new(token),
            },
        },
        POLICY,
    )
    .fetch()
    .await
}

#[rstest]
#[tokio::test]
async fn a_gcs_fetch_sends_the_bearer_token_to_the_object_media_url() {
    let upstream = Upstream::serve(vec![Reply::Raw(OK)]);
    assert_eq!(
        fetched_from_gcs(
            "gs://prices/maps/cost.json",
            &upstream,
            Token(Ok(GCS_TOKEN))
        )
        .await,
        Ok(Fetched {
            body: b"{}".to_vec(),
            etag: Some("\"v1\"".into()),
        })
    );
    let heads = upstream.heads();
    let [head] = heads.as_slice() else {
        panic!("expected one request, got {heads:?}");
    };
    assert!(
        head.starts_with("GET /storage/v1/b/prices/o/maps%2Fcost.json?alt=media HTTP/1.1"),
        "{head}"
    );
    assert_eq!(
        header(head, "authorization"),
        Some(format!("Bearer {GCS_TOKEN}").as_str())
    );
}

#[rstest]
#[case::unavailable(UNAVAILABLE, " (after 3 attempts)", true, 3)]
#[case::rate_limited(
    "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    " (after 3 attempts)",
    true,
    3
)]
#[case::unauthorized(
    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    "",
    false,
    1
)]
#[case::denied(
    "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    "",
    false,
    1
)]
#[case::missing(NOT_FOUND, "", false, 1)]
#[tokio::test]
async fn a_gcs_status_retries_only_when_an_http_status_would(
    #[case] response: &'static str,
    #[case] suffix: &str,
    #[case] retryable: bool,
    #[case] requests: usize,
) {
    let upstream = Upstream::serve(vec![Reply::Raw(response)]);
    let url = "gs://prices/cost.json";
    let failed = fetched_from_gcs(url, &upstream, Token(Ok(GCS_TOKEN)))
        .await
        .unwrap_err();
    let status = &response[9..12];
    assert_eq!(failed.reason, format!("HTTP {status} from {url}{suffix}"));
    assert_eq!(failed.retryable, retryable);
    assert_eq!(upstream.heads().len(), requests);
}

#[rstest]
#[tokio::test]
async fn a_gcs_fetch_without_a_token_retries_without_a_request() {
    let upstream = Upstream::serve(vec![Reply::Raw(OK)]);
    let url = "gs://prices/cost.json";
    let failed = fetched_from_gcs(url, &upstream, Token(Err("Google access token")))
        .await
        .unwrap_err();
    assert!(
        failed.reason.starts_with(&format!(
            "error fetching {url}: Google access token unavailable"
        )),
        "{}",
        failed.reason
    );
    assert!(failed.retryable);
    assert!(upstream.heads().is_empty());
}

struct TokenAfterOneRefusal(AtomicU32);

impl GcpTokenSource for TokenAfterOneRefusal {
    fn fetch_project_id(&self) -> GcpAuthFuture<'_, String> {
        Box::pin(async { Ok("model-cost-project".into()) })
    }

    fn fetch_token(&self) -> GcpAuthFuture<'_, SecretValue> {
        Box::pin(async move {
            match self.0.fetch_add(1, Ordering::Relaxed) {
                0 => Err(Error::CredentialAcquisition(ErrorDetail::Unresolved {
                    subject: "Google access token",
                })),
                _ => Ok(SecretValue::new(GCS_TOKEN)),
            }
        })
    }
}

#[rstest]
#[tokio::test]
async fn a_gcs_token_refused_once_is_retried_into_a_fetch() {
    let upstream = Upstream::serve(vec![Reply::Raw(OK)]);
    let fetched = fetched_from_gcs(
        "gs://prices/cost.json",
        &upstream,
        TokenAfterOneRefusal(AtomicU32::new(0)),
    )
    .await
    .unwrap();
    assert_eq!(fetched.body, b"{}");
    assert_eq!(upstream.heads().len(), 1);
}

#[rstest]
#[tokio::test]
async fn a_gcs_token_that_never_arrives_fails_within_the_attempt_timeout() {
    let upstream = Upstream::serve(vec![Reply::Raw(OK)]);
    let url = "gs://prices/cost.json";
    let once = RetryPolicy {
        max_attempts: 1,
        ..POLICY
    };
    let failed = tokio::time::timeout(
        once.timeout * 2,
        remote(
            url,
            Access {
                s3: S3Access::Environment { region: None },
                gcs: GcsAccess::Config {
                    endpoint: format!("{}/", upstream.base),
                    token_source: Arc::new(StalledToken),
                },
            },
            once,
        )
        .fetch(),
    )
    .await
    .expect("the token wait outlived the attempt timeout")
    .unwrap_err();
    assert!(
        failed.reason.starts_with(&format!(
            "error fetching {url}: Google access token timed out"
        )),
        "{}",
        failed.reason
    );
    assert!(failed.retryable);
    assert!(upstream.heads().is_empty());
}

struct SlowToken(Duration);

impl GcpTokenSource for SlowToken {
    fn fetch_project_id(&self) -> GcpAuthFuture<'_, String> {
        Box::pin(async { Ok("model-cost-project".into()) })
    }

    fn fetch_token(&self) -> GcpAuthFuture<'_, SecretValue> {
        Box::pin(async move {
            tokio::time::sleep(self.0).await;
            Ok(SecretValue::new(GCS_TOKEN))
        })
    }
}

#[rstest]
#[tokio::test]
async fn a_gcs_attempt_spends_one_timeout_across_the_token_and_the_request() {
    let upstream = Upstream::serve(vec![Reply::Stall]);
    let once = RetryPolicy {
        max_attempts: 1,
        timeout: Duration::from_secs(2),
        ..POLICY
    };
    let started = std::time::Instant::now();
    let failed = remote(
        "gs://prices/cost.json",
        Access {
            s3: S3Access::Environment { region: None },
            gcs: GcsAccess::Config {
                endpoint: format!("{}/", upstream.base),
                token_source: Arc::new(SlowToken(once.timeout / 2)),
            },
        },
        once,
    )
    .fetch()
    .await
    .unwrap_err();
    assert!(failed.retryable, "{}", failed.reason);
    assert!(
        started.elapsed() < once.timeout + once.timeout / 4,
        "the attempt took {:?}, over its {:?} timeout",
        started.elapsed(),
        once.timeout
    );
}

const DECLARED_OVERSIZED: &str =
    "HTTP/1.1 200 OK\r\nContent-Length: 104857601\r\nConnection: close\r\n\r\n";

#[rstest]
#[case::http_declared(Reply::Raw(DECLARED_OVERSIZED), false)]
#[case::http_streamed(Reply::Oversized, false)]
#[case::s3_declared(Reply::Raw(DECLARED_OVERSIZED), true)]
#[case::s3_streamed(Reply::Oversized, true)]
#[tokio::test]
async fn a_body_over_100_mib_fails_without_a_retry(#[case] reply: Reply, #[case] s3: bool) {
    let upstream = Upstream::serve(vec![reply, Reply::Raw(OK)]);
    let failed = match s3 {
        true => fetched_from_s3("s3://prices/cost.json", &upstream, keys()).await,
        false => fetched(&upstream.url(), POLICY).await,
    }
    .unwrap_err();
    assert!(
        failed
            .reason
            .contains("response body is over the 104857600 byte limit"),
        "{}",
        failed.reason
    );
    assert!(!failed.retryable);
    assert_eq!(upstream.heads().len(), 1);
}

#[rstest]
#[tokio::test]
async fn a_body_of_exactly_100_mib_is_fetched() {
    let upstream = Upstream::serve(vec![Reply::Raw(Box::leak(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Length: 104857600\r\nConnection: close\r\n\r\n{}",
            " ".repeat(100 * 1024 * 1024)
        )
        .into_boxed_str(),
    ))]);
    let fetched = fetched(&upstream.url(), POLICY).await.unwrap();
    assert_eq!(fetched.body.len(), 100 * 1024 * 1024);
}

#[rstest]
#[case::primary_503(
    "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
)]
#[case::primary_404("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")]
#[tokio::test]
async fn a_failing_primary_falls_back_to_the_fallback_url_with_client_user_agent(
    #[case] primary_reply: &'static str,
) {
    let primary = Upstream::serve(vec![
        Reply::Raw(primary_reply),
        Reply::Raw(primary_reply),
        Reply::Raw(primary_reply),
    ]);
    let fallback = Upstream::serve(vec![Reply::Raw(OK)]);
    let settings = HttpSettings {
        user_agent: Some("litellm-proxy/1.100.0".to_owned()),
        ..HttpSettings::default()
    };
    let config = Resolution::from(&settings).config;
    let client = HttpClientPool::new(Arc::new(PublicDnsResolver))
        .build_unpooled(&config, ClientVariant::Provider)
        .unwrap();
    let source = RemoteSource::new(primary.url(), client, environment(), POLICY)
        .with_fallback_url(fallback.url());

    let fetched = source.fetch().await.unwrap();
    assert_eq!(fetched.body, b"{}");
    assert!(
        primary.heads().iter().any(|head| head
            .to_ascii_lowercase()
            .contains("user-agent: litellm-proxy/1.100.0")),
        "primary heads: {:?}",
        primary.heads()
    );
    assert!(
        fallback.heads().iter().any(|head| head
            .to_ascii_lowercase()
            .contains("user-agent: litellm-proxy/1.100.0")),
        "fallback heads: {:?}",
        fallback.heads()
    );
}

#[rstest]
#[tokio::test]
async fn a_working_primary_does_not_hit_the_fallback_url() {
    let primary = Upstream::serve(vec![Reply::Raw(OK)]);
    let fallback = Upstream::serve(vec![Reply::Raw(OK)]);
    let source = remote(&primary.url(), environment(), POLICY).with_fallback_url(fallback.url());

    let fetched = source.fetch().await.unwrap();
    assert_eq!(fetched.body, b"{}");
    assert_eq!(primary.heads().len(), 1);
    assert_eq!(fallback.heads().len(), 0);
}

#[rstest]
#[tokio::test]
async fn when_both_primary_and_fallback_fail_the_primary_error_is_returned() {
    let fail = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    let primary = Upstream::serve(vec![Reply::Raw(fail)]);
    let fallback = Upstream::serve(vec![Reply::Raw(fail)]);
    let source = remote(&primary.url(), environment(), POLICY).with_fallback_url(fallback.url());

    let err = source.fetch().await.unwrap_err();
    assert!(
        err.reason.contains(&primary.url()),
        "reason: {}",
        err.reason
    );
    assert_eq!(primary.heads().len(), 1);
    assert_eq!(fallback.heads().len(), 1);
}

fn file_url(path: &std::path::Path) -> String {
    url::Url::from_file_path(path).unwrap().into()
}

#[cfg(unix)]
fn fifo_in(directory: &std::path::Path) -> std::path::PathBuf {
    let fifo = directory.join("cost.json");
    assert!(
        std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success()
    );
    fifo
}

#[cfg(unix)]
fn release_the_reader(fifo: &std::path::Path) {
    drop(
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(fifo)
            .unwrap(),
    );
}

#[rstest]
#[tokio::test]
async fn a_file_url_reads_the_local_file_without_an_etag() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cost map.json");
    std::fs::write(&path, br#"{"pinned": {"litellm_provider": "openai"}}"#).unwrap();
    let fetched = fetched(&file_url(&path), POLICY).await.unwrap();
    assert_eq!(
        fetched,
        Fetched {
            body: br#"{"pinned": {"litellm_provider": "openai"}}"#.to_vec(),
            etag: None,
        }
    );
}

#[rstest]
#[tokio::test]
async fn a_missing_file_fails_once_with_the_io_error() {
    let directory = tempfile::tempdir().unwrap();
    let url = file_url(&directory.path().join("missing.json"));
    let failed = fetched(&url, POLICY).await.unwrap_err();
    assert!(
        failed.reason.starts_with(&format!(
            "error fetching {url}: could not read the cost map file: "
        )),
        "{}",
        failed.reason
    );
    assert!(!failed.reason.contains("attempts"), "{}", failed.reason);
    assert!(!failed.retryable);
}

#[cfg(unix)]
#[rstest]
fn a_file_read_that_never_returns_fails_at_the_fetch_timeout_without_holding_up_shutdown() {
    let directory = tempfile::tempdir().unwrap();
    let fifo = fifo_in(directory.path());
    let url = file_url(&fifo);
    let policy = RetryPolicy {
        timeout: Duration::from_millis(200),
        ..POLICY
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let outcome = runtime.block_on(async {
        tokio::time::timeout(Duration::from_secs(5), fetched(&url, policy)).await
    });
    let (dropped, shutdown) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        drop(runtime);
        dropped.send(())
    });
    let shut_down = shutdown.recv_timeout(Duration::from_secs(5));
    release_the_reader(&fifo);
    let failed = outcome
        .expect("the read outlived the fetch timeout")
        .unwrap_err();
    assert_eq!(
        failed.reason,
        format!("error fetching {url}: could not read the cost map file: timed out")
    );
    assert!(!failed.retryable);
    assert!(
        shut_down.is_ok(),
        "runtime shutdown waited on the stuck file read"
    );
}

#[cfg(unix)]
#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn a_file_read_slower_than_a_second_loads_within_a_longer_fetch_timeout() {
    let directory = tempfile::tempdir().unwrap();
    let fifo = fifo_in(directory.path());
    let url = file_url(&fifo);
    let policy = RetryPolicy {
        timeout: Duration::from_secs(10),
        ..POLICY
    };
    let path = fifo.clone();
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(1500));
        std::fs::write(path, br#"{"pinned": {"litellm_provider": "openai"}}"#)
    });
    let outcome = fetched(&url, policy).await;
    writer.join().unwrap().unwrap();
    assert_eq!(
        outcome.unwrap().body,
        br#"{"pinned": {"litellm_provider": "openai"}}"#
    );
}

#[cfg(unix)]
#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn a_file_an_earlier_read_is_still_stuck_on_fails_at_once_until_that_read_returns() {
    let directory = tempfile::tempdir().unwrap();
    let fifo = fifo_in(directory.path());
    let url = file_url(&fifo);
    let policy = RetryPolicy {
        timeout: Duration::from_millis(200),
        ..POLICY
    };
    fetched(&url, policy).await.unwrap_err();
    let failed = fetched(&url, policy).await.unwrap_err();
    assert_eq!(
        failed.reason,
        format!("error fetching {url}: an earlier read of the cost map file has not returned")
    );
    assert!(!failed.retryable);
    release_the_reader(&fifo);
    std::fs::remove_file(&fifo).unwrap();
    std::fs::write(&fifo, b"{}").unwrap();
    let read_again = async {
        loop {
            if let Ok(fetched) = fetched(&url, policy).await {
                return fetched;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    let fetched = tokio::time::timeout(Duration::from_secs(5), read_again)
        .await
        .expect("the file stayed refused after the stuck read returned");
    assert_eq!(fetched.body, b"{}");
}

fn file_of(length: u64) -> tempfile::NamedTempFile {
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(length).unwrap();
    file
}

#[rstest]
#[tokio::test]
async fn a_file_of_exactly_100_mib_is_read() {
    let file = file_of(100 * 1024 * 1024);
    let fetched = fetched(&file_url(file.path()), POLICY).await.unwrap();
    assert_eq!(fetched.body.len(), 100 * 1024 * 1024);
}

#[rstest]
#[tokio::test]
async fn a_file_over_100_mib_fails_without_a_retry() {
    let file = file_of(100 * 1024 * 1024 + 1);
    let failed = fetched(&file_url(file.path()), POLICY).await.unwrap_err();
    assert!(
        failed
            .reason
            .contains("the cost map file is over the 104857600 byte limit"),
        "{}",
        failed.reason
    );
    assert!(!failed.retryable);
}

//! The dedicated metrics port (plan Task 32, D2, D30, OD-7): its routes, bearer check, TLS and
//! the scrape sources that feed it, over the real router and listener. The only stand-in is
//! `Gauge`, a [`ScrapeSource`] with a chosen latency: no real source can be made slow on demand,
//! and what is under test is the scrape timeout, not any source's data.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, header};
use futures_util::FutureExt;
use futures_util::future::BoxFuture;
use litellm_api_http::metrics::{Scrape, bearer_matches, router};
use litellm_api_http::ops;
use litellm_app::SystemClock;
use litellm_app::UlidGen;
use litellm_app::config::{ReloadConfig, Reloader};
use litellm_app::ops::{
    PostgresHealth, Readiness, ReadinessConfig, ReadinessHandle, ReadinessWriter, RedisHealth,
};
use litellm_domain::ids::OrgId;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_telemetry::listener::{MetricsTls, ServeConfig, TlsError, serve};
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::clock::Clock;
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::{
    GaugeSample, Metrics, RequestLabels, RequestOutcome, ScrapeSource, StatusClass, Surface,
    TenantDims,
};
use litellm_test_suite::dist_dir;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::server::{ServerProcess, run};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use rustls::RootCertStore;
use rustls::pki_types::{CertificateDer, ServerName};
use serial_test::serial;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio_rustls::TlsConnector;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;
use ulid::Ulid;

use crate::server::{Fixture, STARTUP};
use crate::support::bounded;

const TOKEN: &str = "metrics-bearer-token-0123456789";
const BODY: &str = "# TYPE litellm_probe gauge\nlitellm_probe 1\n";

struct Ready {
    _db: TestDb,
    pools: PgPools,
    reloader: Reloader<PgSnapshotSource, PgCatalogStore, SystemClock>,
    writer: ReadinessWriter,
    handle: ReadinessHandle,
}

impl Ready {
    async fn open(case: &str) -> Ready {
        let db = TestDb::fresh(case).unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-metrics-port".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let source = PgSnapshotSource::new(
            &pools,
            SecretValue::new(db.url()),
            format!("litellm-test-metrics-listen-{}", Ulid::new()),
        );
        let (reloader, snapshot) = Reloader::new(
            source,
            PgCatalogStore::new(&pools, Arc::new(UlidGen)),
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        let (writer, handle) = Readiness::new(
            ReadinessConfig {
                config_deadline: Duration::from_secs(120),
                probe_max_age: Duration::from_secs(15),
                loaded_keks: BTreeSet::new(),
            },
            Arc::new(SystemClock),
            snapshot,
        );
        Ready {
            _db: db,
            pools,
            reloader,
            writer,
            handle,
        }
    }

    async fn make_ready(&mut self) {
        self.reloader.start().await.unwrap();
        self.writer.set_started();
        self.writer
            .set_postgres(PostgresHealth::Ok, SystemClock.now());
        self.writer.set_redis(RedisHealth::Up);
    }

    async fn close(self) {
        drop(self.reloader);
        self.pools.close().await.unwrap();
    }
}

fn fixed_scrape(body: &'static str) -> Scrape {
    Arc::new(move || async move { body.to_owned() }.boxed())
}

struct Listening {
    port: u16,
    stop: CancellationToken,
    task: JoinHandle<()>,
}

impl Listening {
    async fn start(router: Router, tls: Option<MetricsTls>) -> Listening {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = CancellationToken::new();
        let task = tokio::spawn(serve(
            listener,
            router,
            tls,
            ServeConfig {
                header_read_timeout: Duration::from_secs(5),
                grace: Duration::from_secs(2),
            },
            stop.clone(),
        ));
        Listening { port, stop, task }
    }

    async fn stop(self) {
        self.stop.cancel();
        self.task.await.unwrap();
    }
}

pub(crate) struct Reply {
    pub(crate) status: u16,
    pub(crate) head: String,
    pub(crate) body: String,
}

fn parse(raw: &[u8]) -> Reply {
    let text = String::from_utf8_lossy(raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    Reply {
        status,
        head: head.to_owned(),
        body: body.to_owned(),
    }
}

fn request(path: &str, headers: &[(&str, &str)]) -> String {
    let extra: String = headers
        .iter()
        .map(|(name, value)| format!("{name}: {value}\r\n"))
        .collect();
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n{extra}Connection: close\r\n\r\n")
}

async fn read_all(stream: &mut (impl AsyncReadExt + Unpin)) -> Vec<u8> {
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    while let Ok(read) = stream.read(&mut chunk).await {
        if read == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..read]);
    }
    raw
}

async fn get(port: u16, path: &str, headers: &[(&str, &str)]) -> Reply {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    stream
        .write_all(request(path, headers).as_bytes())
        .await
        .unwrap();
    parse(&read_all(&mut stream).await)
}

pub(crate) fn bearer(token: &str) -> String {
    format!("Bearer {token}")
}

fn headers_of(values: &[&str]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for value in values {
        headers.append(header::AUTHORIZATION, HeaderValue::from_str(value).unwrap());
    }
    headers
}

#[tokio::test]
#[serial(pg_heavy)]
async fn unauthenticated_scrape_is_401_with_empty_body() {
    bounded(async {
        let ready = Ready::open("listener_401").await;
        let app = router(
            ready.handle.clone(),
            fixed_scrape(BODY),
            Some(SecretValue::new(TOKEN)),
        );
        let listening = Listening::start(app, None).await;
        let right = bearer(TOKEN);
        let wrong = bearer("metrics-bearer-token-012345678X");
        let basic = format!("Basic {TOKEN}");
        for headers in [
            vec![],
            vec![("Authorization", wrong.as_str())],
            vec![("Authorization", basic.as_str())],
            vec![("Authorization", "Bearer")],
            vec![("x-api-key", TOKEN)],
            vec![
                ("Authorization", right.as_str()),
                ("Authorization", wrong.as_str()),
            ],
        ] {
            let reply = get(listening.port, "/metrics", &headers).await;
            assert_eq!(reply.status, 401, "{headers:?}");
            assert_eq!(reply.body, "", "{headers:?}");
            assert!(
                reply
                    .head
                    .to_lowercase()
                    .contains("www-authenticate: bearer"),
                "{}",
                reply.head
            );
        }
        let served = get(
            listening.port,
            "/metrics",
            &[("Authorization", right.as_str())],
        )
        .await;
        assert_eq!(served.status, 200);
        assert_eq!(served.body, BODY);
        assert!(
            served
                .head
                .to_lowercase()
                .contains("content-type: text/plain; version=0.0.4"),
            "{}",
            served.head
        );
        let probe = get(listening.port, "/health/live", &[]).await;
        assert_eq!(probe.status, 200, "probes never need the token");
        listening.stop().await;
        ready.close().await;
    })
    .await;
}

#[test]
fn token_comparison_uses_the_constant_time_helper() {
    let expected = SecretValue::new(TOKEN);
    assert!(bearer_matches(&headers_of(&[&bearer(TOKEN)]), &expected));
    assert!(bearer_matches(
        &headers_of(&[&format!("bearer {TOKEN}")]),
        &expected
    ));
    let wrong_prefix = bearer("Xetrics-bearer-token-0123456789");
    let wrong_last = bearer("metrics-bearer-token-012345678X");
    let shorter = bearer(&TOKEN[..TOKEN.len() - 1]);
    let longer = bearer(&format!("{TOKEN}0"));
    let empty = bearer("");
    for wrong in [&wrong_prefix, &wrong_last, &shorter, &longer, &empty] {
        assert!(!bearer_matches(&headers_of(&[wrong]), &expected), "{wrong}");
    }
    assert!(!bearer_matches(&HeaderMap::new(), &expected));
    assert!(!bearer_matches(&headers_of(&[TOKEN]), &expected));
    assert!(!bearer_matches(
        &headers_of(&[&bearer(TOKEN), &bearer(TOKEN)]),
        &expected
    ));
}

#[tokio::test]
#[serial(pg_heavy)]
async fn loopback_bind_without_token_is_allowed() {
    bounded(async {
        let fx = Fixture::new("listener_loopback");
        let server = fx.spawn("listener_loopback", &fx.config(), &[]);
        server.wait_ready(STARTUP).await.unwrap();
        let (status, _) = server.get_metrics("/metrics", &[]).await.unwrap();
        assert_eq!(status, 200);
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn health_and_metrics_share_one_readiness_state() {
    bounded(async {
        let mut ready = Ready::open("listener_ready").await;
        let metrics_port =
            Listening::start(router(ready.handle.clone(), fixed_scrape(BODY), None), None).await;
        let main_port = ops::router(ready.handle.clone());
        for path in ["/health/live", "/health/ready"] {
            let before = get(metrics_port.port, path, &[]).await;
            let main = main_port
                .clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(before.status, main.status().as_u16(), "{path}");
            let main_body = axum::body::to_bytes(main.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(before.body.as_bytes(), &main_body[..], "{path}");
        }
        assert_eq!(
            get(metrics_port.port, "/health/ready", &[]).await.status,
            503
        );
        ready.make_ready().await;
        assert_eq!(
            get(metrics_port.port, "/health/ready", &[]).await.status,
            200
        );
        ready.writer.set_shutting_down();
        assert_eq!(
            get(metrics_port.port, "/health/ready", &[]).await.status,
            503
        );
        assert_eq!(
            get(metrics_port.port, "/health/live", &[]).await.status,
            503
        );
        metrics_port.stop().await;
        ready.close().await;
    })
    .await;
}

pub(crate) struct CertifiedPem {
    pub(crate) cert: SecretValue,
    pub(crate) key: SecretValue,
    pub(crate) der: CertificateDer<'static>,
}

pub(crate) fn certificate() -> CertifiedPem {
    let issued = rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).unwrap();
    CertifiedPem {
        cert: SecretValue::new(issued.cert.pem()),
        key: SecretValue::new(issued.signing_key.serialize_pem()),
        der: issued.cert.der().clone(),
    }
}

pub(crate) async fn tls_get(
    port: u16,
    trusted: &CertificateDer<'static>,
    path: &str,
    headers: &[(&str, &str)],
) -> (Reply, Vec<CertificateDer<'static>>) {
    let mut roots = RootCertStore::empty();
    roots.add(trusted.clone()).unwrap();
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_root_certificates(roots)
    .with_no_client_auth();
    let tcp = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let mut tls = TlsConnector::from(Arc::new(config))
        .connect(ServerName::try_from("localhost").unwrap(), tcp)
        .await
        .unwrap();
    tls.write_all(request(path, headers).as_bytes())
        .await
        .unwrap();
    let raw = read_all(&mut tls).await;
    let presented = tls
        .get_ref()
        .1
        .peer_certificates()
        .unwrap()
        .iter()
        .map(|cert| cert.clone().into_owned())
        .collect();
    (parse(&raw), presented)
}

#[tokio::test]
#[serial(pg_heavy)]
async fn tls_listener_serves_metrics_with_the_configured_certificate() {
    bounded(async {
        let ready = Ready::open("listener_tls").await;
        let configured = certificate();
        let other = certificate();
        let tls = MetricsTls::from_pem(&configured.cert, &configured.key).unwrap();
        let app = router(
            ready.handle.clone(),
            fixed_scrape(BODY),
            Some(SecretValue::new(TOKEN)),
        );
        let listening = Listening::start(app, Some(tls)).await;
        let right = bearer(TOKEN);
        let (reply, presented) = tls_get(
            listening.port,
            &configured.der,
            "/metrics",
            &[("Authorization", right.as_str())],
        )
        .await;
        assert_eq!(reply.status, 200);
        assert_eq!(reply.body, BODY);
        assert_eq!(presented, vec![configured.der.clone()]);
        let (denied, _) = tls_get(listening.port, &configured.der, "/metrics", &[]).await;
        assert_eq!((denied.status, denied.body.as_str()), (401, ""));

        let mut plain = TcpStream::connect(("127.0.0.1", listening.port))
            .await
            .unwrap();
        plain
            .write_all(request("/metrics", &[("Authorization", right.as_str())]).as_bytes())
            .await
            .unwrap();
        let raw = read_all(&mut plain).await;
        assert!(
            !String::from_utf8_lossy(&raw).contains(BODY),
            "a plaintext request must not be served on the TLS port"
        );

        let mismatched = MetricsTls::from_pem(&configured.cert, &other.key);
        assert!(matches!(mismatched, Err(TlsError::Unusable)));
        let garbage = SecretValue::new("not a pem file");
        assert!(matches!(
            MetricsTls::from_pem(&garbage, &configured.key),
            Err(TlsError::Certificate)
        ));
        let rejected = MetricsTls::from_pem(&configured.cert, &garbage)
            .err()
            .unwrap();
        assert!(matches!(rejected, TlsError::PrivateKey));
        assert!(!rejected.to_string().contains("not a pem file"));
        listening.stop().await;
        ready.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn metrics_are_absent_from_the_data_and_admin_ports() {
    bounded(async {
        let fx = Fixture::new("listener_ports");
        let all = fx.spawn("listener_ports_all", &fx.config(), &[]);
        let admin = fx.spawn("listener_ports_admin", &fx.config(), &["--role", "admin"]);
        for server in [&all, &admin] {
            server.wait_ready(STARTUP).await.unwrap();
            let (status, body) = server.get("/metrics").await.unwrap();
            assert_eq!(status, 404, "{body}");
            let (status, _) = server.get_metrics("/metrics", &[]).await.unwrap();
            assert_eq!(status, 200);
            assert_ne!(server.port(), server.metrics_port());
        }
        assert_listens_apart(&all).await;
    })
    .await;
}

async fn assert_listens_apart(server: &ServerProcess) {
    let (status, _) = server.get_metrics("/health/ready", &[]).await.unwrap();
    assert_eq!(status, 200);
    let (main_status, _) = server.get("/health/ready").await.unwrap();
    assert_eq!(main_status, status);
}

struct Gauge {
    samples: Vec<GaugeSample>,
    delay: Duration,
}

impl ScrapeSource for Gauge {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        async move {
            tokio::time::sleep(self.delay).await;
            self.samples.clone()
        }
        .boxed()
    }
}

fn gauge(name: &'static str, value: f64, delay: Duration) -> Arc<Gauge> {
    Arc::new(Gauge {
        samples: vec![GaugeSample {
            name,
            labels: vec![("kind", "quote\"and\\slash".to_owned())],
            value,
        }],
        delay,
    })
}

#[tokio::test]
async fn slow_scrape_source_is_dropped_and_counted() {
    let registry = MetricsRegistry::new(BTreeSet::new())
        .unwrap()
        .with_scrape_timeout(Duration::from_millis(200));
    registry.register_source("fast", gauge("litellm_fast_gauge", 3.0, Duration::ZERO));
    registry.register_source(
        "slow",
        gauge("litellm_slow_gauge", 9.0, Duration::from_secs(30)),
    );

    let started = Instant::now();
    let first = registry.scrape().await;
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the slow source held the scrape"
    );
    assert!(
        first.contains(r#"litellm_fast_gauge{kind="quote\"and\\slash"} 3"#),
        "{first}"
    );
    assert!(first.contains("# TYPE litellm_fast_gauge gauge"), "{first}");
    assert!(!first.contains("litellm_slow_gauge"), "{first}");
    assert!(
        first.contains(r#"litellm_scrape_source_timeouts_total{source="slow"} 1"#),
        "{first}"
    );
    assert!(!first.contains(r#"source="fast""#), "{first}");

    let second = registry.scrape().await;
    assert!(
        second.contains(r#"litellm_scrape_source_timeouts_total{source="slow"} 2"#),
        "{second}"
    );
}

#[tokio::test]
async fn metrics_body_has_no_secret_or_tenant_text() {
    let listed = OrgId::new(Ulid::new());
    let private = OrgId::new(Ulid::new());
    let registry = MetricsRegistry::new(BTreeSet::from([listed])).unwrap();
    let tenant_alias = "acme-private-alias";
    let tenant_provider = "acme-private-provider";
    for org in [Some(private), Some(listed), None] {
        registry.request(
            &RequestLabels {
                org,
                model_group: if org == Some(private) {
                    tenant_alias.to_owned()
                } else {
                    "shared-group".to_owned()
                },
                provider: if org == Some(private) {
                    tenant_provider.to_owned()
                } else {
                    "openai".to_owned()
                },
                surface: Surface::Call(Protocol::Chat),
                tenant: TenantDims::default(),
            },
            &RequestOutcome {
                status_class: StatusClass::Success,
                e2e: Duration::from_millis(3),
                upstream: None,
                ttft: None,
                overhead: Duration::ZERO,
                tokens_in: 1,
                tokens_out: 1,
                cost: Decimal::ZERO,
                extra_tokens: Default::default(),
            },
        );
    }
    registry.register_source("probe", gauge("litellm_probe", 1.0, Duration::ZERO));
    let body = registry.scrape().await;
    for forbidden in [tenant_alias, tenant_provider, &private.to_string(), TOKEN] {
        assert!(!body.contains(forbidden), "`{forbidden}` leaked:\n{body}");
    }
    assert!(body.contains(r#"org="other""#), "{body}");
    assert!(body.contains(r#"model_group="org_private""#), "{body}");
    assert!(body.contains(&format!(r#"org="{listed}""#)), "{body}");
}

#[tokio::test]
#[serial(pg_heavy)]
async fn org_whitelist_comes_from_bootstrap_config() {
    bounded(async {
        let fx = Fixture::new("listener_whitelist");
        let org = OrgId::new(Ulid::new());
        let mut config = fx.config();
        crate::server::set(
            &mut config,
            "telemetry.metrics.org_whitelist",
            toml::Value::Array(vec![toml::Value::String(org.to_string())]),
        );
        let server = fx.spawn("listener_whitelist", &config, &[]);
        let line = server
            .wait_for_log(|line| line["message"] == "metrics_listening", STARTUP)
            .await
            .unwrap();
        assert_eq!(line["fields"]["org_whitelist"], 1, "{line}");

        let mut malformed = fx.config();
        crate::server::set(
            &mut malformed,
            "telemetry.metrics.org_whitelist",
            toml::Value::Array(vec![toml::Value::String("not-an-org".to_owned())]),
        );
        let (code, stderr) = check_config(
            "listener_whitelist_malformed",
            &toml::to_string(&malformed).unwrap(),
        );
        assert_eq!(code, Some(2), "{stderr}");
        assert!(
            stderr.contains("telemetry.metrics.org_whitelist"),
            "{stderr}"
        );
        assert!(!stderr.contains("not-an-org"), "{stderr}");
    })
    .await;
}

fn check_config(case: &str, text: &str) -> (Option<i32>, String) {
    let path = dist_dir(case).unwrap().join("litellm.toml");
    std::fs::write(&path, text).unwrap();
    let out = run(&["check-config", path.to_str().unwrap()], &[]).unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

//! The G3 benchmark tooling (adr_007 §4, §5; adr_022). The tool under test is the benchmark
//! upstream and the TTFB probe themselves, never a provider.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ::xtask::bench_outbox::{DEFAULT_RATE, OutboxArgs, TargetPolicy, check_target};
use ::xtask::bench_upstream;
use ::xtask::k6_quantiles;
use ::xtask::ttfb_probe::{ProbeArgs, ProbeConfig, run, samples_path, write_report};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use litellm_test_suite::live;
use litellm_test_suite::outbox_injector;
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::{dist_dir, workspace_root};
use serde_json::Value;
use tokio::net::{TcpListener, TcpStream};

use crate::server::p3_wiring::Gateway;

const NON_STREAM_FLOOR: Duration = Duration::from_millis(50);
const FIRST_EVENT_FLOOR: Duration = Duration::from_millis(30);
const STREAM_TOTAL_FLOOR: Duration = Duration::from_millis(30 + 31 * 5);
const STREAM_SPREAD_FLOOR: Duration = Duration::from_millis(100);

async fn start_upstream() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(bench_upstream::serve(listener));
    addr
}

struct Reply {
    status: u16,
    headers: hyper::HeaderMap,
    chunks: Vec<(Duration, Bytes)>,
    sent_at: Instant,
}

impl Reply {
    fn body(&self) -> String {
        let bytes: Vec<u8> = self.chunks.iter().flat_map(|(_, c)| c.to_vec()).collect();
        String::from_utf8(bytes).unwrap()
    }
}

async fn post(addr: SocketAddr, path: &str, body: &str) -> Reply {
    send(addr, hyper::Method::POST, path, body).await
}

async fn send(addr: SocketAddr, method: hyper::Method, path: &str, body: &str) -> Reply {
    let stream = TcpStream::connect(addr).await.unwrap();
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .unwrap();
    tokio::spawn(conn);
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header("host", addr.to_string())
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_owned())))
        .unwrap();
    let sent_at = Instant::now();
    let response = sender.send_request(request).await.unwrap();
    let status = response.status().as_u16();
    let headers = response.headers().clone();
    let mut incoming = response.into_body();
    let mut chunks = Vec::new();
    while let Some(frame) = incoming.frame().await {
        if let Ok(data) = frame.unwrap().into_data() {
            chunks.push((sent_at.elapsed(), data));
        }
    }
    Reply {
        status,
        headers,
        chunks,
        sent_at,
    }
}

fn sse_payloads(body: &str) -> Vec<&str> {
    body.split("\n\n")
        .filter(|event| !event.is_empty())
        .map(|event| event.strip_prefix("data: ").unwrap())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn bench_upstream_matches_adr_007_shape() {
    let addr = start_upstream().await;

    let plain = post(
        addr,
        "/v1/chat/completions",
        r#"{"model":"bench","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    let plain_total = plain.sent_at.elapsed();
    assert_eq!(plain.status, 200);
    assert!(plain_total >= NON_STREAM_FLOOR, "{plain_total:?}");
    let upstream_us: u64 = plain.headers["x-bench-upstream-us"]
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(upstream_us >= 50_000, "{upstream_us}");
    assert!(
        u128::from(upstream_us) <= plain_total.as_micros(),
        "upstream time {upstream_us}us exceeds the client round trip {plain_total:?}"
    );
    let completion: Value = serde_json::from_str(&plain.body()).unwrap();
    let usage = &completion["usage"];
    assert_eq!(usage["completion_tokens"], 128);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + 128
    );

    let streamed = post(
        addr,
        "/v1/chat/completions",
        r#"{"model":"bench","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert_eq!(streamed.status, 200);
    assert_eq!(
        streamed.headers["content-type"].to_str().unwrap(),
        "text/event-stream"
    );
    let body = streamed.body();
    let events = sse_payloads(&body);
    assert_eq!(events.last().copied(), Some("[DONE]"));
    let usage_event: Value = serde_json::from_str(events[events.len() - 2]).unwrap();
    assert_eq!(usage_event["usage"]["completion_tokens"], 128);
    let content_events = events[..events.len() - 2]
        .iter()
        .map(|e| serde_json::from_str::<Value>(e).unwrap())
        .filter(|e| e["choices"][0]["delta"]["content"].is_string())
        .count();
    assert_eq!(content_events, 32);
    assert_eq!(events.len(), 34);

    let first = streamed.chunks.first().unwrap().0;
    let last = streamed.chunks.last().unwrap().0;
    assert!(first >= FIRST_EVENT_FLOOR, "first event after {first:?}");
    assert!(last >= STREAM_TOTAL_FLOOR, "stream ended after {last:?}");
    assert!(
        last - first >= STREAM_SPREAD_FLOOR,
        "events were not paced: first {first:?}, last {last:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn bench_upstream_rejects_requests_it_cannot_serve() {
    let addr = start_upstream().await;
    assert_eq!(
        post(addr, "/v1/chat/completions", "not json").await.status,
        400
    );
    assert_eq!(post(addr, "/v1/embeddings", "{}").await.status, 404);
}

fn probe_config(gateway: SocketAddr, direct: SocketAddr) -> ProbeConfig {
    let url =
        |addr: SocketAddr| url::Url::parse(&format!("http://{addr}/v1/chat/completions")).unwrap();
    ProbeConfig {
        gateway: url(gateway),
        direct: url(direct),
        rate: 20,
        duration: Duration::from_secs(2),
        model: "bench".to_owned(),
        api_key: None,
    }
}

struct ProbeOutput {
    report: Value,
    rows: Vec<Vec<String>>,
}

impl ProbeOutput {
    fn column(&self, side: &str, column: usize) -> Vec<&str> {
        self.rows
            .iter()
            .filter(|row| row[0] == side)
            .map(|row| row[column].as_str())
            .collect()
    }
}

async fn run_probe(config: &ProbeConfig, name: &str) -> ProbeOutput {
    let report = run(config).await.unwrap();
    let out = dist_dir(name).unwrap().join("ttfb.json");
    write_report(&out, config, &report).unwrap();
    let rows = std::fs::read_to_string(samples_path(&out))
        .unwrap()
        .lines()
        .skip(1)
        .map(|line| line.split('\t').map(str::to_owned).collect())
        .collect();
    ProbeOutput {
        report: serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap(),
        rows,
    }
}

fn nearest_rank(values: &[&str], quantile: f64) -> u64 {
    let mut sorted: Vec<u64> = values.iter().map(|v| v.parse().unwrap()).collect();
    sorted.sort_unstable();
    let rank = (quantile * sorted.len() as f64).ceil() as usize;
    sorted[rank.max(1) - 1]
}

fn assert_three_digit_match(reported: &Value, exact: u64) {
    let reported = reported.as_u64().unwrap();
    assert!(
        reported.abs_diff(exact) * 1000 <= exact,
        "reported {reported}us vs nearest rank {exact}us"
    );
}

async fn counting_forwarder(upstream: SocketAddr) -> (SocketAddr, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let accepted = Arc::new(AtomicUsize::new(0));
    let counter = accepted.clone();
    tokio::spawn(async move {
        loop {
            let (mut inbound, _) = listener.accept().await.unwrap();
            counter.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let mut outbound = TcpStream::connect(upstream).await.unwrap();
                tokio::io::copy_bidirectional(&mut inbound, &mut outbound)
                    .await
                    .ok();
            });
        }
    });
    (addr, accepted)
}

#[tokio::test(flavor = "multi_thread")]
async fn ttfb_probe_records_histogram() {
    let (addr, connections) = counting_forwarder(start_upstream().await).await;
    let probe = run_probe(&probe_config(addr, addr), "bench_g3_ttfb_probe").await;

    let mut requests = 0;
    for side in ["gateway", "direct"] {
        let stats = &probe.report[side];
        let count = stats["count"].as_u64().unwrap();
        assert!((20..=45).contains(&count), "{side}: {count} samples");
        assert_eq!(stats["errors"], 0, "{side}: {stats}");
        let ttfb = probe.column(side, 2);
        let e2e = probe.column(side, 3);
        assert_eq!(ttfb.len() as u64, count, "{side}: raw samples");
        let p50 = stats["ttfb"]["p50_us"].as_u64().unwrap();
        assert!(
            p50 >= 30_000,
            "{side}: p50 {p50}us below the 30 ms first event"
        );
        assert!(
            stats["e2e"]["p50_us"].as_u64().unwrap() >= 185_000,
            "{side}: {stats}"
        );
        assert_three_digit_match(&stats["ttfb"]["p50_us"], nearest_rank(&ttfb, 0.50));
        assert_three_digit_match(&stats["ttfb"]["p99_us"], nearest_rank(&ttfb, 0.99));
        assert_three_digit_match(&stats["e2e"]["p99_us"], nearest_rank(&e2e, 0.99));
        requests += count;
    }
    assert!(probe.report["added_ttfb_p50_us"].is_i64());
    assert!(probe.report["added_e2e_p99_us"].is_i64());
    let opened = connections.load(Ordering::SeqCst) as u64;
    assert!(
        opened * 2 <= requests,
        "{opened} connections for {requests} requests: the pool did not keep connections alive"
    );
}

async fn start_flaky_upstream() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let served = Arc::new(AtomicUsize::new(0));
    tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            let served = served.clone();
            let service = service_fn(move |req: Request<Incoming>| {
                let nth = served.fetch_add(1, Ordering::SeqCst);
                async move {
                    req.into_body().collect().await.unwrap();
                    if nth % 5 == 4 {
                        let mut refused = Response::new(Full::new(Bytes::new()));
                        *refused.status_mut() = hyper::StatusCode::SERVICE_UNAVAILABLE;
                        return Ok::<_, Infallible>(refused);
                    }
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    Ok(Response::new(Full::new(Bytes::from_static(
                        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n",
                    ))))
                }
            });
            tokio::spawn(
                hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service),
            );
        }
    });
    addr
}

#[tokio::test(flavor = "multi_thread")]
async fn ttfb_probe_counts_failures_as_infinite_latency() {
    let flaky = start_flaky_upstream().await;
    let direct = start_upstream().await;
    let probe = run_probe(&probe_config(flaky, direct), "bench_g3_ttfb_failures").await;

    let gateway = &probe.report["gateway"];
    let count = gateway["count"].as_u64().unwrap();
    let errors = gateway["errors"].as_u64().unwrap();
    assert!(errors >= count / 10 && errors < count / 2, "{gateway}");
    assert!(gateway["first_error"].as_str().unwrap().contains("503"));
    assert!(gateway["ttfb"]["p50_us"].is_u64(), "{gateway}");
    assert_eq!(gateway["ttfb"]["p99_us"], "inf");
    assert_eq!(gateway["e2e"]["p99_us"], "inf");
    assert_eq!(probe.report["added_ttfb_p99_us"], "inf");
    let infinite_rows = probe
        .column("gateway", 2)
        .iter()
        .filter(|v| **v == "inf")
        .count() as u64;
    assert_eq!(infinite_rows, errors);
    assert_eq!(probe.report["direct"]["errors"], 0);
    assert!(probe.report["direct"]["ttfb"]["p99_us"].is_u64());
}

fn start_upstream_on_own_runtime() -> SocketAddr {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(async move {
                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                sender.send(listener.local_addr().unwrap()).unwrap();
                bench_upstream::serve(listener).await.unwrap();
            });
    });
    receiver.recv().unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn ttfb_probe_charges_probe_stalls_from_the_scheduled_tick() {
    let addr = start_upstream_on_own_runtime();
    tokio::spawn(async {
        tokio::time::sleep(Duration::from_millis(700)).await;
        std::thread::sleep(Duration::from_millis(400));
    });
    let probe = run_probe(&probe_config(addr, addr), "bench_g3_ttfb_stall").await;

    for side in ["gateway", "direct"] {
        let delayed = probe
            .column(side, 2)
            .iter()
            .filter(|v| v.parse::<u64>().unwrap() >= 150_000)
            .count();
        assert!(
            delayed >= 4,
            "{side}: only {delayed} samples carry the 400 ms probe stall"
        );
    }
}

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn ttfb_probe_args_follow_the_documented_interface() {
    let parsed = ProbeArgs::parse(&args(&[
        "--gateway",
        "http://gw:4000/v1/chat/completions",
        "--direct",
        "http://mock:9000/v1/chat/completions",
        "--rate",
        "20",
        "--duration",
        "600s",
        "--out",
        "dist/ttfb.json",
    ]))
    .unwrap();
    assert_eq!(parsed.config.rate, 20);
    assert_eq!(parsed.config.duration, Duration::from_secs(600));
    assert_eq!(parsed.config.gateway.host_str(), Some("gw"));
    assert_eq!(parsed.config.direct.port(), Some(9000));
    assert_eq!(parsed.out, std::path::PathBuf::from("dist/ttfb.json"));
}

#[test]
fn ttfb_probe_args_reject_incomplete_or_invalid_input() {
    let base = [
        "--gateway",
        "http://gw/v1/chat/completions",
        "--direct",
        "http://mock/v1/chat/completions",
        "--rate",
        "20",
        "--duration",
        "10s",
        "--out",
        "o.json",
    ];
    assert!(ProbeArgs::parse(&args(&base)).is_ok());
    assert!(
        ProbeArgs::parse(&args(&base[..8])).is_err(),
        "missing --out"
    );
    let replaced = |flag: &str, value: &str| {
        let mut list = args(&base);
        let at = list.iter().position(|a| a == flag).unwrap();
        list[at + 1] = value.to_owned();
        list
    };
    assert!(ProbeArgs::parse(&replaced("--rate", "0")).is_err());
    assert!(ProbeArgs::parse(&replaced("--rate", "2000000000")).is_err());
    assert!(ProbeArgs::parse(&replaced("--duration", "soon")).is_err());
    assert!(ProbeArgs::parse(&replaced("--gateway", "https://gw/x")).is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn ttfb_probe_rejects_an_out_of_range_rate_without_panicking() {
    let addr: SocketAddr = "127.0.0.1:9".parse().unwrap();
    let config = ProbeConfig {
        rate: 2_000_000_000,
        ..probe_config(addr, addr)
    };
    assert!(run(&config).await.is_err());
}

fn outbox_url(name: &str) -> url::Url {
    url::Url::parse(&format!("postgres://bench:s3cret-pw@127.0.0.1:5432/{name}")).unwrap()
}

#[test]
fn bench_outbox_refuses_every_database_outside_its_policy() {
    let case_db = "litellm_rust_0123abcd_t_01jbz8x0000000000000000000";
    let refused = [
        ("litellm_rust_test", TargetPolicy::BenchDatabase),
        ("litellm_rust_test", TargetPolicy::OwnedTestCase),
        ("litellm_rust_0123abcd_dev", TargetPolicy::BenchDatabase),
        ("litellm_rust_0123abcd_dev", TargetPolicy::OwnedTestCase),
        ("litellm_rust_0123abcd_tpl", TargetPolicy::OwnedTestCase),
        (case_db, TargetPolicy::BenchDatabase),
        ("postgres", TargetPolicy::BenchDatabase),
        ("litellm_bench_", TargetPolicy::BenchDatabase),
        ("litellm_bench_G3", TargetPolicy::BenchDatabase),
        ("litellm_bench_g3", TargetPolicy::OwnedTestCase),
    ];
    for (name, policy) in refused {
        let err = check_target(&outbox_url(name), policy).unwrap_err();
        assert!(!err.to_string().contains("s3cret-pw"), "{err}");
    }
    assert_eq!(
        check_target(
            &outbox_url("litellm_bench_g3_run1"),
            TargetPolicy::BenchDatabase
        )
        .unwrap(),
        "litellm_bench_g3_run1"
    );
    assert_eq!(
        check_target(&outbox_url(case_db), TargetPolicy::OwnedTestCase).unwrap(),
        case_db
    );
    assert!(OutboxArgs::parse(&args(&["--rate", "5000", "--duration", "1s"])).is_err());
    let defaulted = OutboxArgs::parse(&args(&[
        "--db-url",
        "postgres://h/litellm_bench_g3",
        "--duration",
        "1s",
    ]))
    .unwrap();
    assert_eq!(defaulted.rate, DEFAULT_RATE);
    let no_secret = OutboxArgs::parse(&args(&["--db-url", "not a url s3cret-pw"]))
        .err()
        .unwrap();
    assert!(!no_secret.to_string().contains("s3cret-pw"));
}

#[tokio::test(flavor = "multi_thread")]
async fn bench_outbox_inserts_at_the_target_rate() {
    let db = TestDb::fresh("bench_g3_outbox").unwrap();
    let outbox = OutboxArgs {
        db_url: url::Url::parse(&db.url()).unwrap(),
        rate: 500,
        duration: Duration::from_secs(1),
    };
    assert!(
        outbox_injector::run(&outbox, TargetPolicy::BenchDatabase)
            .await
            .is_err(),
        "the command-line policy must refuse a test database"
    );
    let refused = tokio::process::Command::new(env!("CARGO_BIN_EXE_bench_outbox"))
        .args(["--db-url", &db.url(), "--rate", "500", "--duration", "1s"])
        .output()
        .await
        .unwrap();
    assert!(
        !refused.status.success(),
        "the binary must refuse a test database"
    );
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains(db.name()), "{stderr}");
    assert!(!stderr.contains(&db.url()), "{stderr}");

    let report = outbox_injector::run(&outbox, TargetPolicy::OwnedTestCase)
        .await
        .unwrap();
    assert_eq!(report.database, db.name());
    assert_eq!(report.inserted, 500);
    assert!(
        report.elapsed >= Duration::from_millis(980) && report.elapsed < Duration::from_secs(3),
        "{:?}",
        report.elapsed
    );
    let pool = db.pool().await.unwrap();
    let rows = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_outbox
            WHERE kind = 'usage' AND metadata->>'bench' = 'outbox_injector'"#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    pool.close().await;
    assert_eq!(rows, 500);
}

fn k6_point(metric: &str, scenario: &str, value: f64) -> String {
    serde_json::json!({
        "type": "Point",
        "metric": metric,
        "data": {"time": "2026-11-03T00:00:00Z", "value": value, "tags": {"scenario": scenario}},
    })
    .to_string()
}

#[test]
fn k6_quantiles_keep_only_the_sampling_window_and_the_direct_baseline() {
    let lines: Vec<String> = std::iter::once(
        r#"{"type":"Metric","metric":"e2e_stream_ms","data":{"type":"trend"}}"#.to_owned(),
    )
    .chain((0..500).map(|_| k6_point("overhead_nonstream_ms", "warmup", 900.0)))
    .chain((0..500).map(|_| k6_point("e2e_stream_ms", "warmup", 900.0)))
    .chain((1..=100).map(|v| k6_point("overhead_nonstream_ms", "sample", f64::from(v))))
    .chain((1..=98).map(|v| k6_point("e2e_stream_ms", "sample", 200.0 + f64::from(v))))
    .chain((0..2).map(|_| k6_point("e2e_stream_ms", "sample", k6_quantiles::FAILURE_MS)))
    .chain((1..=100).map(|v| {
        k6_point(
            "e2e_stream_direct_ms",
            "direct_stream",
            180.0 + f64::from(v),
        )
    }))
    .chain((0..100).map(|_| k6_point("e2e_stream_direct_ms", "warmup", 5000.0)))
    .collect();
    let quantiles = k6_quantiles::compute(std::io::Cursor::new(lines.join("\n"))).unwrap();
    let summary = quantiles.to_json();

    assert_eq!(summary["non_stream_overhead"]["count"], 100);
    assert_eq!(summary["non_stream_overhead"]["p50_ms"], 50.0);
    assert_eq!(summary["non_stream_overhead"]["p99_ms"], 99.0);
    assert_eq!(summary["stream_gateway_e2e"]["count"], 100);
    assert_eq!(summary["stream_gateway_e2e"]["failures"], 2);
    assert_eq!(summary["stream_gateway_e2e"]["p50_ms"], 250.0);
    assert_eq!(summary["stream_gateway_e2e"]["p99_ms"], "inf");
    assert_eq!(summary["stream_direct_e2e"]["p50_ms"], 230.0);
    assert_eq!(summary["stream_overhead_p50_ms"], 20.0);
    assert_eq!(summary["stream_overhead_p99_ms"], "inf");
}

#[test]
fn k6_quantiles_refuse_a_run_without_sampling_window_points() {
    let lines = [
        k6_point("overhead_nonstream_ms", "warmup", 1.0),
        k6_point("e2e_stream_ms", "sample", 1.0),
        k6_point("e2e_stream_direct_ms", "direct_stream", 1.0),
    ];
    assert!(k6_quantiles::compute(std::io::Cursor::new(lines.join("\n"))).is_err());
}

/// 10 s at 10 req/s of the G3 k6 script through a gateway whose compat deployment points at the
/// benchmark upstream. It checks that the tooling runs end to end on a wired server; the run is
/// `non_conforming` (this machine is not the adr_007 §2 environment) and yields no verdict.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn g3_k6_smoke() {
    const TEST: &str = "bench_g3::g3_k6_smoke";
    let k6_found = std::process::Command::new("k6")
        .arg("version")
        .output()
        .is_ok_and(|out| out.status.success());
    let missing: &[&str] = if k6_found { &[] } else { &["k6"] };
    let run = live::evaluate(
        live::mode().unwrap(),
        TEST,
        missing,
        live::skip_log().unwrap(),
    )
    .unwrap();
    if !run {
        return;
    }
    let upstream = start_upstream().await;
    let gateway = Gateway::open(
        "g3_k6_smoke",
        &format!("http://{upstream}/v1"),
        None,
        |_| {},
    )
    .await;
    let summary = dist_dir("g3_k6_smoke_out").unwrap().join("summary.json");
    let background = dist_dir("g3_k6_smoke_out").unwrap().join("background.tsv");
    std::fs::write(&background, format!("{}\t1.0\n", gateway.key())).unwrap();
    let script = workspace_root().join("xtask/bench/g3_hot_account.js");
    let output = std::process::Command::new("k6")
        .arg("run")
        .arg(&script)
        .env(
            "GATEWAY_URL",
            format!("http://127.0.0.1:{}", gateway.port()),
        )
        .env("DIRECT_URL", format!("http://{upstream}"))
        .env("HOT_API_KEYS", gateway.key())
        .env("BACKGROUND_KEYS_FILE", &background)
        .env("MODEL", "chat-main")
        .env("RATE", "10")
        .env("WARMUP_S", "1")
        .env("SAMPLE_S", "10")
        .env("GATEWAY_INSTANCES", "1")
        .env("BACKGROUND_RATE_PER_INSTANCE", "1")
        .env("SUMMARY_OUT", &summary)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "k6 failed: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let report: Value = serde_json::from_slice(&std::fs::read(&summary).unwrap()).unwrap();
    assert!(report["metrics"]["completed"].is_object(), "{report}");
}

/// The G3 script declares the four P4 scenarios, each running an exported function, with the P4
/// families at 16.5 % of the mix (adr_007) and a split that adds up to the whole of it.
#[test]
fn g3_mix_scenarios_are_declared() {
    let script =
        std::fs::read_to_string(workspace_root().join("xtask/bench/g3_hot_account.js")).unwrap();
    let constant = |name: &str| -> f64 {
        let line = script
            .lines()
            .find_map(|line| line.strip_prefix(&format!("const {name} = ")))
            .unwrap_or_else(|| panic!("`{name}` is not declared"));
        line.trim_end_matches(';').parse().unwrap()
    };
    assert!((constant("P4_SHARE") - 0.165).abs() < f64::EPSILON);
    for (scenario, function) in [
        ("responses_background", "responsesBackground"),
        ("resource", "resource"),
        ("async_job", "asyncJob"),
        ("realtime_session", "realtimeSession"),
    ] {
        assert!(
            script.contains(&format!(
                "    {scenario}: p4Arrival('{function}', P4_SPLIT.{function})"
            )),
            "scenario `{scenario}` does not run `{function}`"
        );
        assert!(
            script.contains(&format!("export function {function}()")),
            "`{function}` is not exported"
        );
        assert!(
            script.contains(&format!(
                "'dropped_iterations{{scenario:{scenario}}}': ['count==0']"
            )),
            "`{scenario}` has no dropped-iterations threshold"
        );
    }
    let split_line = script
        .lines()
        .find(|line| line.starts_with("const P4_SPLIT = "))
        .unwrap();
    let total: f64 = split_line
        .split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .filter(|part| part.contains('.'))
        .map(|part| part.parse::<f64>().unwrap())
        .sum();
    assert!((total - 1.0).abs() < 1e-9, "the split adds up to {total}");
}

fn shape_lines(sample: impl Fn(&str) -> Vec<String>) -> Vec<String> {
    k6_quantiles::SHAPES
        .iter()
        .flat_map(|shape| sample(shape))
        .collect()
}

#[test]
fn k6_shape_quantiles_keep_only_the_sampling_window() {
    let lines: Vec<String> = shape_lines(|shape| {
        let metric = format!("shape_{shape}_ms");
        (0..300)
            .map(|_| k6_point(&metric, "warmup", 900.0))
            .chain((1..=100).map(|v| k6_point(&metric, "sample", f64::from(v))))
            .collect()
    });
    let quantiles = k6_quantiles::compute_shapes(std::io::Cursor::new(lines.join("\n"))).unwrap();
    assert_eq!(quantiles.per_shape.len(), k6_quantiles::SHAPES.len());
    for series in quantiles.per_shape.values() {
        assert_eq!(series.count, 100);
        assert_eq!(series.p50, k6_quantiles::Quantile::Millis(50.0));
        assert_eq!(series.p99, k6_quantiles::Quantile::Millis(99.0));
    }
}

#[test]
fn k6_shape_quantiles_count_failures_as_infinite() {
    let lines: Vec<String> = shape_lines(|shape| {
        let metric = format!("shape_{shape}_ms");
        let failures = if shape == "bg_poll" { 2 } else { 0 };
        (1..=98)
            .map(|v| k6_point(&metric, "sample", f64::from(v)))
            .chain((0..2).map(|_| {
                let value = if failures > 0 {
                    k6_quantiles::FAILURE_MS
                } else {
                    1.0
                };
                k6_point(&metric, "sample", value)
            }))
            .collect()
    });
    let quantiles = k6_quantiles::compute_shapes(std::io::Cursor::new(lines.join("\n"))).unwrap();
    assert_eq!(
        quantiles.per_shape["bg_poll"].p99,
        k6_quantiles::Quantile::Infinite
    );
    assert_eq!(quantiles.per_shape["bg_poll"].failures, 2);
    assert_eq!(quantiles.per_shape["call_stream"].failures, 0);
}

#[test]
fn k6_shape_quantiles_refuse_a_run_without_sample_points() {
    let warmup_only: Vec<String> =
        shape_lines(|shape| vec![k6_point(&format!("shape_{shape}_ms"), "warmup", 1.0)]);
    assert!(k6_quantiles::compute_shapes(std::io::Cursor::new(warmup_only.join("\n"))).is_err());
    let missing_one: Vec<String> = shape_lines(|shape| {
        if shape == "resource_get" {
            return Vec::new();
        }
        vec![k6_point(&format!("shape_{shape}_ms"), "sample", 1.0)]
    });
    assert!(k6_quantiles::compute_shapes(std::io::Cursor::new(missing_one.join("\n"))).is_err());
}

#[test]
fn k6_scenario_scripts_parse_under_k6_inspect() {
    const TEST: &str = "bench_g3::k6_scenario_scripts_parse_under_k6_inspect";
    let k6_found = std::process::Command::new("k6")
        .arg("version")
        .output()
        .is_ok_and(|out| out.status.success());
    let missing: &[&str] = if k6_found { &[] } else { &["k6"] };
    let run = live::evaluate(
        live::mode().unwrap(),
        TEST,
        missing,
        live::skip_log().unwrap(),
    )
    .unwrap();
    if !run {
        return;
    }
    let background = dist_dir("k6_inspect").unwrap().join("background.tsv");
    std::fs::write(&background, "b\t1.0\n").unwrap();
    let background_setting = format!("BACKGROUND_KEYS_FILE={}", background.display());
    for (script, settings) in [
        (
            "xtask/bench/mixed.js",
            vec![
                "GATEWAY_URL=http://127.0.0.1:1".to_owned(),
                "HOT_API_KEYS=a".to_owned(),
                background_setting,
            ],
        ),
        (
            "xtask/bench/conditional.js",
            vec![
                "GATEWAY_URL=http://127.0.0.1:1".to_owned(),
                "API_KEYS=a".to_owned(),
                "RATE=1".to_owned(),
            ],
        ),
    ] {
        let mut command = std::process::Command::new("k6");
        command.arg("inspect");
        for setting in settings {
            command.args(["-e", &setting]);
        }
        let out = command.arg(workspace_root().join(script)).output().unwrap();
        assert!(
            out.status.success(),
            "{script}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

mod upstream_behaviors {
    use std::time::{Duration, Instant};

    use futures_util::{SinkExt, StreamExt};
    use hyper::Method;
    use serde_json::{Value, json};
    use tokio_tungstenite::connect_async;
    use tokio_tungstenite::tungstenite::Message;

    use super::{post, send, start_upstream};

    #[tokio::test(flavor = "multi_thread")]
    async fn bench_upstream_background_responses_stream_32_events_every_10_ms() {
        let addr = start_upstream().await;
        let reply = post(
            addr,
            "/v1/responses",
            r#"{"model":"bench","stream":true,"background":true}"#,
        )
        .await;
        assert_eq!(reply.status, 200);
        let body = reply.body();
        let events: Vec<&str> = body.split("\n\n").filter(|e| !e.is_empty()).collect();
        assert_eq!(events.len(), 32);
        let last: Value = serde_json::from_str(events[31].split("data: ").nth(1).unwrap()).unwrap();
        assert_eq!(last["type"], "response.completed");
        assert_eq!(last["response"]["usage"]["output_tokens"], 128);
        let first = reply.chunks.first().unwrap().0;
        let end = reply.chunks.last().unwrap().0;
        assert!(
            first >= Duration::from_millis(10),
            "first event after {first:?}"
        );
        assert!(
            end >= Duration::from_millis(320),
            "stream ended after {end:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bench_upstream_refuses_a_background_response_that_is_not_streamed() {
        let addr = start_upstream().await;
        assert_eq!(
            post(addr, "/v1/responses", r#"{"model":"bench"}"#)
                .await
                .status,
            501
        );
        assert_eq!(post(addr, "/v1/responses", "not json").await.status, 400);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bench_upstream_file_upload_answers_after_20_ms_with_its_own_time() {
        let addr = start_upstream().await;
        let body = "x".repeat(64 * 1024);
        let reply = post(addr, "/v1/files", &body).await;
        assert!(reply.sent_at.elapsed() >= Duration::from_millis(20));
        assert_eq!(reply.status, 200);
        let upstream_us: u64 = reply.headers["x-bench-upstream-us"]
            .to_str()
            .unwrap()
            .parse()
            .unwrap();
        assert!(upstream_us >= 20_000, "{upstream_us}");
        let file: Value = serde_json::from_str(&reply.body()).unwrap();
        assert_eq!(file["bytes"], 64 * 1024);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bench_upstream_batch_submit_answers_after_50_ms() {
        let addr = start_upstream().await;
        let reply = post(addr, "/v1/batches", r#"{"input_file_id":"file-bench"}"#).await;
        assert!(reply.sent_at.elapsed() >= Duration::from_millis(50));
        assert_eq!(reply.status, 200);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bench_upstream_batch_poll_answers_after_100_ms_and_stays_in_progress() {
        let addr = start_upstream().await;
        for _ in 0..2 {
            let reply = send(addr, Method::GET, "/v1/batches/batch_bench", "").await;
            assert!(reply.sent_at.elapsed() >= Duration::from_millis(100));
            let batch: Value = serde_json::from_str(&reply.body()).unwrap();
            assert_eq!(batch["status"], "in_progress");
        }
        assert_eq!(
            send(addr, Method::GET, "/v1/batches/batch_bench/cancel", "")
                .await
                .status,
            404
        );
        assert_eq!(
            post(addr, "/v1/batches/batch_bench", "{}").await.status,
            405
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bench_upstream_webhook_destination_answers_200_after_5_ms() {
        let addr = start_upstream().await;
        let reply = post(addr, "/webhook", r#"{"event":"usage"}"#).await;
        assert_eq!(reply.status, 200);
        assert!(reply.sent_at.elapsed() >= Duration::from_millis(5));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bench_upstream_realtime_turn_produces_response_done_two_seconds_after_create() {
        let addr = start_upstream().await;
        let (mut socket, response) = connect_async(format!("ws://{addr}/v1/realtime?model=bench"))
            .await
            .unwrap();
        assert_eq!(response.status(), 101);
        let sent = Instant::now();
        socket
            .send(Message::text(
                json!({"type": "response.create"}).to_string(),
            ))
            .await
            .unwrap();
        let reply = tokio::time::timeout(Duration::from_secs(10), socket.next())
            .await
            .expect("no response.done")
            .unwrap()
            .unwrap();
        assert!(
            sent.elapsed() >= Duration::from_secs(2),
            "{:?}",
            sent.elapsed()
        );
        let Message::Text(text) = reply else {
            panic!("not a text message: {reply:?}")
        };
        let done: Value = serde_json::from_str(text.as_str()).unwrap();
        assert_eq!(done["type"], "response.done");
        assert_eq!(done["response"]["usage"]["output_tokens"], 128);
    }
}

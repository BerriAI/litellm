//! The G3 benchmark tooling (adr_007 §4, §5; adr_022). The tool under test is the benchmark
//! upstream and the TTFB probe themselves, never a provider.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ::xtask::bench_upstream;
use ::xtask::ttfb_probe::{ProbeArgs, ProbeConfig, run, samples_path, write_report};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use litellm_test_suite::dist_dir;
use serde_json::Value;
use tokio::net::{TcpListener, TcpStream};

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
    let stream = TcpStream::connect(addr).await.unwrap();
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .unwrap();
    tokio::spawn(conn);
    let request = Request::post(path)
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

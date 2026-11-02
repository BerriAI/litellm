//! The G3 benchmark tooling (adr_007 §4, §5; adr_022). The tool under test is the benchmark
//! upstream and the TTFB probe themselves, never a provider.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use ::xtask::bench_upstream;
use ::xtask::ttfb_probe::{ProbeArgs, ProbeConfig, run, write_report};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::Request;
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

#[tokio::test(flavor = "multi_thread")]
async fn ttfb_probe_records_histogram() {
    let addr = start_upstream().await;
    let url = url::Url::parse(&format!("http://{addr}/v1/chat/completions")).unwrap();
    let config = ProbeConfig {
        gateway: url.clone(),
        direct: url,
        rate: 20,
        duration: Duration::from_secs(2),
        model: "bench".to_owned(),
        api_key: None,
    };
    let report = run(&config).await.unwrap();
    let out = dist_dir("bench_g3_ttfb_probe").unwrap().join("ttfb.json");
    write_report(&out, &config, &report).unwrap();

    let saved: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    for side in ["gateway", "direct"] {
        let stats = &saved[side];
        let count = stats["count"].as_u64().unwrap();
        assert!((20..=45).contains(&count), "{side}: {count} samples");
        assert_eq!(stats["errors"], 0, "{side}: {stats}");
        let p50 = stats["p50_us"].as_u64().unwrap();
        let p99 = stats["p99_us"].as_u64().unwrap();
        assert!(
            p50 >= 30_000,
            "{side}: p50 {p50}us below the 30 ms first event"
        );
        assert!(p99 >= p50, "{side}: p99 {p99}us below p50 {p50}us");
    }
    assert!(saved["added_p50_us"].is_i64());
    assert!(saved["added_p99_us"].is_i64());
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
    assert_eq!(parsed.rate, 20);
    assert_eq!(parsed.duration, Duration::from_secs(600));
    assert_eq!(parsed.gateway.host_str(), Some("gw"));
    assert_eq!(parsed.direct.port(), Some(9000));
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
    assert!(ProbeArgs::parse(&replaced("--duration", "soon")).is_err());
    assert!(ProbeArgs::parse(&replaced("--gateway", "https://gw/x")).is_err());
}

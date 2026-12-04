//! The process-level contract of the operational and public routes that carry no management
//! resource: `/health/live` and `/health/ready` (the served names of the legacy
//! `/health/liveliness`, `/health/liveness` and `/health/readiness`, no alias kept), the legacy
//! `/health/services` and Lens routes that do not exist (design appendix A.2, A.4, §8.23.13), and
//! `/robots.txt` with and without a license.

use serial_test::serial;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::p6_wiring::{MASTER, untrusted_license, with_master_key};
use super::{Fixture, STARTUP, set, str_field};
use litellm_test_suite::server::ServerProcess;

/// One HTTP/1.1 request on a fresh connection: status code, the lower-cased head and the body.
async fn raw(
    server: &ServerProcess,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
) -> (u16, String, String) {
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", server.port()))
        .await
        .unwrap();
    let extra: String = headers
        .iter()
        .map(|(name, value)| format!("{name}: {value}\r\n"))
        .collect();
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n{extra}Content-Length: 0\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut bytes = Vec::new();
    stream.read_to_end(&mut bytes).await.unwrap();
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    (status, head.to_ascii_lowercase(), body.to_owned())
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn probe_routes_answer_get_and_options_and_the_legacy_names_do_not_exist() {
    let fx = Fixture::new("server_probe_routes");
    let server = fx.spawn("server_probe_routes", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let auth = format!("Bearer {MASTER}");
    let authorized = [("Authorization", auth.as_str())];

    let (status, _, body) = raw(&server, "GET", "/health/live", &[]).await;
    assert_eq!(status, 200);
    assert_eq!(
        body, r#"{"status":"alive"}"#,
        "liveness needs no credential"
    );
    let (status, _, body) = raw(&server, "GET", "/health/ready", &[]).await;
    assert_eq!(status, 200, "{body}");
    let ready: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(ready["status"], "ready");
    assert_eq!(ready["checks"]["postgres"], "ok");

    for path in ["/health/live", "/health/ready"] {
        let (status, head, _) = raw(&server, "OPTIONS", path, &[]).await;
        assert_eq!(status, 200, "{path}");
        assert!(head.contains("allow: get, options"), "{path}: {head}");
        assert!(
            head.contains("access-control-allow-methods: get, options"),
            "{path}: {head}"
        );
    }

    for legacy in [
        "/health/liveliness",
        "/health/liveness",
        "/health/readiness",
        "/health/services",
    ] {
        let (status, _, body) = raw(&server, "GET", legacy, &authorized).await;
        assert_eq!(status, 404, "{legacy}: {body}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn lens_routes_are_not_served_because_the_remote_adapter_is_not_applicable() {
    let fx = Fixture::new("server_lens_unserved");
    let server = fx.spawn("server_lens_unserved", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let auth = format!("Bearer {MASTER}");
    for method in ["GET", "POST", "PUT", "PATCH", "DELETE"] {
        for path in ["/lens", "/lens/service", "/lens/spend/summary"] {
            let (status, _, body) =
                raw(&server, method, path, &[("Authorization", auth.as_str())]).await;
            assert_eq!(status, 404, "{method} {path} is not served: {body}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn robots_txt_forbids_crawling_for_everyone_with_or_without_a_license() {
    let expected = "User-agent: *\nDisallow: /\n";
    let fx = Fixture::new("server_robots_community");
    let server = fx.spawn("server_robots_community", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let auth = format!("Bearer {MASTER}");
    for credentials in [&[][..], &[("Authorization", auth.as_str())][..]] {
        let (status, head, body) = raw(&server, "GET", "/robots.txt", credentials).await;
        assert_eq!(status, 200);
        assert!(head.contains("content-type: text/plain"), "{head}");
        assert_eq!(body, expected, "the community edition serves it");
    }
    drop(server);

    // A license file that is rejected leaves the instance unlicensed: the answer is the same, so
    // the route holds no license gate of its own (design appendix A.2: a static route).
    let fx = Fixture::new("server_robots_rejected_license");
    let dir = litellm_test_suite::dist_dir("server_robots_rejected_license_file").unwrap();
    let file = dir.join("license.json");
    std::fs::write(&file, untrusted_license()).unwrap();
    let mut config = with_master_key(&fx);
    set(
        &mut config,
        "license.import_file",
        toml::Value::String(file.to_str().unwrap().to_owned()),
    );
    let server = fx.spawn("server_robots_rejected_license", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(
            |line| str_field(line, "event") == Some("license.rejected"),
            STARTUP,
        )
        .await
        .unwrap();
    let (status, _, body) = raw(&server, "GET", "/robots.txt", &[]).await;
    assert_eq!((status, body.as_str()), (200, expected));
}

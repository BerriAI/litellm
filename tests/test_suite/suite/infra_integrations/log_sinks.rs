//! The log sinks `datadog`, `datadog_metrics`, `clickhouse`, `zerobus`, `supabase` and `pointfive`
//! (design §8.19.2 B, plan Task 28): request shapes and limits, the row shapes, idempotent
//! redelivery, the second origin of the token and upload steps, and the rules that keep a
//! tenant's credential, names and endpoint inside what it may reach.
//!
//! No vendor answered: shapes come from the legacy callbacks and the vendors' documentation.

use std::io::Read;
use std::sync::Arc;

use flate2::read::GzDecoder;
use litellm_domain::ids::OrgId;
use litellm_domain::integrations::{
    DeliveryError, EventContent, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
    LegacyTarget, legacy_target,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_sinks::clickhouse::ClickhouseDriver;
use litellm_infra_integrations_sinks::datadog::DatadogDriver;
use litellm_infra_integrations_sinks::datadog_metrics::DatadogMetricsDriver;
use litellm_infra_integrations_sinks::pointfive::PointfiveDriver;
use litellm_infra_integrations_sinks::supabase::SupabaseDriver;
use litellm_infra_integrations_sinks::zerobus::{COLUMNS, ZerobusDriver};
use litellm_ports::egress::EgressProvider;
use litellm_ports::integration::{ConfigError, ConfigSchemas, IntegrationDriver};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received};
use serde_json::{Value, json};
use ulid::Ulid;

use super::gcp_azure::{header, path_of, query_of};
use super::generic_api::registry_gen;
use super::rest_support::{
    ANSWER, PROMPT, Site, factory, failed_event, manifest, other_event, tenant_scopes, usage_event,
    with_content,
};

const KEY: &str = "log-sink-secret-canary-6620";
const APP_KEY: &str = "log-sink-app-key-canary-1187";
const USER: &str = "ch-user-canary-3345";
const PASSWORD: &str = "ch-password-canary-9081";
const CLIENT_SECRET: &str = "zb-client-secret-canary-4417";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sink {
    Datadog,
    Metrics,
    Clickhouse,
    Zerobus,
    Supabase,
    Pointfive,
}

impl Sink {
    const ALL: [Sink; 6] = [
        Sink::Datadog,
        Sink::Metrics,
        Sink::Clickhouse,
        Sink::Zerobus,
        Sink::Supabase,
        Sink::Pointfive,
    ];

    fn kind(self) -> IntegrationKind {
        match self {
            Sink::Datadog => IntegrationKind::Datadog,
            Sink::Metrics => IntegrationKind::DatadogMetrics,
            Sink::Clickhouse => IntegrationKind::Clickhouse,
            Sink::Zerobus => IntegrationKind::Zerobus,
            Sink::Supabase => IntegrationKind::Supabase,
            Sink::Pointfive => IntegrationKind::Pointfive,
        }
    }

    fn driver(self, deps: &DriverDeps) -> Box<dyn IntegrationDriver> {
        match self {
            Sink::Datadog => Box::new(DatadogDriver::new(deps)),
            Sink::Metrics => Box::new(DatadogMetricsDriver::new(deps)),
            Sink::Clickhouse => Box::new(ClickhouseDriver::new(deps)),
            Sink::Zerobus => Box::new(ZerobusDriver::new(deps)),
            Sink::Supabase => Box::new(SupabaseDriver::new(deps)),
            Sink::Pointfive => Box::new(PointfiveDriver::new(deps)),
        }
    }

    fn config(self, base: &str, second: &str) -> Value {
        match self {
            Sink::Datadog => json!({ "endpoint": base }),
            Sink::Metrics | Sink::Supabase | Sink::Pointfive => json!({ "endpoint": base }),
            Sink::Clickhouse => json!({ "endpoint": base, "database": "litellm" }),
            Sink::Zerobus => json!({
                "endpoint": base, "workspace_url": second, "workspace_id": "1234567890",
                "table_name": "main.logs.litellm", "client_id": "zb-client",
            }),
        }
    }

    fn secrets(self) -> Vec<(&'static str, &'static str)> {
        match self {
            Sink::Datadog | Sink::Supabase | Sink::Pointfive => vec![("api_key", KEY)],
            Sink::Metrics => vec![("api_key", KEY), ("app_key", APP_KEY)],
            Sink::Clickhouse => vec![("user", USER), ("password", PASSWORD)],
            Sink::Zerobus => vec![("client_secret", CLIENT_SECRET)],
        }
    }

    fn required(self) -> &'static [&'static str] {
        match self {
            Sink::Datadog | Sink::Supabase | Sink::Pointfive | Sink::Metrics => &["api_key"],
            Sink::Clickhouse => &["user", "password"],
            Sink::Zerobus => &["client_secret"],
        }
    }
}

struct Rig {
    sink: Sink,
    site: Site,
    dest: FakeDestination,
    second: FakeDestination,
    config: Value,
}

fn token_reply(expires_in: u64) -> Behavior {
    Behavior::Reply(
        200,
        json!({ "access_token": "zb-token-canary-5521", "expires_in": expires_in })
            .to_string()
            .into_bytes(),
    )
}

impl Rig {
    async fn open(sink: Sink) -> Rig {
        Rig::with(sink, |config| config).await
    }

    async fn with(sink: Sink, edit: impl FnOnce(Value) -> Value) -> Rig {
        let dest = FakeDestination::start().await.unwrap();
        let second = FakeDestination::start().await.unwrap();
        let config = edit(sink.config(&dest.url(""), &second.url("")));
        let mut deps = DriverDeps::default();
        deps.egress = Some(Arc::new(factory()) as Arc<dyn EgressProvider>);
        match sink {
            Sink::Pointfive => dest.set(Behavior::Reply(
                200,
                json!({ "uploadUrl": second.url("/object/one"), "objectKey": "one" })
                    .to_string()
                    .into_bytes(),
            )),
            Sink::Zerobus => second.set(token_reply(3600)),
            _ => {}
        }
        let site = Site::new(sink.kind(), sink.driver(&deps), &config);
        Rig {
            sink,
            site,
            dest,
            second,
            config,
        }
    }

    async fn send(&self, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
        self.site
            .deliver(
                &self.config,
                IntegrationScope::Global,
                &self.sink.secrets(),
                batch,
            )
            .await
    }
}

fn gunzip(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    GzDecoder::new(bytes).read_to_end(&mut out).unwrap();
    out
}

fn jsons(request: &Received) -> Value {
    serde_json::from_slice(&gunzip(&request.body)).unwrap()
}

fn lines(bytes: &[u8]) -> Vec<Value> {
    String::from_utf8(bytes.to_vec())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn many(count: u64) -> Vec<IntegrationEvent> {
    (1..=count).map(usage_event).collect()
}

fn bulky(n: u64, bytes: usize) -> IntegrationEvent {
    let mut event = usage_event(n);
    event.content = Some(EventContent {
        messages: json!("x".repeat(bytes)),
        response: json!("ok"),
        redaction_version: 1,
    });
    event
}

#[tokio::test]
async fn datadog_splits_over_four_megabytes_and_stays_under_1000_events() {
    let rig = Rig::open(Sink::Datadog).await;
    rig.send(&many(1500)).await.unwrap();
    let received = rig.dest.received();
    assert_eq!(received.len(), 2);
    let sizes: Vec<usize> = received
        .iter()
        .map(|request| jsons(request).as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, [1000, 500], "at most 1000 records, order kept");
    for request in &received {
        assert_eq!(request.method, http::Method::POST);
        assert_eq!(path_of(request), "/api/v2/logs");
        assert_eq!(header(request, "content-encoding"), Some("gzip"));
        assert_eq!(header(request, "dd-api-key"), Some(KEY));
    }
    let first = &jsons(&received[0])[0];
    assert_eq!(first["event_id"], many(1)[0].event_id.to_string());
    assert_eq!(first["ddsource"], "litellm");

    let bulky_rig = Rig::open(Sink::Datadog).await;
    let batch: Vec<IntegrationEvent> = (1..=5).map(|n| bulky(n, 1_200_000)).collect();
    bulky_rig.send(&batch).await.unwrap();
    let received = bulky_rig.dest.received();
    assert!(
        received.len() >= 2,
        "5 x 1.2 MB cannot be one 4 MiB request"
    );
    let mut total = 0;
    for request in &received {
        let plain = gunzip(&request.body);
        assert!(plain.len() <= 4 * 1024 * 1024, "{} bytes", plain.len());
        total += serde_json::from_slice::<Value>(&plain)
            .unwrap()
            .as_array()
            .unwrap()
            .len();
    }
    assert_eq!(total, 5, "every record is sent once");

    let too_big = Rig::open(Sink::Datadog).await;
    let result = too_big
        .send(&[usage_event(1), bulky(2, 5 * 1024 * 1024)])
        .await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentEvent { index: Some(1) })
    );
    assert!(
        too_big.dest.received().is_empty(),
        "nothing leaves from a batch with a bad event"
    );
}

#[tokio::test]
async fn datadog_agent_mode_needs_no_key_and_only_the_platform_may_use_it() {
    let rig = Rig::with(Sink::Datadog, |mut config| {
        config["mode"] = json!("agent");
        config
    })
    .await;
    let result = rig
        .site
        .deliver(&rig.config, IntegrationScope::Global, &[], &many(2))
        .await;
    assert_eq!(result, Ok(()));
    let received = rig.dest.received();
    assert_eq!(received.len(), 1);
    assert!(header(&received[0], "dd-api-key").is_none());
    for (name, scope) in tenant_scopes() {
        assert_eq!(
            rig.site.validate(&rig.config, scope, &[]).await,
            Err(ConfigError::UrlRefused),
            "{name}"
        );
    }
}

#[tokio::test]
async fn datadog_metrics_are_decimal_free_counts_tagged_by_group_and_stay_small() {
    let rig = Rig::open(Sink::Metrics).await;
    rig.send(&[usage_event(1), failed_event(2)]).await.unwrap();
    let received = rig.dest.received();
    assert_eq!(received.len(), 1);
    assert_eq!(path_of(&received[0]), "/api/v2/series");
    assert_eq!(header(&received[0], "content-encoding"), Some("gzip"));
    assert_eq!(header(&received[0], "dd-api-key"), Some(KEY));
    assert_eq!(header(&received[0], "dd-application-key"), Some(APP_KEY));
    let series = jsons(&received[0])["series"].as_array().cloned().unwrap();
    let names: Vec<&str> = series
        .iter()
        .map(|item| item["metric"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "litellm.calls",
            "litellm.tokens",
            "litellm.tokens",
            "litellm.cost",
            "litellm.calls",
            "litellm.tokens",
            "litellm.tokens",
            "litellm.cost"
        ]
    );
    let input = &series[1];
    assert_eq!(input["points"][0]["value"], 120.0);
    assert_eq!(input["type"], 1);
    let tags: Vec<&str> = input["tags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tag| tag.as_str().unwrap())
        .collect();
    assert!(tags.contains(&"direction:input"));
    assert!(tags.contains(&"status:ok"));
    assert!(tags.iter().any(|tag| tag.starts_with("model_group:")));
    assert_eq!(series[3]["points"][0]["value"], 0.12);
    let failed_tags = series[4]["tags"].as_array().unwrap();
    assert!(failed_tags.contains(&json!("status:error")));
    assert!(failed_tags.contains(&json!("error_class:rate_limited")));

    let big = Rig::open(Sink::Metrics).await;
    big.send(&many(800)).await.unwrap();
    let received = big.dest.received();
    assert!(
        received.len() >= 2,
        "800 events do not fit one 400 KB request"
    );
    let mut calls = 0;
    for request in &received {
        assert!(gunzip(&request.body).len() <= 400 * 1024);
        calls += jsons(request)["series"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["metric"] == "litellm.calls")
            .count();
    }
    assert_eq!(calls, 800);

    let no_app = Rig::open(Sink::Metrics).await;
    no_app
        .site
        .deliver(
            &no_app.config,
            IntegrationScope::Global,
            &[("api_key", KEY)],
            &many(1),
        )
        .await
        .unwrap();
    assert!(header(&no_app.dest.received()[0], "dd-application-key").is_none());
}

#[tokio::test]
async fn clickhouse_insert_is_idempotent_via_event_id_dedup_column() {
    let rig = Rig::open(Sink::Clickhouse).await;
    let batch = many(3);
    rig.send(&batch).await.unwrap();
    rig.send(&batch).await.unwrap();
    rig.send(&batch[..2]).await.unwrap();
    let received = rig.dest.received();
    assert_eq!(received.len(), 3);
    let query: std::collections::BTreeMap<String, String> =
        query_of(&received[0]).into_iter().collect();
    assert_eq!(
        query["query"],
        "INSERT INTO litellm.litellm_spend_logs FORMAT JSONEachRow"
    );
    assert_eq!(query["database"], "litellm");
    assert_eq!(query["insert_deduplicate"], "1");
    assert_eq!(query["date_time_input_format"], "best_effort");
    assert_eq!(received[0].uri, received[1].uri, "same batch, same token");
    assert_eq!(received[0].body, received[1].body, "same batch, same bytes");
    assert_ne!(
        received[0].uri, received[2].uri,
        "another batch, another token"
    );
    assert_eq!(header(&received[0], "content-encoding"), Some("gzip"));
    assert_eq!(header(&received[0], "x-clickhouse-user"), Some(USER));
    assert_eq!(header(&received[0], "x-clickhouse-key"), Some(PASSWORD));
    let rows = lines(&gunzip(&received[0].body));
    assert_eq!(rows.len(), 3);
    for (row, event) in rows.iter().zip(&batch) {
        assert_eq!(row["event_id"], event.event_id.to_string());
    }
}

#[tokio::test]
async fn clickhouse_content_none_drops_message_columns() {
    let rig = Rig::open(Sink::Clickhouse).await;
    rig.send(&[
        usage_event(1),
        with_content(usage_event(2)),
        failed_event(3),
    ])
    .await
    .unwrap();
    let rows = lines(&gunzip(&rig.dest.received()[0].body));
    assert!(rows[0].get("messages").is_none() && rows[0].get("response").is_none());
    assert!(rows[1]["messages"].as_str().unwrap().contains(PROMPT));
    assert!(rows[1]["response"].as_str().unwrap().contains(ANSWER));
    assert_eq!(
        rows[0]["cost"], "0.12",
        "money is a decimal string, never a float"
    );
    assert_eq!(rows[0]["input_tokens"], 120);
    assert_eq!(rows[0]["status"], "ok");
    assert_eq!(rows[2]["status"], "error");
    assert_eq!(rows[2]["error_class"], "rate_limited");
    assert!(rows[0].get("error_class").is_none());
}

#[tokio::test]
async fn supabase_upsert_conflict_key_is_event_id() {
    let rig = Rig::open(Sink::Supabase).await;
    let batch = [
        usage_event(1),
        with_content(usage_event(2)),
        failed_event(3),
    ];
    rig.send(&batch).await.unwrap();
    rig.send(&batch).await.unwrap();
    let received = rig.dest.received();
    assert_eq!(received[0].method, http::Method::POST);
    assert_eq!(path_of(&received[0]), "/rest/v1/request_logs");
    assert_eq!(
        query_of(&received[0]),
        [("on_conflict".to_owned(), "event_id".to_owned())]
    );
    assert_eq!(header(&received[0], "apikey"), Some(KEY));
    assert_eq!(
        header(&received[0], "authorization"),
        Some(format!("Bearer {KEY}").as_str())
    );
    assert_eq!(
        header(&received[0], "prefer"),
        Some("resolution=merge-duplicates,return=minimal")
    );
    assert_eq!(
        received[0].body, received[1].body,
        "a redelivery rewrites the same rows"
    );
    let rows: Vec<Value> = serde_json::from_slice(&received[0].body).unwrap();
    let keys: Vec<Vec<&String>> = rows
        .iter()
        .map(|row| row.as_object().unwrap().keys().collect())
        .collect();
    assert!(
        keys.windows(2).all(|pair| pair[0] == pair[1]),
        "a bulk upsert needs equal keys"
    );
    assert_eq!(rows[0]["event_id"], batch[0].event_id.to_string());
    assert_eq!(rows[0]["messages"], Value::Null);
    assert!(rows[1]["messages"].as_str().unwrap().contains(PROMPT));
    assert_eq!(rows[0]["cost"], "0.12");
}

#[tokio::test]
async fn pointfive_two_step_upload_and_size_limits() {
    let rig = Rig::open(Sink::Pointfive).await;
    let batch = many(3);
    rig.send(&batch).await.unwrap();
    let api = rig.dest.received();
    let store = rig.second.received();
    assert_eq!(api.len(), 1);
    assert_eq!(store.len(), 1);
    assert_eq!(path_of(&api[0]), "/upload-url");
    assert_eq!(
        header(&api[0], "authorization"),
        Some(format!("Bearer {KEY}").as_str())
    );
    let ask: Value = serde_json::from_slice(&api[0].body).unwrap();
    assert_eq!(ask["kind"], "LITELLM");
    assert_eq!(ask["byteCount"], store[0].body.len());
    assert_eq!(store[0].method, http::Method::PUT);
    assert_eq!(path_of(&store[0]), "/object/one");
    assert_eq!(header(&store[0], "content-encoding"), Some("gzip"));
    assert_eq!(
        header(&store[0], "content-type"),
        Some("application/x-ndjson")
    );
    assert!(
        store[0].headers.get("authorization").is_none(),
        "the key never reaches the presigned host"
    );
    assert!(!String::from_utf8_lossy(&store[0].body).contains(KEY));
    let objects = lines(&gunzip(&store[0].body));
    assert_eq!(objects.len(), 3);
    assert_eq!(objects[0]["event_id"], batch[0].event_id.to_string());

    let many_rig = Rig::open(Sink::Pointfive).await;
    many_rig.send(&many(1001)).await.unwrap();
    assert_eq!(
        many_rig.second.received().len(),
        2,
        "at most 1000 events per object"
    );

    let bulky_rig = Rig::open(Sink::Pointfive).await;
    let big: Vec<IntegrationEvent> = (1..=3).map(|n| bulky(n, 5 * 1024 * 1024)).collect();
    bulky_rig.send(&big).await.unwrap();
    let objects = bulky_rig.second.received();
    assert_eq!(
        objects.len(),
        3,
        "5 MiB records do not share an 8 MiB object"
    );
    for object in &objects {
        assert!(gunzip(&object.body).len() <= 8 * 1024 * 1024);
    }

    let too_big = Rig::open(Sink::Pointfive).await;
    assert_eq!(
        too_big.send(&[bulky(1, 9 * 1024 * 1024)]).await,
        Err(DeliveryError::PermanentEvent { index: Some(0) })
    );
    assert!(too_big.dest.received().is_empty());
}

#[tokio::test]
async fn pointfive_presigned_url_is_checked_and_a_redirect_is_never_followed() {
    let refused = Rig::open(Sink::Pointfive).await;
    refused.dest.set(Behavior::Reply(
        200,
        json!({ "uploadUrl": "ftp://store.example.org/object" })
            .to_string()
            .into_bytes(),
    ));
    assert_eq!(
        refused.send(&many(1)).await,
        Err(DeliveryError::PermanentBatch {
            reason: "upload_url_refused"
        })
    );
    let unreadable = Rig::open(Sink::Pointfive).await;
    unreadable.dest.set(Behavior::Reply(200, b"{}".to_vec()));
    assert_eq!(
        unreadable.send(&many(1)).await,
        Err(DeliveryError::PermanentBatch {
            reason: "upload_target_unreadable"
        })
    );

    let redirected = Rig::open(Sink::Pointfive).await;
    let elsewhere = FakeDestination::start().await.unwrap();
    redirected
        .second
        .set(Behavior::Redirect(307, elsewhere.url("/other")));
    assert_eq!(
        redirected.send(&many(1)).await,
        Err(DeliveryError::PermanentBatch {
            reason: "redirect_refused"
        })
    );
    assert!(elsewhere.received().is_empty());

    let bare = FakeDestination::start().await.unwrap();
    let second = FakeDestination::start().await.unwrap();
    bare.set(Behavior::Reply(
        200,
        json!({ "uploadUrl": second.url("/object") })
            .to_string()
            .into_bytes(),
    ));
    let config = Sink::Pointfive.config(&bare.url(""), "");
    let site = Site::new(
        IntegrationKind::Pointfive,
        Sink::Pointfive.driver(&DriverDeps::default()),
        &config,
    );
    let result = site
        .deliver(
            &config,
            IntegrationScope::Global,
            &Sink::Pointfive.secrets(),
            &many(1),
        )
        .await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentBatch {
            reason: "egress_unavailable"
        })
    );
    assert!(second.received().is_empty(), "no provider, no upload");
}

#[tokio::test]
async fn zerobus_token_refresh() {
    let rig = Rig::open(Sink::Zerobus).await;
    rig.send(&many(2)).await.unwrap();
    rig.send(&many(1)).await.unwrap();
    let minted = rig.second.received();
    assert_eq!(minted.len(), 1, "a token with an hour left is reused");
    assert_eq!(path_of(&minted[0]), "/oidc/v1/token");
    let basic = header(&minted[0], "authorization").unwrap();
    assert!(basic.starts_with("Basic "));
    assert!(!String::from_utf8_lossy(&minted[0].body).contains(CLIENT_SECRET));
    let form: std::collections::BTreeMap<String, String> =
        url::form_urlencoded::parse(&minted[0].body)
            .into_owned()
            .collect();
    assert_eq!(form["grant_type"], "client_credentials");
    assert_eq!(form["scope"], "all-apis");
    assert_eq!(
        form["resource"],
        "api://databricks/workspaces/1234567890/zerobusDirectWriteApi"
    );
    let details: Value = serde_json::from_str(&form["authorization_details"]).unwrap();
    assert_eq!(details[2]["object_full_path"], "main.logs.litellm");
    assert_eq!(details[0]["object_full_path"], "main");
    assert_eq!(details[1]["object_full_path"], "main.logs");

    let inserts = rig.dest.received();
    assert_eq!(inserts.len(), 2);
    assert_eq!(
        path_of(&inserts[0]),
        "/zerobus/v1/tables/main.logs.litellm/insert"
    );
    assert_eq!(
        header(&inserts[0], "authorization"),
        Some("Bearer zb-token-canary-5521")
    );
    let rows: Vec<Value> = serde_json::from_slice(&inserts[0].body).unwrap();
    for row in &rows {
        let keys: Vec<&str> = row
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let mut expected: Vec<&str> = COLUMNS.to_vec();
        expected.sort_unstable();
        let mut got = keys.clone();
        got.sort_unstable();
        assert_eq!(got, expected, "exactly the table's columns");
    }
    assert!(!String::from_utf8_lossy(&inserts[0].body).contains(CLIENT_SECRET));

    let short = Rig::open(Sink::Zerobus).await;
    short.second.set(token_reply(30));
    short.send(&many(1)).await.unwrap();
    short.send(&many(1)).await.unwrap();
    assert_eq!(
        short.second.received().len(),
        2,
        "a token inside the leeway is not kept"
    );

    let expired = Rig::open(Sink::Zerobus).await;
    expired.dest.set(Behavior::Script(vec![
        Behavior::Ok,
        Behavior::Status(401),
        Behavior::Ok,
    ]));
    expired.send(&many(1)).await.unwrap();
    expired.send(&many(1)).await.unwrap();
    assert_eq!(
        expired.second.received().len(),
        2,
        "a 401 drops the token and mints once more"
    );
    assert_eq!(expired.dest.received().len(), 3);

    let always = Rig::open(Sink::Zerobus).await;
    always.dest.set(Behavior::Status(401));
    always.send(&many(1)).await.unwrap_err();
    always.send(&many(1)).await.unwrap_err();
    assert_eq!(
        always.second.received().len(),
        2,
        "a fresh token is never retried in a loop"
    );
}

#[tokio::test]
async fn zerobus_token_failures_stop_before_any_insert() {
    let unreadable = Rig::open(Sink::Zerobus).await;
    unreadable
        .second
        .set(Behavior::Reply(200, b"{\"oops\":1}".to_vec()));
    assert_eq!(
        unreadable.send(&many(1)).await,
        Err(DeliveryError::PermanentBatch {
            reason: "token_response_unreadable"
        })
    );
    let denied = Rig::open(Sink::Zerobus).await;
    denied.second.set(Behavior::Status(401));
    assert_eq!(
        denied.send(&many(1)).await,
        Err(DeliveryError::PermanentBatch {
            reason: "destination_unauthorized"
        })
    );
    for rig in [&unreadable, &denied] {
        assert!(rig.dest.received().is_empty());
    }
}

#[tokio::test]
async fn secrets_come_only_from_the_credential() {
    for sink in Sink::ALL {
        for secrets in [
            Vec::new(),
            vec![(sink.required()[0], "")],
            vec![("other", "x")],
        ] {
            let rig = Rig::open(sink).await;
            let sent = rig
                .site
                .deliver(&rig.config, IntegrationScope::Global, &secrets, &many(1))
                .await;
            let validated = rig
                .site
                .validate(&rig.config, IntegrationScope::Global, &secrets)
                .await;
            assert_eq!(
                sent,
                Err(DeliveryError::PermanentBatch {
                    reason: "missing_secret"
                }),
                "{sink:?}"
            );
            assert_eq!(
                validated,
                Err(ConfigError::MissingSecret {
                    name: sink.required()[0].to_owned()
                }),
                "{sink:?}"
            );
            assert!(rig.dest.received().is_empty(), "{sink:?}");
            assert!(rig.second.received().is_empty(), "{sink:?}");
        }
    }
}

#[tokio::test]
async fn tenants_need_https_and_only_the_platform_may_use_plain_http() {
    for sink in Sink::ALL {
        let rig = Rig::open(sink).await;
        for (name, scope) in tenant_scopes() {
            assert_eq!(
                rig.site.validate(&rig.config, scope, &sink.secrets()).await,
                Err(ConfigError::UrlRefused),
                "{sink:?} {name}"
            );
            assert_eq!(
                rig.site
                    .deliver(&rig.config, scope, &sink.secrets(), &many(1))
                    .await,
                Err(DeliveryError::PermanentBatch {
                    reason: "endpoint_refused"
                }),
                "{sink:?} {name}"
            );
        }
        assert!(rig.dest.received().is_empty() && rig.second.received().is_empty());
        assert_eq!(
            rig.site
                .validate(&rig.config, IntegrationScope::Global, &sink.secrets())
                .await,
            Ok(())
        );
        for refused in [
            "ftp://collector.example.org/",
            "https://user:pw@collector.example.org/",
            "https://collector.example.org/?token=1",
            "https://collector.example.org/some/path",
        ] {
            let mut config = rig.config.clone();
            config["endpoint"] = json!(refused);
            assert_eq!(
                rig.site
                    .validate(&config, IntegrationScope::Global, &sink.secrets())
                    .await,
                Err(ConfigError::UrlRefused),
                "{sink:?} {refused}"
            );
        }
    }
    let rig = Rig::open(Sink::Zerobus).await;
    let mut config = rig.config.clone();
    config["workspace_url"] = json!("ftp://workspace.example.org/");
    assert_eq!(
        rig.site
            .validate(&config, IntegrationScope::Global, &Sink::Zerobus.secrets())
            .await,
        Err(ConfigError::InvalidField {
            path: "workspace_url".to_owned()
        })
    );
}

#[tokio::test]
async fn another_tenants_events_are_refused_whole_before_anything_is_sent() {
    let elsewhere = IntegrationScope::Org(OrgId::new(Ulid::from_parts(77, 77)));
    for sink in Sink::ALL {
        let config = sink.config(
            "https://tenant.example.org",
            "https://workspace.example.org",
        );
        let site = Site::new(sink.kind(), sink.driver(&DriverDeps::default()), &config);
        let result = site
            .deliver(&config, elsewhere, &sink.secrets(), &many(2))
            .await;
        assert_eq!(
            result,
            Err(DeliveryError::PermanentBatch {
                reason: "scope_mismatch"
            }),
            "{sink:?}"
        );
    }
}

#[tokio::test]
async fn only_consumed_kinds_leave_and_a_poisoned_event_is_named() {
    for sink in Sink::ALL {
        let rig = Rig::open(sink).await;
        let ignored = other_event(EventKind::BudgetAlert, 1);
        rig.send(std::slice::from_ref(&ignored)).await.unwrap();
        assert!(rig.dest.received().is_empty(), "{sink:?}");
        let poisoned = [ignored, usage_event(2), other_event(EventKind::Usage, 3)];
        assert_eq!(
            rig.send(&poisoned).await,
            Err(DeliveryError::PermanentEvent { index: Some(2) }),
            "{sink:?}"
        );
        assert!(rig.dest.received().is_empty(), "{sink:?}");
        assert!(rig.second.received().is_empty(), "{sink:?}");
    }
}

#[tokio::test]
async fn answers_are_classified_by_status_and_the_body_never_steers() {
    for sink in [
        Sink::Datadog,
        Sink::Metrics,
        Sink::Clickhouse,
        Sink::Supabase,
    ] {
        let cases = [
            (
                Behavior::StatusRetryAfter(429, "7".to_owned()),
                DeliveryError::Retryable {
                    retry_after: Some(std::time::Duration::from_secs(7)),
                },
            ),
            (
                Behavior::Status(503),
                DeliveryError::Retryable { retry_after: None },
            ),
            (
                Behavior::Status(401),
                DeliveryError::PermanentBatch {
                    reason: "destination_unauthorized",
                },
            ),
            (
                Behavior::Status(404),
                DeliveryError::PermanentBatch {
                    reason: "destination_not_found",
                },
            ),
            (
                Behavior::Reply(400, br#"{"index":1}"#.to_vec()),
                DeliveryError::PermanentEvent { index: None },
            ),
            (
                Behavior::Status(413),
                DeliveryError::PermanentEvent { index: None },
            ),
            (
                Behavior::Redirect(302, "http://127.0.0.1:9/elsewhere".to_owned()),
                DeliveryError::PermanentBatch {
                    reason: "redirect_refused",
                },
            ),
        ];
        for (behavior, expected) in cases {
            let rig = Rig::open(sink).await;
            rig.dest.set(behavior.clone());
            let result = rig.send(&many(2)).await;
            assert_eq!(result, Err(expected), "{sink:?} {behavior:?}");
            let shown = format!("{result:?}");
            for canary in [KEY, APP_KEY, USER, PASSWORD] {
                assert!(!shown.contains(canary), "{sink:?}");
            }
        }
    }
}

#[tokio::test]
async fn invalid_configuration_is_refused_with_the_field_path() {
    let cases: Vec<(Sink, Value, &str)> = vec![
        (Sink::Datadog, json!({ "surprise": 1 }), "surprise"),
        (Sink::Datadog, json!({ "mode": "relay" }), "mode"),
        (Sink::Datadog, json!({ "service": "a b" }), "service"),
        (Sink::Metrics, json!({ "surprise": 1 }), "surprise"),
        (
            Sink::Clickhouse,
            json!({ "database": "a;drop" }),
            "database",
        ),
        (Sink::Clickhouse, json!({ "table": "1table" }), "table"),
        (Sink::Clickhouse, json!({ "table": "a.b" }), "table"),
        (
            Sink::Zerobus,
            json!({ "workspace_id": "abc" }),
            "workspace_id",
        ),
        (
            Sink::Zerobus,
            json!({ "table_name": "main.logs" }),
            "table_name",
        ),
        (
            Sink::Zerobus,
            json!({ "table_name": "a.b.c.d" }),
            "table_name",
        ),
        (Sink::Zerobus, json!({ "client_id": "" }), "client_id"),
        (Sink::Supabase, json!({ "table": "x y" }), "table"),
        (Sink::Pointfive, json!({ "surprise": 1 }), "surprise"),
    ];
    for (sink, patch, path) in cases {
        let rig = Rig::open(sink).await;
        let mut config = sink.config(
            "https://collector.example.org",
            "https://workspace.example.org",
        );
        for (key, value) in patch.as_object().unwrap() {
            config[key] = value.clone();
        }
        assert_eq!(
            rig.site
                .validate(&config, IntegrationScope::Global, &sink.secrets())
                .await,
            Err(ConfigError::InvalidField {
                path: path.to_owned()
            }),
            "{sink:?} {patch}"
        );
    }
}

#[test]
fn the_manifest_schema_the_registry_and_the_driver_agree() {
    let deps = DriverDeps::default();
    let schemas = ManifestSchemas::load().unwrap();
    let manifest = manifest();
    for sink in Sink::ALL {
        let id = sink.kind().id();
        let documented = sink.config(
            "https://collector.example.org",
            "https://workspace.example.org",
        );
        assert_eq!(schemas.check(sink.kind(), &documented), Ok(()), "{id}");
        let mut surprise = documented.clone();
        surprise["surprise"] = json!(1);
        assert!(schemas.check(sink.kind(), &surprise).is_err(), "{id}");
        assert_eq!(
            legacy_target(id),
            Some(LegacyTarget::Driver(sink.kind())),
            "{id}"
        );
        let driver = registry_gen::build_driver(sink.kind(), &deps).unwrap();
        assert_eq!(driver.kind(), sink.kind());
        let entry = manifest
            .integration
            .iter()
            .find(|entry| entry.id == id)
            .unwrap();
        let batch = entry.batch.as_ref().unwrap();
        let policy = driver.batch_policy();
        assert_eq!(policy.max_events, batch.max_events as usize, "{id}");
        assert_eq!(entry.consumes, ["usage", "usage_failed"], "{id}");
        assert_eq!(entry.feature, "core", "{id}");
        let secrets: Vec<&str> = match sink {
            Sink::Metrics => vec!["api_key", "app_key"],
            other => other.required().to_vec(),
        };
        assert_eq!(entry.secrets, secrets, "{id}");
    }
    let limits = [
        (Sink::Clickhouse, 10_000, std::time::Duration::from_secs(1)),
        (Sink::Pointfive, 1000, std::time::Duration::from_secs(300)),
        (Sink::Datadog, 1000, std::time::Duration::from_secs(5)),
    ];
    for (sink, events, linger) in limits {
        let policy = registry_gen::build_driver(sink.kind(), &deps)
            .unwrap()
            .batch_policy();
        assert_eq!(
            (policy.max_events, policy.max_linger),
            (events, linger),
            "{sink:?}"
        );
    }
}

//! Usage-based charging of the HTTP passthrough over the real ledger, PostgreSQL and the pooled
//! HTTP clients (plan P4 Task 25; design §8.18.9).
//!
//! D2 exception (plan Global Constraints): the upstream is a local HTTP server that answers what
//! the test says. The response bodies are "doc example from memory, not verified against source,
//! not recorded" provider shapes, with the page named in `suite/domain/passthrough/usage.rs`; recorded bytes arrive
//! with the provider credentials (live register, section 11). The price of a parsed response is
//! compared with what the domain's `apply` makes of the same usage under the same catalog entry,
//! so no vendor price is written into a test.

use std::sync::{Arc, PoisonError};

use futures_util::StreamExt;
use litellm_app::passthrough::{Caller, PassthroughBody, PassthroughTarget, UsageSpec};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::passthrough::route::HttpMethod::{self, Delete, Get, Post};
use litellm_domain::passthrough::usage::Handler;
use litellm_domain::usage::UsageSource;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::SettleItem;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{Reply, World, draft, principal_of, read_all, request, world};
use crate::app::inference::rig::{STUB_RESPONSES, closed_base};
use crate::support::bounded;
use litellm_test_suite::tenant::GroupPolicy;

fn settled(w: &World) -> Vec<SettleItem> {
    w.rig
        .settled
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

fn json_reply(status: u16, body: &Value) -> Reply {
    Reply {
        status,
        body: body.to_string().into_bytes(),
        ..Reply::default()
    }
}

fn sse_reply(events: &[&str]) -> Reply {
    let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    Reply {
        headers: vec![("content-type", "text/event-stream".to_owned())],
        body: body.into_bytes(),
        ..Reply::default()
    }
}

/// A target of the registry with `edit` applied: the way a built-in provider route is shaped
/// until the server wires them (plan Task 27).
async fn target_with(
    w: &World,
    path: &str,
    max: Option<&str>,
    edit: impl FnOnce(&mut PassthroughTarget),
) -> Arc<PassthroughTarget> {
    let mut d = draft(path, &w.capture.url());
    d.max_cost_per_request = max.map(dec);
    w.register(&d).await;
    let mut target = (*w.target(Get, &format!("{path}/x"))).clone();
    edit(&mut target);
    Arc::new(target)
}

async fn send(
    w: &World,
    target: &PassthroughTarget,
    method: HttpMethod,
    path: &str,
    body: &Value,
) -> (u16, Vec<u8>) {
    let response = w
        .service
        .call(
            Caller::Keyed(&w.principal),
            target,
            request(method, path, body.to_string().as_bytes()),
        )
        .await
        .unwrap();
    let (status, _, bytes) = read_all(response).await;
    (status, bytes)
}

fn last(w: &World) -> SettleItem {
    settled(w).pop().expect("a settlement")
}

fn evidence(item: &SettleItem) -> Value {
    item.evidence
        .clone()
        .expect("the settlement carries evidence")
}

fn usage_of(item: &SettleItem) -> litellm_domain::usage::Usage {
    match &item.usage_detail {
        UsageDetail::Service { usage, .. } => usage.clone(),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unparseable_response_falls_back_to_cost_per_request_estimated() {
    bounded(async {
        let w = world("pt_unparsed").await;
        let mut flat = draft("/pt/flat", &w.capture.url());
        flat.usage_parser = Some(json!({"cost": "$.cost"}));
        flat.cost_per_request = dec("0.5");
        w.register(&flat).await;
        let mut bounded_d = draft("/pt/bounded", &w.capture.url());
        bounded_d.usage_parser = Some(json!({"cost": "$.cost"}));
        bounded_d.cost_per_request = dec("0.5");
        bounded_d.max_cost_per_request = Some(dec("2"));
        w.register(&bounded_d).await;

        let cases: [(&str, Reply, Decimal, &str); 5] = [
            (
                "/pt/flat/x",
                json_reply(200, &json!({"other": 1})),
                dec("0.5"),
                "usage_absent",
            ),
            (
                "/pt/flat/x",
                json_reply(200, &json!({"cost": "lots"})),
                dec("0.5"),
                "usage_absent",
            ),
            (
                "/pt/flat/x",
                Reply {
                    headers: vec![("content-type", "text/plain".to_owned())],
                    body: b"garbage".to_vec(),
                    ..Reply::default()
                },
                dec("0.5"),
                "not_json",
            ),
            (
                "/pt/bounded/x",
                json_reply(200, &json!({})),
                dec("2"),
                "usage_absent",
            ),
            (
                "/pt/bounded/x",
                sse_reply(&[r#"{"cost":1}"#]),
                dec("2"),
                "unknown_shape",
            ),
        ];
        for (path, reply, total, reason) in cases {
            w.capture.reply_with(reply);
            let before = settled(&w).len();
            let response = w
                .service
                .call(
                    Caller::Keyed(&w.principal),
                    &w.target(Get, path),
                    request(Get, path, b""),
                )
                .await
                .unwrap();
            read_all(response).await;
            let items = settled(&w);
            assert_eq!(items.len(), before + 1, "{path} {reason}");
            let item = last(&w);
            assert_eq!(
                item.event,
                BillingEvent::Settle {
                    basis: SettlementBasis::ContractEstimated
                },
                "{path} {reason}"
            );
            assert_eq!(
                item.cost.total.amount(),
                total,
                "an unreadable response is billed at the declared bound: {path} {reason}"
            );
            assert_eq!(usage_of(&item).usage_source, UsageSource::Estimated);
            let note = evidence(&item);
            assert_eq!(note["usage_parse"], json!("unparsed"), "{path} {reason}");
            assert_eq!(note["reason"], json!(reason), "{path}");
        }

        w.capture
            .reply_with(json_reply(200, &json!({"cost": 0.25})));
        let response = w
            .service
            .call(
                Caller::Keyed(&w.principal),
                &w.target(Get, "/pt/flat/x"),
                request(Get, "/pt/flat/x", b""),
            )
            .await
            .unwrap();
        read_all(response).await;
        let item = last(&w);
        assert_eq!(
            item.event,
            BillingEvent::Settle {
                basis: SettlementBasis::Authoritative
            }
        );
        assert_eq!(item.cost.total.amount(), dec("0.25"));
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn parser_mismatch_does_not_charge_more_than_declared_max_cost() {
    bounded(async {
        let w = world("pt_capped").await;
        let mut d = draft("/pt/capped", &w.capture.url());
        d.usage_parser = Some(json!({"cost": "$.cost", "input_tokens": "$.in"}));
        d.max_cost_per_request = Some(dec("1"));
        w.register(&d).await;
        for (reply, charged, capped_from) in [
            (json!({"cost": 50}), "1", Some("50")),
            (json!({"cost": "0.4"}), "0.4", None),
            (json!({"cost": 1}), "1", None),
        ] {
            w.capture.reply_with(json_reply(200, &reply));
            let response = w
                .service
                .call(
                    Caller::Keyed(&w.principal),
                    &w.target(Get, "/pt/capped/x"),
                    request(Get, "/pt/capped/x", b""),
                )
                .await
                .unwrap();
            read_all(response).await;
            let item = last(&w);
            assert_eq!(item.cost.total.amount(), dec(charged), "{reply}");
            let note = evidence(&item);
            assert_eq!(
                note.get("capped_from").and_then(Value::as_str),
                capped_from,
                "{reply}"
            );
        }

        let header = |value: &str| Reply {
            headers: vec![
                ("content-type", "application/json".to_owned()),
                ("x-litellm-response-cost", value.to_owned()),
            ],
            ..Reply::default()
        };
        w.capture.reply_with(header("99"));
        let response = w
            .service
            .call(
                Caller::Keyed(&w.principal),
                &w.target(Get, "/pt/capped/x"),
                request(Get, "/pt/capped/x", b""),
            )
            .await
            .unwrap();
        read_all(response).await;
        assert_eq!(
            last(&w).cost.total.amount(),
            dec("1"),
            "a reported cost is capped as well"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn error_response_reported_cost_is_adopted() {
    bounded(async {
        let w = world("pt_error_cost").await;
        let mut d = draft("/pt/err", &w.capture.url());
        d.usage_parser = Some(json!({"cost": "$.cost"}));
        d.max_cost_per_request = Some(dec("1"));
        w.register(&d).await;
        let cases: [(u16, Option<&str>, SettlementBasis, Decimal); 6] = [
            (
                500,
                Some("0.25"),
                SettlementBasis::Authoritative,
                dec("0.25"),
            ),
            (429, Some("99"), SettlementBasis::Authoritative, dec("1")),
            (500, Some("-1"), SettlementBasis::ProvenZero, Decimal::ZERO),
            (
                500,
                Some("many"),
                SettlementBasis::ProvenZero,
                Decimal::ZERO,
            ),
            (500, None, SettlementBasis::ProvenZero, Decimal::ZERO),
            (200, Some("0.5"), SettlementBasis::Authoritative, dec("0.5")),
        ];
        for (status, reported, basis, total) in cases {
            let mut reply = json_reply(status, &json!({"error": "upstream"}));
            if let Some(value) = reported {
                reply
                    .headers
                    .push(("x-litellm-response-cost", value.to_owned()));
            }
            w.capture.reply_with(reply);
            let response = w
                .service
                .call(
                    Caller::Keyed(&w.principal),
                    &w.target(Get, "/pt/err/x"),
                    request(Get, "/pt/err/x", b""),
                )
                .await
                .unwrap();
            read_all(response).await;
            let item = last(&w);
            assert_eq!(
                item.event,
                BillingEvent::Settle { basis },
                "{status} {reported:?}"
            );
            assert_eq!(item.cost.total.amount(), total, "{status} {reported:?}");
        }
        w.capture.reply_with({
            let mut reply = json_reply(200, &json!({"cost": 0.2}));
            reply
                .headers
                .push(("x-litellm-total-tokens", "12".to_owned()));
            reply
        });
        let response = w
            .service
            .call(
                Caller::Keyed(&w.principal),
                &w.target(Get, "/pt/err/x"),
                request(Get, "/pt/err/x", b""),
            )
            .await
            .unwrap();
        read_all(response).await;
        let item = last(&w);
        assert_eq!(
            (item.event, item.cost.total.amount()),
            (
                BillingEvent::Settle {
                    basis: SettlementBasis::ContractEstimated
                },
                dec("1")
            ),
            "a report with tokens and no cost is not read as a free call"
        );
        w.close().await;
    })
    .await;
}

fn priced_like_the_catalog(w: &World, item: &SettleItem, provider: &str, model: &str) {
    let snapshot = w.rig.svc.snapshot.load();
    let catalog = snapshot.catalog.as_deref().expect("a catalog");
    let entry = litellm_app::catalog::lookup(catalog, provider, model).expect("a catalog entry");
    let ctx = PricingContext {
        at: jiff::Timestamp::now(),
        explicit_cache: false,
        price_version: item.cost.price_version,
    };
    let expected = apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &usage_of(item),
        &ctx,
    )
    .unwrap();
    assert!(expected.is_complete());
    assert!(expected.total.amount() > Decimal::ZERO);
    assert_eq!(item.cost.total, expected.total);
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn provider_usage_is_priced_under_the_catalog_and_capped_at_the_declared_maximum() {
    bounded(async {
        let w = world("pt_priced").await;
        let target = target_with(&w, "/pt/oai", Some("100"), |t| {
            t.usage = UsageSpec::Provider(Handler::Openai);
        })
        .await;
        let usage = json!({"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500});
        w.capture.reply_with(json_reply(
            200,
            &json!({"model": "gpt-4o", "choices": [], "usage": usage}),
        ));
        send(
            &w,
            &target,
            Post,
            "/pt/oai/v1/chat/completions",
            &json!({"model": "gpt-4o"}),
        )
        .await;
        let item = last(&w);
        assert_eq!(
            item.event,
            BillingEvent::Settle {
                basis: SettlementBasis::Authoritative
            }
        );
        assert_eq!(usage_of(&item).input_uncached, 1000);
        assert_eq!(usage_of(&item).usage_source, UsageSource::Upstream);
        priced_like_the_catalog(&w, &item, "openai", "gpt-4o");

        let unknown = json!({"model": "no-such-model-4711", "choices": [], "usage": usage});
        w.capture.reply_with(json_reply(200, &unknown));
        send(&w, &target, Post, "/pt/oai/v1/chat/completions", &json!({})).await;
        let item = last(&w);
        assert_eq!(
            item.event,
            BillingEvent::Settle {
                basis: SettlementBasis::ContractEstimated
            }
        );
        assert_eq!(
            item.cost.total.amount(),
            dec("100"),
            "an unpriced model is billed at the bound"
        );
        assert_eq!(evidence(&item)["reason"], json!("model_not_in_catalog"));

        let capped = target_with(&w, "/pt/oai-capped", Some("0.000001"), |t| {
            t.usage = UsageSpec::Provider(Handler::Openai);
        })
        .await;
        w.capture.reply_with(json_reply(
            200,
            &json!({"model": "gpt-4o", "choices": [], "usage": usage}),
        ));
        send(
            &w,
            &capped,
            Post,
            "/pt/oai-capped/v1/chat/completions",
            &json!({}),
        )
        .await;
        let item = last(&w);
        assert_eq!(item.cost.total.amount(), dec("0.000001"));
        assert!(evidence(&item).get("capped_from").is_some());

        w.capture
            .reply_with(json_reply(200, &json!({"object": "list", "data": []})));
        send(&w, &target, Get, "/pt/oai/v1/models", &json!({})).await;
        let item = last(&w);
        assert_eq!(
            (item.event, item.cost.total.amount()),
            (
                BillingEvent::Settle {
                    basis: SettlementBasis::ContractEstimated
                },
                Decimal::ZERO
            ),
            "a route that is not billed by its body keeps the flat cost"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_usage_is_aggregated_and_billed_from_the_final_event() {
    bounded(async {
        let w = world("pt_stream_usage").await;
        let target = target_with(&w, "/pt/oai", Some("100"), |t| {
            t.usage = UsageSpec::Provider(Handler::Openai);
        })
        .await;
        let events = [
            r#"{"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"Hi"}}],"usage":null}"#,
            r#"{"model":"gpt-4o","choices":[],"usage":{"prompt_tokens":900,"completion_tokens":300,"total_tokens":1200}}"#,
            "[DONE]",
        ];
        w.capture.reply_with(sse_reply(&events));
        let (_, bytes) = send(&w, &target, Post, "/pt/oai/v1/chat/completions", &json!({"stream": true})).await;
        assert!(String::from_utf8(bytes).unwrap().contains("[DONE]"), "the client gets the stream untouched");
        let item = last(&w);
        assert_eq!(item.event, BillingEvent::Settle { basis: SettlementBasis::Authoritative });
        assert_eq!((usage_of(&item).input_uncached, usage_of(&item).output_text), (900, 300));
        priced_like_the_catalog(&w, &item, "openai", "gpt-4o");

        w.capture.reply_with(sse_reply(&[events[0], "[DONE]"]));
        send(&w, &target, Post, "/pt/oai/v1/chat/completions", &json!({"stream": true})).await;
        let item = last(&w);
        assert_eq!(item.cost.total.amount(), dec("100"), "a stream without usage is billed at the bound");
        assert_eq!(evidence(&item)["reason"], json!("usage_absent"));
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_interrupt_settles_partial_evidence() {
    bounded(async {
        let w = world("pt_stream_cut").await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8192];
            let _ = socket.read(&mut buf).await;
            let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";
            let event = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-3-5-sonnet-20241022\",\"usage\":{\"input_tokens\":25,\"output_tokens\":1}}}\n\n";
            let chunk = format!("{:x}\r\n{event}\r\n", event.len());
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(chunk.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
        });
        let mut d = draft("/pt/anth", &format!("http://127.0.0.1:{port}"));
        d.max_cost_per_request = Some(dec("3"));
        w.register(&d).await;
        let mut target = (*w.target(Get, "/pt/anth/x")).clone();
        target.usage = UsageSpec::Provider(Handler::Anthropic);
        let response = w.service
            .call(Caller::Keyed(&w.principal), &target, request(Post, "/pt/anth/v1/messages", b"{}"))
            .await
            .unwrap();
        let PassthroughBody::Stream(mut stream) = response.body else {
            panic!("a passthrough answer streams");
        };
        while let Some(chunk) = stream.next().await {
            if chunk.is_err() {
                break;
            }
        }
        drop(stream);
        w.rig.svc.tasks.close();
        w.rig.svc.tasks.wait().await;
        let items = settled(&w);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].event, BillingEvent::Settle { basis: SettlementBasis::PartialEvidence });
        assert_eq!(items[0].cost.total.amount(), dec("3"), "a cut stream is billed at the bound");
        let note = evidence(&items[0]);
        assert_eq!(note["reason"], json!("stream_interrupted"));
        assert_eq!(note["usage"]["usage_parse"], json!("cut"));
        assert_eq!(note["usage"]["partial_usage"]["input_uncached"], json!(25));
        w.close().await;
    })
    .await;
}

struct BatchWorld {
    w: World,
    target: Arc<PassthroughTarget>,
    deployment: litellm_domain::ids::DeploymentId,
}

async fn batch_world(case: &str, with_deployment: bool) -> BatchWorld {
    let mut w = world(case).await;
    let group = w
        .rig
        .group("pt-batch", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let deployment = w
        .rig
        .deployment(group, STUB_RESPONSES, closed_base(), "gpt-4o")
        .await;
    w.rig.publish().await;
    w.principal = principal_of(&w.rig, w.rig.key_secret()).await;
    let target = target_with(&w, "/pt/anth", Some("3"), |t| {
        t.usage = UsageSpec::Provider(Handler::Anthropic);
        t.deployment = with_deployment.then_some(deployment);
    })
    .await;
    BatchWorld {
        w,
        target,
        deployment,
    }
}

const BATCH: &str = r#"{"id":"msgbatch_013Zva2CMHLNnXjNJJKqJ2EF","type":"message_batch","processing_status":"in_progress","request_counts":{"processing":1}}"#;

struct Job {
    team: sqlx::types::Uuid,
    user: Option<sqlx::types::Uuid>,
    service_account: Option<sqlx::types::Uuid>,
    deployment: sqlx::types::Uuid,
    kind: String,
    state: String,
}

async fn jobs(w: &World) -> Vec<Job> {
    sqlx::query!(
        "SELECT team_id, owner_user_id, owner_service_account_id, deployment_id, kind, state
         FROM async_jobs ORDER BY created_at"
    )
    .fetch_all(&w.rig.stack.fx.h.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| Job {
        team: r.team_id,
        user: r.owner_user_id,
        service_account: r.owner_service_account_id,
        deployment: r.deployment_id,
        kind: r.kind,
        state: r.state,
    })
    .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn provider_batch_create_registers_async_job_with_inherited_owner() {
    bounded(async {
        let BatchWorld { mut w, target, deployment } = batch_world("pt_batch", true).await;
        let create = json!({"requests": [{"custom_id": "a", "params": {"model": "claude-3-5-haiku-20241022", "max_tokens": 10, "messages": []}}]});
        w.capture.reply_with(Reply {
            body: BATCH.as_bytes().to_vec(),
            ..Reply::default()
        });
        let (status, bytes) = send(&w, &target, Post, "/pt/anth/v1/messages/batches", &create).await;
        assert_eq!(status, 200);
        assert_eq!(bytes, BATCH.as_bytes(), "the client gets the provider's answer");
        assert!(
            settled(&w).is_empty(),
            "the call's operation waits for the job and is not settled with the request"
        );
        let rows = jobs(&w).await;
        assert_eq!(rows.len(), 1);
        let job = &rows[0];
        assert_eq!((job.kind.as_str(), job.state.as_str()), ("batch", "running"));
        assert_eq!(job.team, to_uuid(w.principal.team.ulid()));
        assert_eq!(job.user, w.principal.user.map(|u| to_uuid(u.ulid())));
        assert_eq!(
            job.service_account,
            w.principal.service_account.map(|s| to_uuid(s.ulid()))
        );
        assert_eq!(job.deployment, to_uuid(deployment.ulid()));

        let other_secret = crate::app::responses::other_team_key(&mut w.rig, "pt-batch-other").await;
        let other = principal_of(&w.rig, &other_secret).await;
        let response = w.service
            .call(
                Caller::Keyed(&other),
                &target,
                request(Post, "/pt/anth/v1/messages/batches", create.to_string().as_bytes()),
            )
            .await
            .unwrap();
        read_all(response).await;
        let rows = jobs(&w).await;
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[1].team,
            to_uuid(other.team.ulid()),
            "a job belongs to the team whose call created it, never to another caller"
        );
        assert_ne!(rows[0].team, rows[1].team);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn batch_ids_on_other_routes_are_never_registered() {
    bounded(async {
        let BatchWorld { w, target, .. } = batch_world("pt_batch_routes", true).await;
        let routes: [(HttpMethod, &str, u16, &str, &str); 8] = [
            (
                Post,
                "/pt/anth/v1/messages/batches/msgbatch_victim/cancel",
                200,
                "{}",
                BATCH,
            ),
            (
                Get,
                "/pt/anth/v1/messages/batches/msgbatch_victim",
                200,
                "{}",
                BATCH,
            ),
            (Get, "/pt/anth/v1/messages/batches", 200, "{}", BATCH),
            (
                Delete,
                "/pt/anth/v1/messages/batches/msgbatch_victim",
                200,
                "{}",
                BATCH,
            ),
            (Post, "/pt/anth/v1/messages", 200, "{}", BATCH),
            (Post, "/pt/anth/v1/messages/batches", 400, "{}", BATCH),
            (Post, "/pt/anth/v1/messages/batches", 500, "{}", BATCH),
            (
                Post,
                "/pt/anth/v1/messages/batches",
                200,
                r#"{"requests":[],"id":"msgbatch_victim"}"#,
                r#"{"type":"message_batch"}"#,
            ),
        ];
        for (method, path, status, request_body, reply_body) in routes {
            w.capture.reply_with(Reply {
                status,
                body: reply_body.as_bytes().to_vec(),
                ..Reply::default()
            });
            let response = w
                .service
                .call(
                    Caller::Keyed(&w.principal),
                    &target,
                    request(method, path, request_body.as_bytes()),
                )
                .await
                .unwrap();
            read_all(response).await;
            assert!(
                jobs(&w).await.is_empty(),
                "{method:?} {path} {status} registered a job"
            );
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn batch_that_cannot_be_registered_is_billed_at_the_declared_bound() {
    bounded(async {
        let BatchWorld { w, target, .. } = batch_world("pt_batch_unregistered", false).await;
        w.capture.reply_with(Reply {
            body: BATCH.as_bytes().to_vec(),
            ..Reply::default()
        });
        send(
            &w,
            &target,
            Post,
            "/pt/anth/v1/messages/batches",
            &json!({"requests": []}),
        )
        .await;
        assert!(jobs(&w).await.is_empty());
        let item = last(&w);
        assert_eq!(
            item.event,
            BillingEvent::Settle {
                basis: SettlementBasis::ContractEstimated
            }
        );
        assert_eq!(item.cost.total.amount(), dec("3"));
        let note = evidence(&item);
        assert_eq!(note["usage_parse"], json!("batch_not_registered"));
        assert_eq!(note["reason"], json!("endpoint_without_deployment"));

        w.capture.reply_with(Reply {
            body: br#"{"type":"message_batch"}"#.to_vec(),
            ..Reply::default()
        });
        send(
            &w,
            &target,
            Post,
            "/pt/anth/v1/messages/batches",
            &json!({"requests": []}),
        )
        .await;
        assert_eq!(
            evidence(&last(&w))["reason"],
            json!("response_without_batch")
        );
        assert!(jobs(&w).await.is_empty());
        w.close().await;
    })
    .await;
}

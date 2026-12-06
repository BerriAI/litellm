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

use super::{Reply, World, draft, principal_of, read_all, request, world, world_with};
use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::rig::{STUB_RESPONSES, closed_base, offset_from_now, price_content};
use crate::support::bounded;
use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_domain::limits::{RateLimits, ScopeKind};
use litellm_test_suite::tenant::GroupPolicy;

pub(super) fn settled(w: &World) -> Vec<SettleItem> {
    w.rig
        .settled
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

pub(super) fn json_reply(status: u16, body: &Value) -> Reply {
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
async fn unparseable_response_falls_back_to_cost_per_request_estimated() {
    bounded(async {
        let w = world("pt_unparsed").await;
        let mut flat = draft("/pt/flat", &w.capture.url());
        flat.usage_parser = Some(json!({"cost": "$.cost"}));
        flat.cost_per_request = dec("0.5");
        // A cost parser is always capped (user ruling 78); at the flat cost the bound stays 0.5.
        flat.max_cost_per_request = Some(dec("0.5"));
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

pub(super) fn priced_like_the_catalog(w: &World, item: &SettleItem, provider: &str, model: &str) {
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
async fn stream_interrupt_settles_partial_evidence() {
    bounded(async {
        let w = world("pt_stream_cut").await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8192];
            drop(socket.read(&mut buf).await);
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
    batch_world_with(case, with_deployment, Setup::default()).await
}

async fn batch_world_with(case: &str, with_deployment: bool, setup: Setup) -> BatchWorld {
    let mut w = world_with(case, setup, 1000).await;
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
async fn batch_response_without_a_batch_is_billed_at_the_declared_bound() {
    bounded(async {
        let BatchWorld { w, target, .. } = batch_world("pt_batch_unregistered", true).await;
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
        assert_eq!(note["reason"], json!("response_without_batch"));
        assert!(jobs(&w).await.is_empty());
        w.close().await;
    })
    .await;
}

async fn open_reservations(w: &World) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT COUNT(*) AS "n!" FROM enqueued_token_reservations WHERE released_at IS NULL"#
    )
    .fetch_one(&w.rig.stack.fx.h.pool)
    .await
    .unwrap()
}

fn enqueued_cap(cap: u64) -> Setup {
    Setup {
        team_policy: Some(policy(
            None,
            Some(RateLimits {
                enqueued_tokens: Some(cap),
                ..RateLimits::default()
            }),
        )),
        ..Setup::default()
    }
}

#[tokio::test]
async fn batch_is_admitted_like_the_batches_endpoint_before_it_is_sent() {
    bounded(async {
        let BatchWorld { w, target, .. } =
            batch_world_with("pt_batch_admission", true, enqueued_cap(400)).await;
        let create = |padding: usize| json!({"requests": [], "pad": "x".repeat(padding)});
        w.capture.reply_with(Reply {
            body: BATCH.as_bytes().to_vec(),
            ..Reply::default()
        });
        send(
            &w,
            &target,
            Post,
            "/pt/anth/v1/messages/batches",
            &create(100),
        )
        .await;
        assert_eq!(jobs(&w).await.len(), 1, "within the quota");
        assert_eq!(open_reservations(&w).await, 1, "the team holds the tokens");

        let sent_before = w.capture.seen().len();
        let refused = w
            .service
            .call(
                Caller::Keyed(&w.principal),
                &target,
                request(
                    Post,
                    "/pt/anth/v1/messages/batches",
                    create(500).to_string().as_bytes(),
                ),
            )
            .await
            .err()
            .unwrap();
        let AppError::Admission(AdmissionFailure::RateLimited(rejection)) = refused else {
            panic!("expected a rate limit, got {refused:?}");
        };
        assert_eq!(
            rejection.scope.kind,
            ScopeKind::EnqueuedTokens,
            "the same refusal as the batches endpoint gives"
        );
        assert_eq!(w.capture.seen().len(), sent_before, "nothing was sent");
        assert_eq!(jobs(&w).await.len(), 1);
        assert_eq!(
            open_reservations(&w).await,
            1,
            "the refused batch holds nothing"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn batch_that_cannot_be_registered_is_refused_before_it_is_sent() {
    bounded(async {
        let BatchWorld { w, target, .. } = batch_world("pt_batch_refused", false).await;
        let mut ungranted = (*target).clone();
        let group = w.rig.ungranted_group("pt-ungranted").await;
        ungranted.deployment = Some(
            w.rig
                .deployment(group, STUB_RESPONSES, closed_base(), "gpt-4o")
                .await,
        );
        for (target, expected) in [(&*target, "invalid"), (&ungranted, "not_found")] {
            let error = w
                .service
                .call(
                    Caller::Keyed(&w.principal),
                    target,
                    request(Post, "/pt/anth/v1/messages/batches", b"{}"),
                )
                .await
                .err()
                .unwrap();
            let kind = match error {
                AppError::InvalidRequest { .. } => "invalid",
                AppError::ModelNotFound | AppError::NotFound => "not_found",
                other => panic!("{other:?}"),
            };
            assert_eq!(kind, expected);
        }
        assert!(w.capture.seen().is_empty(), "no batch was created upstream");
        assert!(jobs(&w).await.is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn request_derived_usage_of_an_unkept_or_malformed_request_is_billed_at_the_bound() {
    bounded(async {
        let w = world("pt_request_derived").await;
        let target = target_with(&w, "/pt/fal", Some("5"), |t| {
            t.usage = UsageSpec::Provider(Handler::FalAi);
        })
        .await;
        w.capture
            .reply_with(json_reply(200, &json!({"request_id": "r1"})));
        let oversized = json!({"num_images": 2, "pad": "x".repeat(9 * 1024 * 1024)});
        let cases = [
            (oversized, "request_unreadable", dec("5")),
            (json!({"num_images": "two"}), "usage_invalid", dec("5")),
        ];
        for (body, reason, total) in cases {
            send(&w, &target, Post, "/pt/fal/fal-ai/flux/dev", &body).await;
            let item = last(&w);
            assert_eq!(item.cost.total.amount(), total, "{reason}");
            assert_eq!(evidence(&item)["reason"], json!(reason));
        }
        send(
            &w,
            &target,
            Post,
            "/pt/fal/fal-ai/flux/dev",
            &json!({"prompt": "x"}),
        )
        .await;
        let note = evidence(&last(&w));
        assert_ne!(
            note["reason"],
            json!("request_unreadable"),
            "a missing field is one image"
        );
        assert_ne!(note["reason"], json!("usage_invalid"));

        let images = target_with(&w, "/pt/oai", Some("5"), |t| {
            t.usage = UsageSpec::Provider(Handler::Openai);
        })
        .await;
        w.capture.reply_with(json_reply(
            200,
            &json!({"created": 1, "data": [{"url": "https://x/1.png"}]}),
        ));
        let big = json!({"size": "1024x1792", "quality": "hd", "pad": "x".repeat(9 * 1024 * 1024)});
        send(&w, &images, Post, "/pt/oai/v1/images/generations", &big).await;
        let item = last(&w);
        assert_eq!(item.cost.total.amount(), dec("5"));
        assert_eq!(
            evidence(&item)["reason"],
            json!("request_unreadable"),
            "a size that was not kept is not defaulted"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn batch_token_estimate_is_the_request_body_size_in_bytes() {
    bounded(async {
        let body = json!({"requests": [], "pad": "x".repeat(200)}).to_string();
        let exact = u64::try_from(body.len()).unwrap();
        let BatchWorld { w, target, .. } =
            batch_world_with("pt_batch_estimate", true, enqueued_cap(exact)).await;
        w.capture.reply_with(Reply {
            body: BATCH.as_bytes().to_vec(),
            ..Reply::default()
        });
        let call = |text: String| {
            w.service.call(
                Caller::Keyed(&w.principal),
                &target,
                request(Post, "/pt/anth/v1/messages/batches", text.as_bytes()),
            )
        };
        let longer = format!("{body} ");
        let refused = call(longer).await.err().unwrap();
        assert!(
            matches!(
                refused,
                AppError::Admission(AdmissionFailure::RateLimited(_))
            ),
            "one byte more than the quota is refused: {refused:?}"
        );
        assert!(w.capture.seen().is_empty());
        let admitted = call(body).await.unwrap();
        read_all(admitted).await;
        assert_eq!(
            jobs(&w).await.len(),
            1,
            "a body of exactly the quota is admitted"
        );
        assert_eq!(open_reservations(&w).await, 1);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn anthropic_request_is_bounded_by_its_own_size_and_max_tokens() {
    use litellm_domain::limits::{Budget, BudgetPeriod};
    use litellm_domain::money::Money;

    bounded(async {
        let budget = Budget {
            hard_limit: Some(Money::new(dec("5"))),
            soft_limit: None,
            period: BudgetPeriod::Month,
        };
        let setup = Setup {
            team_policy: Some(policy(Some(budget), None)),
            ..Setup::default()
        };
        let w = world_with("pt_derived_bound", setup, 1000).await;
        let target = target_with(&w, "/pt/anthropic", None, |t| {
            t.usage = UsageSpec::Provider(Handler::Anthropic);
        })
        .await;
        let model = "claude-haiku-4-5-20251001";
        let payload = json!({
            "model": model,
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}],
        });
        let reply = |input: u64, output: u64| {
            json_reply(
                200,
                &json!({
                    "id": "msg_01", "type": "message", "role": "assistant", "model": model,
                    "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                    "usage": {"input_tokens": input, "output_tokens": output},
                }),
            )
        };

        w.capture.reply_with(reply(10, 20));
        let (status, _) = send(&w, &target, Post, "/pt/anthropic/v1/messages", &payload).await;
        assert_eq!(
            status, 200,
            "a request that bounds its own cost needs no declared maximum"
        );
        let item = last(&w);
        assert_eq!(usage_of(&item).output_text, 20);
        priced_like_the_catalog(&w, &item, "anthropic", model);

        let bound = {
            let snapshot = w.rig.svc.snapshot.load();
            let entry = litellm_app::catalog::lookup(
                snapshot.catalog.as_deref().expect("a catalog"),
                "anthropic",
                model,
            )
            .expect("a catalog entry");
            let usage = litellm_domain::usage::Usage {
                input_uncached: u64::try_from(payload.to_string().len()).unwrap(),
                output_text: 100,
                ..litellm_domain::usage::Usage::estimated()
            };
            let ctx = PricingContext {
                at: jiff::Timestamp::now(),
                explicit_cache: false,
                price_version: item.cost.price_version,
            };
            apply(
                &entry.lowered.prices,
                &entry.lowered.adjustments,
                &usage,
                &ctx,
            )
            .unwrap()
            .total
            .amount()
                + target.cost.per_request
        };
        w.capture.reply_with(reply(100_000_000, 100_000_000));
        send(&w, &target, Post, "/pt/anthropic/v1/messages", &payload).await;
        let item = last(&w);
        assert_eq!(
            item.cost.total.amount(),
            bound,
            "a response that reports more than the request allowed is charged the request's bound"
        );
        assert!(evidence(&item).get("capped_from").is_some());

        let before = w.capture.seen().len();
        let unbounded = json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
        let error = w
            .service
            .call(
                Caller::Keyed(&w.principal),
                &target,
                request(
                    Post,
                    "/pt/anthropic/v1/messages",
                    unbounded.to_string().as_bytes(),
                ),
            )
            .await
            .err()
            .unwrap();
        assert!(
            matches!(error, AppError::Admission(AdmissionFailure::Unboundable(_))),
            "{error:?}"
        );
        assert_eq!(w.capture.seen().len(), before, "refused before it was sent");
        w.close().await;
    })
    .await;
}

const ANTHROPIC_MODEL: &str = "claude-haiku-4-5-20251001";

/// An Anthropic endpoint whose requests bound their own cost, on a world with a team budget.
async fn anthropic_endpoint(case: &str) -> (World, Arc<PassthroughTarget>) {
    use litellm_domain::limits::{Budget, BudgetPeriod};
    use litellm_domain::money::Money;

    let budget = Budget {
        hard_limit: Some(Money::new(dec("5"))),
        soft_limit: None,
        period: BudgetPeriod::Month,
    };
    let setup = Setup {
        team_policy: Some(policy(Some(budget), None)),
        ..Setup::default()
    };
    let w = world_with(case, setup, 1000).await;
    let target = target_with(&w, "/pt/anthropic", None, |t| {
        t.usage = UsageSpec::Provider(Handler::Anthropic);
    })
    .await;
    (w, target)
}

fn anthropic_payload() -> Value {
    json!({
        "model": ANTHROPIC_MODEL,
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hi"}],
    })
}

fn anthropic_reply(input: u64, output: u64) -> Reply {
    json_reply(
        200,
        &json!({
            "id": "msg_01", "type": "message", "role": "assistant", "model": ANTHROPIC_MODEL,
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": input, "output_tokens": output},
        }),
    )
}

/// What `usage` costs under the catalog row of `model`, with no cost adjustment.
fn catalog_price(w: &World, item: &SettleItem, usage: &litellm_domain::usage::Usage) -> Decimal {
    let snapshot = w.rig.svc.snapshot.load();
    let entry = litellm_app::catalog::lookup(
        snapshot.catalog.as_deref().expect("a catalog"),
        "anthropic",
        ANTHROPIC_MODEL,
    )
    .expect("a catalog entry");
    let ctx = PricingContext {
        at: jiff::Timestamp::now(),
        explicit_cache: false,
        price_version: item.cost.price_version,
    };
    apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        usage,
        &ctx,
    )
    .unwrap()
    .total
    .amount()
}

#[tokio::test]
async fn a_provider_margin_prices_the_passthrough_bound_and_settlement() {
    bounded(async {
        let (w, target) = anthropic_endpoint("pt_margin").await;
        let payload = anthropic_payload();
        w.rig
            .publish_price_content(price_content(
                Some(("anthropic", "1", (offset_from_now(3600), None))),
                None,
            ))
            .await;
        let url = "/pt/anthropic/v1/messages";

        w.capture.reply_with(anthropic_reply(10, 20));
        send(&w, &target, Post, url, &payload).await;
        let item = last(&w);
        assert_eq!(
            item.cost.total.amount(),
            catalog_price(&w, &item, &usage_of(&item)) * Decimal::TWO,
            "a parsed response settles at the catalog price with the provider's margin"
        );

        // A response that reports more than the request allowed is charged the request's own
        // bound, which therefore carries the margin too.
        w.capture
            .reply_with(anthropic_reply(100_000_000, 100_000_000));
        send(&w, &target, Post, url, &payload).await;
        let item = last(&w);
        let bound_usage = litellm_domain::usage::Usage {
            input_uncached: u64::try_from(payload.to_string().len()).unwrap(),
            output_text: 100,
            ..litellm_domain::usage::Usage::estimated()
        };
        assert_eq!(
            item.cost.total.amount(),
            catalog_price(&w, &item, &bound_usage) * Decimal::TWO + target.cost.per_request,
            "the derived bound carries the provider's margin"
        );
        assert!(evidence(&item).get("capped_from").is_some());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_margin_that_starts_after_admission_does_not_price_the_passthrough_settlement() {
    bounded(async {
        let (w, target) = anthropic_endpoint("pt_window_boundary").await;
        w.rig
            .publish_price_content(price_content(
                Some(("anthropic", "1", (offset_from_now(-3), None))),
                None,
            ))
            .await;
        // The upstream answers after the margin has started; the request was admitted before.
        w.capture.reply_with(Reply {
            delay: std::time::Duration::from_secs(4),
            ..anthropic_reply(10, 20)
        });
        send(
            &w,
            &target,
            Post,
            "/pt/anthropic/v1/messages",
            &anthropic_payload(),
        )
        .await;
        let snapshot = w.rig.svc.snapshot.load();
        assert!(
            snapshot
                .adjustment_for("anthropic", None, jiff::Timestamp::now())
                .is_some(),
            "the margin is in force when the call settles"
        );
        let item = last(&w);
        assert_eq!(
            item.cost.total.amount(),
            catalog_price(&w, &item, &usage_of(&item)),
            "the settlement uses the instant the request was priced at, so no margin"
        );
        w.close().await;
    })
    .await;
}

/// Ruling 106: a token-count parser always has a positive cap, so a parse the catalog cannot
/// price (a model it does not know, or no model at all) settles `declared` at that cap, never 0.
#[tokio::test]
async fn unpriced_or_unknown_model_parse_settles_declared_at_the_max_cost_never_zero() {
    bounded(async {
        let w = world("pt_unpriced_cap").await;
        let mut d = draft("/pt/tokens", &w.capture.url());
        d.usage_parser = Some(json!({"input_tokens": "$.in", "model": "$.model"}));
        d.max_cost_per_request = Some(dec("2"));
        w.register(&d).await;
        for (reply, reason) in [
            (
                json!({"in": 10, "model": "no-such-model"}),
                "model_not_in_catalog",
            ),
            (json!({"in": 10}), "model_unknown"),
        ] {
            w.capture.reply_with(json_reply(200, &reply));
            let response = w
                .service
                .call(
                    Caller::Keyed(&w.principal),
                    &w.target(Get, "/pt/tokens/x"),
                    request(Get, "/pt/tokens/x", b""),
                )
                .await
                .unwrap();
            read_all(response).await;
            let item = last(&w);
            assert_eq!(
                item.event,
                BillingEvent::Settle {
                    basis: SettlementBasis::ContractEstimated
                },
                "{reply}"
            );
            assert_eq!(item.cost.total.amount(), dec("2"), "{reply}");
            let note = evidence(&item);
            assert_eq!(note["usage_parse"], json!("unpriced"), "{reply}");
            assert_eq!(note["reason"], json!(reason), "{reply}");
        }
        w.close().await;
    })
    .await;
}

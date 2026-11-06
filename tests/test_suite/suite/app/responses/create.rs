//! Creation of stored Responses (plan P4 Task 7; design §8.15).

use std::sync::atomic::Ordering;

use litellm_app::UlidGen;
use litellm_app::error::AppError;
use litellm_app::router::RouterError;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::ids::ResponseId;
use litellm_domain::responses::ResponseProtocol;
use litellm_domain::state::response::ResponseState;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::clock::IdGen;
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::super::inference::rig::{
    Edit, Rig, Scripted, StubResp, base_of, binding, closed_base, closed_port,
};
use super::{
    MODEL, ask, complete, count_items, count_rows, create, envelope, id_of, items, message,
    next_frame, row, settled, stream_of, streamed, world, world_with,
};
use crate::support::bounded;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn store_true_persists_full_record_fields() {
    bounded(async {
        let w = world("resp_store_true").await;
        let response = complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "hi", "metadata": {"k": "v"}}),
            )
            .await
            .unwrap(),
        );
        let id = id_of(&response);
        assert_ne!(
            response.id, "resp_upstream",
            "the upstream's id never reaches the client"
        );
        let stored = row(&w.rig, &id).await.expect("the response is stored");
        let fx = &w.rig.stack.fx;
        assert_eq!(stored.owner.team, fx.team);
        assert_eq!(stored.owner.user, Some(fx.owner));
        assert_eq!(stored.owner.service_account, None);
        assert_eq!(stored.key, w.rig.stack.key.key);
        assert_eq!(stored.model_group, w.group);
        assert_eq!(stored.origin_deployment, Some(w.deployment));
        assert_eq!(stored.previous_response, None);
        assert_eq!(stored.depth, 0);
        assert_eq!(stored.protocol, ResponseProtocol::Responses);
        assert!(!stored.background);
        assert_eq!(stored.status, ResponseState::Completed);
        assert!(stored.usage.is_some(), "the usage of the call is kept");
        assert_eq!(
            stored.expires_at.as_second() - stored.created_at.as_second(),
            30 * 24 * 3600,
            "the default retention"
        );
        assert_eq!(
            items(&w.rig, &stored, false).await,
            vec![json!({"type": "message", "role": "user", "content": "hi"})]
        );
        let output = items(&w.rig, &stored, true).await;
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["content"][0]["text"], "hello");
        let kept = envelope(&w.rig, &stored).await;
        assert_eq!(kept["id"], response.id.as_str());
        assert_eq!(kept["status"], "completed");
        assert_eq!(kept["metadata"], json!({"k": "v"}));
        assert_eq!(kept["store"], true);
        assert!(
            kept.get("output").is_none(),
            "the items are kept by hash, not in the envelope"
        );
        let upstream = w.rig.stub_responses.requests();
        assert_eq!(upstream[0].store, Some(false), "the upstream never stores");
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn store_false_creates_no_resource_but_keeps_billing_facts() {
    bounded(async {
        let w = world("resp_store_false").await;
        let response = complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "hi", "store": false}),
            )
            .await
            .unwrap(),
        );
        assert_ne!(response.id, "resp_upstream");
        assert_eq!(response.extra["store"], false);
        assert_eq!(count_rows(&w.rig).await, 0);
        assert_eq!(count_items(&w.rig).await, 0);
        settled(&w.rig, 1).await;
        assert_eq!(w.rig.events().await.len(), 1, "the usage event is kept");
        let plans = w.rig.plans.lock().unwrap().clone();
        assert!(plans[0].admit_effects.is_empty());
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn team_force_false_overrides_sdk_default_store_true() {
    bounded(async {
        let mut w = world("resp_force_false").await;
        let fx = &w.rig.stack.fx;
        sqlx::query!(
            "UPDATE teams SET store_policy = '{\"mode\":\"force_false\"}'::jsonb, \
             version = version + 1 WHERE id = $1",
            to_uuid(fx.team.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let org = w.rig.org();
        w.rig.bump_org(org).await;
        w.rig.publish().await;
        let explicit = complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "hi", "store": true}),
            )
            .await
            .unwrap(),
        );
        let sdk_default = complete(create(&w.rig, ask("hi")).await.unwrap());
        assert_eq!(explicit.extra["store"], false);
        assert_eq!(sdk_default.extra["store"], false);
        assert_eq!(count_rows(&w.rig).await, 0, "the team keeps no body");
        w.rig.close().await;
    })
    .await;
}

pub(super) fn answered(status: &str, extra: Value) -> Value {
    let mut body = StubResp::answer("partial text");
    body["status"] = json!(status);
    if let (Some(target), Some(fields)) = (body.as_object_mut(), extra.as_object()) {
        target.extend(fields.clone());
    }
    body
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn incomplete_and_failed_terminals_are_stored_and_readable() {
    bounded(async {
        let w = world("resp_terminals").await;
        w.rig.stub_responses.reply(answered(
            "incomplete",
            json!({"incomplete_details": {"reason": "max_output_tokens"}}),
        ));
        w.rig.stub_responses.reply(answered(
            "failed",
            json!({"error": {"code": "server_error", "message": "boom"}, "output": []}),
        ));
        let incomplete = complete(create(&w.rig, ask("one")).await.unwrap());
        let failed = complete(create(&w.rig, ask("two")).await.unwrap());
        let cut = row(&w.rig, &id_of(&incomplete)).await.unwrap();
        assert_eq!(cut.status, ResponseState::Incomplete);
        let kept = envelope(&w.rig, &cut).await;
        assert_eq!(kept["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(
            items(&w.rig, &cut, true).await.len(),
            1,
            "the partial output is kept"
        );
        let broken = row(&w.rig, &id_of(&failed)).await.unwrap();
        assert_eq!(broken.status, ResponseState::Failed);
        assert_eq!(
            envelope(&w.rig, &broken).await["error"]["code"],
            "server_error"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn output_rejected_by_plugin_never_enters_stored_body() {
    bounded(async {
        let w = world_with("resp_plugin_reject", vec![binding(Edit::RejectAnswer)]).await;
        let result = create(&w.rig, ask("hi")).await;
        assert!(matches!(result, Err(AppError::Plugin(_))), "{result:?}");
        assert_eq!(count_rows(&w.rig).await, 0);
        assert_eq!(
            count_items(&w.rig).await,
            0,
            "neither the answer nor the input of a rejected call is kept"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cache_hit_returns_new_id_and_own_metadata() {
    bounded(async {
        let w = world("resp_cache_hit").await;
        let first = complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "hi", "metadata": {"n": "a"}}),
            )
            .await
            .unwrap(),
        );
        assert!(
            w.rig.cache_slot.lock().unwrap().is_some(),
            "a text answer is reusable"
        );
        w.rig.cache_reuse.store(true, Ordering::SeqCst);
        let second = complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "hi", "metadata": {"n": "b"}}),
            )
            .await
            .unwrap(),
        );
        assert_eq!(
            w.rig.stub_responses.calls.load(Ordering::SeqCst),
            1,
            "the second call was a hit"
        );
        assert_ne!(first.id, second.id, "a hit is a new resource");
        assert_eq!(second.extra["metadata"], json!({"n": "b"}));
        let (first_id, second_id) = (id_of(&first), id_of(&second));
        assert!(
            row(&w.rig, &second_id).await.is_some(),
            "the hit is stored again"
        );
        sqlx::query!(
            "UPDATE responses SET deleted_at = now() WHERE id = $1",
            first_id.to_string()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert!(
            row(&w.rig, &second_id).await.unwrap().deleted_at.is_none(),
            "deleting one does not touch the other"
        );
        let through_cache = create(
            &w.rig,
            json!({"model": MODEL, "input": "more", "previous_response_id": first.id}),
        )
        .await;
        assert!(
            matches!(
                through_cache,
                Err(AppError::Admission(
                    litellm_app::admission::AdmissionFailure::PreviousResponseNotFound
                ))
            ),
            "a deleted parent cannot be continued, cache or not: {through_cache:?}"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn responses_cache_allows_only_stateless_text_output() {
    bounded(async {
        let w = world("resp_cache_text_only").await;
        let with_output = |output: Value| {
            let mut body = StubResp::answer("x");
            body["output"] = output;
            body
        };
        let slot = || w.rig.cache_slot.lock().unwrap().take();
        w.rig.stub_responses.reply(with_output(json!([
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"}
        ])));
        create(&w.rig, ask("tool")).await.unwrap();
        assert!(slot().is_none(), "a tool call has side effects");
        w.rig.stub_responses.reply(with_output(json!([
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"},
            message("x")
        ])));
        create(&w.rig, ask("reasoning")).await.unwrap();
        assert!(slot().is_none(), "encrypted reasoning is provider state");
        w.rig
            .stub_responses
            .reply(with_output(json!([message("x")])));
        create(&w.rig, ask("text")).await.unwrap();
        assert!(slot().is_some(), "plain text is reusable");
        w.rig.close().await;
    })
    .await;
}

fn reasoning_answer() -> Value {
    let mut body = StubResp::answer("thought");
    body["output"] = json!([
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-1"},
        message("thought")
    ]);
    body
}

fn encrypted_of(response: &litellm_protocol::responses::Response) -> String {
    serde_json::to_value(response).unwrap()["output"][0]["encrypted_content"]
        .as_str()
        .unwrap()
        .to_owned()
}

async fn other_family(w: &mut super::World) {
    let group = w
        .rig
        .group(
            "other-family",
            ModelGroupKind::Exact,
            GroupPolicy::default(),
        )
        .await;
    w.rig
        .deployment(group, "xai", closed_base(), "grok-4.3")
        .await;
    w.rig.publish().await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unstoredable_provider_state_is_rejected_on_unsupported_bridge_or_fallback() {
    bounded(async {
        let mut w = world("resp_state_pinned").await;
        other_family(&mut w).await;
        w.rig.stub_responses.reply(reasoning_answer());
        let first = complete(create(&w.rig, ask("think")).await.unwrap());
        let wrapped = encrypted_of(&first);
        assert!(
            wrapped.starts_with("lcp1:"),
            "the client sees the family's wrapping"
        );
        let calls = w.rig.stub_responses.calls.load(Ordering::SeqCst);
        let pinned = create(
            &w.rig,
            json!({"model": "other-family", "input": "go on",
                   "previous_response_id": first.id,
                   "litellm": {"num_retries": 0, "disable_fallbacks": true}}),
        )
        .await;
        assert!(
            matches!(
                pinned,
                Err(AppError::Routing(RouterError::PinnedTargetUnavailable))
            ),
            "the state of one family is refused on another, never dropped: {pinned:?}"
        );
        assert_eq!(w.rig.stub_responses.calls.load(Ordering::SeqCst), calls);
        let same = complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "go on", "previous_response_id": first.id}),
            )
            .await
            .unwrap(),
        );
        assert!(!same.id.is_empty());
        let sent = w.rig.stub_responses.requests().pop().unwrap();
        let history = serde_json::to_value(sent.input.unwrap()).unwrap();
        assert_eq!(
            history[1]["encrypted_content"], "enc-1",
            "the reasoning item replays with its original value: {history}"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn codex_style_store_false_with_encrypted_content_routes_by_provenance() {
    bounded(async {
        let mut w = world("resp_codex_style").await;
        other_family(&mut w).await;
        w.rig.stub_responses.reply(reasoning_answer());
        let first = complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "think", "store": false}),
            )
            .await
            .unwrap(),
        );
        let held = serde_json::to_value(&first).unwrap()["output"][0].clone();
        assert!(
            held["encrypted_content"]
                .as_str()
                .unwrap()
                .starts_with("lcp1:")
        );
        let replay = |model: &str| {
            json!({"model": model, "store": false,
                   "input": [held.clone(), {"role": "user", "content": "go on"}],
                   "litellm": {"num_retries": 0, "disable_fallbacks": true}})
        };
        let pinned = create(&w.rig, replay("other-family")).await;
        assert!(
            matches!(
                pinned,
                Err(AppError::Routing(RouterError::PinnedTargetUnavailable))
            ),
            "{pinned:?}"
        );
        create(&w.rig, replay(MODEL)).await.unwrap();
        let sent = w.rig.stub_responses.requests().pop().unwrap();
        assert_eq!(
            serde_json::to_value(sent.input.unwrap()).unwrap()[0]["encrypted_content"],
            "enc-1",
            "the upstream sees the original ciphertext"
        );
        assert_eq!(count_rows(&w.rig).await, 0);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_final_event_waits_for_resource_commit() {
    bounded(async {
        let w = world("resp_stream_commit").await;
        w.rig
            .stub_responses
            .script(stream_of("streamed", &w.rig.stub_responses.usage));
        let mut body = streamed(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "hi", "stream": true}),
            )
            .await
            .unwrap(),
        );
        let created = next_frame(&mut body).await.unwrap();
        let id: ResponseId = super::id_of_event(&created);
        let mut seen = vec![created];
        while let Some(next) = next_frame(&mut body).await {
            if next.contains("event: response.completed") {
                assert_eq!(
                    w.rig.stack.in_state("settled").await,
                    1,
                    "the closing event follows the confirmed settlement"
                );
                let stored = row(&w.rig, &id)
                    .await
                    .expect("the resource committed first");
                assert_eq!(stored.status, ResponseState::Completed);
                assert_eq!(
                    items(&w.rig, &stored, true).await[0]["content"][0]["text"],
                    "streamed"
                );
            }
            seen.push(next);
        }
        assert!(
            seen.last()
                .is_some_and(|last| last.contains("response.completed")),
            "{seen:?}"
        );
        assert!(
            seen.iter().all(|frame| !frame.contains("resp_upstream")),
            "{seen:?}"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn uncertain_cost_still_persists_confirmed_terminal() {
    bounded(async {
        let w = world("resp_uncertain").await;
        w.rig.stub_responses.pause.store(true, Ordering::SeqCst);
        w.rig.stub_responses.estimated.store(true, Ordering::SeqCst);
        let inbound = w.rig.inbound(ask("hi"), &[]);
        let request_id = inbound.request_id;
        let pipeline = w
            .rig
            .pipeline::<litellm_app::inference::ResponsesEndpoint>();
        let call = pipeline.run(inbound);
        let takeover = async {
            w.rig.stub_responses.entered.notified().await;
            w.rig.stack.recover_request(request_id).await;
            w.rig.stub_responses.release.notify_one();
        };
        let (_result, ()) = tokio::join!(call, takeover);
        assert_eq!(
            count_rows(&w.rig).await,
            1,
            "the confirmed terminal is saved although the ledger took the operation over"
        );
        assert_eq!(w.rig.stack.in_state("dispatched").await, 0);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn client_disconnect_mid_stream_settles_partial_and_saves_partial_incomplete() {
    bounded(async {
        let w = world("resp_stream_cut").await;
        let mut script = stream_of("Hello", &w.rig.stub_responses.usage);
        script.truncate(3);
        script.push(Scripted::Stall);
        w.rig.stub_responses.script(script);
        let inbound = w
            .rig
            .inbound(json!({"model": MODEL, "input": "hi", "stream": true}), &[]);
        let cancel = inbound.cancel.clone();
        let mut body = streamed(
            w.rig
                .pipeline::<litellm_app::inference::ResponsesEndpoint>()
                .run(inbound)
                .await
                .unwrap(),
        );
        let created = next_frame(&mut body).await.unwrap();
        let id: ResponseId = super::id_of_event(&created);
        next_frame(&mut body).await.unwrap();
        assert!(
            next_frame(&mut body)
                .await
                .unwrap()
                .contains("response.output_item.done")
        );
        cancel.cancel();
        assert_eq!(next_frame(&mut body).await, None);
        settled(&w.rig, 1).await;
        let items_written = w.rig.settled.lock().unwrap().clone();
        assert_eq!(items_written.len(), 1);
        assert!(
            matches!(
                items_written[0].event,
                BillingEvent::Settle {
                    basis: SettlementBasis::PartialEvidence
                }
            ),
            "the cut stream settles on partial evidence"
        );
        let stored = row(&w.rig, &id)
            .await
            .expect("the partial response is saved");
        assert_eq!(stored.status, ResponseState::Incomplete);
        assert_eq!(
            items(&w.rig, &stored, true).await[0]["content"][0]["text"],
            "Hello"
        );
        assert_eq!(
            envelope(&w.rig, &stored).await["incomplete_details"]["reason"],
            "client_cancelled"
        );
        w.rig.close().await;
    })
    .await;
}

#[test]
fn response_ids_from_production_generator_have_no_sequential_random_part() {
    let ids: Vec<u128> = (0..1000)
        .map(|_| ResponseId::from_ulid(UlidGen.ulid()).ulid().random())
        .collect();
    let unique: std::collections::BTreeSet<_> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "every id is unique");
    let successive = ids
        .windows(2)
        .filter(|pair| pair[1] == pair[0].wrapping_add(1))
        .count();
    assert_eq!(successive, 0, "no id follows the one before it");
    let ascending = ids.windows(2).filter(|pair| pair[1] > pair[0]).count();
    assert!(
        (350..=650).contains(&ascending),
        "the random part shows no trend: {ascending} of 999 pairs ascend"
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn compat_adapter_forces_store_false_upstream() {
    bounded(async {
        let mut rig = Rig::open(
            "resp_compat_store_false",
            crate::app::admission::e2e::Setup::default(),
        )
        .await;
        let proxy = FaultProxy::start(
            format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
            Fault::CaptureThenReset,
        )
        .await
        .unwrap();
        let group = rig
            .group("compat", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        rig.deployment(group, "xai", base_of(proxy.addr()), "grok-4.3")
            .await;
        rig.publish().await;
        let result = super::create(
            &rig,
            json!({"model": "compat", "input": "hi", "store": true,
                   "litellm": {"num_retries": 0, "disable_fallbacks": true}}),
        )
        .await;
        assert!(matches!(result, Err(AppError::Upstream(_))), "{result:?}");
        let captured = proxy.captured_requests();
        let request = &captured[0];
        let at = request.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let sent: Value = serde_json::from_slice(&request[at..]).unwrap();
        assert_eq!(sent["store"], false);
        assert!(!request.is_empty() && request.starts_with(b"POST /v1/responses "));
        rig.close().await;
    })
    .await;
}

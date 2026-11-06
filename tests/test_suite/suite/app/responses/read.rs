//! The read side of stored Responses (plan P4 Task 8; design §8.15, §8.18.4.2, Review Focus 1):
//! `GET`, `DELETE` and `input_items` over the one visibility rule, on the real admission stack and
//! the real store. The upstream is the typed stub of the plan's OD-8 exception; its answers only
//! choose what gets stored.

use std::sync::atomic::Ordering;

use litellm_app::error::AppError;
use litellm_app::inference::ResponsesEndpoint;
use litellm_app::responses::read::{ItemsQuery, ResponsesRead};
use litellm_domain::ids::ResponseId;
use litellm_domain::responses::ResponseProtocol;
use litellm_domain::state::response::ResponseState;
use serde_json::{Value, json};
use ulid::Ulid;

use super::create::answered;
use super::{
    MODEL, ask, complete, create, create_as, expire, id_of, insert_generating, member_key,
    other_team_key, principal, reader, row, seed, world, world_limited,
};
use crate::support::bounded;

fn unknown() -> String {
    ResponseId::from_ulid(Ulid::new()).to_string()
}

fn query(raw: &str) -> ItemsQuery {
    ItemsQuery::parse(Some(raw)).unwrap()
}

async fn all_not_found(
    reader: &ResponsesRead<crate::app::inference::rig::Api>,
    caller: &litellm_app::auth::Principal,
    id: &str,
    label: &str,
) {
    let got = reader.get(caller, id).await;
    assert!(
        matches!(got, Err(AppError::NotFound)),
        "get {label}: {got:?}"
    );
    let items = reader.input_items(caller, id, &query("limit=5")).await;
    assert!(
        matches!(items, Err(AppError::NotFound)),
        "input_items {label}: {items:?}"
    );
    let deleted = reader.delete(caller, id).await;
    assert!(
        matches!(deleted, Err(AppError::NotFound)),
        "delete {label}: {deleted:?}"
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn get_delete_input_items_share_one_visibility_rule() {
    bounded(async {
        let mut w = world("resp_read_visibility").await;
        let first = complete(create(&w.rig, ask("hi")).await.unwrap());
        let colleague = member_key(&w.rig, "colleague@example.test").await;
        let outsider = other_team_key(&mut w.rig, "elsewhere").await;
        let reader = reader(&w.rig);
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let colleague = principal(&w.rig, &colleague).await;
        let outsider = principal(&w.rig, &outsider).await;

        let got = reader.get(&owner, &first.id).await.unwrap();
        assert_eq!(got.body["id"], first.id.as_str());
        let items = reader
            .input_items(&owner, &first.id, &query("order=asc"))
            .await
            .unwrap();
        assert_eq!(items.body.data.len(), 1);

        for stranger in [&colleague, &outsider] {
            all_not_found(&reader, stranger, &first.id, "foreign").await;
        }
        all_not_found(&reader, &owner, &unknown(), "unknown").await;
        all_not_found(&reader, &owner, "resp_not-an-id", "foreign format").await;
        assert!(
            row(&w.rig, &id_of(&first))
                .await
                .unwrap()
                .deleted_at
                .is_none(),
            "a refused delete left a mark"
        );

        reader.delete(&owner, &first.id).await.unwrap();
        all_not_found(&reader, &owner, &first.id, "deleted").await;
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn legacy_response_id_is_404() {
    bounded(async {
        let w = world("resp_read_legacy").await;
        let reader = reader(&w.rig);
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        for legacy in [
            "resp_67ccd2bed1ec8190b14f964abc0542670bb6a6b452d3795b",
            "resp_01HX",
            "resp_",
            "response-123",
            "",
        ] {
            all_not_found(&reader, &owner, legacy, legacy).await;
        }
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_resource_of_another_protocol_is_not_a_response() {
    bounded(async {
        let w = world("resp_read_protocol").await;
        let id = ResponseId::from_ulid(Ulid::new());
        seed(&w, id, ResponseState::Completed, 0).await;
        sqlx::query!(
            "UPDATE responses SET protocol = 'interactions' WHERE id = $1",
            id.to_string()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        all_not_found(&reader(&w.rig), &owner, &id.to_string(), "interactions").await;
        assert_eq!(
            row(&w.rig, &id).await.unwrap().protocol,
            ResponseProtocol::Interactions
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn get_returns_failed_and_incomplete_with_partial_output() {
    bounded(async {
        let w = world("resp_read_terminals").await;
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
        let reader = reader(&w.rig);
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;

        let cut = reader.get(&owner, &incomplete.id).await.unwrap().body;
        assert_eq!(cut["status"], "incomplete");
        assert_eq!(cut["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(cut["output"][0]["content"][0]["text"], "partial text");
        let broken = reader.get(&owner, &failed.id).await.unwrap().body;
        assert_eq!(broken["status"], "failed");
        assert_eq!(broken["error"]["code"], "server_error");
        assert_eq!(broken["output"], json!([]));
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn get_returns_what_the_client_saw_and_no_internal_columns() {
    bounded(async {
        let w = world("resp_read_shape").await;
        let created = complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "hi", "metadata": {"k": "v"}}),
            )
            .await
            .unwrap(),
        );
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let got = reader(&w.rig).get(&owner, &created.id).await.unwrap().body;

        let sent = serde_json::to_value(&created).unwrap();
        assert_eq!(got, sent, "GET returns the resource the create returned");
        assert_eq!(got["object"], "response");
        assert_eq!(got["metadata"], json!({"k": "v"}));
        let object = got.as_object().unwrap();
        for internal in [
            "team_id",
            "owner_user_id",
            "owner_service_account_id",
            "key_id",
            "model_group_id",
            "origin_deployment_id",
            "input_snapshot",
            "output_items",
            "response_envelope",
            "deleted_at",
            "expires_at",
            "depth",
            "version",
            "protocol",
            "background",
            "cancel_requested_at",
        ] {
            assert!(!object.contains_key(internal), "{internal} leaked");
        }
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn generating_store_true_resource_returns_not_ready_error_for_authorised_caller() {
    bounded(async {
        let mut w = world("resp_read_generating").await;
        let running = ResponseId::from_ulid(Ulid::new());
        let queued = ResponseId::from_ulid(Ulid::new());
        super::insert_generating(&w, running, "in_progress", &["hello"]).await;
        super::insert_generating(&w, queued, "queued", &["hello"]).await;
        let colleague = member_key(&w.rig, "colleague@example.test").await;
        let outsider = other_team_key(&mut w.rig, "elsewhere").await;
        let reader = reader(&w.rig);
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let colleague = principal(&w.rig, &colleague).await;
        let outsider = principal(&w.rig, &outsider).await;

        for id in [running, queued] {
            let id = id.to_string();
            let got = reader.get(&owner, &id).await;
            assert!(matches!(got, Err(AppError::ResourceNotReady)), "{got:?}");
            let deleted = reader.delete(&owner, &id).await;
            assert!(
                matches!(deleted, Err(AppError::ResourceNotReady)),
                "{deleted:?}"
            );
            for stranger in [&colleague, &outsider] {
                all_not_found(&reader, stranger, &id, "generating, not the creator").await;
            }
        }
        let still_there = row(&w.rig, &running).await.unwrap();
        assert_eq!(still_there.status, ResponseState::InProgress);
        assert!(still_there.deleted_at.is_none());
        all_not_found(&reader, &owner, &unknown(), "store=false has no resource").await;
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn input_items_work_while_generating() {
    bounded(async {
        let w = world("resp_read_generating_items").await;
        let running = ResponseId::from_ulid(Ulid::new());
        insert_generating(&w, running, "in_progress", &["first", "second"]).await;
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let page = reader(&w.rig)
            .input_items(&owner, &running.to_string(), &query("order=asc"))
            .await
            .unwrap()
            .body;
        let texts: Vec<Value> = page
            .data
            .iter()
            .map(|item| serde_json::to_value(item).unwrap()["content"].clone())
            .collect();
        assert_eq!(texts, [json!("first"), json!("second")]);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn delete_soft_deletes_and_forbids_new_references_immediately() {
    bounded(async {
        let w = world("resp_read_delete").await;
        let first = complete(create(&w.rig, ask("hi")).await.unwrap());
        let reader = reader(&w.rig);
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let calls = w.rig.stub_responses.calls.load(Ordering::SeqCst);

        let gone = reader.delete(&owner, &first.id).await.unwrap().body;
        assert_eq!(
            gone,
            json!({"id": first.id, "object": "response.deleted", "deleted": true})
        );
        let stored = row(&w.rig, &id_of(&first)).await.unwrap();
        assert!(stored.deleted_at.is_some(), "a soft delete keeps the row");

        all_not_found(&reader, &owner, &first.id, "deleted").await;
        let follow_up = create(
            &w.rig,
            json!({"model": MODEL, "input": "and?", "previous_response_id": first.id}),
        )
        .await;
        assert!(
            matches!(
                follow_up,
                Err(AppError::Admission(
                    litellm_app::admission::AdmissionFailure::PreviousResponseNotFound
                ))
            ),
            "{follow_up:?}"
        );
        assert_eq!(w.rig.stub_responses.calls.load(Ordering::SeqCst), calls);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn expired_resource_is_unreadable_before_cleanup_runs() {
    bounded(async {
        let w = world("resp_read_expired").await;
        let first = complete(create(&w.rig, ask("hi")).await.unwrap());
        expire(&w.rig, &id_of(&first)).await;
        let reader = reader(&w.rig);
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;

        all_not_found(&reader, &owner, &first.id, "expired").await;
        let follow_up = create(
            &w.rig,
            json!({"model": MODEL, "input": "and?", "previous_response_id": first.id}),
        )
        .await;
        assert!(follow_up.is_err(), "an expired parent was continued");
        assert!(
            row(&w.rig, &id_of(&first)).await.is_some(),
            "no cleanup has run, the row is still there"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn delete_does_not_fail_in_flight_continuation_that_passed_the_check() {
    bounded(async {
        let w = world("resp_read_delete_in_flight").await;
        let first = complete(create(&w.rig, ask("hi")).await.unwrap());
        let parent = id_of(&first);
        w.rig.stub_responses.pause.store(true, Ordering::SeqCst);
        let svc = std::sync::Arc::clone(&w.rig.svc);
        let inbound = w.rig.inbound(
            json!({"model": MODEL, "input": "and?", "previous_response_id": first.id}),
            &[],
        );
        let follow_up = tokio::spawn(async move {
            litellm_app::inference::CallPipeline::<ResponsesEndpoint, _>::new(svc)
                .run(inbound)
                .await
        });
        w.rig.stub_responses.entered.notified().await;

        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        reader(&w.rig).delete(&owner, &first.id).await.unwrap();
        w.rig.stub_responses.release.notify_one();

        let child = complete(follow_up.await.unwrap().unwrap());
        let stored = row(&w.rig, &id_of(&child)).await.unwrap();
        assert_eq!(stored.previous_response, Some(parent));
        assert!(row(&w.rig, &parent).await.unwrap().deleted_at.is_some());
        let got = reader(&w.rig).get(&owner, &child.id).await;
        assert!(
            got.is_ok(),
            "the child outlives its deleted parent: {got:?}"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn service_account_continues_after_key_rotation() {
    bounded(async {
        use litellm_app::admin::keys::OwnerRef;
        use litellm_domain::authz::Role;
        use litellm_ports::tenancy::NewServiceAccount;

        use super::super::keys::{body, request};

        let mut w = world("resp_read_service_account").await;
        let (first_key, second_key) = {
            let fx = &w.rig.stack.fx;
            let sa =
                fx.h.tenancy
                    .create_service_account(
                        &fx.admin,
                        NewServiceAccount {
                            team: fx.team,
                            name: "bot".to_owned(),
                            role: Role::Member,
                        },
                    )
                    .await
                    .unwrap();
            let issue = |name: &'static str| {
                let req = request(fx.team, OwnerRef::ServiceAccount(sa));
                async move {
                    fx.keys
                        .create(&fx.admin, req, name, &body(name))
                        .await
                        .unwrap()
                }
            };
            (
                issue("sa-key-1").await.secret,
                issue("sa-key-2").await.secret,
            )
        };
        let org = w.rig.org();
        w.rig.bump_org(org).await;
        w.rig.publish().await;
        let colleague = member_key(&w.rig, "colleague@example.test").await;

        let made = complete(create_as(&w.rig, &first_key, ask("hi")).await.unwrap());
        let stored = row(&w.rig, &id_of(&made)).await.unwrap();
        assert!(stored.owner.service_account.is_some());
        assert_eq!(stored.owner.user, None);

        let reader = reader(&w.rig);
        let rotated = principal(&w.rig, &second_key).await;
        assert!(reader.get(&rotated, &made.id).await.is_ok());
        let again = create_as(
            &w.rig,
            &second_key,
            json!({"model": MODEL, "input": "more", "previous_response_id": made.id}),
        )
        .await;
        assert!(again.is_ok(), "{again:?}");

        let colleague = principal(&w.rig, &colleague).await;
        all_not_found(&reader, &colleague, &made.id, "a user of the same team").await;
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn input_items_pagination_order_and_limit_bounds() {
    bounded(async {
        let w = world("resp_read_pagination").await;
        let input: Vec<Value> = (1..=5)
            .map(|n| json!({"role": "user", "content": format!("m{n}")}))
            .collect();
        let made = complete(
            create(&w.rig, json!({"model": MODEL, "input": input}))
                .await
                .unwrap(),
        );
        let reader = reader(&w.rig);
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let page = |raw: &'static str| {
            let (reader, owner, id) = (&reader, &owner, made.id.clone());
            async move { reader.input_items(owner, &id, &query(raw)).await }
        };
        let texts = |page: &litellm_protocol::responses::InputItemsPage| -> Vec<String> {
            page.data
                .iter()
                .map(|item| {
                    serde_json::to_value(item).unwrap()["content"]
                        .as_str()
                        .unwrap()
                        .to_owned()
                })
                .collect()
        };
        let cursor = |page: &litellm_protocol::responses::InputItemsPage, pick: &str| -> String {
            let ids: Vec<String> = page
                .data
                .iter()
                .map(|item| {
                    serde_json::to_value(item).unwrap()["id"]
                        .as_str()
                        .unwrap()
                        .to_owned()
                })
                .collect();
            match pick {
                "first" => ids.first().cloned().unwrap(),
                _ => ids.last().cloned().unwrap(),
            }
        };

        let newest_first = page("").await.unwrap().body;
        assert_eq!(texts(&newest_first), ["m5", "m4", "m3", "m2", "m1"]);
        assert_eq!(newest_first.has_more, Some(false));
        assert_eq!(newest_first.object.as_deref(), Some("list"));

        let one = page("order=asc&limit=2").await.unwrap().body;
        assert_eq!(texts(&one), ["m1", "m2"]);
        assert_eq!(one.has_more, Some(true));
        let after_two = reader
            .input_items(
                &owner,
                &made.id,
                &query(&format!("order=asc&limit=2&after={}", cursor(&one, "last"))),
            )
            .await
            .unwrap()
            .body;
        assert_eq!(texts(&after_two), ["m3", "m4"]);
        assert_eq!(after_two.has_more, Some(true));
        let last = reader
            .input_items(
                &owner,
                &made.id,
                &query(&format!(
                    "order=asc&limit=2&after={}",
                    cursor(&after_two, "last")
                )),
            )
            .await
            .unwrap()
            .body;
        assert_eq!(texts(&last), ["m5"]);
        assert_eq!(last.has_more, Some(false));

        let before_third = reader
            .input_items(
                &owner,
                &made.id,
                &query(&format!("order=asc&before={}", cursor(&after_two, "first"))),
            )
            .await
            .unwrap()
            .body;
        assert_eq!(texts(&before_third), ["m1", "m2"]);
        let descending_after = reader
            .input_items(
                &owner,
                &made.id,
                &query(&format!("after={}", cursor(&newest_first, "first"))),
            )
            .await
            .unwrap()
            .body;
        assert_eq!(
            texts(&descending_after),
            ["m4", "m3", "m2", "m1"],
            "after follows the listing order"
        );

        assert_eq!(page("limit=100").await.unwrap().body.data.len(), 5);
        for bad in ["limit=0", "limit=101", "limit=x", "order=sideways"] {
            let refused = ItemsQuery::parse(Some(bad));
            assert!(
                matches!(refused, Err(AppError::InvalidRequest { .. })),
                "{bad}: {refused:?}"
            );
        }
        let unknown_cursor = page("after=nope").await;
        assert!(
            matches!(unknown_cursor, Err(AppError::InvalidRequest { .. })),
            "{unknown_cursor:?}"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn reads_count_in_the_request_rate_only_for_an_addressable_resource() {
    bounded(async {
        let w = world_limited("resp_read_rpm", 100).await;
        let first = complete(create(&w.rig, ask("hi")).await.unwrap());
        let colleague = member_key(&w.rig, "colleague@example.test").await;
        let reader = reader(&w.rig);
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let colleague = principal(&w.rig, &colleague).await;
        let scope = w.rig.stack.team_scope();
        let (requests, tokens, permits) = w.rig.stack.counters(&scope).await;
        let operations = w.rig.stack.operations().await;

        reader.get(&owner, &first.id).await.unwrap();
        reader
            .input_items(&owner, &first.id, &query(""))
            .await
            .unwrap();
        assert_eq!(
            w.rig.stack.counters(&scope).await,
            (requests + 2, tokens, permits),
            "two reads, two requests, no tokens, no permit"
        );

        let refused = reader.get(&colleague, &first.id).await;
        assert!(matches!(refused, Err(AppError::NotFound)));
        assert_eq!(
            w.rig.stack.counters(&scope).await,
            (requests + 2, tokens, permits),
            "a resource the caller may not address is not counted"
        );
        assert_eq!(w.rig.stack.operations().await, operations);
        w.rig.close().await;
    })
    .await;
}

#[test]
fn items_query_reads_only_its_own_parameters() {
    let parsed = ItemsQuery::parse(Some(
        "limit=7&order=asc&after=a&before=b&include=x&include[]=y&stream=true",
    ))
    .unwrap();
    assert_eq!(parsed.limit, 7);
    assert_eq!(parsed.after.as_deref(), Some("a"));
    assert_eq!(parsed.before.as_deref(), Some("b"));
    assert_eq!(parsed.include, ["x", "y"]);
    let default = ItemsQuery::parse(None).unwrap();
    assert_eq!(default.limit, 20);
    assert_eq!(default, ItemsQuery::parse(Some("")).unwrap());
}

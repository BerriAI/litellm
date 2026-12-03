//! Sub-call billing across every kind of sub-call (design §8.24.8, §8.23 common conventions):
//! each kind is an operation and a usage event of its own with the right `origin`, a hard budget
//! denies it instead of being bypassed, `requests` counts only `origin = user`, and the request
//! total is the sum of its events.
//!
//! The kinds that go through `SubCallRunner` run here over the real ledger of the pipeline rig.
//! The kinds whose sub-call is made by a feature service (RAG, harness, skills and sandbox
//! execution, policy assist, compaction and cache embedding) are cited with the test of that
//! feature that pins the same properties. The smart-routing classifier and router embedding
//! runtime, shadow evaluation and the judge wait for the `feature/smart-routing-runtime` lane;
//! their origin and budget path is covered here through the runner they will call.

use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::time::Duration;

use litellm_app::admission::AdmissionFailure;
use litellm_app::subcall::{SubCallError, SubCallOpts, SubCallShape};
use litellm_domain::billing::UsageOrigin;
use litellm_infra_postgres::ids::to_uuid;
use litellm_protocol::embeddings;

use super::{Cited, assert_cited};
use crate::app::admission::e2e::{Setup, policy};
use crate::app::subcall::{parent_of, request, runner, stocked};
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;

/// Origins of sub-calls made through `SubCallRunner::chat`.
const CHAT_KINDS: [UsageOrigin; 7] = [
    UsageOrigin::RouterClassifier,
    UsageOrigin::Compaction,
    UsageOrigin::ShadowEval,
    UsageOrigin::Judge,
    UsageOrigin::Harness,
    UsageOrigin::RagSubcall,
    UsageOrigin::PolicyTemplateAssist,
];

/// Origins of sub-calls made through `SubCallRunner::embed`.
const EMBED_KINDS: [UsageOrigin; 2] = [UsageOrigin::RouterEmbedding, UsageOrigin::RagSubcall];

fn opts() -> SubCallOpts {
    SubCallOpts {
        timeout: Duration::from_secs(30),
        shape: SubCallShape::Independent,
    }
}

fn embedding_request() -> embeddings::Request {
    embeddings::Request {
        model: "embed".to_owned(),
        input: embeddings::Input::Texts(vec!["4".to_owned()]),
        encoding_format: Some(embeddings::EncodingFormat::Base64),
        dimensions: None,
        user: None,
        extra: Default::default(),
    }
}

#[tokio::test]
async fn every_subcall_kind_has_its_own_operation_origin_role_and_a_budget_denial_path() {
    bounded(async {
        let rig = stocked(
            "p9_subcall_kinds",
            Setup {
                team_policy: Some(policy(Some(monthly("100.00")), None)),
                ..Setup::default()
            },
        )
        .await;
        let mut booked = Vec::new();
        for origin in CHAT_KINDS {
            let parent = parent_of(&rig, origin).await;
            runner(&rig)
                .chat(&parent, request("chat"), opts())
                .await
                .unwrap();
            booked.push((origin, parent, false));
        }
        for origin in EMBED_KINDS {
            let parent = parent_of(&rig, origin).await;
            runner(&rig)
                .embed(&parent, embedding_request(), opts())
                .await
                .unwrap();
            booked.push((origin, parent, true));
        }

        // an operation and an event of its own per sub-call, attributed to the kind that asked
        let mut operations = BTreeSet::new();
        for (origin, parent, _) in &booked {
            let parent_request = to_uuid(parent.request_id.unwrap().ulid());
            let rows = sqlx::query!(
                "SELECT role, attached_role, origin, request_id, operation_id FROM spend_events WHERE parent_request_id = $1",
                parent_request
            )
            .fetch_all(rig.pg())
            .await
            .unwrap();
            assert_eq!(rows.len(), 1, "{origin:?}: one event per sub-call");
            let row = &rows[0];
            assert_eq!(row.origin, origin.name(), "{origin:?}");
            assert_eq!(row.role, "primary", "{origin:?}: an independent sub-call");
            assert!(row.attached_role.is_none(), "{origin:?}");
            assert_ne!(row.request_id, parent_request, "{origin:?}");
            assert!(
                operations.insert(row.operation_id),
                "{origin:?}: its operation is shared with another sub-call"
            );
        }
        assert_eq!(operations.len(), booked.len());

        // the hard budget now denies every kind: nothing reaches the upstream, nothing is booked
        sqlx::query!("UPDATE budget_accounts SET hard_limit = settled WHERE scope_kind = 'team'")
            .execute(rig.pg())
            .await
            .unwrap();
        let reached = rig.stub.calls.load(Ordering::SeqCst);
        for (origin, parent, embed) in &booked {
            let denied = if *embed {
                runner(&rig)
                    .embed(parent, embedding_request(), opts())
                    .await
                    .map(|_| ())
            } else {
                runner(&rig)
                    .chat(parent, request("chat"), opts())
                    .await
                    .map(|_| ())
            };
            assert!(
                matches!(
                    denied,
                    Err(SubCallError::BudgetDenied(
                        AdmissionFailure::BudgetExceeded { .. }
                    ))
                ),
                "{origin:?}: {denied:?}"
            );
        }
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            reached,
            "a denied sub-call never reaches the upstream"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn request_level_aggregate_equals_the_sum_of_events_for_a_request_with_subcalls() {
    bounded(async {
        let rig = stocked("p9_subcall_total", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::RouterClassifier).await;
        for _ in 0..2 {
            runner(&rig)
                .chat(&parent, request("chat"), opts())
                .await
                .unwrap();
        }
        runner(&rig)
            .embed(&parent, embedding_request(), opts())
            .await
            .unwrap();

        let events = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE kind = 'usage'"#
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(events, 4, "the parent call and three sub-calls");
        let event_cost = sqlx::query_scalar!(
            r#"SELECT coalesce(sum(cost), 0) AS "cost!" FROM spend_events WHERE kind = 'usage'"#
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        let rolled_up = sqlx::query_scalar!(
            r#"SELECT coalesce(sum(cost), 0) AS "cost!" FROM spend_rollups WHERE scope_type = 'team' AND period_type = 'month'"#
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(
            rolled_up, event_cost,
            "the team total is the sum of its events"
        );
        assert!(
            !event_cost.is_zero(),
            "the stocked chat group is priced, so the sum is not trivially zero"
        );
        let requests = sqlx::query_scalar!(
            r#"SELECT coalesce(sum(requests), 0)::bigint AS "n!" FROM spend_rollups WHERE scope_type = 'team' AND period_type = 'month'"#
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(requests, 1, "only the origin = user call is a request");
        rig.close().await;
    })
    .await;
}

#[test]
fn the_kinds_of_subcall_that_a_feature_service_makes_are_pinned_by_that_features_test() {
    assert_cited(&[
        Cited {
            family: "rag embedding, search and rerank",
            file: "app/resources/vector_stores/rag_retrieval.rs",
            test: "search_cost_is_part_of_the_total_and_equals_the_sum_of_events_by_request_id",
        },
        Cited {
            family: "harness turns",
            file: "app/sandbox/billing.rs",
            test: "each_turn_settles_actual_seconds_with_an_incrementing_part_index",
        },
        Cited {
            family: "sandbox execution budget denial",
            file: "app/sandbox/billing.rs",
            test: "an_execution_the_hard_budget_cannot_hold_or_a_profile_without_a_price_is_refused",
        },
        Cited {
            family: "sandbox execution parts",
            file: "app/sandbox/code_exec.rs",
            test: "each_execution_bills_sandbox_seconds_and_each_model_round_is_a_new_part",
        },
        Cited {
            family: "skills and code loop budget denial",
            file: "app/sandbox/code_exec.rs",
            test: "hard_budget_denial_mid_loop_ends_the_loop_with_a_clear_error_and_keeps_executed_rounds_billed",
        },
        Cited {
            family: "policy assist origin",
            file: "app/policy/templates.rs",
            test: "enrich_and_suggest_bill_the_callers_team_with_policy_template_assist_origin",
        },
        Cited {
            family: "compaction embedding",
            file: "app/platform/compression.rs",
            test: "embedding_scoring_is_an_attached_operation_billed_to_the_embedding_group",
        },
        Cited {
            family: "cache embedding",
            file: "app/inference/attached.rs",
            test: "cache_hit_settles_primary_zero_but_cache_embedding_attached_still_settles",
        },
        Cited {
            family: "attached embedding group",
            file: "app/inference/attached.rs",
            test: "attached_embedding_bills_to_embedding_group_not_primary_group",
        },
        Cited {
            family: "attached roles are not user requests",
            file: "app/inference/attached.rs",
            test: "no_attached_role_counts_as_a_user_request_and_dedicated_origins_are_kept",
        },
        Cited {
            family: "attached aggregate",
            file: "app/inference/attached.rs",
            test: "request_level_aggregate_total_equals_sum_of_events",
        },
        Cited {
            family: "system and sampling sub-calls",
            file: "app/subcall.rs",
            test: "system_subcall_bills_org_system_for_private_resources",
        },
        Cited {
            family: "agent aggregate",
            file: "app/agents/call.rs",
            test: "settlement_total_equals_the_sum_of_events_for_a_bridged_agent",
        },
        Cited {
            family: "smart-routed aggregate",
            file: "app/inference/smart_complexity.rs",
            test: "a_smart_routed_request_total_equals_the_sum_of_its_events_and_counts_one_request",
        },
        Cited {
            family: "requests counts origin user only",
            file: "app/subcall.rs",
            test: "requests_counter_counts_only_origin_user",
        },
    ]);
}

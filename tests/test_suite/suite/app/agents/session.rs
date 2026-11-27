//! Agent session limits and attribution (plan P9 Task 30b, design §8.23.7, appendix A.3.3.1 D-S1
//! and D-I1) over the rig's real ledger, PostgreSQL and Redis. The agent is the local recording
//! server of `app::agents::call`.

use std::time::Duration;

use litellm_app::admission::AdmissionFailure;
use litellm_app::agents::session::limits;
use litellm_app::error::AppError;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::money::Money;
use litellm_infra_a2a::A2aLimits;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::limits::LimitKind;
use litellm_test_suite::recording_server::Reply;
use serde_json::{Value, json};

use super::call::{answer, basis, dec, flat, json_body, message, world_with};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const SESSION: &str = "x-litellm-session-id";

fn headers(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect()
}

#[test]
fn session_limits_need_a_policy_and_a_session_id_and_refuse_a_policy_they_cannot_read() {
    let policy = json!({"max_budget_per_session": "0.5", "max_iterations": 3});
    let none = json!({});
    let found = limits(Some(&policy), &headers(&[(SESSION, " s1 ")]), &none)
        .unwrap()
        .unwrap();
    assert_eq!(found.id, "s1");
    assert_eq!(found.max_budget, Some(Money::new(dec("0.5"))));
    assert_eq!(found.max_iterations, Some(3));

    let metadata = json!({"metadata": {"session_id": "from-metadata"}});
    assert_eq!(
        limits(Some(&policy), &[], &metadata).unwrap().unwrap().id,
        "from-metadata"
    );
    let both = limits(
        Some(&policy),
        &headers(&[(SESSION, "from-header")]),
        &metadata,
    );
    assert_eq!(both.unwrap().unwrap().id, "from-header");

    assert_eq!(
        limits(Some(&policy), &[], &none),
        Ok(None),
        "no session id, no session scope"
    );
    assert_eq!(limits(None, &headers(&[(SESSION, "s1")]), &none), Ok(None));
    assert_eq!(
        limits(
            Some(&json!({"timeout_seconds": 5})),
            &headers(&[(SESSION, "s1")]),
            &none
        ),
        Ok(None),
        "an agent without session limits adds no session scope"
    );
    for id in ["", "bad\nid", &"x".repeat(129)] {
        assert_eq!(
            limits(Some(&policy), &headers(&[(SESSION, id)]), &none),
            Ok(None),
            "{id:?}"
        );
    }
    for bad in [
        json!({"max_budget_per_session": "lots"}),
        json!({"max_budget_per_session": -1}),
        json!({"max_budget_per_session": true}),
        json!({"max_iterations": -2}),
        json!({"max_iterations": "3"}),
    ] {
        assert!(
            limits(Some(&bad), &headers(&[(SESSION, "s1")]), &none).is_err(),
            "{bad}"
        );
    }
}

fn session_policy(extra: Value) -> Option<Value> {
    Some(extra)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn session_budget_denial_is_402_session_budget_exceeded() {
    bounded(async {
        let w = world_with(
            "a2a_session_budget",
            Setup::default(),
            A2aLimits::default(),
            Duration::from_secs(60),
        )
        .await;
        let mut agent = w.spec_of("planner");
        agent.price = Some(flat("0.4"));
        agent.limit_policy = session_policy(json!({"max_budget_per_session": "0.5"}));
        w.add(agent).await;
        w.server.queue(Reply::json(200, &answer()));
        let call = |session: Option<&'static str>| {
            let w = &w;
            async move {
                let pairs: Vec<(&str, &str)> =
                    session.map(|id| (SESSION, id)).into_iter().collect();
                w.call("planner", &message("message/send"), &pairs).await
            }
        };

        assert_eq!(json_body(call(Some("s1")).await.unwrap()).0, 200);
        let denied = call(Some("s1")).await.unwrap_err();
        let AppError::Admission(failure) = denied else {
            panic!("{denied:?}");
        };
        assert!(
            matches!(failure, AdmissionFailure::BudgetExceeded { .. }),
            "{failure:?}"
        );
        assert_eq!(failure.code(), "session_budget_exceeded");
        assert_eq!(w.server.requests().len(), 1, "denied before dispatch");

        assert_eq!(
            json_body(call(Some("s2")).await.unwrap()).0,
            200,
            "another session has its own budget"
        );
        assert_eq!(
            json_body(call(None).await.unwrap()).0,
            200,
            "no session id, no session budget"
        );
        assert_eq!(json_body(call(None).await.unwrap()).0, 200);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn session_iterations_over_max_are_429_and_failed_requests_also_count() {
    bounded(async {
        let w = world_with(
            "a2a_session_iterations",
            Setup::default(),
            A2aLimits::default(),
            Duration::from_secs(60),
        )
        .await;
        let mut agent = w.spec_of("planner");
        agent.limit_policy = session_policy(json!({"max_iterations": 2}));
        w.add(agent).await;
        let send = |session: &'static str| {
            let w = &w;
            let body = message("message/send");
            async move { w.call("planner", &body, &[(SESSION, session)]).await }
        };
        w.server.queue(Reply::json(500, &json!({})));
        assert_eq!(
            json_body(send("s1").await.unwrap()).0,
            502,
            "an upstream failure"
        );
        w.server.queue(Reply::json(200, &answer()));
        assert_eq!(json_body(send("s1").await.unwrap()).0, 200);
        let refused = send("s1").await.unwrap_err();
        let AppError::Admission(AdmissionFailure::RateLimited(rejection)) = refused else {
            panic!("{refused:?}");
        };
        assert_eq!(rejection.kind, LimitKind::IterationCap);
        assert_eq!(
            w.server.requests().len(),
            2,
            "the third call never reached the agent"
        );
        assert_eq!(
            json_body(send("s2").await.unwrap()).0,
            200,
            "another session counts apart"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn usage_event_carries_actor_target_and_billing_agent_ids() {
    bounded(async {
        let w = world_with(
            "a2a_attribution",
            Setup::default(),
            A2aLimits::default(),
            Duration::from_secs(60),
        )
        .await;
        let mut agent = w.spec_of("planner");
        agent.price = Some(flat("0.1"));
        let id = w.add(agent).await;
        w.server.queue(Reply::json(200, &answer()));
        let response = w
            .call("planner", &message("message/send"), &[])
            .await
            .unwrap();
        assert_eq!(json_body(response).0, 200);
        assert_eq!(
            basis(&w.settled()[0]),
            Some(SettlementBasis::ContractEstimated)
        );

        let rows = sqlx::query!(
            "SELECT agent_actor_id, agent_target_id, agent_billing_id FROM spend_events
              WHERE resource_kind = 'agent' AND resource_id = $1",
            to_uuid(id.ulid())
        )
        .fetch_all(&w.env.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].agent_target_id, Some(to_uuid(id.ulid())));
        assert_eq!(rows[0].agent_billing_id, Some(to_uuid(id.ulid())));
        assert_eq!(rows[0].agent_actor_id, None, "no agent key made this call");
        w.close().await;
    })
    .await;
}

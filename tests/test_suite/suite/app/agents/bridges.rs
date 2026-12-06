//! Agents whose platform does not speak A2A (`backend_kind` other than `a2a`, design §8.23.7)
//! through the same lookup, authorization, admission, dispatch and settlement as an A2A agent, over
//! the rig's real ledger, PostgreSQL and Redis and the real outbound client. The platform is a
//! local server that records what it receives and answers what the test says; the credential
//! comes from the typed stand-in of the A2A tests.

use std::sync::Arc;

use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::bound::PRICE_MISSING;
use litellm_domain::money::{Money, UnitPrice};
use litellm_domain::platform::agent::price::AgentPrice;
use litellm_domain::platform::agent::record::{AgentSpec, SpecInvalid};
use litellm_domain::resource::TargetRef;
use litellm_domain::usage::UsageSource;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_infra_a2a::all_bridges;
use litellm_test_suite::recording_server::Reply;
use serde_json::{Value, json};

use super::call::{
    AGENT_SECRET, World, basis, chat_to, client, completion_text, dec, flat, frames, json_body,
    message, rpc, world_with_bridges,
};
use super::service::{credential, insert_direct};
use crate::support::bounded;

async fn bridged_world(case: &str) -> World {
    world_with_bridges(case, all_bridges(&client(Default::default()))).await
}

fn langgraph(w: &World, name: &str) -> AgentSpec {
    AgentSpec {
        backend_kind: "langgraph".to_owned(),
        bridge_config: Some(json!({"assistant_id": "agent"})),
        ..w.spec_of(name)
    }
}

fn graph_answer(text: &str) -> Reply {
    Reply::json(
        200,
        &json!({"messages": [{"type": "human", "content": "q"}, {"type": "ai", "content": text}]}),
    )
}

fn result_text(value: &Value) -> &str {
    value["result"]["parts"][0]["text"]
        .as_str()
        .unwrap_or_default()
}

#[tokio::test]
async fn a_bridged_agent_is_served_billed_and_attributed_like_an_a2a_agent() {
    bounded(async {
        let w = bridged_world("bridge_send").await;
        let mut spec = langgraph(&w, "planner");
        spec.price = Some(flat("0.25"));
        spec.credential_id = Some(credential(&w.env, None, AGENT_SECRET).await);
        spec.passthrough_headers = vec!["x-forward-me".to_owned()];
        let id = w.add(spec).await;
        w.server.queue(graph_answer("hello caller"));

        let headers = [
            ("authorization", "Bearer client-token"),
            ("x-forward-me", "yes"),
            ("x-not-declared", "nope"),
        ];
        let (status, value) = json_body(
            w.call("planner", &message("message/send"), &headers)
                .await
                .unwrap(),
        );
        assert_eq!(status, 200);
        assert_eq!(result_text(&value), "hello caller");
        assert_eq!(value["id"], 1, "the answer carries the id of the request");

        let seen = w.server.requests();
        assert_eq!(seen.len(), 1, "one request to the platform");
        assert_eq!(seen[0].path, "/runs/wait");
        assert_eq!(seen[0].json()["assistant_id"], "agent");
        assert_eq!(
            seen[0].json()["input"]["messages"][0]["content"],
            "hello agent",
            "the text of the message and nothing else"
        );
        assert_eq!(seen[0].header("x-agent-key"), Some(AGENT_SECRET));
        assert_eq!(seen[0].header("x-forward-me"), Some("yes"));
        for name in ["authorization", "x-not-declared"] {
            assert_eq!(
                seen[0].header(name),
                None,
                "{name} is the client's, not the agent's"
            );
        }

        let items = w.settled();
        assert_eq!(items.len(), 1);
        assert_eq!(basis(&items[0]), Some(SettlementBasis::ContractEstimated));
        assert_eq!(items[0].cost.total, Money::new(dec("0.25")));
        match &items[0].usage_detail {
            UsageDetail::Service { family, target, .. } => {
                assert_eq!(*family, EndpointFamily::A2a);
                assert_eq!(*target, TargetRef::Agent(id));
            }
            other => panic!("{other:?}"),
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_bridged_agent_streams_its_whole_answer_as_a2a_events_and_settles_once() {
    bounded(async {
        let w = bridged_world("bridge_stream").await;
        let mut spec = langgraph(&w, "planner");
        spec.price = Some(flat("0.5"));
        w.add(spec).await;
        w.server.queue(graph_answer("streamed answer"));

        let response = w
            .call("planner", &message("message/stream"), &[])
            .await
            .unwrap();
        let events = frames(response).await;
        let kinds: Vec<&str> = events
            .iter()
            .map(|event| event["result"]["kind"].as_str().unwrap_or_default())
            .collect();
        assert_eq!(
            kinds,
            ["task", "status-update", "artifact-update", "status-update"]
        );
        assert_eq!(
            events[2]["result"]["artifact"]["parts"][0]["text"],
            "streamed answer"
        );
        assert_eq!(events[3]["result"]["final"], true);
        let items = w.settled();
        assert_eq!(items.len(), 1, "the stream ended after the settlement ran");
        assert_eq!(basis(&items[0]), Some(SettlementBasis::ContractEstimated));
        assert_eq!(items[0].cost.total, Money::new(dec("0.5")));
        assert_eq!(
            w.server.requests().len(),
            1,
            "the platform is asked once, for the whole answer"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_chat_to_a_bridged_agent_enters_the_same_path_and_is_answered_with_a_completion() {
    bounded(async {
        let w = bridged_world("bridge_chat").await;
        let mut spec = langgraph(&w, "planner");
        spec.price = Some(flat("0.25"));
        w.add(spec).await;
        w.server.queue(graph_answer("chat answer"));

        let text = completion_text(chat_to(&w, json!({})).await.unwrap());
        assert_eq!(text, "chat answer");
        let seen = w.server.requests();
        assert_eq!(
            seen[0].json()["input"]["messages"][0]["content"],
            "user: hello agent"
        );
        let items = w.settled();
        assert_eq!(items.len(), 1);
        assert_eq!(basis(&items[0]), Some(SettlementBasis::ContractEstimated));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_bridged_agent_that_cannot_be_called_is_refused_before_anything_is_admitted() {
    bounded(async {
        let w = bridged_world("bridge_refused").await;
        let mut unconfigured = langgraph(&w, "unconfigured");
        unconfigured.bridge_config = None;
        w.add(unconfigured).await;
        let mut half_priced = langgraph(&w, "halfpriced");
        half_priced.price = Some(AgentPrice {
            input_cost_per_token: Some(UnitPrice::new(dec("0.000001")).unwrap()),
            ..AgentPrice::default()
        });
        w.add(half_priced).await;
        let mut other = langgraph(&w, "unbridged");
        other.backend_kind = "no_such_platform".to_owned();
        w.add(other).await;
        let mut attachment = langgraph(&w, "text-only");
        attachment.price = Some(flat("0.25"));
        w.add(attachment).await;

        for (name, status) in [("unconfigured", 503), ("unbridged", 501)] {
            let (got, value) =
                json_body(w.call(name, &message("message/send"), &[]).await.unwrap());
            assert_eq!(got, status, "{name}");
            assert!(value["error"]["code"].is_i64(), "{name}");
        }
        let half = w
            .call("halfpriced", &message("message/send"), &[])
            .await
            .unwrap_err();
        assert!(
            matches!(
                half,
                AppError::Admission(AdmissionFailure::Unboundable(reason)) if reason.reason == PRICE_MISSING
            ),
            "a token price with one side missing is refused as unpriced: {half:?}"
        );
        let with_file = rpc(
            "message/send",
            json!({"message": {"role": "user", "messageId": "m1", "parts": [
                {"kind": "text", "text": "see this"},
                {"kind": "file", "file": {"uri": "https://internal.example.com/secret", "mimeType": "text/plain"}},
            ]}}),
        );
        let (got, value) = json_body(w.call("text-only", &with_file, &[]).await.unwrap());
        assert_eq!(got, 400, "a part the platform would not get is refused, not dropped");
        assert_eq!(value["error"]["code"], -32602);

        assert!(w.server.requests().is_empty(), "nothing reached a platform");
        assert!(w.settled().is_empty(), "nothing was admitted or settled");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_bridged_agent_has_no_tasks_and_answers_those_methods_with_method_not_found() {
    bounded(async {
        let w = bridged_world("bridge_tasks").await;
        w.add(langgraph(&w, "planner")).await;
        for method in [
            "tasks/get",
            "tasks/cancel",
            "tasks/resubscribe",
            "agent/getAuthenticatedExtendedCard",
        ] {
            let body = rpc(method, json!({"id": "t1"}));
            let (status, value) = json_body(w.call("planner", &body, &[]).await.unwrap());
            assert_eq!(status, 200, "{method}");
            assert_eq!(value["error"]["code"], -32601, "{method}");
        }
        assert!(w.server.requests().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_answer_the_gateway_cannot_read_and_a_platform_error_are_not_passed_on() {
    bounded(async {
        let w = bridged_world("bridge_unreadable").await;
        let mut spec = langgraph(&w, "planner");
        spec.price = Some(flat("0.25"));
        w.add(spec).await;

        w.server.queue(Reply::json(
            200,
            &json!({"unrelated": "blob", "secret": "vendor-internal"}),
        ));
        let (status, value) = json_body(
            w.call("planner", &message("message/send"), &[])
                .await
                .unwrap(),
        );
        assert_eq!(status, 502);
        assert!(!value.to_string().contains("vendor-internal"), "{value}");
        let items = w.settled_count(1).await;
        assert_eq!(basis(&items[0]), Some(SettlementBasis::Unknown));

        w.server.queue(Reply::json(500, &json!({"detail": "boom"})));
        let (status, _) = json_body(
            w.call("planner", &message("message/send"), &[])
                .await
                .unwrap(),
        );
        assert_eq!(status, 502);
        let items = w.settled_count(2).await;
        assert_eq!(basis(&items[1]), Some(SettlementBasis::ProvenZero));
        assert_eq!(
            items[1].cost.total,
            Money::ZERO,
            "a platform that failed is not billed"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_organizations_bridged_agent_resolves_its_credential_as_the_organization_and_reaches_no_internal_address()
 {
    bounded(async {
        let w = bridged_world("bridge_org").await;
        let mut spec = langgraph(&w, "private");
        spec.owner_org = Some(w.env.org);
        spec.credential_id = Some(credential(&w.env, Some(w.env.org), AGENT_SECRET).await);
        insert_direct(&w.env, &spec).await;

        let (status, _) = json_body(
            w.call("private", &message("message/send"), &[])
                .await
                .unwrap(),
        );
        assert_eq!(
            status, 502,
            "an organization's agent may not reach a loopback address"
        );
        assert_eq!(
            w.credential_owners(),
            vec![Some(w.env.org)],
            "the credential is looked up as the organization's, never as the platform's"
        );
        assert!(
            w.server.requests().is_empty(),
            "nothing, and no credential, reached the host"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_bridged_conversation_id_is_bound_to_the_calling_key() {
    bounded(async {
        let w = bridged_world("bridge_session").await;
        let spec = AgentSpec {
            backend_kind: "langflow".to_owned(),
            bridge_config: Some(json!({"flow_id": "flow-1"})),
            ..w.spec_of("flow")
        };
        w.add(spec).await;
        w.server.queue(Reply::json(
            200,
            &json!({"outputs": [{"outputs": [{"results": {"message": {"text": "ok"}}}]}]}),
        ));
        let body = rpc(
            "message/send",
            json!({"message": {"role": "user", "messageId": "m1", "contextId": "ctx-42",
                               "parts": [{"kind": "text", "text": "hello agent"}]}}),
        );
        let (status, value) = json_body(w.call("flow", &body, &[]).await.unwrap());
        assert_eq!(status, 200, "{value}");

        let session = w.server.requests()[0].json()["session_id"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        let (prefix, rest) = session.split_at(17);
        assert!(
            prefix.ends_with('-') && prefix[..16].bytes().all(|b| b.is_ascii_hexdigit()),
            "{session}"
        );
        assert_eq!(
            rest, "ctx-42",
            "the client's id keeps its place behind the key's hash"
        );
        w.close().await;
    })
    .await;
}

fn token_priced() -> AgentPrice {
    AgentPrice {
        input_cost_per_token: Some(UnitPrice::new(dec("0.001")).unwrap()),
        output_cost_per_token: Some(UnitPrice::new(dec("0.002")).unwrap()),
        ..AgentPrice::default()
    }
}

fn databricks(w: &World, name: &str) -> AgentSpec {
    AgentSpec {
        backend_kind: "databricks_agent".to_owned(),
        bridge_config: Some(json!({"endpoint": "e"})),
        price: Some(token_priced()),
        ..w.spec_of(name)
    }
}

fn usage_of(item: &litellm_ports::billing::SettleItem) -> &litellm_domain::usage::Usage {
    match &item.usage_detail {
        UsageDetail::Service { usage, .. } => usage,
        other => panic!("{other:?}"),
    }
}

fn responses_answer(text: &str, usage: Option<Value>) -> Reply {
    let mut body = json!({"output": [{"type": "message",
        "content": [{"type": "output_text", "text": text}]}]});
    if let Some(usage) = usage {
        body["usage"] = usage;
    }
    Reply::json(200, &body)
}

#[tokio::test]
async fn usage_the_platform_reports_settles_authoritatively_and_an_answer_without_it_is_estimated()
{
    bounded(async {
        let w = bridged_world("bridge_usage").await;
        w.add(databricks(&w, "reports")).await;
        let mut silent = langgraph(&w, "silent");
        silent.price = Some(token_priced());
        w.add(silent).await;

        w.server.queue(responses_answer(
            "reported answer",
            Some(json!({"input_tokens": 10, "output_tokens": 5})),
        ));
        let (status, _) = json_body(
            w.call("reports", &message("message/send"), &[])
                .await
                .unwrap(),
        );
        assert_eq!(status, 200);
        let items = w.settled_count(1).await;
        assert_eq!(basis(&items[0]), Some(SettlementBasis::Authoritative));
        assert_eq!(
            items[0].cost.total,
            Money::new(dec("0.020")),
            "10 x 0.001 + 5 x 0.002"
        );
        let usage = usage_of(&items[0]);
        assert_eq!(
            (usage.usage_source, usage.input_uncached, usage.output_text),
            (UsageSource::Upstream, 10, 5)
        );

        w.server.queue(responses_answer("no usage here", None));
        let (status, _) = json_body(
            w.call("reports", &message("message/send"), &[])
                .await
                .unwrap(),
        );
        assert_eq!(status, 200);
        let items = w.settled_count(2).await;
        assert_eq!(basis(&items[1]), Some(SettlementBasis::ContractEstimated));
        assert_eq!(usage_of(&items[1]).usage_source, UsageSource::Estimated);
        assert_eq!(items[1].evidence, Some(json!({"estimated": true})));

        w.server.queue(graph_answer("no usage field exists"));
        let (status, _) = json_body(
            w.call("silent", &message("message/send"), &[])
                .await
                .unwrap(),
        );
        assert_eq!(status, 200);
        let items = w.settled_count(3).await;
        assert_eq!(basis(&items[2]), Some(SettlementBasis::ContractEstimated));
        assert_eq!(usage_of(&items[2]).usage_source, UsageSource::Estimated);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_streamed_bridged_answer_settles_from_the_usage_the_platform_reported() {
    bounded(async {
        let w = bridged_world("bridge_usage_stream").await;
        w.add(databricks(&w, "reports")).await;
        w.server.queue(responses_answer(
            "short",
            Some(json!({"input_tokens": 40, "output_tokens": 7})),
        ));
        let response = w
            .call("reports", &message("message/stream"), &[])
            .await
            .unwrap();
        let _ = frames(response).await;
        let items = w.settled_count(1).await;
        assert_eq!(basis(&items[0]), Some(SettlementBasis::Authoritative));
        let usage = usage_of(&items[0]);
        assert_eq!(
            (usage.usage_source, usage.input_uncached, usage.output_text),
            (UsageSource::Upstream, 40, 7),
            "the events are not added up on top of the reported figure"
        );
        assert_eq!(items[0].cost.total, Money::new(dec("0.054")));
        w.close().await;
    })
    .await;
}

#[test]
fn bridge_configuration_is_typed_per_kind_and_checked_at_registration() {
    let base = |kind: &str, config: Option<Value>| AgentSpec {
        backend_kind: kind.to_owned(),
        bridge_config: config,
        ..super::service::spec(None, "bridged")
    };
    let accepted = [
        ("langgraph", json!({"assistant_id": "agent"})),
        ("langflow", json!({"flow_id": "f"})),
        ("databricks_agent", json!({})),
        (
            "watsonx_orchestrate",
            json!({"instance_id": "i", "wxo_agent_id": "w", "username": "u"}),
        ),
        (
            "watsonx_orchestrate",
            json!({"instance_id": "i", "wxo_agent_id": "w", "auth_mode": "ibm_cloud"}),
        ),
        (
            "agentcore",
            json!({"runtime_arn": "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/x"}),
        ),
    ];
    for (kind, config) in accepted {
        assert_eq!(
            base(kind, Some(config.clone())).validate(),
            Ok(()),
            "{kind} {config}"
        );
    }
    let refused = [
        ("langgraph", None),
        ("langgraph", Some(json!({}))),
        ("langgraph", Some(json!({"assistant_id": "  "}))),
        (
            "langgraph",
            Some(json!({"assistant_id": "a", "surprise": 1})),
        ),
        ("langflow", Some(json!({"flow_id": "f", "tweaks": {}}))),
        (
            "watsonx_orchestrate",
            Some(json!({"instance_id": "i", "wxo_agent_id": "w"})),
        ),
        (
            "watsonx_orchestrate",
            Some(
                json!({"instance_id": "i", "wxo_agent_id": "w", "auth_mode": "other", "username": "u"}),
            ),
        ),
        ("agentcore", Some(json!({"qualifier": "prod"}))),
        ("no_such_platform", Some(json!({"anything": 1}))),
        ("no_such_platform", None),
        ("a2a", Some(json!({"assistant_id": "agent"}))),
    ];
    for (kind, config) in refused {
        assert_eq!(
            base(kind, config.clone()).validate(),
            Err(SpecInvalid::BridgeConfig),
            "{kind} {config:?}"
        );
    }
}

/// A bridge that answers a long text and reports `usage`, without a network: an organization's
/// agent cannot reach a local server, and what it reports is the thing under test.
struct Reporting {
    usage: litellm_ports::a2a::BridgeUsage,
}

impl litellm_ports::a2a::AgentBridge for Reporting {
    fn kind(&self) -> &'static str {
        "langgraph"
    }

    fn validate(
        &self,
        _params: &serde_json::Map<String, Value>,
        _url: Option<&url::Url>,
    ) -> Result<(), litellm_ports::a2a::BridgeConfigError> {
        Ok(())
    }

    fn credential_origin(
        &self,
        _params: &serde_json::Map<String, Value>,
        _url: Option<&url::Url>,
    ) -> Option<String> {
        None
    }

    fn call<'a>(
        &'a self,
        _request: litellm_ports::a2a::BridgeRequest<'a>,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<litellm_ports::a2a::BridgeReply, litellm_ports::a2a::A2aError>,
    > {
        Box::pin(std::future::ready(Ok(litellm_ports::a2a::BridgeReply {
            text: "a long answer ".repeat(40),
            usage: Some(self.usage),
        })))
    }
}

#[tokio::test]
async fn usage_an_organizations_endpoint_reports_never_settles_below_the_estimate() {
    bounded(async {
        let usage = litellm_ports::a2a::BridgeUsage {
            input_tokens: 1,
            output_tokens: 1,
        };
        let w = world_with_bridges("bridge_usage_floor", vec![Arc::new(Reporting { usage })]).await;
        let mut platform = langgraph(&w, "platform");
        platform.price = Some(token_priced());
        w.add(platform).await;
        let mut private = langgraph(&w, "private");
        private.owner_org = Some(w.env.org);
        private.price = Some(token_priced());
        insert_direct(&w.env, &private).await;

        json_body(
            w.call("platform", &message("message/send"), &[])
                .await
                .unwrap(),
        );
        let items = w.settled_count(1).await;
        assert_eq!(basis(&items[0]), Some(SettlementBasis::Authoritative));
        let usage = usage_of(&items[0]);
        assert_eq!(
            (usage.input_uncached, usage.output_text),
            (1, 1),
            "the operator's platform is believed"
        );
        assert_eq!(items[0].cost.total, Money::new(dec("0.003")));

        let (status, _) = json_body(
            w.call("private", &message("message/send"), &[])
                .await
                .unwrap(),
        );
        assert_eq!(status, 200);
        let items = w.settled_count(2).await;
        assert_eq!(basis(&items[1]), Some(SettlementBasis::ContractEstimated));
        let usage = usage_of(&items[1]);
        assert_eq!(usage.usage_source, UsageSource::Estimated);
        assert!(
            usage.input_uncached > 1,
            "the input floor comes from the request"
        );
        assert!(
            usage.output_text >= 140,
            "the output floor comes from the returned text: {}",
            usage.output_text
        );
        assert!(
            items[1].cost.total.amount() > dec("0.003"),
            "{:?}",
            items[1].cost.total
        );
        assert_eq!(
            items[1]
                .evidence
                .as_ref()
                .map(|e| e["upstream_usage"].clone()),
            Some(json!({"input_tokens": 1, "output_tokens": 1})),
            "what the endpoint reported is kept as evidence"
        );

        let response = w
            .call("private", &message("message/stream"), &[])
            .await
            .unwrap();
        let _ = frames(response).await;
        let items = w.settled_count(3).await;
        assert_eq!(basis(&items[2]), Some(SettlementBasis::ContractEstimated));
        assert!(usage_of(&items[2]).output_text >= 140);
        assert!(usage_of(&items[2]).input_uncached > 1);
        w.close().await;
    })
    .await;
}

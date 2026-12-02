//! The prompt-cache observation writer of the call pipeline (design §8.23): a completed Anthropic
//! messages call records the prefix its provider usage proves, under the caller's team, after the
//! settlement and off the request path; a call that proved nothing or went to another provider
//! records nothing.
//!
//! Depends on `Rig::open_messages_native_anthropic` of feature/post-merge-tests, which registers
//! the messages stub as provider `anthropic`; it resolves when both branches are merged.

use std::time::Duration;

use litellm_app::inference::{MessagesEndpoint, ResponseBody};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cache::prefix::prompt_prefix;
use litellm_domain::ids::{DeploymentId, OrgId, TeamId};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_redis::KeySpace;
use litellm_infra_redis::prompt_cache::RedisPromptCache;
use litellm_ports::prompt_cache::{ObservationScope, PromptCacheStore};
use serde_json::{Value, json};

use super::rig::{PROMPT_CACHE_KEY, Rig, STUB_MESSAGES, closed_base};
use super::stream::{all_frames, delta_event, start_event};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

fn body(model: &str) -> Value {
    json!({
        "model": model, "max_tokens": 64, "stream": true,
        "system": "You are terse.",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "long shared context", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "and the question"},
        ]}],
    })
}

fn cache_write() -> Usage {
    Usage {
        input_uncached: 200,
        cache_write_5m: 800,
        output_text: 5,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    }
}

fn script() -> Vec<super::rig::Scripted> {
    vec![
        start_event("m1"),
        delta_event("hello"),
        super::rig::Scripted::Chunk(json!({"type": "message_stop"})),
        super::rig::Scripted::Usage(cache_write()),
    ]
}

async fn run(rig: &Rig, model: &str) {
    let response = rig
        .pipeline::<MessagesEndpoint>()
        .run(rig.inbound(body(model), &[]))
        .await
        .unwrap();
    match response.body {
        ResponseBody::Stream(stream) => {
            all_frames(stream).await;
        }
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
}

async fn observed(rig: &Rig, scope: &ObservationScope, sent: &Value) -> Option<u64> {
    let store = RedisPromptCache::new(
        connect(&rig._health).await,
        KeySpace::new(rig._health.prefix()),
    );
    let prefix = prompt_prefix(sent, &PROMPT_CACHE_KEY).expect("the sent request has a prefix");
    for _ in 0..100 {
        let found = store.read(scope, &prefix.lookup).await.unwrap();
        if let Some(found) = found.into_iter().flatten().next() {
            return Some(found.cached_tokens);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    None
}

fn scope_of(rig: &Rig, deployment: DeploymentId) -> ObservationScope {
    ObservationScope {
        org: OrgId::new(rig.stack.fx.org),
        team: TeamId::new(rig.stack.fx.team),
        deployment,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_completed_anthropic_call_records_its_prefix_under_the_callers_team() {
    bounded(async {
        let mut rig =
            Rig::open_messages_native_anthropic("prompt_cache_hook", Setup::default()).await;
        let group = rig
            .group("claude-cache", ModelGroupKind::Exact, Default::default())
            .await;
        let deployment = rig
            .deployment(group, "anthropic", closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;
        rig.stub_messages_anthropic
            .scripts
            .lock()
            .unwrap()
            .push_back(script());

        run(&rig, "claude-cache").await;

        let sent =
            serde_json::to_value(&rig.stub_messages_anthropic.seen.lock().unwrap()[0]).unwrap();
        let own = scope_of(&rig, deployment);
        assert_eq!(observed(&rig, &own, &sent).await, Some(800));
        // Another team's scope, and another deployment's, hold nothing of it.
        let other_team = ObservationScope {
            team: TeamId::new(ulid::Ulid::new()),
            ..own
        };
        let other_deployment = ObservationScope {
            deployment: DeploymentId::new(ulid::Ulid::new()),
            ..own
        };
        let store = RedisPromptCache::new(
            connect(&rig._health).await,
            KeySpace::new(rig._health.prefix()),
        );
        let prefix = prompt_prefix(&sent, &PROMPT_CACHE_KEY).unwrap();
        for scope in [other_team, other_deployment] {
            assert!(
                store
                    .read(&scope, &prefix.lookup)
                    .await
                    .unwrap()
                    .iter()
                    .all(Option::is_none)
            );
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_call_to_another_provider_or_without_cache_usage_records_nothing() {
    bounded(async {
        let mut rig =
            Rig::open_messages_native_anthropic("prompt_cache_hook_none", Setup::default()).await;
        let other = rig
            .group("other-provider", ModelGroupKind::Exact, Default::default())
            .await;
        let other_deployment = rig
            .deployment(other, STUB_MESSAGES, closed_base(), PRICED_MODEL)
            .await;
        let plain = rig
            .group("no-cache-usage", ModelGroupKind::Exact, Default::default())
            .await;
        let plain_deployment = rig
            .deployment(plain, "anthropic", closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;
        rig.stub_messages
            .scripts
            .lock()
            .unwrap()
            .push_back(script());
        let no_cache = Usage {
            cache_write_5m: 0,
            input_uncached: 1000,
            ..cache_write()
        };
        rig.stub_messages_anthropic
            .scripts
            .lock()
            .unwrap()
            .push_back(vec![
                start_event("m2"),
                delta_event("hello"),
                super::rig::Scripted::Chunk(json!({"type": "message_stop"})),
                super::rig::Scripted::Usage(no_cache),
            ]);

        run(&rig, "other-provider").await;
        run(&rig, "no-cache-usage").await;

        let store = RedisPromptCache::new(
            connect(&rig._health).await,
            KeySpace::new(rig._health.prefix()),
        );
        for (deployment, stub) in [
            (other_deployment, &rig.stub_messages),
            (plain_deployment, &rig.stub_messages_anthropic),
        ] {
            let sent = serde_json::to_value(&stub.seen.lock().unwrap()[0]).unwrap();
            let prefix = prompt_prefix(&sent, &PROMPT_CACHE_KEY).unwrap();
            tokio::time::sleep(Duration::from_millis(500)).await;
            let found = store
                .read(&scope_of(&rig, deployment), &prefix.lookup)
                .await
                .unwrap();
            assert!(found.iter().all(Option::is_none), "{deployment:?}");
        }
        rig.close().await;
    })
    .await;
}

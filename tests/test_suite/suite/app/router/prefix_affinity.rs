//! `prompt_caching_deployment` (design §8.3 affinity, `prompt_prefix` mode): requests that share
//! a prompt prefix stay on the deployment that holds the upstream prompt cache, and a different
//! prefix is drawn afresh.

use std::num::{NonZeroU32, NonZeroUsize};

use litellm_domain::router::affinity::{AffinityKey, AffinityMode, affinity_key};
use litellm_domain::router::policy::AffinityPolicy;

use super::fixture::{World, ask, routing};
use crate::support::bounded;

const SYSTEM: &[u8] = br#"{"content":"be brief","role":"system"}"#;
const USER_A: &[u8] = br#"{"content":"first question","role":"user"}"#;
const USER_B: &[u8] = br#"{"content":"second question","role":"user"}"#;
const OTHER_SYSTEM: &[u8] = br#"{"content":"be verbose","role":"system"}"#;

fn prefix_affinity() -> AffinityPolicy {
    AffinityPolicy {
        mode: AffinityMode::PromptPrefix,
        ttl_s: NonZeroU32::new(60).unwrap(),
        prefix_messages: NonZeroUsize::MIN,
    }
}

fn key(messages: &[&[u8]]) -> Option<AffinityKey> {
    affinity_key(AffinityMode::PromptPrefix, None, None, messages, 1)
}

#[tokio::test]
async fn a_shared_prompt_prefix_returns_to_the_deployment_that_served_it_and_another_prefix_is_drawn_afresh()
 {
    bounded(async {
        let mut w = World::new();
        w.draws = vec![0, 0, 1];
        let g = w.group("gpt", routing(|r| r.affinity = Some(prefix_affinity())));
        let first = w.deployment(g, "openai");
        let second = w.deployment(g, "openai");
        let fx = w.start("router_prefix_affinity").await;

        let mut request = ask(g);
        request.affinity = key(&[SYSTEM, USER_A]);
        let opening = fx.route(&request).await.unwrap();
        // Same first message, different tail: the prefix key is the first message only.
        request.affinity = key(&[SYSTEM, USER_B]);
        let same_prefix = fx.route(&request).await.unwrap();
        request.affinity = key(&[OTHER_SYSTEM, USER_A]);
        let other_prefix = fx.route(&request).await.unwrap();

        assert_eq!(
            (opening.deployment.id, opening.affinity_hit),
            (first, false)
        );
        assert_eq!(
            (same_prefix.deployment.id, same_prefix.affinity_hit),
            (first, true)
        );
        assert_eq!(
            (other_prefix.deployment.id, other_prefix.affinity_hit),
            (second, false)
        );
    })
    .await;
}

#[tokio::test]
async fn a_request_without_messages_has_no_affinity_key_and_is_never_a_hit() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", routing(|r| r.affinity = Some(prefix_affinity())));
        w.deployment(g, "openai");
        w.deployment(g, "openai");
        let fx = w.start("router_prefix_affinity_empty").await;

        assert_eq!(key(&[]), None);
        let mut request = ask(g);
        request.affinity = key(&[]);
        let routed = fx.route(&request).await.unwrap();
        assert!(!routed.affinity_hit);
    })
    .await;
}

//! The request's redaction control reaches the content store (design A.3.13.8,
//! `litellm.logging.redact` and the `litellm-disable-message-redaction` header): `true` keeps at
//! most redacted content and never widens, `false` and the header relax only for a caller with
//! the opt-out capability under a policy that allows request overrides, and never past redacted
//! content. The request log's side is `api_http::request_log_mw`.

use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::integrations::{CallContent, ContentPlan};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::controls::ControlError;
use litellm_domain::controls::rules::Capability;
use litellm_domain::integrations::policy::{
    ContentMode, LoggingPolicy, RequestOverride, effective_content,
};
use litellm_ports::event_payloads::SealedPayload;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, chat, closed_base};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

/// A content store under a fixed policy that records the mode of every plan it hands out.
struct Recording {
    policy: Arc<LoggingPolicy>,
    modes: Mutex<Vec<ContentMode>>,
}

impl Recording {
    fn under(policy: LoggingPolicy) -> Arc<Recording> {
        Arc::new(Recording {
            policy: Arc::new(policy),
            modes: Mutex::new(Vec::new()),
        })
    }

    fn sealed(&self) -> Vec<ContentMode> {
        self.modes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl CallContent for Recording {
    fn plan(&self, principal: &Principal, request: Option<RequestOverride>) -> Option<ContentPlan> {
        let mode = effective_content(&self.policy, None, request);
        (mode != ContentMode::None).then(|| ContentPlan {
            team: principal.team,
            policy: Arc::clone(&self.policy),
            mode,
        })
    }

    fn seal<'a>(
        &'a self,
        plan: &'a ContentPlan,
        _: &'a Value,
        _: &'a Value,
    ) -> BoxFuture<'a, Option<SealedPayload>> {
        self.modes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(plan.mode);
        Box::pin(async { None })
    }
}

fn policy(content: ContentMode, allow_request_override: bool) -> LoggingPolicy {
    LoggingPolicy {
        content,
        allow_request_override,
        ..LoggingPolicy::default()
    }
}

fn redacting(redact: bool) -> Value {
    let mut body = chat("rows");
    body["litellm"] = json!({"logging": {"redact": redact}});
    body
}

async fn world(case: &str, content: &Arc<Recording>) -> Rig {
    let mut rig = Rig::open(case, Setup::default()).await;
    let group = rig
        .group("rows", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    rig.deployment(group, STUB, closed_base(), "gpt-4o").await;
    rig.publish().await;
    rig.content.install(Arc::clone(content) as Arc<_>);
    rig
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_request_that_asks_for_redaction_keeps_at_most_redacted_content_and_never_widens() {
    bounded(async {
        let full = Recording::under(policy(ContentMode::Full, false));
        let rig = world("redact_tightens", &full).await;
        rig.call(chat("rows"), &[]).await.unwrap();
        rig.call(redacting(true), &[]).await.unwrap();
        assert_eq!(
            full.sealed(),
            vec![ContentMode::Full, ContentMode::Redacted],
            "redact = true lowers full content to redacted"
        );
        rig.close().await;

        let none = Recording::under(policy(ContentMode::None, true));
        let rig = world("redact_never_widens", &none).await;
        rig.call(redacting(true), &[]).await.unwrap();
        assert!(
            none.sealed().is_empty(),
            "redact = true keeps nothing the policy does not keep"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn switching_redaction_off_needs_the_capability_and_a_policy_that_allows_it_and_stops_at_redacted()
 {
    bounded(async {
        let allowing = Recording::under(policy(ContentMode::None, true));
        let rig = world("redact_optout_allowed", &allowing).await;
        let without = rig.call(redacting(false), &[]).await;
        assert!(
            matches!(
                without,
                Err(AppError::Control(ControlError::NotPermitted { .. }))
            ),
            "the opt-out needs the capability: {without:?}"
        );
        assert!(allowing.sealed().is_empty());
        rig.caps
            .0
            .lock()
            .unwrap()
            .insert(Capability::RedactionOptOut);
        rig.call(redacting(false), &[]).await.unwrap();
        assert_eq!(
            allowing.sealed(),
            vec![ContentMode::Redacted],
            "relaxing never goes past redacted content"
        );
        rig.close().await;

        let refusing = Recording::under(policy(ContentMode::None, false));
        let rig = world("redact_optout_refused_by_policy", &refusing).await;
        rig.caps
            .0
            .lock()
            .unwrap()
            .insert(Capability::RedactionOptOut);
        rig.call(redacting(false), &[]).await.unwrap();
        assert!(
            refusing.sealed().is_empty(),
            "a policy that does not allow request overrides ignores the opt-out"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_disable_message_redaction_header_is_the_same_opt_out_and_fails_closed() {
    bounded(async {
        let allowing = Recording::under(policy(ContentMode::None, true));
        let rig = world("redact_header", &allowing).await;
        let header = [("litellm-disable-message-redaction", "true")];
        let without = rig.call(chat("rows"), &header).await;
        assert!(
            matches!(
                without,
                Err(AppError::Control(ControlError::NotPermitted { .. }))
            ),
            "the header needs the opt-out capability: {without:?}"
        );
        let conflicting = rig.call(redacting(true), &header).await;
        assert!(
            matches!(
                conflicting,
                Err(AppError::Control(ControlError::Conflict { .. }))
            ),
            "{conflicting:?}"
        );
        let invalid = rig
            .call(
                chat("rows"),
                &[("litellm-disable-message-redaction", "maybe")],
            )
            .await;
        assert!(
            matches!(
                invalid,
                Err(AppError::Control(ControlError::Invalid { .. }))
            ),
            "{invalid:?}"
        );
        rig.call(
            chat("rows"),
            &[("litellm-disable-message-redaction", "false")],
        )
        .await
        .unwrap();
        assert!(
            allowing.sealed().is_empty(),
            "a header that asks for nothing relaxes nothing"
        );
        rig.caps
            .0
            .lock()
            .unwrap()
            .insert(Capability::RedactionOptOut);
        rig.call(chat("rows"), &header).await.unwrap();
        assert_eq!(allowing.sealed(), vec![ContentMode::Redacted]);
        rig.close().await;
    })
    .await;
}

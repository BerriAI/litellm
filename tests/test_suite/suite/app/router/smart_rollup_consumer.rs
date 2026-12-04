//! Which usage events the smart router rollup consumer folds: a settled turn of the caller itself
//! with LLM detail, never a sub-call of the router, an unsettled event or a non-LLM one; a store
//! failure is retried.

use std::sync::{Arc, Mutex};

use litellm_app::integrations::InternalConsumer;
use litellm_app::router::smart::rollup::{SmartRollupConsumer, turn_of};
use litellm_domain::billing::{
    ChargePolicy, CredentialSource, OperationRole, SettlementBasis, Slot, UsageOrigin,
};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, EventId, ModelGroupId, OperationId, OrgId, RequestId,
    TeamId,
};
use litellm_domain::integrations::{DeliveryError, EventBody, EventKind, IntegrationEvent};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{UsageEvent, UsageEventStatus};
use litellm_ports::smart_rollups::{RollupStoreError, RollupTurn, SmartRollupStore, TurnOutcome};
use rust_decimal::Decimal;
use ulid::Ulid;

fn u(n: u64) -> Ulid {
    Ulid::from_parts(n, u128::from(n))
}

fn usage_event() -> UsageEvent {
    UsageEvent {
        event_id: EventId::new(u(1)),
        operation_id: OperationId::new(u(2)),
        request_id: RequestId::from_ulid(u(3)),
        attempt_index: 0,
        part_index: 0,
        slot: Slot::PRIMARY,
        role: OperationRole::Primary,
        origin: UsageOrigin::User,
        parent_operation_id: None,
        parent_request_id: None,
        org: OrgId::new(u(4)),
        team: TeamId::new(u(5)),
        project: None,
        key: Some(ApiKeyId::new(u(9))),
        user: None,
        end_user: None,
        tags: Vec::new(),
        resource: ResourceRef::ModelGroup(ModelGroupId::new(u(6))),
        charge: ChargePolicy::Billable,
        settlement_basis: Some(SettlementBasis::Authoritative),
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(u(7)),
            overrides: OverridesRevision(3),
        },
        cost: Money::new(Decimal::new(12, 2)),
        price_missing: false,
        status: UsageEventStatus::Settled,
        detail: UsageDetail::Llm {
            requested_group: ModelGroupId::new(u(6)),
            served_group: ModelGroupId::new(u(10)),
            deployment: DeploymentId::new(u(8)),
            provider: "openai".to_owned(),
            captured_model: None,
            usage: Usage {
                input_uncached: 10,
                cache_read: 20,
                output_text: 5,
                ..Usage::default()
            },
            cache_hit: false,
        },
        session_id: Some("session-1".to_owned()),
        credential_source: Some(CredentialSource::Deployment),
        event_at: "2026-11-01T00:00:00Z".parse().unwrap(),
        trace: None,
        timeline: None,
        error: None,
        adjusts_event_id: None,
        controls: None,
        imported: false,
        agent_actor_id: None,
        agent_target_id: None,
        agent_billing_id: None,
    }
}

fn wrapped(usage: UsageEvent) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq: 1,
        event_id: usage.event_id,
        kind: EventKind::Usage,
        org: Some(usage.org),
        team: Some(usage.team),
        key: usage.key,
        body: EventBody::Usage(Box::new(usage)),
        content: None,
    }
}

#[derive(Clone, Default)]
struct Recording {
    applied: Arc<Mutex<Vec<RollupTurn>>>,
    fail: bool,
}

impl SmartRollupStore for Recording {
    async fn apply_turn(&self, turn: &RollupTurn) -> Result<TurnOutcome, RollupStoreError> {
        if self.fail {
            return Err(RollupStoreError::Db("down".to_owned()));
        }
        self.applied.lock().unwrap().push(turn.clone());
        Ok(TurnOutcome::Applied)
    }

    async fn purge_applied_before(
        &self,
        _: &litellm_ports::jobs::LeaderLease,
        _: jiff::Timestamp,
    ) -> Result<u64, RollupStoreError> {
        Ok(0)
    }
}

#[test]
fn a_settled_user_turn_carries_its_served_group_tokens_and_cache_facts() {
    let turn = turn_of(&usage_event()).expect("a user turn counts");
    assert_eq!(turn.served_group, ModelGroupId::new(u(10)));
    assert_eq!(turn.total_tokens, 35);
    assert_eq!(turn.cost, Decimal::new(12, 2));
    assert_eq!(turn.session.as_deref(), Some("session-1"));
    assert!(turn.cache.covered);
    assert_eq!(turn.cache.read_tokens, 20);
}

#[test]
fn a_router_sub_call_an_unsettled_event_and_a_blank_session_are_handled_apart() {
    let mut sub_call = usage_event();
    sub_call.origin = UsageOrigin::RouterClassifier;
    assert!(
        turn_of(&sub_call).is_none(),
        "a classifier call is not a turn"
    );
    let mut resolved = usage_event();
    resolved.status = UsageEventStatus::Resolved;
    assert!(turn_of(&resolved).is_none(), "only a settled event counts");
    let mut blank = usage_event();
    blank.session_id = Some("  ".to_owned());
    assert_eq!(
        turn_of(&blank).unwrap().session,
        None,
        "no session: daily rollup only"
    );
}

#[tokio::test]
async fn the_consumer_folds_user_turns_only_and_retries_a_store_failure() {
    let store = Recording::default();
    let consumer = SmartRollupConsumer::new(store.clone());
    let mut sub_call = usage_event();
    sub_call.origin = UsageOrigin::RouterClassifier;
    consumer
        .handle(&[wrapped(sub_call), wrapped(usage_event())])
        .await
        .unwrap();
    assert_eq!(store.applied.lock().unwrap().len(), 1);

    let failing = SmartRollupConsumer::new(Recording {
        fail: true,
        ..Recording::default()
    });
    let error = failing.handle(&[wrapped(usage_event())]).await.unwrap_err();
    assert!(
        matches!(error, DeliveryError::Retryable { .. }),
        "{error:?}"
    );
}

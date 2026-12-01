//! Manual resolution through the management use case over the real ledger (plan P10 Task 26;
//! design §8.7.1, §8.11.8): the resolution settles the ledger once, releases the reservation,
//! is idempotent per key, and keeps secrets out of the stored evidence and the audit row.

use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::admin::billing_ops::{BillingOpsAdmin, ResolveRequest};
use litellm_app::admin::failure::AdminFailure;
use litellm_app::billing::{ManualResolution, Pricing, settle_item_for_end};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::billing::CallEnd;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::ids::{DeploymentId, InstanceId, OperationId, UserId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::usage::Usage;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::billing_ops::PgBillingOpsRepo;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::BillingRepo;
use litellm_ports::tenancy::Actor;
use litellm_util::redaction::SecretRedactor;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::infra_postgres::billing::{Ledger, dec, gpt4o, llm_detail, monthly, settle_item};
use crate::support::bounded;

type Admin = BillingOpsAdmin<PgBillingOpsRepo, PgBillingRepo, PgIdempotencyRepo, UlidGen>;

fn admin(l: &Ledger) -> Admin {
    BillingOpsAdmin::new(
        PgBillingOpsRepo::new(&l.pools),
        ManualResolution::new(l.repo.clone(), InstanceId::new(Ulid::new())),
        PgIdempotencyRepo::new(&l.pools),
        UlidGen,
        SecretRedactor::new(16).unwrap(),
    )
}

fn billing_admin(l: &Ledger) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(l.tenant.user),
            },
            grants: vec![RoleGrant {
                role: Role::BillingAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: "test".to_owned(),
    }
}

fn pricing<'a>(l: &Ledger, entry: &'a CatalogEntry, at: Timestamp) -> Pricing<'a> {
    Pricing {
        prices: &entry.lowered.prices,
        adjustments: &entry.lowered.adjustments,
        ctx: PricingContext {
            at,
            explicit_cache: false,
            price_version: l.price,
        },
    }
}

/// An admitted, dispatched operation on a team budget of 10.00; `settle` also ends the call with
/// no evidence, which makes it `uncertain`.
async fn operation(l: &Ledger, settle: bool) -> OperationId {
    let deployment: DeploymentId = l.deployment().await;
    let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.50");
    batch.ops[0].deployment = Some(deployment);
    let op = l.repo.admit(batch).await.unwrap().ops[0].clone();
    let lease = l
        .repo
        .dispatch(&[op.id], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    if settle {
        let entry = gpt4o();
        let item = settle_item_for_end(
            op.id,
            CallEnd::NoEvidence,
            llm_detail(l, deployment, Usage::default()),
            &pricing(l, &entry, op.event_at),
        )
        .unwrap();
        settle_item(l, Some(lease), item).await.unwrap();
    }
    op.id
}

fn request(amount: Option<&str>, evidence: Value) -> (ResolveRequest, Value) {
    let raw =
        json!({"verified_amount": amount, "not_executed": amount.is_none(), "evidence": evidence});
    (
        ResolveRequest {
            verified_amount: amount.map(str::to_owned),
            not_executed: amount.is_none(),
            evidence,
        },
        raw,
    )
}

async fn team_account(l: &Ledger) -> (rust_decimal::Decimal, rust_decimal::Decimal) {
    let row = sqlx::query!(
        r#"SELECT reserved, settled
             FROM budget_accounts WHERE scope_kind = 'team'"#
    )
    .fetch_one(&l.pool)
    .await
    .unwrap();
    (row.reserved, row.settled)
}

#[tokio::test]
async fn billing_admin_resolves_an_uncertain_operation_and_the_ledger_settles() {
    bounded(async {
        let l = Ledger::open("billing_ops_resolve", 2).await;
        let ops = admin(&l);
        let actor = billing_admin(&l);
        let op = operation(&l, true).await;
        assert_eq!(l.state(op).await, "uncertain");
        let (req, raw) = request(Some("0.20"), json!({"ticket": "BILL-1"}));
        let done = ops
            .resolve(&actor, &op.to_string(), req, "k1", &raw)
            .await
            .unwrap();
        assert!(!done.replayed);
        assert_eq!(done.body["state"], "settled");
        assert_eq!(done.body["amount"], "0.20");
        assert_eq!(l.state(op).await, "settled");
        let events = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events
                WHERE operation_id = $1 AND status = 'resolved'"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(events, 1, "one `resolved` spend event");
        let resolutions = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_resolutions WHERE operation_id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(resolutions, 1);
        assert_eq!(team_account(&l).await, (dec("0"), dec("0.20")));
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log
                WHERE action = 'billing.resolve' AND target_id = $1"#,
            op.to_string()
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(audited, 1);
        let seen = ops.get(&actor, &op.to_string()).await.unwrap();
        assert_eq!(seen.state, "settled");
        assert_eq!(seen.resolution.unwrap().decision, "settled");
    })
    .await;
}

#[tokio::test]
async fn resolve_of_a_non_uncertain_operation_is_409() {
    bounded(async {
        let l = Ledger::open("billing_ops_not_uncertain", 2).await;
        let ops = admin(&l);
        let actor = billing_admin(&l);
        let dispatched = operation(&l, false).await;
        let (req, raw) = request(Some("0.20"), json!({}));
        let refused = ops
            .resolve(&actor, &dispatched.to_string(), req, "k1", &raw)
            .await
            .unwrap_err();
        assert!(
            matches!(refused, AdminFailure::StateConflict { .. }),
            "{refused:?}"
        );
        assert_eq!(l.state(dispatched).await, "dispatched");
        // An operation that is already resolved is not uncertain any more either.
        let op = operation(&l, true).await;
        let (req, raw) = request(Some("0.20"), json!({}));
        ops.resolve(&actor, &op.to_string(), req, "k2", &raw)
            .await
            .unwrap();
        let (req, raw) = request(Some("0.30"), json!({}));
        let again = ops
            .resolve(&actor, &op.to_string(), req, "k3", &raw)
            .await
            .unwrap_err();
        assert!(
            matches!(again, AdminFailure::StateConflict { .. }),
            "{again:?}"
        );
    })
    .await;
}

#[tokio::test]
async fn not_executed_releases_the_reservation() {
    bounded(async {
        let l = Ledger::open("billing_ops_not_executed", 2).await;
        let ops = admin(&l);
        let actor = billing_admin(&l);
        let op = operation(&l, true).await;
        assert_eq!(
            team_account(&l).await.0,
            dec("0.50"),
            "held while uncertain"
        );
        let (req, raw) = request(None, json!({"note": "the provider never ran it"}));
        let done = ops
            .resolve(&actor, &op.to_string(), req, "k1", &raw)
            .await
            .unwrap();
        assert_eq!(done.body["decision"], "not_executed");
        assert_eq!(l.state(op).await, "cancelled");
        assert_eq!(team_account(&l).await, (dec("0"), dec("0")));
        let decision = sqlx::query_scalar!(
            "SELECT decision FROM billing_resolutions WHERE operation_id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(decision, "not_executed");
    })
    .await;
}

#[tokio::test]
async fn replay_with_the_same_key_never_settles_twice() {
    bounded(async {
        let l = Ledger::open("billing_ops_replay", 2).await;
        let ops = admin(&l);
        let actor = billing_admin(&l);
        let op = operation(&l, true).await;
        let (req, raw) = request(Some("0.20"), json!({"ticket": "BILL-1"}));
        let first = ops
            .resolve(&actor, &op.to_string(), req.clone(), "same", &raw)
            .await
            .unwrap();
        let second = ops
            .resolve(&actor, &op.to_string(), req, "same", &raw)
            .await
            .unwrap();
        assert!(second.replayed);
        assert_eq!(second.body, first.body);
        let (other, other_raw) = request(Some("9.00"), json!({"ticket": "BILL-2"}));
        let mismatch = ops
            .resolve(&actor, &op.to_string(), other, "same", &other_raw)
            .await
            .unwrap_err();
        assert_eq!(mismatch, AdminFailure::IdempotencyMismatch);
        let resolutions =
            sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_resolutions"#)
                .fetch_one(&l.pool)
                .await
                .unwrap();
        assert_eq!(resolutions, 1);
        let events = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE status = 'resolved'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(events, 1);
        assert_eq!(team_account(&l).await.1, dec("0.20"), "settled once");
    })
    .await;
}

#[tokio::test]
async fn evidence_secret_like_values_are_redacted_in_audit() {
    bounded(async {
        let l = Ledger::open("billing_ops_redaction", 2).await;
        let ops = admin(&l);
        let actor = billing_admin(&l);
        let op = operation(&l, true).await;
        let evidence = json!({
            "ticket": "BILL-1",
            "note": "customer pasted sk-abcdefghijklmnopqrstuvwxyz0123456789 in the chat",
            "api_key": "hunter2-hunter2-hunter2",
            "nested": {"password": "correct horse battery staple"}
        });
        let (req, raw) = request(Some("0.20"), evidence);
        ops.resolve(&actor, &op.to_string(), req, "k1", &raw)
            .await
            .unwrap();
        let stored = sqlx::query_scalar!(
            "SELECT evidence FROM billing_resolutions WHERE operation_id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        let audited = sqlx::query_scalar!(
            "SELECT details FROM audit_log WHERE action = 'billing.resolve' AND target_id = $1",
            op.to_string()
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        for text in [stored.to_string(), audited.to_string()] {
            assert!(
                !text.contains("abcdefghijklmnopqrstuvwxyz0123456789"),
                "{text}"
            );
            assert!(!text.contains("hunter2"), "{text}");
            assert!(!text.contains("battery"), "{text}");
            assert!(text.contains("BILL-1"), "non-secret evidence stays: {text}");
        }
        assert_eq!(stored["api_key"], "REDACTED");
        assert_eq!(stored["nested"]["password"], "REDACTED");
    })
    .await;
}

#[tokio::test]
async fn evidence_must_be_a_bounded_object_and_exactly_one_decision() {
    bounded(async {
        let l = Ledger::open("billing_ops_validation", 2).await;
        let ops = admin(&l);
        let actor = billing_admin(&l);
        let op = operation(&l, true).await;
        let invalid = |failure: AdminFailure| matches!(failure, AdminFailure::Validation { .. });
        let big = json!({"blob": "x".repeat(20_000)});
        for (req, raw) in [
            request(Some("0.20"), json!("not an object")),
            request(Some("0.20"), big),
            request(Some("-1"), json!({})),
            request(Some("abc"), json!({})),
        ] {
            let failure = ops
                .resolve(&actor, &op.to_string(), req, "kv", &raw)
                .await
                .unwrap_err();
            assert!(invalid(failure));
        }
        let both = ResolveRequest {
            verified_amount: Some("0.20".to_owned()),
            not_executed: true,
            evidence: json!({}),
        };
        let failure = ops
            .resolve(&actor, &op.to_string(), both, "kv2", &json!({}))
            .await
            .unwrap_err();
        assert!(invalid(failure));
        assert_eq!(l.state(op).await, "uncertain", "nothing was settled");
    })
    .await;
}

/// Makes every insert of a `billing.resolve` audit row fail, or lifts that again.
async fn audit_failure(l: &Ledger, on: bool) {
    if on {
        sqlx::query!(
            r#"DO $do$ BEGIN
                 EXECUTE 'CREATE FUNCTION fail_billing_resolve_audit() RETURNS trigger
                          LANGUAGE plpgsql AS $f$ BEGIN
                            IF NEW.action = ''billing.resolve'' THEN
                              RAISE EXCEPTION ''injected audit failure'';
                            END IF;
                            RETURN NEW;
                          END $f$';
                 EXECUTE 'CREATE TRIGGER fail_billing_resolve_audit BEFORE INSERT ON audit_log
                          FOR EACH ROW EXECUTE FUNCTION fail_billing_resolve_audit()';
               END $do$"#
        )
        .execute(&l.pool)
        .await
        .unwrap();
    } else {
        sqlx::query!(
            r#"DO $do$ BEGIN
                 EXECUTE 'DROP TRIGGER fail_billing_resolve_audit ON audit_log';
                 EXECUTE 'DROP FUNCTION fail_billing_resolve_audit()';
               END $do$"#
        )
        .execute(&l.pool)
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn failed_audit_write_rolls_the_settlement_back() {
    bounded(async {
        let l = Ledger::open("billing_ops_audit_atomic", 2).await;
        let ops = admin(&l);
        let actor = billing_admin(&l);
        let op = operation(&l, true).await;
        let (req, raw) = request(Some("0.20"), json!({"ticket": "BILL-1"}));
        audit_failure(&l, true).await;
        let failed = ops
            .resolve(&actor, &op.to_string(), req.clone(), "atomic", &raw)
            .await
            .unwrap_err();
        assert_eq!(failed, AdminFailure::Persistence);
        assert_eq!(
            l.state(op).await,
            "uncertain",
            "the operation was not settled"
        );
        assert_eq!(
            team_account(&l).await,
            (dec("0.50"), dec("0")),
            "the hold is kept"
        );
        let resolutions =
            sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_resolutions"#)
                .fetch_one(&l.pool)
                .await
                .unwrap();
        let events = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE status = 'resolved'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        let records = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM idempotency_keys WHERE key = 'atomic'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!((resolutions, events, records), (0, 0, 0));
        // The lifted failure lets the very same request through: its key was never consumed.
        audit_failure(&l, false).await;
        let done = ops
            .resolve(&actor, &op.to_string(), req, "atomic", &raw)
            .await
            .unwrap();
        assert!(!done.replayed);
        assert_eq!(l.state(op).await, "settled");
    })
    .await;
}

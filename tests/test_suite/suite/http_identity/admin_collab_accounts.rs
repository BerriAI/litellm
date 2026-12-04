//! The state the management samples of the account-bound routes need and no management route
//! makes: a personal provider credential and the membership that seals its token, an uncertain
//! ledger operation nobody works on, and a console session whose single sign-on provider asserted
//! the address verified. Each seed is real state in the real stores: the credential and the
//! membership are rows, the operation is admitted, dispatched and ended without evidence through
//! the ledger repository (its accounts, reservation and event come from there), the session is
//! the record a single sign-on login stores.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::billing::{Pricing, settle_item_for_end};
use litellm_domain::billing::{
    CallEnd, ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    CatalogVersionId, DeploymentId, InstanceId, ModelGroupId, OrgId, RequestId, TeamId, UserId,
};
use litellm_domain::limits::{Budget, BudgetPeriod, LimitScope, ScopeKind};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_redis::{KeySpace, RedisSessionStore};
use litellm_ports::billing::{
    AdmissionBatch, Attribution, BillingRepo, BudgetScope, OperationKey, OperationSpec,
    PeriodAnchor, SettlementBatch,
};
use litellm_ports::sessions::SessionStore;
use rust_decimal::Decimal;
use ulid::Ulid;

use super::admin_identity::AdminRig;
use super::admin_models::KEK;
use crate::app::admin::billing_import::ensure_current_partition;
use crate::infra_postgres::billing::gpt4o;

/// The account of the sample runner's default caller, the administrator of the fixture
/// organization (the runner signs it in under this address).
const BOSS_EMAIL: &str = "closure-oa@example.test";

/// The credential `admin_ops::FakeFlows` grants on the first poll.
const PERSONAL_CREDENTIAL: &str = "github-copilot";

fn failed(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// The id a step captured, as the type the seed needs it as.
fn captured<T: std::str::FromStr>(
    vars: &BTreeMap<String, String>,
    name: &str,
) -> Result<T, String> {
    vars.get(name)
        .ok_or_else(|| format!("`${{{name}}}` was never captured"))?
        .parse()
        .map_err(|_| format!("`${{{name}}}` is not an id of the kind the seed needs"))
}

/// Runs the seed `name` if this file owns it; `None` for any other name.
pub(super) async fn seed(
    rig: &AdminRig,
    name: &str,
    vars: &mut BTreeMap<String, String>,
) -> Option<Result<(), String>> {
    match name {
        "personal_connection" => Some(personal_connection(rig, vars).await),
        "uncertain_billing_operation" => Some(uncertain_billing_operation(rig, vars).await),
        "sso_verified_session" => Some(sso_verified_session(rig, vars).await),
        _ => None,
    }
}

async fn boss_user(rig: &AdminRig) -> Result<UserId, String> {
    let id = sqlx::query_scalar!(
        r#"SELECT id AS "id!" FROM users WHERE email = $1"#,
        BOSS_EMAIL
    )
    .fetch_one(&rig.base.pool)
    .await
    .map_err(failed)?;
    Ok(UserId::new(from_uuid(id)))
}

/// A per-user OAuth credential the device flow of the rig grants, and a team membership of the
/// sample runner's default caller (the team that seals a user's token is the team of one of the
/// user's memberships). Defines `${pc_credential_id}` (the audit target of a connection) and
/// `${pc_user}` (its actor).
async fn personal_connection(
    rig: &AdminRig,
    vars: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let pool = &rig.base.pool;
    let user = boss_user(rig).await?;
    let credential = Ulid::new();
    sqlx::query!(
        "INSERT INTO credentials (id, name, credential_kind, allowed_provider, ciphertext,
                                  wrapped_dek, kek_id, per_user_oauth)
         VALUES ($1, $2, 'oauth_device', 'github_copilot', '\\x00'::bytea, '\\x00'::bytea,
                 $3, true)",
        to_uuid(credential),
        PERSONAL_CREDENTIAL,
        KEK
    )
    .execute(pool)
    .await
    .map_err(failed)?;
    sqlx::query!(
        "INSERT INTO memberships (id, user_id, org_id, team_id, role)
         SELECT $1::uuid, $2::uuid, $3::uuid, $4::uuid, 'member'
          WHERE NOT EXISTS (SELECT 1 FROM memberships
                             WHERE user_id = $2::uuid AND team_id = $4::uuid)",
        to_uuid(Ulid::new()),
        to_uuid(user.ulid()),
        to_uuid(rig.base.org.ulid()),
        to_uuid(rig.base.team.ulid())
    )
    .execute(pool)
    .await
    .map_err(failed)?;
    vars.insert("pc_credential_id".to_owned(), credential.to_string());
    vars.insert("pc_user".to_owned(), user.to_string());
    Ok(())
}

/// A metered operation of the fixture team under the first sample catalog, admitted against a
/// team budget, dispatched to an instance that has no heartbeat, and ended without evidence: the
/// ledger makes it `uncertain` and keeps its reservation. Defines `${billing_op}`.
async fn uncertain_billing_operation(
    rig: &AdminRig,
    vars: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let pool = &rig.base.pool;
    let price = PriceVersion {
        catalog: captured::<CatalogVersionId>(vars, "catalog_first")?,
        overrides: OverridesRevision(0),
    };
    ensure_current_partition(pool).await;
    let group = ModelGroupId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO model_groups (id, name) VALUES ($1, $2)",
        to_uuid(group.ulid()),
        format!("samples-uncertain-{group}")
    )
    .execute(pool)
    .await
    .map_err(failed)?;
    let deployment = DeploymentId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, provider, endpoint, upstream_model)
         VALUES ($1, $2, 'openai', '{\"kind\":\"url\",\"base_url\":\"https://api.openai.com\"}'::jsonb, 'gpt-4o')",
        to_uuid(deployment.ulid()),
        to_uuid(group.ulid())
    )
    .execute(pool)
    .await
    .map_err(failed)?;

    let repo = PgBillingRepo::new(
        &rig.base.pools,
        BillingConfig {
            lease_ttl: Duration::from_secs(600),
            accrual_lookback_days: 7,
        },
        Arc::new(UlidGen),
    );
    let request = RequestId::from_ulid(Ulid::new());
    let bound = Money::new(Decimal::new(50, 2));
    let batch = AdmissionBatch {
        effects: Vec::new(),
        request_id: request,
        anchor: PeriodAnchor::Transaction,
        attribution: team_attribution(rig.base.org, rig.base.team),
        budgets: vec![BudgetScope {
            scope: LimitScope::owner(ScopeKind::Team, rig.base.team.ulid().to_string()),
            budget: Budget {
                hard_limit: Some(Money::new(Decimal::new(1000, 2))),
                soft_limit: None,
                period: BudgetPeriod::Month,
            },
            policy_version: 1,
        }],
        ops: vec![OperationSpec {
            priced_at: Timestamp::UNIX_EPOCH,
            key: OperationKey {
                request_id: request,
                attempt_index: 0,
                part_index: 0,
                slot: Slot::PRIMARY,
            },
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(group),
            deployment: Some(deployment),
            provider: Some("openai".to_owned()),
            captured_model: None,
            parent_resource: None,
            contract: SettlementContract::Metered,
            charge: ChargePolicy::Billable,
            bound: UpperBound {
                amount: bound,
                units: BTreeMap::new(),
                price_version: price,
            },
        }],
    };
    let admitted = repo.admit(batch).await.map_err(failed)?;
    let op = admitted
        .ops
        .first()
        .ok_or_else(|| "the admission returned no operation".to_owned())?;
    let lease = repo
        .dispatch(&[op.id], InstanceId::new(Ulid::new()))
        .await
        .map_err(failed)?
        .lease;
    let entry = gpt4o();
    let item = settle_item_for_end(
        op.id,
        CallEnd::NoEvidence,
        UsageDetail::Llm {
            requested_group: group,
            served_group: group,
            deployment,
            provider: "openai".to_owned(),
            captured_model: None,
            usage: Usage::default(),
            cache_hit: false,
        },
        &Pricing {
            prices: &entry.lowered.prices,
            adjustments: &entry.lowered.adjustments,
            ctx: PricingContext {
                at: op.event_at,
                explicit_cache: false,
                price_version: price,
            },
        },
    )
    .map_err(failed)?;
    repo.settle(SettlementBatch {
        effects: Vec::new(),
        release: Vec::new(),
        lease: Some(lease),
        items: vec![item],
    })
    .await
    .map_err(failed)?;
    let state = sqlx::query_scalar!(
        "SELECT state FROM billing_operations WHERE id = $1",
        to_uuid(op.id.ulid())
    )
    .fetch_one(pool)
    .await
    .map_err(failed)?;
    if state != "uncertain" {
        return Err(format!("the operation is `{state}`, not `uncertain`"));
    }
    vars.insert("billing_op".to_owned(), op.id.to_string());
    Ok(())
}

fn team_attribution(org: OrgId, team: TeamId) -> Attribution {
    Attribution {
        org,
        team,
        project: None,
        key: None,
        user: None,
        membership: None,
        end_user: None,
        tags: Vec::new(),
    }
}

/// The live sessions of the sample runner's default caller become sessions its single sign-on
/// provider asserted the caller's own address verified for: the record a single sign-on login
/// stores (`sso_verified_email`), written back under the same session hash. The invitation of the
/// same address is read from the delivery port: `${accept_token}` is its link token, and
/// `${accept_user}` the account that accepts.
async fn sso_verified_session(
    rig: &AdminRig,
    vars: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let user = boss_user(rig).await?;
    let link = rig.delivery.link_to(BOSS_EMAIL);
    let token = url::Url::parse(link.expose())
        .map_err(failed)?
        .query_pairs()
        .find(|(key, _)| key == "invite")
        .map(|(_, value)| value.into_owned())
        .ok_or_else(|| "the invitation link carries no token".to_owned())?;
    let store = RedisSessionStore::new(
        rig.base.client.clone(),
        KeySpace::new(rig.base.redis.prefix()),
    );
    let live = store.list_for_user(user).await.map_err(failed)?;
    if live.is_empty() {
        return Err(format!("the account {user} has no live session"));
    }
    for (hash, mut record) in live {
        record.sso_verified_email = Some(BOSS_EMAIL.to_owned());
        let remaining =
            Duration::try_from(record.absolute_expires_at.duration_since(Timestamp::now()))
                .map_err(failed)?;
        store
            .create(&hash, &record, remaining)
            .await
            .map_err(failed)?;
    }
    vars.insert("accept_token".to_owned(), token);
    vars.insert("accept_user".to_owned(), user.to_string());
    Ok(())
}

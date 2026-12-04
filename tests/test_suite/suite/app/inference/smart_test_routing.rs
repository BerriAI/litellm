//! A routing test (`POST /admin/v1/router-profiles/test-routing`, design §8.24.5) over the real
//! seat of the authenticator, the real tenancy rows and a complexity router with the local
//! heuristic: it answers where the request would go and leaves nothing behind. The pins of a
//! session store are written only by a call that follows the routing.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::auth::{AuthError, DryRunSeat, DryRunSeats};
use litellm_app::router::group_row;
use litellm_app::router::smart::admin::{RouterRoutingTest, RoutingTestQuery};
use litellm_app::router::smart::complexity::ComplexityStrategy;
use litellm_app::router::smart::hook::{SmartRequest, SmartRouting, SmartRuntime, SmartStrategy};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ModelGroupId, OrgId, RequestId, TeamId, UserId};
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::provider::Protocol;
use litellm_ports::smart_state::{AffinityEntry, SmartAffinity, SmartStateError};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::tenant::{GroupPolicy, ModelFixture, TenantFixture};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::rig::{Rig, STUB, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::app::auth::TestAuth;
use crate::support::bounded;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

/// A session store that holds nothing and counts the pins written to it.
#[derive(Default)]
struct CountingPins {
    writes: AtomicUsize,
}

impl SmartAffinity for CountingPins {
    fn get<'a>(
        &'a self,
        _: ModelGroupId,
        _: OrgId,
        _: &'a str,
        _: Duration,
    ) -> BoxFuture<'a, Result<Option<AffinityEntry>, SmartStateError>> {
        Box::pin(async { Ok(None) })
    }

    fn set<'a>(
        &'a self,
        _: ModelGroupId,
        _: OrgId,
        _: &'a str,
        _: &'a AffinityEntry,
        _: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async {
            self.writes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
    }
}

struct World {
    rig: Rig,
    router: ModelGroupId,
    pins: Arc<CountingPins>,
}

async fn open(case: &str) -> World {
    let mut rig = Rig::open(case, Setup::default()).await;
    for name in ["cheap", "mid"] {
        let group = rig
            .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), true)
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
    }
    let router = rig
        .smart_router_group_of(
            "auto",
            "complexity",
            json!({
                "tiers": {
                    "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "mid", "REASONING": "mid"
                },
                "session_affinity": true,
                "session_affinity_ttl_seconds": 600,
            }),
        )
        .await;
    rig.publish().await;
    let pins = Arc::new(CountingPins::default());
    rig.smart.set(Arc::new(
        SmartRuntime::new(BTreeMap::from([(
            RouterKind::Complexity,
            Arc::new(ComplexityStrategy::new()) as Arc<dyn SmartStrategy>,
        )]))
        .with_affinity(Arc::clone(&pins) as Arc<dyn SmartAffinity>),
    ));
    World { rig, router, pins }
}

fn platform_admin(user: UserId) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: user.to_string(),
    }
}

fn flow(world: &World) -> RouterRoutingTest<Arc<TestAuth>, PgTenancyRepo, UlidGen> {
    RouterRoutingTest::new(
        world.rig.stack.running.authenticator(),
        PgTenancyRepo::new(world.rig.pools()),
        Arc::clone(&world.rig.smart) as Arc<dyn SmartRouting>,
        UlidGen,
        TEST_TIMEOUT,
    )
}

fn hello() -> Value {
    json!({ "model": "auto", "messages": [{ "role": "user", "content": "hello" }] })
}

async fn decision(rig: &Rig) -> Value {
    sqlx::query!(
        r#"SELECT routing_decision AS "decision!" FROM spend_events
           WHERE kind = 'usage' AND origin = 'user'"#
    )
    .fetch_one(&rig.stack.fx.h.pool)
    .await
    .unwrap()
    .decision
}

async fn spend_rows(rig: &Rig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
        .fetch_one(&rig.stack.fx.h.pool)
        .await
        .unwrap()
}

#[tokio::test]
async fn a_routing_test_answers_where_the_request_goes_and_bills_and_baselines_nothing() {
    bounded(async {
        let world = open("inf_routing_test_answer").await;
        let fx = &world.rig.stack.fx;
        let actor = platform_admin(fx.owner);

        let reply = flow(&world)
            .test_routing(
                &actor,
                RoutingTestQuery {
                    router: "auto".to_owned(),
                    team: fx.team,
                    body: hello(),
                },
            )
            .await
            .unwrap();

        assert_eq!(reply["router"], "auto", "{reply}");
        assert_eq!(reply["routed_model"], "cheap", "{reply}");
        let decided = &reply["routing_decision"];
        assert_eq!(decided["router_type"], "complexity", "{reply}");
        assert_eq!(decided["cause"], "heuristic_scorer", "{reply}");
        assert_eq!(decided["tier"], "SIMPLE", "{reply}");
        assert!(decided["savings_baseline_model"].is_null(), "{reply}");
        assert!(
            decided["savings_baseline_deployment_id"].is_null(),
            "{reply}"
        );
        assert_eq!(
            spend_rows(&world.rig).await,
            0,
            "a routing test sends nothing to the target and the local heuristic makes no sub-call"
        );

        world.rig.call(hello(), &[]).await.unwrap();
        let sent = decision(&world.rig).await;
        assert!(
            sent["savings_baseline_model"].is_string(),
            "a routed call derives the baseline the test leaves out: {sent}"
        );
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_dry_run_routing_writes_no_session_pin_and_a_routed_call_does() {
    bounded(async {
        let world = open("inf_routing_test_pins").await;
        let snapshot = world.rig.services().snapshot.load();
        let principal = world.rig.principal().await;
        let router = group_row(&snapshot, &principal, world.router).expect("the router is granted");
        let body = hello();
        let cancel = CancellationToken::new();
        let route = |dry_run: bool| {
            world.rig.smart.route(SmartRequest {
                snapshot: &snapshot,
                principal: &principal,
                router,
                protocol: Protocol::Chat,
                caller_max_tokens: None,
                body: &body,
                tags: &[],
                session_id: Some("session-1"),
                headers: &[],
                request_id: RequestId::from_ulid(Ulid::new()),
                cancel: &cancel,
                deadline: Instant::now() + TEST_TIMEOUT,
                dry_run,
            })
        };

        let dry = route(true).await.unwrap();
        assert_eq!(dry.decision.tier.as_deref(), Some("SIMPLE"));
        assert_eq!(
            world.pins.writes.load(Ordering::SeqCst),
            0,
            "a dry run pins no session"
        );
        assert!(dry.decision.savings_baseline_model.is_none());

        let routed = route(false).await.unwrap();
        assert_eq!(
            world.pins.writes.load(Ordering::SeqCst),
            1,
            "the same request followed by a call pins the session"
        );
        assert!(routed.decision.savings_baseline_model.is_some());
        world.rig.close().await;
    })
    .await;
}

/// Gives the seat of the caller's own team whichever team is asked for, so a router of the
/// caller's organization is visible to a test run for a team of another organization, a state
/// the real seat never produces.
struct SeatOfTeam {
    inner: Arc<TestAuth>,
    team: TeamId,
}

impl DryRunSeats for SeatOfTeam {
    fn seat<'a>(
        &'a self,
        actor: &'a Actor,
        _: TeamId,
    ) -> BoxFuture<'a, Result<DryRunSeat, AuthError>> {
        self.inner.seat(actor, self.team)
    }
}

#[tokio::test]
async fn a_router_of_another_organization_than_the_teams_answers_not_found_before_it_routes() {
    bounded(async {
        let world = open("inf_routing_test_org_bind").await;
        let fx = &world.rig.stack.fx;
        let pool = &fx.h.pool;
        let profile = ModelFixture::router_profile(
            pool,
            Some(fx.org),
            "private-auto",
            "complexity",
            json!({"tiers": {
                "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "mid", "REASONING": "mid"
            }}),
        )
        .await
        .unwrap();
        ModelFixture::smart_router_group(pool, Some(fx.org), "private-auto", profile)
            .await
            .unwrap();
        world.rig.bump_org(fx.org).await;
        world.rig.publish().await;
        let foreign = TenantFixture::insert_org_team_key(pool).await.unwrap();
        let actor = platform_admin(fx.owner);
        let query = |router: &str| RoutingTestQuery {
            router: router.to_owned(),
            team: TeamId::new(foreign.team),
            body: hello(),
        };
        let flow = RouterRoutingTest::new(
            SeatOfTeam {
                inner: world.rig.stack.running.authenticator(),
                team: fx.team,
            },
            PgTenancyRepo::new(world.rig.pools()),
            Arc::clone(&world.rig.smart) as Arc<dyn SmartRouting>,
            UlidGen,
            TEST_TIMEOUT,
        );

        let refused = flow.test_routing(&actor, query("private-auto")).await;
        let global = flow.test_routing(&actor, query("auto")).await;

        assert_eq!(refused, Err(AdminFailure::NotFound), "{refused:?}");
        assert!(
            global.is_ok(),
            "a gateway-wide router has no organization to bind: {global:?}"
        );
        world.rig.close().await;
    })
    .await;
}

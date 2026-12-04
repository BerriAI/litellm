//! A routing test (`POST /admin/v1/router-profiles/test-routing`, design §8.24.5) over the real
//! seat of the authenticator, the real tenancy rows and a complexity router with the local
//! heuristic: it answers where the request would go and leaves nothing behind. The pins of a
//! session store are written only by a call that follows the routing.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use http::{Method, StatusCode};
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::router_profiles::routing_test_router;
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
use litellm_infra_postgres::ids::to_uuid;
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
use crate::http_identity::{Req, body_json, ctx, edge};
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

/// The tier table every router of these tests carries.
fn tiers() -> Value {
    json!({
        "tiers": { "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "mid", "REASONING": "mid" },
    })
}

fn acting(user: UserId, role: Role, scope: RoleScope) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: user.to_string(),
    }
}

/// What the routers of these tests are named, beside the visible gateway-wide `auto`.
struct Extra {
    /// Gateway-wide, not granted to the caller's organization.
    invisible: &'static str,
    /// Private to another organization.
    foreign: &'static str,
    /// Private to the caller's organization.
    own: &'static str,
    missing: &'static str,
    /// A visible group that is no router.
    not_a_router: &'static str,
    /// A second team of the caller's organization.
    other_team: TeamId,
    /// An organization that is not the caller's.
    other_org: OrgId,
}

async fn open_with_extra_routers(case: &str) -> (World, Extra) {
    let mut world = open(case).await;
    let rig = &mut world.rig;
    let other_org = rig.other_org().await;
    let own = rig.org();
    rig.smart_router_group_in(None, "hidden-auto", "complexity", tiers(), false)
        .await;
    rig.smart_router_group_in(
        Some(other_org),
        "foreign-auto",
        "complexity",
        tiers(),
        false,
    )
    .await;
    rig.smart_router_group_in(Some(own), "own-auto", "complexity", tiers(), false)
        .await;
    let other_team = TeamId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
        to_uuid(other_team.ulid()),
        to_uuid(own.ulid()),
        "second-team"
    )
    .execute(&rig.stack.fx.h.pool)
    .await
    .unwrap();
    rig.bump_org(other_org).await;
    rig.bump_org(own).await;
    rig.publish().await;
    (
        world,
        Extra {
            invisible: "hidden-auto",
            foreign: "foreign-auto",
            own: "own-auto",
            missing: "no-such-router",
            not_a_router: "cheap",
            other_team,
            other_org,
        },
    )
}

async fn try_router(
    world: &World,
    actor: &Actor,
    team: TeamId,
    router: &str,
) -> Result<Value, AdminFailure> {
    flow(world)
        .test_routing(
            actor,
            RoutingTestQuery {
                router: router.to_owned(),
                team,
                body: hello(),
            },
        )
        .await
}

#[tokio::test]
async fn an_invisible_router_answers_not_found_like_a_missing_router() {
    bounded(async {
        let (world, extra) = open_with_extra_routers("inf_routing_test_invisible").await;
        let fx = &world.rig.stack.fx;
        let callers = [
            platform_admin(fx.owner),
            acting(fx.owner, Role::OrgAdmin, RoleScope::Org(fx.org)),
            acting(fx.owner, Role::TeamAdmin, RoleScope::Team(fx.team)),
        ];
        for actor in &callers {
            let seen = try_router(&world, actor, fx.team, "auto").await;
            assert_eq!(
                seen.as_ref().map(|reply| reply["routed_model"].clone()),
                Ok(json!("cheap")),
                "the visible router resolves for {actor:?}: {seen:?}"
            );
            for name in [extra.missing, extra.invisible, extra.not_a_router] {
                assert_eq!(
                    try_router(&world, actor, fx.team, name).await,
                    Err(AdminFailure::NotFound),
                    "{name} is not a router the team can see, for {actor:?}"
                );
            }
        }
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn another_organizations_router_answers_not_found_like_a_missing_router() {
    bounded(async {
        let (world, extra) = open_with_extra_routers("inf_routing_test_foreign").await;
        let fx = &world.rig.stack.fx;
        let callers = [
            platform_admin(fx.owner),
            acting(fx.owner, Role::OrgAdmin, RoleScope::Org(fx.org)),
        ];
        for actor in &callers {
            let own = try_router(&world, actor, fx.team, extra.own)
                .await
                .expect("a router of the team's own organization resolves");
            assert_eq!(own["router"], extra.own, "{own}");
            assert_eq!(own["routed_model"], "cheap", "{own}");
            for name in [extra.missing, extra.foreign] {
                assert_eq!(
                    try_router(&world, actor, fx.team, name).await,
                    Err(AdminFailure::NotFound),
                    "{name} belongs to organization {} for {actor:?}",
                    extra.other_org
                );
            }
        }
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_team_admin_tests_in_its_own_team_and_is_refused_in_another_team_of_the_organization() {
    bounded(async {
        let (world, extra) = open_with_extra_routers("inf_routing_test_team_admin").await;
        let fx = &world.rig.stack.fx;
        let team_admin = acting(fx.owner, Role::TeamAdmin, RoleScope::Team(fx.team));

        let own = try_router(&world, &team_admin, fx.team, "auto")
            .await
            .expect("a team admin tests in its own team");
        assert_eq!(own["routed_model"], "cheap", "{own}");
        assert_eq!(
            try_router(&world, &team_admin, extra.other_team, "auto").await,
            Err(AdminFailure::Forbidden),
            "a team admin does not test in a team it does not administer"
        );
        let platform = try_router(&world, &platform_admin(fx.owner), extra.other_team, "auto")
            .await
            .expect("the other team can be tested by a caller who may act in it");
        assert_eq!(platform["routed_model"], "cheap", "{platform}");
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn members_viewers_and_another_organizations_admins_are_refused_before_the_router_is_resolved()
 {
    bounded(async {
        let (world, extra) = open_with_extra_routers("inf_routing_test_refused").await;
        let fx = &world.rig.stack.fx;
        let refused = [
            (
                "member",
                acting(fx.owner, Role::Member, RoleScope::Team(fx.team)),
            ),
            (
                "viewer",
                acting(fx.owner, Role::Viewer, RoleScope::Team(fx.team)),
            ),
            (
                "org admin of another organization",
                acting(fx.owner, Role::OrgAdmin, RoleScope::Org(extra.other_org)),
            ),
        ];
        for (label, actor) in &refused {
            for name in ["auto", extra.missing] {
                assert_eq!(
                    try_router(&world, actor, fx.team, name).await,
                    Err(AdminFailure::Forbidden),
                    "{label} asking for {name}: the refusal does not depend on the router"
                );
            }
        }
        let org_admin = acting(fx.owner, Role::OrgAdmin, RoleScope::Org(fx.org));
        assert!(
            try_router(&world, &org_admin, fx.team, "auto")
                .await
                .is_ok(),
            "the org admin of the team's organization tests"
        );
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
        let mut world = open("inf_routing_test_org_bind").await;
        let (org, owner, team) = {
            let fx = &world.rig.stack.fx;
            (fx.org, fx.owner, fx.team)
        };
        let pool = &world.rig.stack.fx.h.pool.clone();
        let profile = ModelFixture::router_profile(
            pool,
            Some(org),
            "private-auto",
            "complexity",
            json!({"tiers": {
                "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "mid", "REASONING": "mid"
            }}),
        )
        .await
        .unwrap();
        ModelFixture::smart_router_group(pool, Some(org), "private-auto", profile)
            .await
            .unwrap();
        world.rig.bump_org(org).await;
        world.rig.publish().await;
        let foreign = TenantFixture::insert_org_team_key(pool).await.unwrap();
        let actor = platform_admin(owner);
        let query = |router: &str| RoutingTestQuery {
            router: router.to_owned(),
            team: TeamId::new(foreign.team),
            body: hello(),
        };
        let flow = RouterRoutingTest::new(
            SeatOfTeam {
                inner: world.rig.stack.running.authenticator(),
                team: team,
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

const TEST_ROUTING: &str = "/admin/v1/router-profiles/test-routing";

#[derive(Clone)]
struct Fixed(Actor);

impl AdminAuthority for Fixed {
    async fn authenticate(&self, _: &http::request::Parts) -> Result<AdminCaller, AdminError> {
        Ok(AdminCaller {
            actor: self.0.clone(),
            ctx: ctx(),
        })
    }
}

async fn http_test(world: &World, actor: &Actor, team: TeamId, model: &str) -> (StatusCode, Value) {
    let app = routing_test_router(
        Fixed(actor.clone()),
        Arc::new(flow(world)),
        edge(&[], false, None),
    );
    let reply = Req::new(Method::POST, TEST_ROUTING)
        .json(&json!({ "model": model, "team_id": team.to_string(), "prompt": "hello" }))
        .send(&app)
        .await;
    (reply.status(), body_json(reply).await)
}

#[tokio::test]
async fn over_http_an_invisible_a_foreign_and_a_missing_router_answer_the_same_404() {
    bounded(async {
        let (world, extra) = open_with_extra_routers("inf_routing_test_http_not_found").await;
        let fx = &world.rig.stack.fx;
        let org_admin = acting(fx.owner, Role::OrgAdmin, RoleScope::Org(fx.org));

        let (status, seen) = http_test(&world, &org_admin, fx.team, "auto").await;
        assert_eq!(status, StatusCode::OK, "{seen}");
        assert_eq!(seen["routed_model"], "cheap", "{seen}");
        let (status, own) = http_test(&world, &org_admin, fx.team, extra.own).await;
        assert_eq!(status, StatusCode::OK, "{own}");
        assert_eq!(own["router"], extra.own, "{own}");

        let (status, missing) = http_test(&world, &org_admin, fx.team, extra.missing).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{missing}");
        assert_eq!(missing["error"]["code"], "not_found", "{missing}");
        for name in [extra.invisible, extra.foreign, extra.not_a_router] {
            let (status, body) = http_test(&world, &org_admin, fx.team, name).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{name}: {body}");
            assert_eq!(
                body, missing,
                "{name} reads exactly like a router that does not exist"
            );
        }
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn over_http_the_administrators_of_the_team_route_and_members_and_other_teams_are_refused() {
    bounded(async {
        let (world, extra) = open_with_extra_routers("inf_routing_test_http_authz").await;
        let fx = &world.rig.stack.fx;
        for (label, actor) in [
            ("platform admin", platform_admin(fx.owner)),
            (
                "org admin",
                acting(fx.owner, Role::OrgAdmin, RoleScope::Org(fx.org)),
            ),
            (
                "team admin of the team",
                acting(fx.owner, Role::TeamAdmin, RoleScope::Team(fx.team)),
            ),
        ] {
            let (status, body) = http_test(&world, &actor, fx.team, "auto").await;
            assert_eq!(status, StatusCode::OK, "{label}: {body}");
            assert_eq!(body["routed_model"], "cheap", "{label}: {body}");
        }
        for (label, actor, team) in [
            (
                "member",
                acting(fx.owner, Role::Member, RoleScope::Team(fx.team)),
                fx.team,
            ),
            (
                "viewer",
                acting(fx.owner, Role::Viewer, RoleScope::Team(fx.team)),
                fx.team,
            ),
            (
                "team admin of another team",
                acting(fx.owner, Role::TeamAdmin, RoleScope::Team(fx.team)),
                extra.other_team,
            ),
            (
                "org admin of another organization",
                acting(fx.owner, Role::OrgAdmin, RoleScope::Org(extra.other_org)),
                fx.team,
            ),
        ] {
            let (status, body) = http_test(&world, &actor, team, "auto").await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{label}: {body}");
            assert_eq!(body["error"]["code"], "forbidden", "{label}: {body}");
        }
        world.rig.close().await;
    })
    .await;
}

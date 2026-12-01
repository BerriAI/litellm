//! Memory storage, scoping and sealing (plan P9 Task 18, design §8.23.5) on the rig's real
//! PostgreSQL and the real team-sealed value path. The callers are the rig's principal and copies
//! of it that carry other users, teams, organizations and roles.

use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_app::UlidGen;
use litellm_app::auth::Principal;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::memory::{
    MemoryEdit, MemoryError, MemoryFlows, MemoryKeyFilter, MemoryListQuery, MemoryService,
    NewMemoryRequest,
};
use litellm_app::secrets::TeamSealer;
use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::ids::{OrgId, TeamId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::memories::PgMemoryRepo;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::secrets::KekId;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use sqlx::PgPool;
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::Rig;
use crate::support::bounded;

const CANARY: &str = "memory-canary-71c2";

type Sealer = TeamSealer<KeyRing, PgTeamDekRepo>;
type Svc = MemoryService<PgMemoryRepo, Sealer, UlidGen>;

struct Env {
    rig: Rig,
    svc: Svc,
    pool: PgPool,
    owner: Arc<Principal>,
}

async fn env(case: &str) -> Env {
    let mut rig = Rig::open(case, Setup::default()).await;
    rig.publish().await;
    let mut material = [0u8; 32];
    OsRng.fill_bytes(&mut material);
    let ring = KeyRing::from_material(
        KekId("responses-kek".to_owned()),
        SecretValue::new(STANDARD.encode(material)),
    )
    .unwrap();
    let sealer = TeamSealer::new(
        ring,
        PgTeamDekRepo::new(rig.pools()),
        rig.services().snapshot.clone(),
        Duration::from_secs(60),
        16,
    );
    let svc = MemoryService::new(PgMemoryRepo::new(rig.pools()), sealer, UlidGen);
    let inbound = rig.inbound(json!({}), &[]);
    let owner = rig
        .services()
        .auth
        .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
        .await
        .unwrap();
    let pool = rig.pg().clone();
    Env {
        rig,
        svc,
        pool,
        owner,
    }
}

async fn add_org(env: &Env, name: &str) -> OrgId {
    let id = OrgId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO organizations (id, name) VALUES ($1, $2)",
        to_uuid(id.ulid()),
        name
    )
    .execute(&env.pool)
    .await
    .unwrap();
    id
}

async fn add_team(env: &Env, org: OrgId, name: &str) -> TeamId {
    let id = TeamId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
        to_uuid(id.ulid()),
        to_uuid(org.ulid()),
        name
    )
    .execute(&env.pool)
    .await
    .unwrap();
    id
}

async fn add_user(env: &Env, name: &str, home: Option<OrgId>) -> UserId {
    let id = UserId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO users (id, email, home_org_id) VALUES ($1, $2, $3)",
        to_uuid(id.ulid()),
        format!("{name}@memory.example.test"),
        home.map(|org| to_uuid(org.ulid()))
    )
    .execute(&env.pool)
    .await
    .unwrap();
    id
}

fn who(env: &Env, user: UserId, team: TeamId, grants: Vec<RoleGrant>) -> Arc<Principal> {
    let mut principal = (*env.owner).clone();
    principal.user = Some(user);
    principal.team = team;
    principal.key = None;
    principal.subject.grants = grants;
    Arc::new(principal)
}

fn in_org(principal: Arc<Principal>, org: OrgId) -> Arc<Principal> {
    let mut moved = (*principal).clone();
    moved.org = org;
    Arc::new(moved)
}

fn grant(role: Role, scope: RoleScope) -> RoleGrant {
    RoleGrant { role, scope }
}

async fn member(env: &Env, name: &str, team: TeamId) -> Arc<Principal> {
    let user = add_user(env, name, Some(env.owner.org)).await;
    who(
        env,
        user,
        team,
        vec![grant(Role::Member, RoleScope::Team(team))],
    )
}

fn new_memory(key: &str, value: &str) -> NewMemoryRequest {
    NewMemoryRequest {
        key: key.to_owned(),
        value: value.to_owned(),
        metadata: None,
        user: None,
        team: None,
    }
}

fn edit(value: Option<&str>, metadata: Option<Value>) -> MemoryEdit {
    MemoryEdit {
        value: value.map(str::to_owned),
        metadata,
        user: None,
        team: None,
    }
}

fn everything() -> MemoryListQuery {
    MemoryListQuery {
        key: None,
        page: 1,
        page_size: 500,
    }
}

async fn keys(env: &Env, caller: &Principal, query: MemoryListQuery) -> Vec<String> {
    env.svc
        .list(caller, query)
        .await
        .unwrap()
        .memories
        .into_iter()
        .map(|memory| memory.key)
        .collect()
}

async fn sorted_keys(env: &Env, caller: &Principal) -> Vec<String> {
    let mut found = keys(env, caller, everything()).await;
    found.sort();
    found
}

struct Raw {
    cipher: Vec<u8>,
    dek: uuid::Uuid,
    owner_user: Option<uuid::Uuid>,
    owner_team: Option<uuid::Uuid>,
    version: i64,
}

async fn raw(env: &Env, key: &str) -> Raw {
    sqlx::query_as!(
        Raw,
        "SELECT value_ciphertext AS cipher, dek_team_id AS dek, user_id AS owner_user,
                team_id AS owner_team, version
           FROM memories WHERE org_id = $1 AND key = $2",
        to_uuid(env.owner.org.ulid()),
        key
    )
    .fetch_one(&env.pool)
    .await
    .unwrap()
}

async fn make_team_row(env: &Env, key: &str) {
    sqlx::query!(
        "UPDATE memories SET user_id = NULL WHERE org_id = $1 AND key = $2",
        to_uuid(env.owner.org.ulid()),
        key
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

async fn make_user_row(env: &Env, key: &str) {
    sqlx::query!(
        "UPDATE memories SET team_id = NULL WHERE org_id = $1 AND key = $2",
        to_uuid(env.owner.org.ulid()),
        key
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_memory_round_trips_with_its_value_sealed_at_rest() {
    bounded(async {
        let env = env("memory_roundtrip").await;
        let created = env
            .svc
            .create(
                &env.owner,
                NewMemoryRequest {
                    metadata: Some(json!({"tag": "notes"})),
                    ..new_memory("notes/a", CANARY)
                },
            )
            .await
            .unwrap();
        assert_eq!(created.version, 1);
        assert_eq!(created.value.expose(), CANARY);
        assert_eq!(created.user, env.owner.user);
        assert_eq!(created.team, Some(env.owner.team));
        assert_eq!(created.created_by, env.owner.user);
        let read = env.svc.get(&env.owner, "notes/a").await.unwrap();
        assert_eq!(read.id, created.id);
        assert_eq!(read.value.expose(), CANARY);
        assert_eq!(read.metadata, json!({"tag": "notes"}));

        let stored = raw(&env, "notes/a").await;
        assert!(
            !stored
                .cipher
                .windows(CANARY.len())
                .any(|window| window == CANARY.as_bytes()),
            "the value is ciphertext at rest"
        );
        assert!(stored.cipher.len() > CANARY.len());
        assert_eq!(stored.dek, to_uuid(env.owner.team.ulid()));
        assert_eq!(stored.owner_team, Some(to_uuid(env.owner.team.ulid())));
        assert_eq!(
            stored.owner_user,
            env.owner.user.map(|user| to_uuid(user.ulid()))
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn same_key_in_two_orgs_neither_conflicts_nor_leaks_existence_via_409() {
    bounded(async {
        let env = env("memory_two_orgs").await;
        let org_b = add_org(&env, "memory-org-b").await;
        let team_b = add_team(&env, org_b, "b-team").await;
        let user_b = add_user(&env, "b-user", Some(org_b)).await;
        let foreign = in_org(
            who(
                &env,
                user_b,
                team_b,
                vec![grant(Role::Member, RoleScope::Team(team_b))],
            ),
            org_b,
        );

        env.svc
            .create(&env.owner, new_memory("shared", "a-value"))
            .await
            .unwrap();
        let b = env
            .svc
            .create(&foreign, new_memory("shared", "b-value"))
            .await
            .unwrap();
        assert_eq!(b.value.expose(), "b-value");
        assert_eq!(
            env.svc
                .get(&env.owner, "shared")
                .await
                .unwrap()
                .value
                .expose(),
            "a-value"
        );

        env.svc
            .create(&env.owner, new_memory("only-in-a", "x"))
            .await
            .unwrap();
        assert_eq!(
            env.svc.get(&foreign, "only-in-a").await,
            Err(MemoryError::NotFound)
        );
        assert!(
            env.svc
                .create(&foreign, new_memory("only-in-a", "y"))
                .await
                .is_ok(),
            "another organization's key is not a conflict"
        );
        assert_eq!(
            env.svc
                .create(&env.owner, new_memory("shared", "again"))
                .await,
            Err(MemoryError::Conflict)
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn user_row_decrypts_with_the_recorded_dek_team_even_after_the_keys_team_changed() {
    bounded(async {
        let env = env("memory_dek_team").await;
        env.svc
            .create(&env.owner, new_memory("mine", CANARY))
            .await
            .unwrap();
        make_user_row(&env, "mine").await;
        let other_team = add_team(&env, env.owner.org, "moved-to").await;
        let moved = who(
            &env,
            env.owner.user.unwrap(),
            other_team,
            vec![grant(Role::Member, RoleScope::Team(other_team))],
        );
        let read = env.svc.get(&moved, "mine").await.unwrap();
        assert_eq!(read.value.expose(), CANARY);
        assert_eq!(read.team, None);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn member_reads_own_rows_and_own_team_rows_only() {
    bounded(async {
        let env = env("memory_member_reads").await;
        let team_a = env.owner.team;
        let team_b = add_team(&env, env.owner.org, "b").await;
        let u1 = member(&env, "u1", team_a).await;
        let u2 = member(&env, "u2", team_a).await;
        let u3 = member(&env, "u3", team_b).await;
        env.svc.create(&u1, new_memory("r1", "1")).await.unwrap();
        env.svc.create(&u3, new_memory("r3", "3")).await.unwrap();

        assert_eq!(env.svc.get(&u2, "r1").await.unwrap().value.expose(), "1");
        assert_eq!(env.svc.get(&u2, "r3").await, Err(MemoryError::NotFound));
        assert_eq!(env.svc.get(&u3, "r1").await, Err(MemoryError::NotFound));
        assert_eq!(sorted_keys(&env, &u2).await, vec!["r1".to_owned()]);
        assert_eq!(sorted_keys(&env, &u3).await, vec!["r3".to_owned()]);

        make_user_row(&env, "r1").await;
        assert_eq!(env.svc.get(&u2, "r1").await, Err(MemoryError::NotFound));
        assert_eq!(env.svc.get(&u1, "r1").await.unwrap().value.expose(), "1");

        let both = who(
            &env,
            u2.user.unwrap(),
            team_a,
            vec![
                grant(Role::Member, RoleScope::Team(team_a)),
                grant(Role::Viewer, RoleScope::Team(team_b)),
            ],
        );
        assert_eq!(sorted_keys(&env, &both).await, vec!["r3".to_owned()]);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn team_admin_reads_team_and_org_admin_reads_org() {
    bounded(async {
        let env = env("memory_admin_reads").await;
        let team_a = env.owner.team;
        let team_b = add_team(&env, env.owner.org, "b").await;
        let u1 = member(&env, "u1", team_a).await;
        let u3 = member(&env, "u3", team_b).await;
        env.svc.create(&u1, new_memory("a-row", "1")).await.unwrap();
        env.svc.create(&u3, new_memory("b-row", "3")).await.unwrap();
        env.svc.create(&u1, new_memory("solo", "s")).await.unwrap();
        make_user_row(&env, "solo").await;

        let team_admin = who(
            &env,
            add_user(&env, "ta", Some(env.owner.org)).await,
            team_a,
            vec![grant(Role::TeamAdmin, RoleScope::Team(team_a))],
        );
        assert_eq!(
            sorted_keys(&env, &team_admin).await,
            vec!["a-row".to_owned()]
        );

        let all = vec!["a-row".to_owned(), "b-row".to_owned(), "solo".to_owned()];
        let org_admin = who(
            &env,
            add_user(&env, "oa", Some(env.owner.org)).await,
            team_a,
            vec![grant(Role::OrgAdmin, RoleScope::Org(env.owner.org))],
        );
        assert_eq!(sorted_keys(&env, &org_admin).await, all);
        let platform_admin = who(
            &env,
            add_user(&env, "pa", None).await,
            team_a,
            vec![grant(Role::PlatformAdmin, RoleScope::Platform)],
        );
        assert_eq!(sorted_keys(&env, &platform_admin).await, all);

        let other_org = add_org(&env, "memory-other-admin").await;
        let elsewhere = in_org(
            who(
                &env,
                add_user(&env, "ob", None).await,
                team_a,
                vec![grant(Role::OrgAdmin, RoleScope::Org(other_org))],
            ),
            other_org,
        );
        assert!(sorted_keys(&env, &elsewhere).await.is_empty());
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cannot_create_a_row_for_another_user_or_a_foreign_team_403() {
    bounded(async {
        let env = env("memory_create_scope").await;
        let team_a = env.owner.team;
        let team_b = add_team(&env, env.owner.org, "b").await;
        let team_c = add_team(&env, env.owner.org, "c").await;
        let u1 = member(&env, "u1", team_a).await;
        let stranger = add_user(&env, "stranger", Some(env.owner.org)).await;

        let other_user = NewMemoryRequest {
            user: Some(stranger),
            ..new_memory("k1", "v")
        };
        assert_eq!(
            env.svc.create(&u1, other_user).await,
            Err(MemoryError::Forbidden)
        );
        let foreign_team = NewMemoryRequest {
            team: Some(team_b),
            ..new_memory("k2", "v")
        };
        assert_eq!(
            env.svc.create(&u1, foreign_team).await,
            Err(MemoryError::Forbidden)
        );
        let own_user = NewMemoryRequest {
            user: u1.user,
            ..new_memory("k3", "v")
        };
        assert!(env.svc.create(&u1, own_user).await.is_ok());

        let also_in_b = who(
            &env,
            u1.user.unwrap(),
            team_a,
            vec![
                grant(Role::Member, RoleScope::Team(team_a)),
                grant(Role::Member, RoleScope::Team(team_b)),
            ],
        );
        let in_b = NewMemoryRequest {
            team: Some(team_b),
            ..new_memory("k4", "v")
        };
        let stamped = env.svc.create(&also_in_b, in_b).await.unwrap();
        assert_eq!(stamped.team, Some(team_b));
        assert_eq!(raw(&env, "k4").await.dek, to_uuid(team_b.ulid()));

        let admin = who(
            &env,
            add_user(&env, "adm", Some(env.owner.org)).await,
            team_a,
            vec![grant(Role::OrgAdmin, RoleScope::Org(env.owner.org))],
        );
        let for_other = NewMemoryRequest {
            user: Some(stranger),
            team: Some(team_c),
            ..new_memory("k5", "v")
        };
        let made = env.svc.create(&admin, for_other).await.unwrap();
        assert_eq!((made.user, made.team), (Some(stranger), Some(team_c)));
        assert_eq!(made.created_by, admin.user);

        let org_b = add_org(&env, "memory-scope-b").await;
        let foreign_user = add_user(&env, "foreign", Some(org_b)).await;
        let team_of_b = add_team(&env, org_b, "bb").await;
        for request in [
            NewMemoryRequest {
                user: Some(foreign_user),
                ..new_memory("k6", "v")
            },
            NewMemoryRequest {
                team: Some(team_of_b),
                ..new_memory("k7", "v")
            },
        ] {
            assert_eq!(
                env.svc.create(&admin, request).await,
                Err(MemoryError::InvalidScope)
            );
        }
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn seeing_a_row_is_not_authority_to_change_it() {
    bounded(async {
        let env = env("memory_write_authority").await;
        let team_a = env.owner.team;
        let u1 = member(&env, "u1", team_a).await;
        let u2 = member(&env, "u2", team_a).await;
        env.svc.create(&u1, new_memory("r1", "1")).await.unwrap();

        assert_eq!(
            env.svc.upsert(&u2, "r1", edit(Some("hijack"), None)).await,
            Err(MemoryError::Forbidden)
        );
        assert_eq!(env.svc.delete(&u2, "r1").await, Err(MemoryError::Forbidden));
        assert_eq!(env.svc.get(&u1, "r1").await.unwrap().value.expose(), "1");

        make_team_row(&env, "r1").await;
        assert_eq!(
            env.svc.upsert(&u1, "r1", edit(Some("2"), None)).await,
            Err(MemoryError::Forbidden),
            "a pure team row is not its creator's"
        );
        let team_admin = who(
            &env,
            add_user(&env, "ta", Some(env.owner.org)).await,
            team_a,
            vec![grant(Role::TeamAdmin, RoleScope::Team(team_a))],
        );
        let changed = env
            .svc
            .upsert(&team_admin, "r1", edit(Some("2"), None))
            .await
            .unwrap();
        assert_eq!(changed.value.expose(), "2");
        assert_eq!(env.svc.delete(&u2, "r1").await, Err(MemoryError::Forbidden));
        env.svc.delete(&team_admin, "r1").await.unwrap();
        assert_eq!(env.svc.get(&u1, "r1").await, Err(MemoryError::NotFound));

        env.svc.create(&u1, new_memory("r2", "x")).await.unwrap();
        let org_admin = who(
            &env,
            add_user(&env, "oa", Some(env.owner.org)).await,
            team_a,
            vec![grant(Role::OrgAdmin, RoleScope::Org(env.owner.org))],
        );
        env.svc.delete(&org_admin, "r2").await.unwrap();

        env.svc.create(&u1, new_memory("r3", "y")).await.unwrap();
        assert!(env.svc.delete(&u1, "r3").await.is_ok());
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_row_of_another_org_or_an_invisible_one_is_404_on_delete_and_409_on_put() {
    bounded(async {
        let env = env("memory_foreign_row").await;
        let team_b = add_team(&env, env.owner.org, "b").await;
        let u3 = member(&env, "u3", team_b).await;
        env.svc
            .create(&env.owner, new_memory("r1", "1"))
            .await
            .unwrap();
        let org_b = add_org(&env, "memory-foreign-org").await;
        let team_of_b = add_team(&env, org_b, "bb").await;
        let foreign = in_org(
            who(
                &env,
                add_user(&env, "fb", Some(org_b)).await,
                team_of_b,
                vec![grant(Role::Member, RoleScope::Team(team_of_b))],
            ),
            org_b,
        );

        for stranger in [&foreign, &u3] {
            assert_eq!(
                env.svc.delete(stranger, "r1").await,
                Err(MemoryError::NotFound)
            );
        }
        assert_eq!(
            env.svc.upsert(&u3, "r1", edit(Some("x"), None)).await,
            Err(MemoryError::Conflict)
        );
        assert_eq!(
            env.svc.get(&env.owner, "r1").await.unwrap().value.expose(),
            "1",
            "nothing was changed or deleted"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_prefix_with_like_metacharacters_is_matched_literally() {
    bounded(async {
        let env = env("memory_like").await;
        for key in ["a%b", "a_b", "axb", "a\\b", "ab"] {
            env.svc
                .create(&env.owner, new_memory(key, "v"))
                .await
                .unwrap();
        }
        let prefixed = |prefix: &str| MemoryListQuery {
            key: Some(MemoryKeyFilter::Prefix(prefix.to_owned())),
            page: 1,
            page_size: 50,
        };
        for (prefix, expected) in [("a%", "a%b"), ("a_", "a_b"), ("a\\", "a\\b")] {
            assert_eq!(
                keys(&env, &env.owner, prefixed(prefix)).await,
                vec![expected.to_owned()],
                "{prefix}"
            );
        }
        let mut all = keys(&env, &env.owner, prefixed("a")).await;
        all.sort();
        assert_eq!(all.len(), 5);
        let exact = MemoryListQuery {
            key: Some(MemoryKeyFilter::Exact("a_b".to_owned())),
            page: 1,
            page_size: 50,
        };
        assert_eq!(keys(&env, &env.owner, exact).await, vec!["a_b".to_owned()]);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn search_matches_key_and_id_never_the_value() {
    bounded(async {
        let env = env("memory_search").await;
        let one = env
            .svc
            .create(&env.owner, new_memory("proj/alpha", "needle in the value"))
            .await
            .unwrap();
        env.svc
            .create(&env.owner, new_memory("proj/beta", "x"))
            .await
            .unwrap();
        env.svc
            .create(&env.owner, new_memory("other", "y"))
            .await
            .unwrap();
        let search = |text: &str| MemoryListQuery {
            key: Some(MemoryKeyFilter::Search(text.to_owned())),
            page: 1,
            page_size: 50,
        };
        assert!(keys(&env, &env.owner, search("needle")).await.is_empty());
        let mut by_key = keys(&env, &env.owner, search("proj/")).await;
        by_key.sort();
        assert_eq!(
            by_key,
            vec!["proj/alpha".to_owned(), "proj/beta".to_owned()]
        );
        assert_eq!(
            keys(&env, &env.owner, search(&one.id.to_string())).await,
            vec!["proj/alpha".to_owned()]
        );

        let org_b = add_org(&env, "memory-search-b").await;
        let team_b = add_team(&env, org_b, "bb").await;
        let foreign = in_org(
            who(
                &env,
                add_user(&env, "sb", Some(org_b)).await,
                team_b,
                vec![grant(Role::Member, RoleScope::Team(team_b))],
            ),
            org_b,
        );
        assert!(
            keys(&env, &foreign, search(&one.id.to_string()))
                .await
                .is_empty()
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pages_are_ordered_by_recent_update_and_bounded() {
    bounded(async {
        let env = env("memory_pages").await;
        for key in ["k1", "k2", "k3", "k4", "k5"] {
            env.svc
                .create(&env.owner, new_memory(key, "v"))
                .await
                .unwrap();
        }
        env.svc
            .upsert(&env.owner, "k2", edit(Some("w"), None))
            .await
            .unwrap();
        let page = |page: u64, page_size: u64| MemoryListQuery {
            key: None,
            page,
            page_size,
        };
        let first = env.svc.list(&env.owner, page(1, 2)).await.unwrap();
        assert_eq!(first.total, 5);
        let names = |listing: &litellm_app::platform::memory::MemoryListing| {
            listing
                .memories
                .iter()
                .map(|memory| memory.key.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&first), vec!["k2".to_owned(), "k5".to_owned()]);
        let second = env.svc.list(&env.owner, page(2, 2)).await.unwrap();
        assert_eq!(names(&second), vec!["k4".to_owned(), "k3".to_owned()]);
        let last = env.svc.list(&env.owner, page(3, 2)).await.unwrap();
        assert_eq!(names(&last), vec!["k1".to_owned()]);
        assert!(
            env.svc
                .list(&env.owner, page(4, 2))
                .await
                .unwrap()
                .memories
                .is_empty()
        );

        for (number, size) in [(0, 10), (1, 0), (1, 501)] {
            assert_eq!(
                env.svc.list(&env.owner, page(number, size)).await,
                Err(MemoryError::InvalidPage),
                "page {number} size {size}"
            );
        }
        assert!(env.svc.list(&env.owner, page(1, 500)).await.is_ok());
        assert_eq!(
            env.svc.list(&env.owner, page(u64::MAX, 500)).await,
            Err(MemoryError::InvalidPage),
            "a page whose offset overflows is refused, not wrapped"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn put_is_upsert_and_bumps_version() {
    bounded(async {
        let env = env("memory_upsert").await;
        assert_eq!(
            env.svc.upsert(&env.owner, "k", edit(None, None)).await,
            Err(MemoryError::EmptyUpdate)
        );
        assert_eq!(
            env.svc
                .upsert(&env.owner, "k", edit(None, Some(json!({"a": 1}))))
                .await,
            Err(MemoryError::MissingValue),
            "a new row needs a value"
        );
        let created = env
            .svc
            .upsert(&env.owner, "k", edit(Some("one"), Some(json!({"a": 1}))))
            .await
            .unwrap();
        assert_eq!((created.version, created.value.expose()), (1, "one"));
        let second = env
            .svc
            .upsert(&env.owner, "k", edit(Some("two"), None))
            .await
            .unwrap();
        assert_eq!(second.id, created.id);
        assert_eq!((second.version, second.value.expose()), (2, "two"));
        assert_eq!(
            second.metadata,
            json!({"a": 1}),
            "an absent metadata is kept"
        );
        let meta_only = env
            .svc
            .upsert(&env.owner, "k", edit(None, Some(json!(["x"]))))
            .await
            .unwrap();
        assert_eq!((meta_only.version, meta_only.value.expose()), (3, "two"));
        assert_eq!(meta_only.metadata, json!(["x"]));
        let cleared = env
            .svc
            .upsert(&env.owner, "k", edit(None, Some(Value::Null)))
            .await
            .unwrap();
        assert_eq!(cleared.metadata, Value::Null);
        assert_eq!(
            env.svc.get(&env.owner, "k").await.unwrap().metadata,
            Value::Null
        );
        assert!(second.updated_at >= created.updated_at);
        assert_eq!(raw(&env, "k").await.version, 4);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_puts_of_a_new_key_all_succeed_on_one_row() {
    bounded(async {
        let env = env("memory_upsert_race").await;
        let attempts: Vec<_> = (0..16)
            .map(|n| {
                let value = format!("v{n}");
                let env = &env;
                async move {
                    env.svc
                        .upsert(&env.owner, "raced", edit(Some(&value), None))
                        .await
                }
            })
            .collect();
        let results = futures_util::future::join_all(attempts).await;
        assert!(results.iter().all(Result::is_ok), "{results:?}");
        assert_eq!(raw(&env, "raced").await.version, 16);
        assert_eq!(
            sorted_keys(&env, &env.owner).await,
            vec!["raced".to_owned()]
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn keys_values_and_metadata_have_bounds() {
    bounded(async {
        let env = env("memory_bounds").await;
        for key in ["", "has\ncontrol", &"k".repeat(1025)] {
            assert_eq!(
                env.svc.create(&env.owner, new_memory(key, "v")).await,
                Err(MemoryError::InvalidKey),
                "{key:?}"
            );
        }
        assert!(
            env.svc
                .create(&env.owner, new_memory(&"k".repeat(1024), ""))
                .await
                .is_ok(),
            "the longest key and an empty value are fine"
        );
        let big = "v".repeat(1024 * 1024 + 1);
        assert_eq!(
            env.svc.create(&env.owner, new_memory("big", &big)).await,
            Err(MemoryError::TooLarge)
        );
        assert!(
            env.svc
                .create(&env.owner, new_memory("edge", &big[..1024 * 1024]))
                .await
                .is_ok()
        );
        let heavy_metadata = NewMemoryRequest {
            metadata: Some(json!({"blob": "m".repeat(64 * 1024)})),
            ..new_memory("meta", "v")
        };
        assert_eq!(
            env.svc.create(&env.owner, heavy_metadata).await,
            Err(MemoryError::TooLarge)
        );
        assert_eq!(
            env.svc
                .upsert(&env.owner, "edge", edit(Some(&big), None))
                .await,
            Err(MemoryError::TooLarge)
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_value_moved_to_another_row_fails_authentication() {
    bounded(async {
        let env = env("memory_swapped").await;
        env.svc
            .create(&env.owner, new_memory("first", "one"))
            .await
            .unwrap();
        env.svc
            .create(&env.owner, new_memory("second", "two"))
            .await
            .unwrap();
        let first = raw(&env, "first").await.cipher;
        let second = raw(&env, "second").await.cipher;
        for (key, cipher) in [("first", second), ("second", first)] {
            sqlx::query!(
                "UPDATE memories SET value_ciphertext = $3 WHERE org_id = $1 AND key = $2",
                to_uuid(env.owner.org.ulid()),
                key,
                cipher
            )
            .execute(&env.pool)
            .await
            .unwrap();
        }
        assert_eq!(
            env.svc.get(&env.owner, "first").await,
            Err(MemoryError::Unavailable)
        );
        assert_eq!(
            env.svc.list(&env.owner, everything()).await,
            Err(MemoryError::Unavailable),
            "a listing never hides a row it cannot open"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn memory_values_never_reach_logs_or_audit_details() {
    bounded(async {
        let env = env("memory_no_leak").await;
        let created = env
            .svc
            .create(&env.owner, new_memory("k", CANARY))
            .await
            .unwrap();
        env.svc
            .upsert(&env.owner, "k", edit(Some(CANARY), None))
            .await
            .unwrap();
        assert!(!format!("{created:?}").contains(CANARY));
        env.svc.delete(&env.owner, "k").await.unwrap();

        let audit = sqlx::query_scalar!(
            r#"SELECT action || ' ' || target_kind || ' ' || target_id || ' ' || details::text AS "line!"
                 FROM audit_log WHERE target_kind = 'memory' ORDER BY at"#
        )
        .fetch_all(&env.pool)
        .await
        .unwrap();
        assert_eq!(audit.len(), 3);
        assert!(audit[0].starts_with("memory.create memory "));
        assert!(audit[1].starts_with("memory.update memory "));
        assert!(audit[2].starts_with("memory.delete memory "));
        let outbox = sqlx::query_scalar!(
            r#"SELECT metadata::text AS "metadata!" FROM event_outbox WHERE kind = 'admin_audit'
                  AND metadata ->> 'target_kind' = 'memory'"#
        )
        .fetch_all(&env.pool)
        .await
        .unwrap();
        assert_eq!(outbox.len(), 3);
        for text in audit.iter().chain(&outbox) {
            assert!(!text.contains(CANARY), "{text}");
        }
        env.rig.close().await;
    })
    .await;
}

#[test]
fn memory_endpoints_add_no_hook_to_the_inference_pipeline() {
    let root = litellm_test_suite::workspace_root();
    let mut stack = vec![root.join("crates/app/src/inference")];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let source = std::fs::read_to_string(&path).unwrap();
                assert!(
                    !source.contains("platform::memory") && !source.contains("MemoryRepo"),
                    "{}",
                    path.display()
                );
            }
        }
    }
}

/// A sealer whose team key is not wrapped by the active KEK.
struct StaleSealer;

impl litellm_ports::blob::ChunkSealer for StaleSealer {
    fn seal<'a>(
        &'a self,
        _: TeamId,
        _: &'a [u8],
        _: &'a [u8],
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>>
    {
        Box::pin(async { Err(litellm_ports::blob::SealFailure::StaleKek) })
    }

    fn open<'a>(
        &'a self,
        _: TeamId,
        _: &'a [u8],
        _: &'a [u8],
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>>
    {
        Box::pin(async { Err(litellm_ports::blob::SealFailure::StaleKek) })
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stale_kek_while_sealing_a_value_is_kek_rotating_and_stores_nothing() {
    bounded(async {
        let env = env("memory_stale_kek").await;
        let svc = MemoryService::new(PgMemoryRepo::new(env.rig.pools()), StaleSealer, UlidGen);
        let refused = svc.create(&env.owner, new_memory("notes/a", CANARY)).await;
        assert_eq!(refused.map(|_| ()), Err(MemoryError::KekRotating));
        let stored = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM memories"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(stored, 0);
    })
    .await;
}

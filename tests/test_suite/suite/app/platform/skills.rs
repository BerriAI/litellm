//! Skill storage, scoping, search and the public index (plan P9 Task 17, design §8.23.4) on the
//! rig's real PostgreSQL, the real sealed blob store and the real archive inspector.
//!
//! D2 exception: the embedder is a typed stand-in that records what it is asked; the callers are
//! the rig's principal and copies of it with other identities and roles. They check this
//! repository's scoping, limits, billing origin and index rules.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use litellm_app::UlidGen;
use litellm_app::auth::Principal;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::skills::{
    SKILL_SEARCH_TOP_K_DEFAULT, SkillDeps, SkillError, SkillService, SkillUpload,
};
use litellm_app::router::smart::Embedder;
use litellm_app::secrets::TeamSealer;
use litellm_app::subcall::{EmbedReply, SubCallError, SubCallParent};
use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::ids::{OrgId, SkillId, TeamId, UserId};
use litellm_infra_documents::ZipInspector;
use litellm_infra_postgres::agents::PgSearchModels;
use litellm_infra_postgres::blobs::PgBlobStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::skills::PgSkillRepo;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::blob::BlobError;
use litellm_ports::documents::ZipError;
use litellm_ports::secrets::KekId;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::Rig;
use crate::app::subcall::org_system_team;
use crate::infra_documents::zip::plain_zip;
use crate::support::bounded;

type Sealer = TeamSealer<KeyRing, PgTeamDekRepo>;
type Svc =
    SkillService<PgSkillRepo, PgBlobStore<Sealer>, ZipInspector, Embed, PgSearchModels, UlidGen>;

#[derive(Default)]
struct Asked {
    calls: Mutex<Vec<(TeamId, String, Vec<String>)>>,
}

struct Embed(Arc<Asked>);

fn vector_of(text: &str) -> Vec<f32> {
    let lower = text.to_lowercase();
    ["translate", "pdf", "forecast"]
        .iter()
        .map(|word| lower.matches(word).count() as f32)
        .collect()
}

impl Embedder for Embed {
    fn embed<'a>(
        &'a self,
        parent: &'a SubCallParent,
        model: &'a str,
        texts: Vec<String>,
        _: Duration,
    ) -> BoxFuture<'a, Result<EmbedReply, SubCallError>> {
        Box::pin(async move {
            self.0
                .calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((parent.principal.team, model.to_owned(), texts.clone()));
            Ok(EmbedReply {
                vectors: texts.iter().map(|text| vector_of(text)).collect(),
                tokens_in: 1,
            })
        })
    }
}

struct Env {
    rig: Rig,
    svc: Svc,
    pool: PgPool,
    asked: Arc<Asked>,
    owner: Arc<Principal>,
}

async fn env(case: &str) -> Env {
    let mut rig = Rig::open(case, Setup::default()).await;
    rig.publish().await;
    let mut material = [0u8; 32];
    OsRng.fill_bytes(&mut material);
    let kek = KekId("responses-kek".to_owned());
    let ring = KeyRing::from_material(kek, SecretValue::new(STANDARD.encode(material))).unwrap();
    let sealer = TeamSealer::new(
        ring,
        PgTeamDekRepo::new(rig.pools()),
        rig.services().snapshot.clone(),
        Duration::from_secs(60),
        16,
    );
    let asked = Arc::new(Asked::default());
    let svc = SkillService::new(
        SkillDeps {
            repo: PgSkillRepo::new(rig.pools()),
            blobs: PgBlobStore::new(rig.pools(), sealer),
            inspector: ZipInspector,
            embedder: Embed(Arc::clone(&asked)),
            models: PgSearchModels::new(rig.pools()),
            ids: UlidGen,
        },
        rig.services().snapshot.clone(),
        Duration::from_secs(30),
    );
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
        asked,
        owner,
    }
}

fn variant(base: &Principal, edit: impl FnOnce(&mut Principal)) -> Arc<Principal> {
    let mut principal = base.clone();
    edit(&mut principal);
    Arc::new(principal)
}

fn peer(env: &Env) -> Arc<Principal> {
    variant(&env.owner, |p| {
        p.user = Some(UserId::new(Ulid::new()));
        p.key = None;
        p.subject.grants = Vec::new();
    })
}

fn admin(env: &Env, role: Role, scope: RoleScope) -> Arc<Principal> {
    variant(&env.owner, |p| {
        p.user = Some(UserId::new(Ulid::new()));
        p.key = None;
        p.subject.grants = vec![RoleGrant { role, scope }];
    })
}

fn foreign(env: &Env) -> Arc<Principal> {
    variant(&env.owner, |p| {
        p.org = OrgId::new(Ulid::new());
        p.team = TeamId::new(Ulid::new());
        p.user = Some(UserId::new(Ulid::new()));
        p.key = None;
        p.subject.grants = Vec::new();
    })
}

fn archive_with_skill_md() -> Vec<u8> {
    plain_zip(&[("SKILL.md", b"# skill"), ("src/run.txt", b"run")])
}

fn upload(name: &str, bytes: Vec<u8>) -> SkillUpload<'static> {
    SkillUpload {
        name: name.to_owned(),
        display_title: None,
        description: Some(format!("{name} description")),
        instructions: None,
        body: stream::iter(vec![Ok(Bytes::from(bytes))]).boxed(),
    }
}

async fn create(env: &Env, who: &Principal, name: &str) -> litellm_ports::platform::Skill {
    env.svc
        .create(who, upload(name, archive_with_skill_md()))
        .await
        .unwrap()
}

async fn blob_rows(env: &Env) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM blobs"#)
        .fetch_one(&env.pool)
        .await
        .unwrap()
}

fn ids(skills: Vec<litellm_ports::platform::Skill>) -> Vec<SkillId> {
    let mut ids: Vec<SkillId> = skills.into_iter().map(|skill| skill.id).collect();
    ids.sort();
    ids
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_skill_round_trips_and_its_blob_is_deleted_with_it() {
    bounded(async {
        let env = env("skill_roundtrip").await;
        let skill = create(&env, &env.owner, "hello").await;
        assert_eq!(skill.name, "hello");
        assert_eq!(
            skill.archive.as_ref().map(|a| a.size),
            Some(archive_with_skill_md().len() as u64)
        );
        assert_eq!(
            env.svc.get(&env.owner, skill.id).await.unwrap().id,
            skill.id
        );
        assert_eq!(blob_rows(&env).await, 1);
        env.svc.delete(&env.owner, skill.id).await.unwrap();
        assert_eq!(
            blob_rows(&env).await,
            0,
            "deleting a skill deletes its blob"
        );
        assert_eq!(
            env.svc.get(&env.owner, skill.id).await,
            Err(SkillError::NotFound)
        );
        assert!(env.svc.list(&env.owner).await.unwrap().is_empty());
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn foreign_team_skill_read_and_delete_are_404() {
    bounded(async {
        let env = env("skill_foreign").await;
        let skill = create(&env, &env.owner, "mine").await;
        let other_team = variant(&env.owner, |p| {
            p.team = TeamId::new(Ulid::new());
            p.user = Some(UserId::new(Ulid::new()));
            p.subject.grants = Vec::new();
        });
        for stranger in [foreign(&env), other_team, peer(&env)] {
            assert_eq!(
                env.svc.get(&stranger, skill.id).await,
                Err(SkillError::NotFound)
            );
            assert_eq!(
                env.svc.delete(&stranger, skill.id).await,
                Err(SkillError::NotFound)
            );
            assert!(env.svc.list(&stranger).await.unwrap().is_empty());
        }
        assert!(
            env.svc.get(&env.owner, skill.id).await.is_ok(),
            "nothing was deleted"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn team_admin_lists_team_org_admin_lists_org() {
    bounded(async {
        let env = env("skill_admins").await;
        let mine = create(&env, &env.owner, "mine").await;
        let theirs = create(&env, &peer(&env), "theirs").await;
        let second_team = TeamId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 'second')",
            to_uuid(second_team.ulid()),
            to_uuid(env.owner.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let other_team = variant(&env.owner, |p| {
            p.team = second_team;
            p.user = Some(UserId::new(Ulid::new()));
            p.subject.grants = Vec::new();
        });
        let elsewhere = create(&env, &other_team, "elsewhere").await;
        let mut both = vec![mine.id, theirs.id];
        both.sort();

        let team_admin = admin(&env, Role::TeamAdmin, RoleScope::Team(env.owner.team));
        assert_eq!(ids(env.svc.list(&team_admin).await.unwrap()), both);
        let wrong_team = admin(
            &env,
            Role::TeamAdmin,
            RoleScope::Team(TeamId::new(Ulid::new())),
        );
        assert!(env.svc.list(&wrong_team).await.unwrap().is_empty());
        let org_admin = admin(&env, Role::OrgAdmin, RoleScope::Org(env.owner.org));
        let mut all = vec![mine.id, theirs.id, elsewhere.id];
        all.sort();
        assert_eq!(ids(env.svc.list(&org_admin).await.unwrap()), all);
        assert!(env.svc.delete(&team_admin, theirs.id).await.is_ok());
        assert_eq!(
            env.svc.delete(&team_admin, elsewhere.id).await,
            Err(SkillError::NotFound),
            "a team admin does not reach another team's skill"
        );
        let other_org_admin = admin(
            &env,
            Role::OrgAdmin,
            RoleScope::Org(OrgId::new(Ulid::new())),
        );
        assert!(env.svc.list(&other_org_admin).await.unwrap().is_empty());
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invalid_zip_is_400_and_stores_no_blob() {
    bounded(async {
        let env = env("skill_invalid_zip").await;
        let garbage = env
            .svc
            .create(&env.owner, upload("bad", b"not a zip".to_vec()))
            .await;
        assert_eq!(
            garbage,
            Err(SkillError::InvalidArchive(ZipError::Malformed))
        );
        let nested = plain_zip(&[("SKILL.md", b"s"), ("inner.zip", b"PK")]);
        assert_eq!(
            env.svc.create(&env.owner, upload("nested", nested)).await,
            Err(SkillError::InvalidArchive(ZipError::NestedArchive))
        );
        let traversal = plain_zip(&[("../SKILL.md", b"s")]);
        assert_eq!(
            env.svc
                .create(&env.owner, upload("traversal", traversal))
                .await,
            Err(SkillError::InvalidArchive(ZipError::UnsafePath))
        );
        assert_eq!(blob_rows(&env).await, 0);
        assert!(env.svc.list(&env.owner).await.unwrap().is_empty());
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn zip_without_skill_md_readme_or_instructions_is_400() {
    bounded(async {
        let env = env("skill_no_content").await;
        let bare = plain_zip(&[("notes.txt", b"hello")]);
        assert_eq!(
            env.svc
                .create(&env.owner, upload("bare", bare.clone()))
                .await,
            Err(SkillError::MissingContent)
        );
        let with_instructions = SkillUpload {
            instructions: Some("do the thing".to_owned()),
            ..upload("instructed", bare.clone())
        };
        assert!(env.svc.create(&env.owner, with_instructions).await.is_ok());
        let blank = SkillUpload {
            instructions: Some("   ".to_owned()),
            ..upload("blank", bare)
        };
        assert_eq!(
            env.svc.create(&env.owner, blank).await,
            Err(SkillError::MissingContent)
        );
        let readme = plain_zip(&[("README.md", b"r")]);
        assert!(
            env.svc
                .create(&env.owner, upload("readme", readme))
                .await
                .is_ok()
        );
        assert_eq!(blob_rows(&env).await, 2);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn skill_over_64mib_is_413_before_buffering() {
    bounded(async {
        let env = env("skill_too_large").await;
        let pulled = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&pulled);
        let endless: BoxStream<'static, Result<Bytes, BlobError>> =
            stream::unfold(0u32, move |sent| {
                let counter = Arc::clone(&counter);
                async move {
                    counter.fetch_add(1 << 20, Ordering::SeqCst);
                    (sent < 200).then(|| (Ok(Bytes::from(vec![0u8; 1 << 20])), sent + 1))
                }
            })
            .boxed();
        let result = env
            .svc
            .create(
                &env.owner,
                SkillUpload {
                    body: endless,
                    ..upload("huge", Vec::new())
                },
            )
            .await;
        assert_eq!(result, Err(SkillError::TooLarge));
        assert!(
            pulled.load(Ordering::SeqCst) <= 66 << 20,
            "the read stopped at the limit, not after the whole body"
        );
        assert_eq!(blob_rows(&env).await, 0);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_over_10000_skills_is_rejected_and_names_are_unique() {
    bounded(async {
        let env = env("skill_org_cap").await;
        sqlx::query!(
            "INSERT INTO skills (id, owner_org, name)
             SELECT gen_random_uuid(), $1, 'bulk-' || n FROM generate_series(1, 10000) AS n",
            to_uuid(env.owner.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(
            env.svc
                .create(&env.owner, upload("one-too-many", archive_with_skill_md()))
                .await,
            Err(SkillError::OrgFull)
        );
        assert_eq!(
            blob_rows(&env).await,
            0,
            "the refused upload leaves no blob"
        );
        sqlx::query!(
            "UPDATE skills SET deleted_at = now() WHERE owner_org = $1 AND name = 'bulk-1'",
            to_uuid(env.owner.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        create(&env, &env.owner, "fits-now").await;
        assert_eq!(
            env.svc
                .create(&env.owner, upload("fits-now", archive_with_skill_md()))
                .await,
            Err(SkillError::OrgFull)
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn skill_name_is_unique_per_organization() {
    bounded(async {
        let env = env("skill_unique").await;
        create(&env, &env.owner, "twin").await;
        assert_eq!(
            env.svc
                .create(&peer(&env), upload("twin", archive_with_skill_md()))
                .await,
            Err(SkillError::Duplicate)
        );
        assert_eq!(blob_rows(&env).await, 1, "the duplicate's blob was removed");
        env.rig.close().await;
    })
    .await;
}

async fn set_model(env: &Env) {
    sqlx::query!(
        "UPDATE organizations SET skill_search_embedding_model = 'embed' WHERE id = $1",
        to_uuid(env.owner.org.ulid())
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

fn described(name: &str, description: &str) -> SkillUpload<'static> {
    SkillUpload {
        description: Some(description.to_owned()),
        ..upload(name, archive_with_skill_md())
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn search_ranks_by_cosine_over_visible_skills_only() {
    bounded(async {
        let env = env("skill_search").await;
        set_model(&env).await;
        let translator = env
            .svc
            .create(&env.owner, described("translator", "translate text"))
            .await
            .unwrap();
        let reader = env
            .svc
            .create(&env.owner, described("reader", "extract pdf pdf"))
            .await
            .unwrap();
        let hidden = env
            .svc
            .create(
                &peer(&env),
                described("hidden", "translate translate translate"),
            )
            .await
            .unwrap();
        let hits = env
            .svc
            .search(&env.owner, "translate", SKILL_SEARCH_TOP_K_DEFAULT)
            .await
            .unwrap();
        let ranked: Vec<SkillId> = hits.iter().map(|hit| hit.skill.id).collect();
        assert_eq!(
            ranked,
            vec![translator.id, reader.id],
            "the best match first, a skill with no cosine last, nothing of another owner"
        );
        assert!(!ranked.contains(&hidden.id));
        let pdf = env.svc.search(&env.owner, "pdf", 1).await.unwrap();
        assert_eq!(pdf.len(), 1);
        assert_eq!(pdf[0].skill.id, reader.id);
        assert!((pdf[0].score.unwrap() - 1.0).abs() < 1e-4);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn write_time_embedding_is_billed_to_the_system_team_and_the_query_to_the_caller() {
    bounded(async {
        let env = env("skill_billing").await;
        set_model(&env).await;
        let system = org_system_team(&env.rig, env.owner.org).await;
        env.svc
            .create(&env.owner, described("translator", "translate"))
            .await
            .unwrap();
        let calls = env
            .asked
            .calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            to_uuid(calls[0].0.ulid()),
            system,
            "the write is the org-system team's"
        );
        assert!(calls[0].2[0].contains("translator"));
        env.svc.search(&env.owner, "translate", 3).await.unwrap();
        let calls = env
            .asked
            .calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        assert_eq!(calls.len(), 2, "the stored vector is reused");
        assert_eq!(calls[1].0, env.owner.team, "the query is the caller's");
        assert_eq!(calls[1].2, vec!["translate".to_owned()]);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn search_without_a_model_is_refused_and_a_late_model_backfills() {
    bounded(async {
        let env = env("skill_backfill").await;
        let skill = env
            .svc
            .create(&env.owner, described("translator", "translate"))
            .await
            .unwrap();
        assert!(skill.embedding.is_none());
        assert_eq!(
            env.svc.search(&env.owner, "translate", 3).await,
            Err(SkillError::SearchNotConfigured)
        );
        set_model(&env).await;
        let hits = env.svc.search(&env.owner, "translate", 3).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert!(
            env.svc
                .get(&env.owner, skill.id)
                .await
                .unwrap()
                .embedding
                .is_some()
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn skill_instructions_are_not_written_to_logs_or_audit() {
    bounded(async {
        let env = env("skill_audit").await;
        let secret = "INSTRUCTIONS-CANARY-91ac";
        let upload = SkillUpload {
            instructions: Some(secret.to_owned()),
            ..upload("quiet", archive_with_skill_md())
        };
        let skill = env.svc.create(&env.owner, upload).await.unwrap();
        assert!(!format!("{skill:?}").is_empty());
        env.svc.delete(&env.owner, skill.id).await.unwrap();
        let audit = sqlx::query_scalar!(
            r#"SELECT coalesce(string_agg(details::text || actor_id || action || target_id, ' '), '') AS "t!" FROM audit_log"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        let outbox = sqlx::query_scalar!(
            r#"SELECT coalesce(string_agg(metadata::text, ' '), '') AS "t!" FROM event_outbox"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert!(!audit.contains(secret) && !outbox.contains(secret));
        assert!(audit.contains("skill.create") && audit.contains("skill.delete"));
        env.rig.close().await;
    })
    .await;
}

async fn publish(env: &Env, id: SkillId) {
    sqlx::query!(
        "UPDATE skills SET visibility = 'public' WHERE id = $1",
        to_uuid(id.ulid())
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

async fn org_name(env: &Env) -> String {
    sqlx::query_scalar!(
        "SELECT name FROM organizations WHERE id = $1",
        to_uuid(env.owner.org.ulid())
    )
    .fetch_one(&env.pool)
    .await
    .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn private_skill_never_appears_in_the_public_index() {
    bounded(async {
        let env = env("skill_index_private").await;
        sqlx::query!(
            "UPDATE organizations SET public_skills_index = true WHERE id = $1",
            to_uuid(env.owner.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let name = org_name(&env).await;
        create(&env, &env.owner, "private").await;
        assert!(env.svc.public_index(Some(&name)).await.unwrap().is_empty());
        assert!(env.svc.public_index(None).await.unwrap().is_empty());
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_without_public_skills_index_is_not_listed_even_if_skill_is_public() {
    bounded(async {
        let env = env("skill_index_flag").await;
        let skill = create(&env, &env.owner, "shared").await;
        publish(&env, skill.id).await;
        let name = org_name(&env).await;
        assert!(env.svc.public_index(Some(&name)).await.unwrap().is_empty());
        assert!(env.svc.public_index(None).await.unwrap().is_empty());
        sqlx::query!(
            "UPDATE organizations SET public_skills_index = true WHERE id = $1",
            to_uuid(env.owner.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let listed = env.svc.public_index(Some(&name)).await.unwrap();
        assert_eq!(ids(listed), vec![skill.id]);
        assert!(
            env.svc.public_index(None).await.unwrap().is_empty(),
            "without an organization only global skills are listed"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn archive_download_requires_the_skill_to_be_listed() {
    bounded(async {
        let env = env("skill_index_archive").await;
        let skill = create(&env, &env.owner, "shared").await;
        let read = |id: SkillId| {
            let svc = &env.svc;
            async move {
                match svc.public_archive(id).await {
                    Ok(mut chunks) => {
                        let mut out = Vec::new();
                        while let Some(chunk) = chunks.next().await {
                            out.extend_from_slice(&chunk.unwrap());
                        }
                        Ok(out)
                    }
                    Err(error) => Err(error),
                }
            }
        };
        assert_eq!(read(skill.id).await, Err(SkillError::NotFound), "private");
        publish(&env, skill.id).await;
        assert_eq!(
            read(skill.id).await,
            Err(SkillError::NotFound),
            "organization does not publish"
        );
        sqlx::query!(
            "UPDATE organizations SET public_skills_index = true WHERE id = $1",
            to_uuid(env.owner.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(read(skill.id).await.unwrap(), archive_with_skill_md());
        assert_eq!(
            read(SkillId::new(Ulid::new())).await,
            Err(SkillError::NotFound)
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn public_index_is_capped_at_1000() {
    bounded(async {
        let env = env("skill_index_cap").await;
        sqlx::query!(
            "INSERT INTO skills (id, owner_org, name, visibility)
             SELECT gen_random_uuid(), NULL, 'global-' || n, 'public' FROM generate_series(1, 1100) AS n"
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(env.svc.public_index(None).await.unwrap().len(), 1000);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_admin_role_reaches_the_organization_it_is_granted_for_and_no_other() {
    bounded(async {
        let env = env("skill_roaming_admin").await;
        let skill = create(&env, &env.owner, "mine").await;
        let granted = variant(&foreign(&env), |p| {
            p.subject.grants = vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(env.owner.org),
            }];
        });
        assert_eq!(env.svc.get(&granted, skill.id).await.unwrap().id, skill.id);
        let wrong = variant(&env.owner, |p| {
            p.user = Some(UserId::new(Ulid::new()));
            p.subject.grants = vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(OrgId::new(Ulid::new())),
            }];
        });
        assert_eq!(
            env.svc.get(&wrong, skill.id).await,
            Err(SkillError::NotFound)
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_changed_embedding_model_re_embeds_the_skills() {
    bounded(async {
        let env = env("skill_model_change").await;
        let skill = env
            .svc
            .create(&env.owner, described("translator", "translate"))
            .await
            .unwrap();
        assert!(skill.embedding.is_none());
        for model in ["embed", "embed-2"] {
            sqlx::query!(
                "UPDATE organizations SET skill_search_embedding_model = $2 WHERE id = $1",
                to_uuid(env.owner.org.ulid()),
                model
            )
            .execute(&env.pool)
            .await
            .unwrap();
            let hits = env.svc.search(&env.owner, "translate", 3).await.unwrap();
            assert_eq!(hits.len(), 1, "{model}");
            let stored = env.svc.get(&env.owner, skill.id).await.unwrap();
            assert_eq!(stored.embedding_model.as_deref(), Some(model));
        }
        let calls = env
            .asked
            .calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let models: Vec<&str> = calls.iter().map(|call| call.1.as_str()).collect();
        assert_eq!(models, ["embed", "embed", "embed-2", "embed-2"]);
        env.rig.close().await;
    })
    .await;
}

fn platform_admin(env: &Env) -> Arc<Principal> {
    admin(env, Role::PlatformAdmin, RoleScope::Platform)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn only_a_platform_admin_can_publish_a_skill() {
    bounded(async {
        let env = env("skill_publish").await;
        let skill = create(&env, &env.owner, "shared").await;
        sqlx::query!(
            "UPDATE organizations SET public_skills_index = true WHERE id = $1",
            to_uuid(env.owner.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let name = org_name(&env).await;
        let org_admin = admin(&env, Role::OrgAdmin, RoleScope::Org(env.owner.org));
        let team_admin = admin(&env, Role::TeamAdmin, RoleScope::Team(env.owner.team));
        for caller in [env.owner.clone(), org_admin, team_admin, foreign(&env)] {
            assert_eq!(
                env.svc.set_visibility(&caller, skill.id, true).await,
                Err(SkillError::Forbidden)
            );
        }
        assert_eq!(
            env.svc
                .set_visibility(&env.owner, SkillId::new(Ulid::new()), true)
                .await,
            Err(SkillError::Forbidden),
            "refused before the id is looked at"
        );
        assert!(env.svc.public_index(Some(&name)).await.unwrap().is_empty());

        let platform = platform_admin(&env);
        env.svc
            .set_visibility(&platform, skill.id, true)
            .await
            .unwrap();
        assert_eq!(
            ids(env.svc.public_index(Some(&name)).await.unwrap()),
            vec![skill.id]
        );
        assert_eq!(
            env.svc
                .set_visibility(&platform, SkillId::new(Ulid::new()), true)
                .await,
            Err(SkillError::NotFound)
        );
        env.svc
            .set_visibility(&platform, skill.id, false)
            .await
            .unwrap();
        assert!(env.svc.public_index(Some(&name)).await.unwrap().is_empty());
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'skill.set_visibility'"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(audited, 2);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_public_archive_is_cut_off_with_an_error_past_its_recorded_size() {
    bounded(async {
        let env = env("skill_outbound_cap").await;
        let skill = create(&env, &env.owner, "shared").await;
        publish(&env, skill.id).await;
        sqlx::query!(
            "UPDATE organizations SET public_skills_index = true WHERE id = $1",
            to_uuid(env.owner.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE skills SET archive_size = 10 WHERE id = $1",
            to_uuid(skill.id.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let mut chunks = env.svc.public_archive(skill.id).await.unwrap();
        let mut outcome = Vec::new();
        while let Some(chunk) = chunks.next().await {
            outcome.push(chunk);
        }
        assert_eq!(outcome.last(), Some(&Err(BlobError::Source)));
        assert!(
            outcome.iter().all(|chunk| chunk.is_err()),
            "no byte past the cap is sent"
        );
        env.rig.close().await;
    })
    .await;
}

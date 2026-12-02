//! The administrator's view of memories and hosted skills (design §8.23.4, §8.23.5, §8.23.26).
//!
//! D2 exception: the repositories, the sealer and the blob store are typed in-memory stand-ins.
//! What is under test is the use cases' decisions: whose rows an administrator sees, when a value
//! is opened, the version precondition and the removal of a skill's archive. The actors are real
//! `Subject`s with real grants.

use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream, StreamExt};
use litellm_app::UlidGen;
use litellm_app::platform::memory::{
    AdminMemoryEdit, MemoryAdmin, MemoryAdminError, MemoryAdminFlows,
};
use litellm_app::platform::skills::{SkillAdmin, SkillAdminError, SkillAdminFlows};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{BlobId, MemoryId, OrgId, SkillId, TeamId, UserId};
use litellm_ports::blob::{BlobError, BlobRef, BlobStore, ChunkSealer, SealFailure};
use litellm_ports::platform::{
    AdminReach, MemoryAdminFilter, MemoryAdminRepo, MemoryChange, MemoryRepoError, NewSkill, Skill,
    SkillAdminRepo, SkillArchive, SkillRepo, SkillRepoError, StoredMemory,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::json;
use ulid::Ulid;

fn id(n: u128) -> Ulid {
    Ulid::from_parts(1_793_491_200_000, n)
}

fn org(n: u128) -> OrgId {
    OrgId::new(id(n))
}

fn team(n: u128) -> TeamId {
    TeamId::new(id(n))
}

fn actor(grants: Vec<RoleGrant>) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(id(100)),
            },
            grants,
        },
        audit_id: "user:test".to_owned(),
    }
}

fn grant(role: Role, scope: RoleScope) -> Actor {
    actor(vec![RoleGrant { role, scope }])
}

fn platform_admin() -> Actor {
    grant(Role::PlatformAdmin, RoleScope::Platform)
}

fn platform_viewer() -> Actor {
    grant(Role::PlatformViewer, RoleScope::Platform)
}

fn org_admin(n: u128) -> Actor {
    grant(Role::OrgAdmin, RoleScope::Org(org(n)))
}

fn team_admin() -> Actor {
    grant(Role::TeamAdmin, RoleScope::Team(team(1)))
}

fn member() -> Actor {
    grant(Role::Member, RoleScope::Team(team(1)))
}

const PLAIN: &str = "the-secret-memory-text";

/// Seals by prefixing a marker: reversible, and never equal to the plain text.
struct MarkerSealer;

impl ChunkSealer for MarkerSealer {
    fn seal<'a>(
        &'a self,
        _team: TeamId,
        _aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move { Ok([b"S:".as_slice(), plain].concat()) })
    }

    fn open<'a>(
        &'a self,
        _team: TeamId,
        _aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move {
            sealed
                .strip_prefix(b"S:")
                .map(<[u8]>::to_vec)
                .ok_or(SealFailure::Failed)
        })
    }
}

fn now() -> jiff::Timestamp {
    jiff::Timestamp::from_second(1_793_491_200).unwrap_or(jiff::Timestamp::UNIX_EPOCH)
}

fn stored(n: u128, org_n: u128, key: &str) -> StoredMemory {
    StoredMemory {
        id: MemoryId::new(id(n)),
        org: org(org_n),
        team: Some(team(org_n)),
        user: None,
        key: key.to_owned(),
        value_ciphertext: [b"S:".as_slice(), PLAIN.as_bytes()].concat(),
        dek_team: team(org_n),
        metadata: json!({"k": 1}),
        created_by: None,
        created_at: now(),
        updated_at: now(),
        version: 1,
    }
}

#[derive(Default)]
struct MemoryRows(Mutex<Vec<StoredMemory>>);

impl MemoryRows {
    fn with(rows: Vec<StoredMemory>) -> MemoryRows {
        MemoryRows(Mutex::new(rows))
    }

    fn all(&self) -> Vec<StoredMemory> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl MemoryAdminRepo for MemoryRows {
    async fn list_in(
        &self,
        reach: &AdminReach,
        filter: &MemoryAdminFilter,
        after: Option<MemoryId>,
        limit: u64,
    ) -> Result<Vec<StoredMemory>, MemoryRepoError> {
        let mut rows: Vec<StoredMemory> = self
            .all()
            .into_iter()
            .filter(|row| match reach {
                AdminReach::All => true,
                AdminReach::Orgs(orgs) => orgs.contains(&row.org),
            })
            .filter(|row| filter.org.is_none_or(|org| org == row.org))
            .filter(|row| after.is_none_or(|after| row.id > after))
            .collect();
        rows.sort_by_key(|row| row.id);
        rows.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        Ok(rows)
    }

    async fn get_by_id(&self, id: MemoryId) -> Result<Option<StoredMemory>, MemoryRepoError> {
        Ok(self.all().into_iter().find(|row| row.id == id))
    }

    async fn update_at_version(
        &self,
        _audit: &AuditEntry,
        id: MemoryId,
        expected: u64,
        change: &MemoryChange<'_>,
    ) -> Result<Option<StoredMemory>, MemoryRepoError> {
        let mut rows = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(row) = rows
            .iter_mut()
            .find(|row| row.id == id && row.version == expected)
        else {
            return Ok(None);
        };
        if let Some(sealed) = change.value_ciphertext {
            row.value_ciphertext = sealed.to_vec();
        }
        if let Some(metadata) = change.metadata {
            row.metadata = metadata.clone();
        }
        row.version += 1;
        Ok(Some(row.clone()))
    }

    async fn delete_row(
        &self,
        _audit: &AuditEntry,
        org: OrgId,
        id: MemoryId,
    ) -> Result<(), MemoryRepoError> {
        let mut rows = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let before = rows.len();
        rows.retain(|row| !(row.id == id && row.org == org));
        if rows.len() == before {
            Err(MemoryRepoError::NotFound)
        } else {
            Ok(())
        }
    }
}

fn memories() -> MemoryAdmin<MemoryRows, MarkerSealer, UlidGen> {
    MemoryAdmin::new(
        MemoryRows::with(vec![stored(1, 1, "a"), stored(2, 2, "b")]),
        MarkerSealer,
        UlidGen,
    )
}

#[tokio::test]
async fn a_memory_listing_never_carries_a_value() {
    let admin = memories();
    let listed = admin
        .list(&platform_admin(), MemoryAdminFilter::default(), None, 50)
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(listed.len(), 2);
    assert!(listed.iter().all(|row| row.value.is_none()));
}

#[tokio::test]
async fn only_a_writer_sees_the_value_of_a_memory() {
    let admin = memories();
    let row = MemoryId::new(id(1));
    let by_admin = admin
        .get(&org_admin(1), row)
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(by_admin.value.as_ref().map(|v| v.expose()), Some(PLAIN));
    let by_viewer = admin
        .get(&platform_viewer(), row)
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(by_viewer.key, "a");
    assert!(by_viewer.value.is_none());
}

#[tokio::test]
async fn an_administrator_of_another_organization_sees_neither_row_nor_listing() {
    let admin = memories();
    let theirs = MemoryId::new(id(2));
    assert_eq!(
        admin.get(&org_admin(1), theirs).await,
        Err(MemoryAdminError::NotFound)
    );
    assert_eq!(
        admin
            .update(
                &org_admin(1),
                theirs,
                1,
                AdminMemoryEdit {
                    value: Some("x".to_owned()),
                    metadata: None
                }
            )
            .await,
        Err(MemoryAdminError::NotFound)
    );
    assert_eq!(
        admin.delete(&org_admin(1), theirs).await,
        Err(MemoryAdminError::NotFound)
    );
    let listed = admin
        .list(&org_admin(1), MemoryAdminFilter::default(), None, 50)
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        listed.iter().map(|row| row.org).collect::<Vec<_>>(),
        vec![org(1)]
    );
    // naming the other organization in the filter does not widen the reach
    let narrowed = admin
        .list(
            &org_admin(1),
            MemoryAdminFilter {
                org: Some(org(2)),
                ..MemoryAdminFilter::default()
            },
            None,
            50,
        )
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(narrowed.is_empty());
}

#[tokio::test]
async fn team_roles_and_members_are_refused_the_administrators_view() {
    let admin = memories();
    for caller in [team_admin(), member()] {
        assert_eq!(
            admin
                .list(&caller, MemoryAdminFilter::default(), None, 50)
                .await,
            Err(MemoryAdminError::Forbidden)
        );
        assert_eq!(
            admin.get(&caller, MemoryId::new(id(1))).await,
            Err(MemoryAdminError::NotFound)
        );
        assert_eq!(
            admin.delete(&caller, MemoryId::new(id(1))).await,
            Err(MemoryAdminError::NotFound)
        );
    }
}

#[tokio::test]
async fn an_edit_needs_the_version_read_and_a_reader_cannot_write() {
    let admin = memories();
    let row = MemoryId::new(id(1));
    let edit = |value: &str| AdminMemoryEdit {
        value: Some(value.to_owned()),
        metadata: None,
    };
    assert_eq!(
        admin.update(&org_admin(1), row, 7, edit("new")).await,
        Err(MemoryAdminError::VersionConflict)
    );
    assert_eq!(
        admin.update(&platform_viewer(), row, 1, edit("new")).await,
        Err(MemoryAdminError::Forbidden)
    );
    assert_eq!(
        admin
            .update(
                &org_admin(1),
                row,
                1,
                AdminMemoryEdit {
                    value: None,
                    metadata: None
                }
            )
            .await,
        Err(MemoryAdminError::EmptyUpdate)
    );
    let updated = admin
        .update(&org_admin(1), row, 1, edit("new"))
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(updated.version, 2);
    assert_eq!(updated.value.as_ref().map(|v| v.expose()), Some("new"));
    // the same version cannot be used twice
    assert_eq!(
        admin.update(&org_admin(1), row, 1, edit("again")).await,
        Err(MemoryAdminError::VersionConflict)
    );
}

#[tokio::test]
async fn an_oversized_value_is_refused_and_a_deleted_row_is_gone() {
    let admin = memories();
    let row = MemoryId::new(id(1));
    let huge = "x".repeat(2 * 1024 * 1024);
    assert_eq!(
        admin
            .update(
                &org_admin(1),
                row,
                1,
                AdminMemoryEdit {
                    value: Some(huge),
                    metadata: None
                }
            )
            .await,
        Err(MemoryAdminError::TooLarge)
    );
    admin
        .delete(&org_admin(1), row)
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        admin.get(&org_admin(1), row).await,
        Err(MemoryAdminError::NotFound)
    );
}

// ----- skills -----

fn skill(n: u128, owner: Option<OrgId>, blob: u128) -> Skill {
    Skill {
        id: SkillId::new(id(n)),
        owner_org: owner,
        name: format!("skill-{n}"),
        team: owner.map(|o| TeamId::new(o.ulid())),
        owner_principal: Some("user:x".to_owned()),
        display_title: None,
        description: None,
        instructions: Some("body that must not be listed".to_owned()),
        public: false,
        archive: Some(SkillArchive {
            blob: BlobId::new(id(blob)),
            sha256: "0".repeat(64),
            size: 10,
        }),
        embedding: None,
        embedding_model: None,
        created_at: now(),
        version: 1,
    }
}

#[derive(Default)]
struct SkillRows(Mutex<Vec<Skill>>);

impl SkillRows {
    fn all(&self) -> Vec<Skill> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl SkillRepo for SkillRows {
    async fn create(
        &self,
        _audit: &AuditEntry,
        _id: SkillId,
        _new: &NewSkill,
        _max_per_org: usize,
    ) -> Result<Skill, SkillRepoError> {
        Err(SkillRepoError::Db("not used".to_owned()))
    }

    async fn get(&self, id: SkillId) -> Result<Option<Skill>, SkillRepoError> {
        Ok(self.all().into_iter().find(|row| row.id == id))
    }

    async fn list_in_org(&self, org: OrgId) -> Result<Vec<Skill>, SkillRepoError> {
        Ok(self
            .all()
            .into_iter()
            .filter(|row| row.owner_org == Some(org))
            .collect())
    }

    async fn delete(&self, _audit: &AuditEntry, id: SkillId) -> Result<Skill, SkillRepoError> {
        let mut rows = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let at = rows
            .iter()
            .position(|row| row.id == id)
            .ok_or(SkillRepoError::NotFound)?;
        Ok(rows.remove(at))
    }

    async fn set_embedding(
        &self,
        _id: SkillId,
        _version: u64,
        _model: &str,
        _vector: &[f32],
    ) -> Result<(), SkillRepoError> {
        Ok(())
    }

    async fn set_public(
        &self,
        _audit: &AuditEntry,
        id: SkillId,
        public: bool,
    ) -> Result<(), SkillRepoError> {
        let mut rows = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let row = rows
            .iter_mut()
            .find(|row| row.id == id)
            .ok_or(SkillRepoError::NotFound)?;
        row.public = public;
        Ok(())
    }

    async fn public_index(
        &self,
        _org: Option<&str>,
        _limit: usize,
    ) -> Result<Vec<Skill>, SkillRepoError> {
        Ok(Vec::new())
    }

    async fn listed(&self, _id: SkillId) -> Result<Option<Skill>, SkillRepoError> {
        Ok(None)
    }
}

impl SkillAdminRepo for SkillRows {
    async fn list_in(&self, reach: &AdminReach) -> Result<Vec<Skill>, SkillRepoError> {
        Ok(self
            .all()
            .into_iter()
            .filter(|row| match reach {
                AdminReach::All => true,
                AdminReach::Orgs(orgs) => row.owner_org.is_some_and(|o| orgs.contains(&o)),
            })
            .collect())
    }
}

#[derive(Default)]
struct Blobs {
    deleted: Mutex<Vec<(TeamId, BlobId)>>,
}

impl BlobStore for Blobs {
    fn put<'a>(
        &'a self,
        _team: TeamId,
        _body: BoxStream<'a, Result<Bytes, BlobError>>,
        _max_bytes: u64,
    ) -> impl std::future::Future<Output = Result<BlobRef, BlobError>> + Send + 'a {
        async { Err(BlobError::Source) }
    }

    fn open<'a>(&'a self, _team: TeamId, _id: BlobId) -> BoxStream<'a, Result<Bytes, BlobError>> {
        stream::empty().boxed()
    }

    fn delete(
        &self,
        team: TeamId,
        id: BlobId,
    ) -> impl std::future::Future<Output = Result<(), BlobError>> + Send {
        self.deleted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((team, id));
        async { Ok(()) }
    }
}

/// Lets the test read what the use case deleted.
struct SharedBlobs(Arc<Blobs>);

impl BlobStore for SharedBlobs {
    fn put<'a>(
        &'a self,
        team: TeamId,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        max_bytes: u64,
    ) -> impl std::future::Future<Output = Result<BlobRef, BlobError>> + Send + 'a {
        self.0.put(team, body, max_bytes)
    }

    fn open<'a>(&'a self, team: TeamId, id: BlobId) -> BoxStream<'a, Result<Bytes, BlobError>> {
        self.0.open(team, id)
    }

    fn delete(
        &self,
        team: TeamId,
        id: BlobId,
    ) -> impl std::future::Future<Output = Result<(), BlobError>> + Send {
        self.0.delete(team, id)
    }
}

fn skills() -> (SkillAdmin<SkillRows, SharedBlobs, UlidGen>, Arc<Blobs>) {
    let rows = SkillRows(Mutex::new(vec![
        skill(1, Some(org(1)), 11),
        skill(2, Some(org(2)), 12),
        skill(3, None, 13),
    ]));
    let blobs = Arc::new(Blobs::default());
    (
        SkillAdmin::new(rows, SharedBlobs(Arc::clone(&blobs)), UlidGen),
        blobs,
    )
}

#[tokio::test]
async fn a_skill_listing_is_the_administrators_scope_and_shows_no_instructions() {
    let (admin, _) = skills();
    let names = |rows: Vec<Skill>| rows.into_iter().map(|row| row.name).collect::<Vec<_>>();
    assert_eq!(
        names(
            admin
                .list(&org_admin(1))
                .await
                .unwrap_or_else(|e| panic!("{e}"))
        ),
        vec!["skill-1".to_owned()]
    );
    let mut all = names(
        admin
            .list(&platform_admin())
            .await
            .unwrap_or_else(|e| panic!("{e}")),
    );
    all.sort();
    assert_eq!(all, vec!["skill-1", "skill-2", "skill-3"]);
    assert_eq!(admin.list(&member()).await, Err(SkillAdminError::Forbidden));
    assert_eq!(
        admin.list(&team_admin()).await,
        Err(SkillAdminError::Forbidden)
    );
}

#[tokio::test]
async fn deleting_a_skill_removes_its_archive_blob() {
    let (admin, blobs) = skills();
    admin
        .delete(&org_admin(1), SkillId::new(id(1)))
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        admin.get(&org_admin(1), SkillId::new(id(1))).await,
        Err(SkillAdminError::NotFound)
    );
    let deleted = blobs
        .deleted
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    assert_eq!(deleted, vec![(team(1), BlobId::new(id(11)))]);
}

#[tokio::test]
async fn another_organizations_skill_is_not_found_and_keeps_its_blob() {
    let (admin, blobs) = skills();
    let theirs = SkillId::new(id(2));
    assert_eq!(
        admin.get(&org_admin(1), theirs).await,
        Err(SkillAdminError::NotFound)
    );
    assert_eq!(
        admin.delete(&org_admin(1), theirs).await,
        Err(SkillAdminError::NotFound)
    );
    assert_eq!(
        admin
            .set_public(&org_admin(1), theirs, true)
            .await
            .map(|_| ()),
        Err(SkillAdminError::NotFound)
    );
    // a global skill is not an organization administrator's either
    assert_eq!(
        admin.delete(&org_admin(1), SkillId::new(id(3))).await,
        Err(SkillAdminError::NotFound)
    );
    assert!(admin.get(&platform_admin(), theirs).await.is_ok());
    assert!(
        blobs
            .deleted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    );
}

#[tokio::test]
async fn only_a_platform_administrator_publishes_a_skill() {
    let (admin, _) = skills();
    let mine = SkillId::new(id(1));
    assert_eq!(
        admin
            .set_public(&org_admin(1), mine, true)
            .await
            .map(|_| ()),
        Err(SkillAdminError::Forbidden)
    );
    assert_eq!(
        admin
            .set_public(&platform_viewer(), mine, true)
            .await
            .map(|_| ()),
        Err(SkillAdminError::Forbidden)
    );
    let shown = admin
        .set_public(&platform_admin(), mine, true)
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(shown.public);
}

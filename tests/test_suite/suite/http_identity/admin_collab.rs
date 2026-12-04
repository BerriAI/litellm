//! What the sample rig (`AdminRig::for_samples`) gives the management routes that seal state under
//! a team or an organization data key: one key ring for every sealer of the rig, and the data keys
//! the sealers open, created before the first request.
//!
//! A sealer creates a missing data key under the active KEK its configuration snapshot knows, and
//! the rig's snapshot is loaded before the KEK is initialized, so the data keys are created here,
//! directly in the store, under the KEK that `admin_models::ensure_kek` made active. Every sealer
//! of the rig is built over `ring()`, so a value one route sealed is opened by every other.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::config::SnapshotHandle;
use litellm_app::secrets::{OrgSealer, TeamSealer};
use litellm_domain::ids::{OrgId, TeamId};
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::org_dek::PgOrgDeks;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::blob::{ChunkSealer, SealFailure};
use litellm_ports::secrets::{Envelope, KekId, OrgDekRepo, TeamDekRepo};
use litellm_util::secret::SecretValue;

use super::Base;
use super::admin_identity::AdminRig;
use super::admin_models::KEK;

/// 32 zero bytes, base64: the key material of the rig's data-key sealers.
const MATERIAL: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";

/// The data-key sealer of the rig: only the KEK that `ensure_kek` makes active.
pub(super) fn ring() -> KeyRing {
    KeyRing::from_material(KekId(KEK.to_owned()), SecretValue::new(MATERIAL))
        .expect("the rig's key material is 32 bytes of base64")
}

pub(super) type RigTeamSealer = TeamSealer<KeyRing, PgTeamDekRepo>;

pub(super) type RigOrgSealer = OrgSealer<KeyRing, PgOrgDeks>;

/// A sealer of team data keys over `ring()`.
pub(super) fn team_sealer(base: &Base, snapshot: SnapshotHandle) -> RigTeamSealer {
    TeamSealer::new(
        ring(),
        PgTeamDekRepo::new(&base.pools),
        snapshot,
        Duration::from_secs(60),
        64,
    )
}

/// A sealer of organization data keys over `ring()`; each call is a sealer of its own (the cache
/// is per sealer, the data key is the stored one).
pub(super) fn org_sealer(base: &Base, snapshot: SnapshotHandle) -> RigOrgSealer {
    OrgSealer::new(
        ring(),
        PgOrgDeks::new(&base.pools),
        snapshot,
        Duration::from_secs(60),
        64,
    )
}

/// A team sealer behind a handle, for the stores that take their sealer by value.
pub(super) struct SharedTeamSealer(pub(super) Arc<RigTeamSealer>);

impl ChunkSealer for SharedTeamSealer {
    fn seal<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        ChunkSealer::seal(self.0.as_ref(), team, aad, plain)
    }

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        ChunkSealer::open(self.0.as_ref(), team, aad, sealed)
    }
}

/// The system team of the fixture organization (the team its agents seal under).
pub(super) async fn system_team(rig: &AdminRig) -> TeamId {
    let id = sqlx::query_scalar!(
        r#"SELECT id AS "id!" FROM teams WHERE org_id = $1 AND is_system AND deleted_at IS NULL"#,
        to_uuid(rig.base.org.ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .expect("the fixture organization has a system team");
    TeamId::new(from_uuid(id))
}

/// Creates the data keys of the fixture teams (the fixture team and the system team of the
/// organization) and of the fixture organization, under the active KEK. Called once, after
/// `ensure_kek`.
pub(super) async fn prepare(rig: &AdminRig) {
    let kek = KekId(KEK.to_owned());
    let envelope = ring();
    let teams = PgTeamDekRepo::new(&rig.base.pools);
    for team in [rig.base.team, system_team(rig).await] {
        teams
            .get_or_create(team, &kek, || envelope.new_wrapped_data_key(&kek))
            .await
            .expect("the team data key is created under the active KEK");
    }
    let org: OrgId = rig.base.org;
    PgOrgDeks::new(&rig.base.pools)
        .get_or_create(org, &kek, || envelope.new_wrapped_data_key(&kek))
        .await
        .expect("the organization data key is created under the active KEK");
}

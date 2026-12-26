use crate::{
    AuthHost, Error, TeamCopy,
    authn::key::{KeyRecord, UI_TEAM_ID},
    host::Rows,
};

use super::KeyTeam;

pub(super) enum Read<R: Rows> {
    Stored(KeyTeam<R::Team>),
    KeyCopy(TeamCopy<R>),
}

pub(super) async fn read<H: AuthHost>(
    host: &H,
    record: &KeyRecord,
) -> Result<Option<Read<H::Rows>>, Error> {
    let Some(team_id) = record.team_id.as_deref() else {
        return Ok(None);
    };
    let loaded = match team_id {
        UI_TEAM_ID => None,
        team_id => host.find_key_team(team_id).await?,
    };
    if let Some(team) = loaded {
        return Ok(Some(Read::Stored(team)));
    }
    let object_permission = match record.team_object_permission_id.as_deref() {
        None => None,
        Some(id) => host.find_object_permission(id).await?,
    };
    Ok(Some(Read::KeyCopy(TeamCopy {
        team_id: team_id.to_owned(),
        object_permission,
    })))
}

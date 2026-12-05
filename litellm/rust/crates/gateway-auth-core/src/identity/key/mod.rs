use crate::{
    Affiliation, AuthHost, Error, Holder, KeyHash, Named, Team, Token,
    authn::key::Keyed,
    host::{AffiliationRead, EndUserRow, KeyRow, MembershipRow, OrgRow, Rows},
    outcome::Refused,
};

mod owner;
pub(crate) mod project;
mod team;

#[derive(Clone, Debug, PartialEq)]
pub struct Owner<U> {
    /// Deactivated through SCIM.
    pub deactivated: bool,
    pub row: U,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KeyTeam<T> {
    pub row: T,
    pub organization_id: Option<String>,
}

/// A virtual key that passed its checks, with what it belongs to and the request's end user.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyContext<R: Rows> {
    pub key: R::Key,
    pub affiliation: Affiliation<R>,
    pub end_user: R::EndUser,
}

#[derive(Clone, Debug, PartialEq)]
pub enum KeyIdentity<R: Rows> {
    /// No master key is configured, so any token, the one a pass-through endpoint read included, is let through.
    NoMasterKey {
        token: Option<Token>,
    },
    UserAuthRoute,
    CachedAdmin {
        key: R::Key,
        end_user: R::EndUser,
    },
    /// `hash` is the master key's hash, which the host caches the admin identity under.
    MasterKey {
        hash: KeyHash,
        end_user: R::EndUser,
    },
    VirtualKey(Box<KeyContext<R>>),
}

pub fn organization_id(key_org_id: Option<String>, team_org_id: Option<String>) -> Option<String> {
    key_org_id.or(team_org_id)
}

pub async fn organization<H: AuthHost>(host: &H, org_id: &str) -> Result<Option<OrgRow<H>>, Error> {
    Ok(Box::pin(host.find_org(org_id, AffiliationRead::Key))
        .await?
        .map(|org| org.row))
}

pub async fn membership<H: AuthHost>(
    host: &H,
    user_id: Option<&str>,
    team_id: Option<&str>,
) -> Result<Option<MembershipRow<H>>, Error> {
    match (user_id, team_id) {
        (Some(user_id), Some(team_id)) => {
            Box::pin(host.load_team_membership(user_id, team_id, AffiliationRead::Key)).await
        }
        _ => Ok(None),
    }
}

/// Who holds a verified virtual key: its owner, team, organization and project, read before any budget.
pub(crate) async fn resolve_principal<H: AuthHost>(
    host: &H,
    key: Keyed<KeyRow<H>>,
    end_user: EndUserRow<H>,
) -> Result<KeyPrincipal<H::Rows>, Refused<H::Rows>> {
    host.prefetch_auth_objects(&key.row, &end_user).await?;
    let owner = owner::read(host, &key.record)
        .await
        .map_err(|denial| Refused::new(denial, Some(&key.row)))?;
    let team = team::read(host, &key.record).await?;
    let org = if H::READ_KEY_AFFILIATIONS_IN_PRINCIPAL {
        let team_org_id = match &team {
            Some(team::Read::Stored(team)) => team.organization_id.clone(),
            _ => None,
        };
        match organization_id(key.record.org_id.clone(), team_org_id) {
            Some(id) => {
                let org = Box::pin(organization(host, &id)).await?;
                Named::of(Some(id), org)
            }
            None => None,
        }
    } else {
        None
    };
    let membership = if H::READ_KEY_AFFILIATIONS_IN_PRINCIPAL
        && owner.is_some()
        && matches!(&team, Some(team::Read::Stored(_)))
    {
        Box::pin(membership(
            host,
            key.record.user_id.as_deref(),
            key.record.team_id.as_deref(),
        ))
        .await?
    } else {
        None
    };
    let team = team.map(|team| match team {
        team::Read::Stored(team) => Team::Row(team.row),
        team::Read::KeyCopy(copy) => Team::KeyCopy(copy),
    });
    let project = project::read(host, &key.record).await?;
    Ok(KeyPrincipal {
        key,
        affiliation: Affiliation {
            holder: Holder::new(owner, team.map(|team| (team, membership))),
            org,
            project,
        },
        end_user,
    })
}

/// A virtual key with everything read about who holds it, which admission checks next.
pub(crate) struct KeyPrincipal<R: Rows> {
    pub(crate) key: Keyed<R::Key>,
    pub(crate) affiliation: Affiliation<R>,
    pub(crate) end_user: R::EndUser,
}

impl<R: Rows> From<KeyPrincipal<R>> for KeyContext<R> {
    fn from(principal: KeyPrincipal<R>) -> Self {
        Self {
            key: principal.key.row,
            affiliation: principal.affiliation,
            end_user: principal.end_user,
        }
    }
}

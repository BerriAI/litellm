use litellm_config::UserIdAffix;

use crate::{
    Affiliation, AuthHost, Holder, KeyHash, Named, Team, Token,
    authn::key::Keyed,
    host::{AffiliationRead, EndUserRow, KeyRow, Rows},
    identity::user_id::canonical_user_id,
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
    /// The id the key's owner was read as: its `user_id` without its `strip_user_id_affixes` affix.
    pub owner_id: Option<String>,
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

/// Who holds a verified virtual key: its owner, team, organization and project, read before any budget.
pub(crate) async fn resolve_principal<H: AuthHost>(
    host: &H,
    key: Keyed<KeyRow<H>>,
    end_user: EndUserRow<H>,
    user_id_affixes: &[UserIdAffix],
) -> Result<KeyPrincipal<H::Rows>, Refused<H::Rows>> {
    host.prefetch_auth_objects(&key.row, &end_user).await?;
    let owner_id = key
        .record
        .user_id
        .clone()
        .map(|user_id| canonical_user_id(user_id_affixes, user_id));
    let owner = owner::read(host, key.record.user_id.as_deref(), owner_id.clone())
        .await
        .map_err(|denial| Refused::new(denial, Some(&key.row)))?;
    let team = team::read(host, &key.record).await?;
    let org = if H::READ_KEY_AFFILIATIONS {
        let org_id = key.record.org_id.clone().or_else(|| match &team {
            Some(team::Read::Stored(team)) => team.organization_id.clone(),
            _ => None,
        });
        match org_id {
            Some(id) => {
                let org = Box::pin(host.find_org(&id, AffiliationRead::Key)).await?;
                Named::of(Some(id), org.map(|org| org.row))
            }
            None => None,
        }
    } else {
        None
    };
    let membership = match (&owner, &team, owner_id.as_deref(), &key.record.team_id) {
        (Some(_), Some(team::Read::Stored(_)), Some(user_id), Some(team_id))
            if H::READ_KEY_AFFILIATIONS =>
        {
            Box::pin(host.load_team_membership(user_id, team_id, AffiliationRead::Key)).await?
        }
        _ => None,
    };
    let team = team.map(|team| match team {
        team::Read::Stored(team) => Team::Row(team.row),
        team::Read::KeyCopy(copy) => Team::KeyCopy(copy),
    });
    let project = project::read(host, &key.record).await?;
    Ok(KeyPrincipal {
        key,
        owner_id,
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
    pub(crate) owner_id: Option<String>,
    pub(crate) affiliation: Affiliation<R>,
    pub(crate) end_user: R::EndUser,
}

impl<R: Rows> From<KeyPrincipal<R>> for KeyContext<R> {
    fn from(principal: KeyPrincipal<R>) -> Self {
        Self {
            key: principal.key.row,
            owner_id: principal.owner_id,
            affiliation: principal.affiliation,
            end_user: principal.end_user,
        }
    }
}
